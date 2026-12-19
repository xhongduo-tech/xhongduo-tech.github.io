#!/usr/bin/env python3
"""手写因果语言模型，供 5.7、5.8 的实验共同使用。
python tools/train_book_5_8.py 数据目录 独立运行目录 --dataset play
python tools/train_book_5_8.py 数据目录 独立运行目录 --dataset web
两个目录均在网站外。代码仅加载本地语料和本次生成的检查点。
"""
import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import time
import tarfile

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class Config:
    width: int = 64
    heads: int = 4
    kv: int = 4
    layers: int = 2
    context: int = 128
    dropout: float = 0.05
    modern: bool = False
    qknorm: bool = False


def rms(x, weight, eps=1e-5):
    return x * torch.rsqrt(x.float().square().mean(-1, keepdim=True)+eps).to(x.dtype)*weight


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return rms(x, self.weight)


def rope(x, pos):
    # 与 Llama 采用同一前后半配对约定。pos 是整个请求里的绝对编号。
    d = x.size(-1)
    assert d % 2 == 0
    rates = 10000.**(-torch.arange(0, d, 2, device=x.device).float()/d)
    phase = pos[:, None]*rates
    a, b = x.chunk(2, -1)
    c, s = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
    return torch.cat((a*c-b*s, b*c+a*s), -1)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h, g = cfg.width, cfg.heads, cfg.kv
        assert d % h == 0 and h % g == 0
        self.cfg = cfg
        self.q = nn.Linear(d, d, bias=not cfg.modern)
        self.k = nn.Linear(d, g*(d//h), bias=not cfg.modern)
        self.v = nn.Linear(d, g*(d//h), bias=not cfg.modern)
        self.out = nn.Linear(d, d, bias=not cfg.modern)
        self.qn, self.kn = [RMSNorm(d//h) if cfg.qknorm else nn.Identity() for _ in range(2)]
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, pos, old=None):
        b, t, d = x.shape
        h, g = self.cfg.heads, self.cfg.kv
        w = d//h
        q = self.qn(self.q(x).view(b, t, h, w).transpose(1, 2))
        k = self.kn(self.k(x).view(b, t, g, w).transpose(1, 2))
        v = self.v(x).view(b, t, g, w).transpose(1, 2)
        if self.cfg.modern:
            q, k = rope(q, pos), rope(k, pos)
        if old is not None:
            k = torch.cat([old[0], k], dim=2)
            v = torch.cat([old[1], v], dim=2)
        # 每组的查询被排为连续的行。无需把键值复制成 h 份。
        queries = q.reshape(b, g, (h//g)*t, w)
        scores = (queries @ k.transpose(-1, -2))/math.sqrt(w)
        scores = scores.view(b, g, h//g, t, -1)
        visible = torch.arange(k.size(-2), device=x.device)[None, :] <= pos[:, None]
        p = scores.masked_fill(~visible, -torch.inf).float().softmax(-1).to(q.dtype)
        y = self.drop(p).reshape(b, g, (h//g)*t, -1) @ v
        y = y.view(b, h, t, w).transpose(1, 2).reshape(b, t, d)
        return self.out(y), (k, v)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        norm = RMSNorm if cfg.modern else nn.LayerNorm
        self.n1, self.n2 = norm(d), norm(d)
        self.attn = Attention(cfg)
        m = 8*math.ceil(d/3) if cfg.modern else 4*d
        self.up = nn.Linear(d, m, bias=not cfg.modern)
        self.gate = nn.Linear(d, m, bias=False) if cfg.modern else None
        self.down = nn.Linear(m, d, bias=not cfg.modern)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, pos, old=None):
        y, cache = self.attn(self.n1(x), pos, old)
        x = x + self.drop(y)
        u = self.n2(x)
        if self.gate is None:
            hidden = F.gelu(self.up(u), approximate="tanh")
        else:
            hidden = F.silu(self.gate(u))*self.up(u)
        return x+self.drop(self.down(hidden)), cache


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token = nn.Embedding(256, cfg.width)
        self.position = None if cfg.modern else nn.Embedding(cfg.context, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = (RMSNorm if cfg.modern else nn.LayerNorm)(cfg.width)
        with torch.no_grad():
            for p in self.parameters():
                if p.ndim == 2:
                    p.normal_(0, .02)
            for m in self.modules():
                if isinstance(m, nn.Linear) and m.bias is not None:
                    m.bias.zero_()
            for b in self.blocks:
                for m in [b.attn.out, b.down]:
                    m.weight.div_(math.sqrt(2*cfg.layers))

    def forward(self, ids, past=None, last=False, trace=None):
        offset = 0 if past is None else past[0][0].size(-2)
        assert ids.ndim == 2 and 0 < ids.size(1) <= self.cfg.context-offset
        pos = torch.arange(offset, offset+ids.size(1), device=ids.device)
        x = self.token(ids)
        if self.position is not None:
            x = x+self.position(pos)
        updated = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, pos, None if past is None else past[i])
            updated.append(kv)
            if trace is not None:
                trace.append(x.detach())
        z = self.norm(x[:, -1:] if last else x)
        return F.linear(z, self.token.weight), updated

    @torch.inference_mode()
    def generate(self, prompt, length, temp=.8, seed=0):
        assert 0 < len(prompt) <= self.cfg.context and 0 < temp
        assert 0 < length <= self.cfg.context-len(prompt)+1
        self.eval()
        rng = torch.Generator().manual_seed(seed)
        ids = torch.tensor([list(prompt)])
        cache, emitted = None, bytearray()
        for _ in range(length):
            logits, cache = self(ids, cache, last=True)
            p = (logits[:, -1]/temp).softmax(-1)
            ids = torch.multinomial(p, 1, generator=rng)
            emitted.append(ids.item())
        return bytes(emitted)


class Stream:
    def __init__(self, folder, raw, targets):
        folder.mkdir(exist_ok=True, parents=True)
        self.data = []
        self.info = {}
        for name, payload in zip(["train", "valid"], raw, strict=True):
            path = folder/(name+".bin")
            if path.exists():
                assert path.read_bytes() == payload
            else:
                path.write_bytes(payload)
            self.info[name] = dict(n=len(payload), sha256=sha256(payload).hexdigest())
            self.data.append(np.memmap(path, dtype=np.uint8, mode="r"))
        self.n_eval = targets
        assert len(self.data[1]) > targets

    def batch(self, starts, context, split=0):
        # 每行读取 T+1 个编号。高级索引复制小批次，无需修改源文件。
        windows = self.data[split][np.asarray(starts)[:, None]+np.arange(context+1)]
        z = torch.from_numpy(windows.astype(np.int64))
        return z[:, :-1], z[:, 1:]


def prepare(dataset, source, work):
    if dataset == "play":
        raw = (source/"input.txt").read_bytes()
        assert sha256(raw).hexdigest() == "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
        cut = len(raw)*9//10
        pieces = raw[:cut], raw[cut:]
    elif dataset == "web":
        pieces = web_bytes(source)
    else:
        raise ValueError(dataset)
    return Stream(work/dataset, pieces, 16384)


def web_bytes(source):
    archive = source/"subset.tar.xz"
    assert sha256(archive.read_bytes()).hexdigest() == "1dd150ffa3361ab32fa9f129d1b5ce20ac48728be16be436558f844d1761c572"
    # 只读压缩包内普通文本。按实际使用的片段去重，划分后再拼接。
    pieces, seen = [], set()
    with tarfile.open(archive) as outer:
        with tarfile.open(fileobj=outer.extractfile("openwebtext-10k/10k.xz"), mode="r|*") as docs:
            for item in docs:
                if item.isfile() and item.name.endswith(".txt"):
                    part = docs.extractfile(item).read(2048).strip()
                    if part and part not in seen:
                        pieces.append(part)
                        seen.add(part)
                    if len(pieces) == 720:
                        break
    assert len(pieces) == 720
    return b"\n\n".join(pieces[:640]), b"\n\n".join(pieces[640:])


def ce(logits, target, reduction="mean"):
    return F.cross_entropy(logits.flatten(0,1), target.flatten(), reduction=reduction, ignore_index=-100)


def optimizer(model, lr):
    groups = [dict(params=[p for p in model.parameters() if (p.ndim >= 2)==matrix],
                   weight_decay=.1 if matrix else 0.) for matrix in (True, False)]
    return torch.optim.AdamW(groups, lr=lr, betas=(.9, .95))


@torch.no_grad()
def evaluate(model, stream):
    model.eval()
    losses = []
    t = model.cfg.context
    assert stream.n_eval % (8*t) == 0
    for offset in range(0, stream.n_eval, 8*t):
        x, y = stream.batch(offset+np.arange(8)*t, t, split=1)
        logits, _ = model(x)
        losses.append(float(ce(logits, y, reduction="sum")))
    return math.fsum(losses)/stream.n_eval


def schedule(step, total, peak, warm):
    if step <= warm:
        return peak*step/warm
    fraction = (step-warm)/(total-warm)
    return peak*(.1+.45*(1+math.cos(math.pi*fraction)))


def read_checkpoint(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(Config(**state["config"]))
    model.load_state_dict(state["model"])
    model.eval()
    return model, state


def train(model, stream, steps, peak, warm, seed, destination=None, resume=None, until=None):
    assert 0 < warm < steps
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed+1000)
    t = model.cfg.context
    opt = optimizer(model, peak)
    first = 1
    history = []
    elapsed = 0.
    if resume is not None:
        state = torch.load(resume, map_location="cpu", weights_only=True)
        assert state["settings"] == (steps, peak, warm, seed)
        assert state["stream"] == stream.info and state["config"] == asdict(model.cfg)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        generator.set_state(state["sampler"])
        torch.set_rng_state(state["rng"])
        first = state["step"]+1
        history = state["history"]
    if not history:
        history.append(dict(step=0, valid=evaluate(model, stream)))
    stop = until or steps
    assert first <= stop <= steps
    for step in range(first, stop+1):
        start = time.perf_counter()
        lr = schedule(step, steps, peak, warm)
        for group in opt.param_groups:
            group["lr"] = lr
        model.train()
        opt.zero_grad(set_to_none=True)
        summed = 0.
        for _ in range(2):
            offsets = torch.randint(len(stream.data[0])-t, (4,), generator=generator)
            x, y = stream.batch(offsets.numpy(), t)
            logits, _ = model(x)
            loss = ce(logits, y, reduction="sum")/(8*t)
            loss.backward()
            summed += float(loss.detach())
        norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True))
        opt.step()
        elapsed += time.perf_counter()-start
        if step == 1 or step % 100 == 0 or step == steps:
            history.append(dict(step=step, train=summed, valid=evaluate(model, stream),
                                lr=lr, grad_before_clip=norm))
            print(step, history[-1], flush=True)
        if destination and (step == stop or step % 200 == 0):
            state = dict(model=model.state_dict(), config=asdict(model.cfg), optimizer=opt.state_dict(),
                         step=step, settings=(steps,peak,warm,seed), history=history,
                         stream=stream.info, sampler=generator.get_state(), rng=torch.get_rng_state())
            tmp = destination.with_suffix(".pending")
            torch.save(state, tmp)
            tmp.replace(destination)
    return history, dict(seconds=elapsed, tokens_per_second=8*t*(stop-first+1)/elapsed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--dataset", choices=["play", "web"], default="play")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--extend", action="store_true", help="另做剧本长训，从 1200 步的模型重启优化器")
    args = p.parse_args()
    if args.extend and args.dataset != "play":
        p.error("长训只用于 play")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(58)
    model = GPT(Config())
    stream = prepare(args.dataset, args.source, args.work)
    label = "extended" if args.extend else args.dataset
    ckpt = args.work/(label+".pt")
    settings = (1200, .002, 60, 58)
    if args.extend:
        model, state = read_checkpoint(args.work/"play.pt")
        assert state["step"] == 1200 and state["stream"] == stream.info
        settings = (12000, .001, 100, 59)
    if ckpt.exists() and not args.resume:
        p.error("已有同名检查点，请换运行目录或使用 --resume")
    history, speed = train(model, stream, *settings, ckpt, ckpt if args.resume else None)
    prompt = b"ROMEO:\n" if args.dataset=="play" else b"The book "
    sample = model.generate(prompt, 96)
    result = dict(torch=str(torch.__version__), numpy=np.__version__, config=asdict(model.cfg),
                  parameters=sum(p.numel() for p in model.parameters()), data=stream.info,
                  history=history, speed_current_run=speed, prompt=prompt.decode(),
                  sample=sample.decode("utf-8", "replace"), sample_hex=sample.hex())
    (args.work/(label+".json")).write_text(json.dumps(result,indent=2)+"\n")
    print(speed, sample)


if __name__ == "__main__":
    main()
