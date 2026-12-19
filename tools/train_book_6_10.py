"""6.10 书店算例。固定整条训练流，分叉后只换末段的标签、日程或两者。

python3.12 -m pip install torch==2.16.0
python3.12 tools/train_book_6_10.py --size 100m --out result.json

CPU 单线程，未使用外部权重或私有数据。临时存档约需 1.2 GB 磁盘。
"""
import argparse
import json
import math
import platform
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

BOS, MINUS, EQUAL, END = 10, 11, 12, 13
VALID = [(2, 1), (3, 0), (4, 2), (5, 1), (6, 6),
         (7, 4), (7, 2), (8, 2), (9, 2), (9, 1)]
TRAIN = [(n, k) for n in range(10) for k in range(n + 1) if (n, k) not in VALID]


def records(pairs):
    return torch.tensor([[BOS, n, MINUS, k, EQUAL, n-k, END] for n, k in pairs])


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ff = nn.Sequential(nn.Linear(d, 4*d, bias=False), nn.GELU(),
                                nn.Linear(4*d, d, bias=False))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (a.reshape(b, t, d//64, 64).transpose(1, 2)
                   for a in self.qkv(self.norm1(x)).chunk(3, dim=-1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(self.norm2(x))


class Decoder(nn.Module):
    def __init__(self, d, layers):
        super().__init__()
        self.word = nn.Embedding(14, d)
        self.pos = nn.Embedding(6, d)
        self.blocks = nn.Sequential(*(Block(d) for _ in range(layers)))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 14, bias=False)

    def forward(self, ids):
        x = self.word(ids) + self.pos(torch.arange(ids.size(1)))
        return self.head(self.norm(self.blocks(x)))


def ns(update):
    """CPU 用 FP32 做五轮近似正交化，省去 BF16 的软件模拟。"""
    tall = update.size(0) > update.size(1)
    x = update.T if tall else update
    x = x / x.norm().clamp(min=1e-7)
    for _ in range(5):
        a = x @ x.T
        b = torch.addmm(a, a, a, beta=-4.775, alpha=2.0315)
        x = torch.addmm(x, b, x, beta=3.4445)
    return x.T if tall else x


@torch.no_grad()
def muon_step(params, buffers, lr):
    for w, v in zip(params, buffers, strict=True):
        v.lerp_(w.grad, .05)
        u = ns(w.grad.lerp(v, .95))
        w.mul_(1 - lr*.1).add_(u, alpha=-lr*.2*math.sqrt(max(w.shape)))


def loss_for(scores, seq):
    return F.cross_entropy(scores.flatten(0, 1), seq[:, 1:].flatten())


@torch.no_grad()
def evaluate(model):
    def one(pairs):
        data = records(pairs)
        z = model(data[:, :-1])
        return dict(loss=round(loss_for(z, data).item(), 6),
                    answer_loss=round(F.cross_entropy(z[:, 4], data[:, 5]).item(), 6),
                    hits=(z[:, 4].argmax(-1) == data[:, 5]).sum().item(),
                    n=len(pairs))
    return dict(seen=one(TRAIN), held_out=one(VALID))


def train(args, name):
    torch.manual_seed(args.seed)
    d, layers = {"small": (128, 3), "100m": (768, 14)}[args.size]
    model = Decoder(d, layers)
    matrices, other = [], []
    for key, w in model.named_parameters():
        (matrices if key.startswith("blocks.") and w.ndim == 2 else other).append(w)
    adam_groups = [dict(params=other, weight_decay=0.)]
    if name == "AdamW":
        adam_groups.append(dict(params=matrices, weight_decay=.1))
        matrices = []
    opt = torch.optim.AdamW(adam_groups, lr=args.lr, betas=(.9, .95), foreach=False)
    buffers = [torch.zeros_like(w) for w in matrices]
    gen = torch.Generator().manual_seed(args.seed + 123)
    batches = records(TRAIN)[torch.randint(len(TRAIN), (args.steps, 32), generator=gen)]
    dirty = batches.clone()
    # 固定每批前八张卡，把答案改为下一位数。每张出现的位置按均匀抽样决定。
    dirty[:, :8, 5] = (dirty[:, :8, 5]+1) % 10
    split = args.steps*9//10
    stats = dict(params=sum(w.numel() for w in model.parameters()),
                 muon_params=sum(w.numel() for w in matrices), initial=evaluate(model))

    def step(i, clean=False, decay=False):
        lr = args.lr * min(1., (i+1)/(args.steps//10))
        if decay:
            lr *= 1 - .9*(i+1-split)/(args.steps-split)
        data = (batches if clean else dirty)[i]
        model.zero_grad(set_to_none=True)
        loss = loss_for(model(data[:, :-1]), data)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        for group in opt.param_groups:
            group["lr"] = lr
        opt.step()
        muon_step(matrices, buffers, lr)
        if (i+1) % 10 == 0:
            print(name, i+1, clean, decay, f"{loss.item():.5f}", flush=True)

    for i in range(split):
        step(i)
    stats["fork"] = evaluate(model)
    model.zero_grad(set_to_none=True)
    # 分支从同一份模型、两类优化器状态及相同的后续输入恢复。模型中没有 dropout。
    with tempfile.TemporaryDirectory() as root:
        file = Path(root)/"state.pt"
        torch.save((model.state_dict(), opt.state_dict(), buffers), file)
        for label, clean, decay in [("same", False, False), ("correct", True, False),
                                    ("cool", False, True), ("both", True, True)]:
            if label != "same":
                model.zero_grad(set_to_none=True)
                opt.state.clear()
                buffers = []
                state, opt_state, buffers = torch.load(file, weights_only=True, mmap=True)
                model.load_state_dict(state)
                opt.load_state_dict(opt_state)
                del state, opt_state
            for i in range(split, args.steps):
                step(i, clean, decay)
            stats[label] = evaluate(model)
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=["small", "100m"], default="small")
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=.0003)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.steps < 10 or args.steps % 10:
        p.error("步数须为正的 10 的倍数")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = dict(python=platform.python_version(), torch=str(torch.__version__),
                  platform=platform.machine(), dtype="float32", device="cpu",
                  seed=args.seed, lr=args.lr, size=args.size, steps=args.steps,
                  train_examples=TRAIN, held_out_examples=VALID)
    for name in ["AdamW", "Muon"]:
        result[name] = train(args, name)
        args.out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
