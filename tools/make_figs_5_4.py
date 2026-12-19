#!/usr/bin/env python3
"""python tools/make_figs_5_4.py ud
Python 3.12.16 · PyTorch 2.16 CPU，沿用 4.4 的 UD English-EWT 数据处理。
python tools/make_figs_5_4.py --plot 直接用已保存的记录制图。
"""
import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/experiments/5-4/ffn.json"
D, H, LIMIT = 48, 4, 256


def experiment(folder):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from make_figs_4_4 import corpus

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    vocab, (train, dev, _) = corpus(folder)
    known = len(vocab)
    indices = {s: i for i, s in enumerate(vocab)}
    assert max(len(x) for x in train + dev) <= LIMIT

    def batches(rows):
        result = []
        rows = sorted(rows, key=len)
        for i in range(0, len(rows), 64):
            batch = rows[i:i+64]
            t = len(batch[-1])
            ids = [[known]+[indices[s] for s in row]+[known]*(t-len(row)) for row in batch]
            result.append(torch.tensor(ids))
        return result

    train_set, validation = batches(train), batches(dev)

    class Decoder(nn.Module):
        def __init__(self, gated):
            super().__init__()
            # 所有公共层先构造，两版模型在同一随机种子下逐位相同。
            self.word = nn.Embedding(known+1, D)
            self.pos = nn.Embedding(LIMIT, D)
            self.ln1, self.ln2, self.final = (nn.LayerNorm(D) for _ in range(3))
            self.qkv = nn.Linear(D, D*3, bias=False)
            self.proj = nn.Linear(D, D, bias=False)
            self.out = nn.Linear(D, known, bias=False)
            m = D*8//3 if gated else D*4
            self.up = nn.Linear(D, m, bias=False)
            self.gate = nn.Linear(D, m, bias=False) if gated else None
            self.down = nn.Linear(m, D, bias=False)

        def forward(self, rows):
            truth = rows[:, 1:]
            keep = truth != known
            b, t = truth.shape
            x = self.word(rows[:, :-1]) + self.pos(torch.arange(t))
            q, k, v = self.qkv(self.ln1(x)).chunk(3, -1)
            q, k, v = [a.view(b, t, H, D//H).transpose(1, 2) for a in (q, k, v)]
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            # 只有一层。移除尾部填充，逐行执行剩下的前馈与打分。
            u = (x + self.proj(y.transpose(1, 2).reshape(b, t, D)))[keep]
            z = self.ln2(u)
            h = F.gelu(self.up(z)) if self.gate is None else self.up(z)*F.silu(self.gate(z))
            logits = self.out(self.final(u+self.down(h)))
            loss = F.cross_entropy(logits, truth[keep], reduction="sum")
            return loss, h

    def train_once(gated, seed):
        torch.manual_seed(seed)
        shuffle = Random(seed)
        model = Decoder(gated)
        nparams = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        steps = list(range(len(train_set)))
        losses = []
        for epoch in range(3):
            model.train()
            shuffle.shuffle(steps)
            total = n = 0
            for step in steps:
                opt.zero_grad(set_to_none=True)
                loss, h = model(train_set[step])
                (loss/len(h)).backward()
                opt.step()
                n += len(h)
                total += float(loss.detach())
            model.eval()
            with torch.no_grad():
                val, hidden = 0, []
                for batch in validation:
                    loss, h = model(batch)
                    val += float(loss)
                    hidden.append(h)
                a = torch.cat(hidden)
                losses.append([round(total/n, 7), round(val/len(a), 7)])
                print(gated, seed, epoch+1, losses[-1], flush=True)

        def quant_mse(scale):
            s = scale.clamp_min(1e-12)/127
            return float(((a/s).round().clamp(-127, 127)*s-a).square().mean())

        ab = a.abs()
        # 诊断只使用验证集，在完整计算后再清零，不能据此宣称节省了时间。
        small = ab < 0.01
        approx = a.masked_fill(small, 0)
        with torch.no_grad():
            reference = model.down(a)
            rel = (reference-model.down(approx)).norm()/reference.norm()
        return dict(parameters=nparams, train_events=n, dev_events=len(a),
                    losses_train_dev=losses, exact_zeros=int((a==0).sum()),
                    total_values=a.numel(), small_fraction=float(small.float().mean()),
                    relative_output_error=float(rel), peak=float(ab.max()),
                    global_mse=quant_mse(ab.max()), row_mse=quant_mse(ab.amax(1, keepdim=True)))

    pairs = []
    for seed in (0, 1, 2):
        a, b = (train_once(gated, seed) for gated in (False, True))
        assert a['parameters'] == b['parameters']
        pairs.append(dict(seed=seed, gelu=a, swiglu=b))
    return dict(torch=str(torch.__version__), vocabulary=known, runs=pairs)


def plot(data):
    parts = []
    def text(x,y,t):
        parts.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:31px">{t}</text>')
    text(360,39,"第三轮验证损失的差值")
    text(360,84,"SwiGLU 减 GELU")
    differences = [r['swiglu']['losses_train_dev'][-1][1] - r['gelu']['losses_train_dev'][-1][1]
                   for r in data['runs']]
    differences.append(mean(differences))
    scale = 172/max(max(map(abs, differences)), 0.00001)
    parts.append('<path class="axis" d="M318 108V404"/>')
    for i, diff in enumerate(differences):
        y = 142+i*74
        text(70, y+11, f"种子 {i}" if i < 3 else "均值")
        end = 318+diff*scale
        css = "ca" if i == 3 else "cb"
        parts.append(f'<rect class="{css}" x="{min(end,318):.1f}" y="{y-17}" '
                     f'width="{abs(diff*scale):.1f}" height="34" rx="4"/>')
        text(604, y+11, f"{diff:+.5f}")
    text(318,438,"0")
    text(169,483,"SwiGLU 较低")
    text(508,483,"GELU 较低")
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 510" '
           'role="img" aria-label="验证损失的配对差，负值表示 SwiGLU 较低。" style="min-width:0">'
           + "".join(parts) + '</svg>\n')
    target = ROOT / "content/book/5-4/figs"
    target.mkdir(exist_ok=True, parents=True)
    (target/"paired.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.plot:
        result = json.loads(OUT.read_text())
    else:
        if not args.folder:
            parser.error("请传入 UD 目录或用 --plot 直接读取实验结果")
        result = experiment(args.folder)
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_text(json.dumps(result, indent=2)+"\n")
    plot(result)
