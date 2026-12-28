#!/usr/bin/env python3
"""24 层解码器首卡回忆实验。python tools/make_figs_5_5.py
Python 3.12.16、PyTorch 2.16.0，单线程 CPU。可用 --plot 从记录重画图。
"""
import argparse
import json
from math import log10
from pathlib import Path
from random import Random
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs/experiments/5-5/norm.json"
L, D, H, T = 24, 32, 4, 8


def train(shape=None):
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    L, D, H = shape if shape is not None else (24, 32, 4)
    digits = Random(42).sample(range(4**T), 4096+512)
    sequences = torch.tensor([[(n//4**i) % 4 for i in range(T)] for n in digits])
    inputs, dev = sequences[:4096], sequences[4096:]
    if shape is not None:
        rest = sorted(set(range(4**T)).difference(digits))
        extra = Random(43).sample(rest, 512)
        test = torch.tensor([[(n//4**i) % 4 for i in range(T)] for n in extra])

    class Block(nn.Module):
        def __init__(self, pre):
            super().__init__()
            self.pre = pre
            self.ln1, self.ln2 = nn.LayerNorm(D), nn.LayerNorm(D)
            self.qkv = nn.Linear(D, D*3, bias=False)
            self.proj = nn.Linear(D, D, bias=False)
            self.up = nn.Linear(D, D*4, bias=False)
            self.down = nn.Linear(D*4, D, bias=False)

        def attn(self, x):
            q, k, v = self.qkv(x).chunk(3, -1)
            q, k, v = [t.reshape(len(x), T, H, D//H).transpose(1, 2) for t in (q, k, v)]
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            return self.proj(y.transpose(1, 2).reshape(x.shape))

        def ffn(self, x):
            return self.down(F.gelu(self.up(x)))

        def forward(self, x):
            if self.pre:
                x = x + self.attn(self.ln1(x))
                return x + self.ffn(self.ln2(x))
            x = self.ln1(x+self.attn(x))
            return self.ln2(x+self.ffn(x))

    class Network(nn.Module):
        def __init__(self, pre, scaled):
            super().__init__()
            self.token = nn.Embedding(4, D)
            self.pos = nn.Embedding(T, D)
            self.blocks = nn.ModuleList([Block(pre) for _ in range(L)])
            self.final = nn.LayerNorm(D) if pre else nn.Identity()
            self.output = nn.Linear(D, 4, bias=False)
            with torch.no_grad():
                for p in self.parameters():
                    if p.ndim == 2:
                        p.normal_(0., .02)
                if scaled:
                    for block in self.blocks:
                        for layer in (block.proj, block.down):
                            layer.weight.div_((2*L)**0.5)

        def forward(self, batch, trace=False):
            x = self.token(batch)+self.pos(torch.arange(T))
            if trace:
                self.records = [x]
            for block in self.blocks:
                x = block(x)
                if trace:
                    self.records.append(x)
            if trace:
                for h in self.records:
                    h.retain_grad()
            return self.output(self.final(x[:, -1]))

    def run(seed, pre, warmup, scaled, peak=.003):
        torch.manual_seed(seed)
        sampler = torch.Generator().manual_seed(seed+100)
        model = Network(pre, scaled)
        opt = torch.optim.AdamW(model.parameters(), lr=peak, weight_decay=.01)
        result = dict(seed=seed, peak=peak, pre=pre, warmup=warmup, scaled=scaled,
                      parameters=sum(p.numel() for p in model.parameters()), validation=[])
        for step in range(1, 161):
            batch = inputs[torch.randint(len(inputs), (32,), generator=sampler)]
            opt.zero_grad(set_to_none=True)
            logits = model(batch, trace=step==1)
            loss = F.cross_entropy(logits, batch[:, 0])
            assert torch.isfinite(loss)
            loss.backward()
            if step == 1:
                result["residual_norm"] = [float(z.detach().norm(dim=-1).mean()) for z in model.records]
                result["gradient_norm"] = [float(z.grad.norm()) for z in model.records]
                result["down_grad"] = [float(b.down.weight.grad.norm()) for b in model.blocks]
                del model.records
            for group in opt.param_groups:
                group['lr'] = peak*min(1, step/20) if warmup else peak
            opt.step()
            if step in (1, 20, 40, 80, 120, 160):
                with torch.no_grad():
                    logits = model(dev)
                    result["validation"].append(dict(
                        step=step, loss=float(F.cross_entropy(logits, dev[:, 0])),
                        hits=int((logits.argmax(1)==dev[:, 0]).sum())))
        if shape is not None:
            return result, model
        print(seed, peak, pre, warmup, scaled, result["validation"][-1], flush=True)
        return result

    if shape is not None:
        candidates = {}
        for lr in (.001, .003):
            trials = [run(s, True, False, False, lr) for s in range(3)]
            scores = [row["validation"][-1]["loss"] for row, _ in trials]
            print(shape, "参数", trials[0][0]["parameters"], "学习率", lr,
                  "验证损失", round(mean(scores), 5), flush=True)
            candidates[lr] = mean(scores), trials
        best = min(candidates, key=lambda lr: candidates[lr][0])
        with torch.no_grad():
            for row, model in candidates[best][1]:
                logits = model(test)
                print(shape, "学习率", best, "种子", row["seed"], "测试命中",
                      int((logits.argmax(1) == test[:, 0]).sum()), "测试损失",
                      round(float(F.cross_entropy(logits, test[:, 0])), 5), flush=True)
        return

    outputs = [run(s, pre, warm, False) for s in range(3)
               for pre in (True, False) for warm in (False, True)]
    outputs += [run(s, True, False, True) for s in range(3)]
    # 看过 0.003 的结果后追加一档较低的峰值。各项比较只在同一峰值内进行。
    outputs += [run(s, pre, warm, False, .001) for s in range(3)
                for pre in (True, False) for warm in (False, True)]
    for row in outputs:
        if not row['scaled']:
            ref = next(r for r in outputs if not r['scaled'] and r['seed']==row['seed']
                       and r['pre']==row['pre'])
            assert row['down_grad'] == ref['down_grad']
    return dict(torch=str(torch.__version__), dev_histogram=dev[:,0].bincount().tolist(), runs=outputs)


def plot(out):
    parts = []
    def label(x, y, t):
        parts.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:31px">{t}</text>')

    groups = [[r for r in out["runs"] if r["pre"]==p and not r["warmup"] and not r["scaled"] and r["peak"]==.003]
              for p in (True,False)]
    curves = [[mean(r["down_grad"][i] for r in rows) for i in range(L)] for rows in groups]
    high = int(log10(max(map(max,curves)))//1+1)
    low = int(log10(min(map(min,curves)))//1)
    label(360,40,"第一次反传的降维权重梯度范数")
    for x, t, c in [(171, "Pre-LN", "vb"), (472, "Post-LN", "va")]:
        parts.append(f'<path class="{c}" d="M{x-86} 93h62" style="stroke-width:6"/>')
        label(x+56,104,t)
    def y(v):
        return 141+310*(high-v)/(high-low)
    for i in range(low, high+1):
        parts.append(f'<path class="lnd" d="M137 {y(i):.2f}h535"/>')
        label(70,y(i)+10,f"{10.**i:g}")
    for i in (1,6,12,18,24):
        label(137+535*(i-1)/23,499,str(i))
    label(404,551,"第几块")
    for row,c in zip(curves, ("vb","va")):
        points = [f"{137+535*i/23:.2f},{y(log10(v)):.2f}" for i,v in enumerate(row)]
        parts.append(f'<polyline points="{" ".join(points)}" class="{c}" style="stroke-width:5"/>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 575" role="img" '
           'aria-label="三个种子首次更新前各块前馈降维表的梯度范数均值，纵轴取对数。" style="min-width:0">'
           +"".join(parts)+"</svg>\n")
    dest = ROOT/"content/book/5-5/figs"
    dest.mkdir(exist_ok=True, parents=True)
    (dest/"gradient.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plot", action="store_true")
    mode.add_argument("--shapes", action="store_true", help="固定投影预算，比较 24×32 和 6×64，只打印结果")
    args = parser.parse_args()
    if args.shapes:
        for shape in ((24, 32, 4), (6, 64, 8)):
            train(shape)
        raise SystemExit(0)
    if args.plot:
        data = json.loads(OUT.read_text())
    else:
        data = train()
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_text(json.dumps(data, indent=2)+"\n")
    plot(data)
