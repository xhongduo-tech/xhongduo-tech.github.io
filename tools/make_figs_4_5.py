#!/usr/bin/env python3
"""python tools/make_figs_4_5.py

日期实验，无外部数据。Python 3.12、PyTorch 2.16.0 CPU 单线程。
训练时输入上一步正确字符，验证和测试用模型的上一步输出。四组按同一份验证集选轮。
"""
from datetime import date, timedelta
import json
from pathlib import Path
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
SYMBOLS = "0123456789/-^$~"
BOS, EOS, PAD = (SYMBOLS.index(ch) for ch in "^$~")
A = 32
E = 16


def calendar(start, stop):
    first = date(start, 1, 1)
    return [first + timedelta(days=i) for i in range((date(stop, 1, 1)-first).days)]


def source(t):
    return f"{t.day}/{t.month}/{t.year}"


def batch(dates, reverse):
    def ids(text):
        return [SYMBOLS.index(ch) for ch in text]
    x = [ids(source(t)) for t in dates]
    if reverse:
        x = [row[::-1] for row in x]
    y = torch.tensor([ids(t.isoformat()) + [EOS] for t in dates])
    return torch.tensor([row + [PAD]*(10-len(row)) for row in x]), y


class Model(nn.Module):
    def __init__(self, attention, hidden):
        super().__init__()
        self.lookup = nn.Embedding(len(SYMBOLS), E, padding_idx=PAD)
        self.encoder = nn.GRU(E, hidden, batch_first=True)
        self.decoder = nn.GRUCell(E + hidden, hidden)
        self.out = nn.Linear(hidden, len(SYMBOLS))
        self.attention = attention
        if attention:
            self.key = nn.Linear(hidden, A)
            self.query = nn.Linear(hidden, A, bias=False)
            self.score = nn.Linear(A, 1, bias=False)

    def forward(self, x, forced=None):
        valid = x != PAD
        memory = self.encoder(self.lookup(x))[0]
        # 单向 GRU，不读取补位之后的状态。每一行只取最后一个有效位置。
        last = memory[torch.arange(len(x)), valid.sum(dim=1)-1]
        state = last
        prev = torch.full((len(x),), BOS)
        logits, weights = [], []
        if self.attention:
            keys = self.key(memory)
        for step in range(11):
            if self.attention:
                z = self.score(torch.tanh(keys + self.query(state)[:, None, :])).squeeze(-1)
                attn = torch.softmax(z.masked_fill(~valid, float("-inf")), dim=-1)
                context = torch.bmm(attn[:, None, :], memory).squeeze(1)
                weights.append(attn)
            else:
                context = last
            state = self.decoder(torch.cat([self.lookup(prev), context], dim=-1), state)
            logits.append(self.out(state))
            prev = logits[-1].argmax(1) if forced is None else forced[:, step]
        return torch.stack(logits, dim=1), torch.stack(weights, dim=1) if weights else None


def decode(row):
    return "".join(SYMBOLS[i] for i in row)


def rule(s):
    dd, mm, yyyy = map(int, s.split("/"))
    return date(yyyy, mm, dd).isoformat()


@torch.no_grad()
def test(model, dates, reverse, include_examples=False):
    model.eval()
    x, y = batch(dates, reverse)
    logits, weights = model(x)
    p = logits.argmax(-1)
    ok = p == y
    whole = ok.all(dim=1)
    if weights is not None:
        assert torch.allclose(weights.sum(-1), torch.ones_like(weights[:, :, 0]), atol=1e-6)
        assert torch.all(weights.masked_select((x == PAD)[:, None, :]) == 0)
    result = dict(n=len(dates), exact=int(whole.sum()), positions=int(ok.sum()),
                  year=int(ok[:, :4].all(dim=1).sum()), month=int(ok[:, 5:7].all(dim=1).sum()),
                  day=int(ok[:, 8:10].all(dim=1).sum()), eos=int(ok[:, -1].sum()))
    if include_examples:
        result["lengths"] = {k: [int(whole[(x != PAD).sum(-1) == k].sum()),
                                 int(((x != PAD).sum(-1) == k).sum())] for k in (8, 9, 10)}
        errors = []
        for t, row, correct in zip(dates, p.tolist(), whole.tolist()):
            gold = t.isoformat()
            assert rule(source(t)) == gold
            if not correct and len(errors) < 5:
                errors.append([source(t), decode(row)])
        result["first_errors"] = errors
    return result


def fit(mode, train, dev, tests, seed):
    torch.manual_seed(seed)
    model = Model(mode == "attn", 51 if mode == "wide" else 48)
    reverse = mode == "reverse"
    rng = Random(seed)
    opt = torch.optim.Adam(model.parameters(), lr=0.004)
    result = {"parameters": sum(p.numel() for p in model.parameters()), "valid_exact": []}
    best = -1
    for epoch in range(1, 16):
        model.train()
        order = train.copy()
        rng.shuffle(order)
        for i in range(0, len(train), 128):
            x, y = batch(order[i:i+128], reverse)
            logits, _ = model(x, y)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten())
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        score = test(model, dev, reverse)["exact"]
        result["valid_exact"].append(score)
        if score > best:
            best = score
            result["epoch"] = epoch
            state = {name: t.clone() for name,t in model.state_dict().items()}
    model.load_state_dict(state)
    print(mode, result)
    for key, dates in tests.items():
        result[key] = test(model, dates, reverse, True)
        print(key, result[key])
    examples = []
    with torch.no_grad():
        for t in (date(2024, 2, 29), date(2024, 2, 28), date(2100, 3, 1)):
            x, _ = batch([t], reverse)
            p, matrix = model(x)
            row = {"input": source(t), "gold": t.isoformat()+"$", "output": decode(p.argmax(-1)[0].tolist())}
            if matrix is not None:
                row["weights"] = [[round(v, 6) for v in line]
                                  for line in matrix[0, :, :len(source(t))].tolist()]
            examples.append(row)
            print(t, row["output"], [max(range(len(line)), key=line.__getitem__)+1 for line in row.get("weights", [])])
    result["examples"] = examples
    return result


def plot(example):
    parts = []

    def label(x, y, word):
        parts.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:32px">{word}</text>')

    label(384, 40, "输入位置，从左到右")
    for j, ch in enumerate(example["input"]):
        label(158+58*j, 88, ch)
    for i, (ch, row) in enumerate(zip(example["output"], example["weights"])):
        y = 131 + 46*i
        label(91, y+10, ch)
        for j, w in enumerate(row):
            x = 158+58*j
            parts.append(f'<rect class="mk-a" x="{x-27}" y="{y-21}" width="54" '
                         f'height="42" rx="3" opacity="{0.06+0.94*w:.4f}"/>')
            if j == max(range(len(row)), key=row.__getitem__):
                parts.append(f'<rect class="ln" x="{x-27}" y="{y-21}" width="54" height="42" '
                             'rx="3" style="stroke-width:3"/>')
    for i, ch in enumerate("逐步输出"):
        label(33, 270+i*47, ch)
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 637" style="min-width:0" '
           'role="img" aria-label="日期转换中每个输出位置的注意力。框线标出行内最大权重。">'
           + "".join(parts) + '</svg>\n')
    folder = ROOT / "content/book/4-5/figs"
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "alignment.svg").write_text(svg, encoding="utf-8")


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pool = calendar(2000, 2024)
    Random(0).shuffle(pool)
    train, dev = pool[:4096], pool[4096:4608]
    tests = {"held": pool[4608:5120], "leap": calendar(2024, 2025), "century": calendar(2100, 2101)}
    modes = ("fixed", "reverse", "wide", "attn")
    results = {mode: fit(mode, train, dev, tests, 0) for mode in modes}
    for seed in (1, 2):
        scores = {}
        for mode in modes:
            other = fit(mode, train, dev, tests, seed)
            scores[mode] = {"epoch": other["epoch"], **{key: other[key]["exact"] for key in tests}}
        results[f"seed{seed}"] = scores
    folder = ROOT / "docs/experiments/4-5"
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "dates.json").write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
    plot(results["attn"]["examples"][0])


if __name__ == "__main__":
    main()
