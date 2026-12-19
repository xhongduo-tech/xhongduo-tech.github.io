#!/usr/bin/env python3
"""字符级 RNN 与 LSTM，CPU，Python 3.12 / PyTorch 2.16.0。
python tools/make_figs_3_9.py input.txt
原文 https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
"""
import argparse
import hashlib
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[1] / "content/book/3-9/figs"
DIGEST = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
WIDTH, BATCH, EPOCHS = 48, 32, 4


def data(path):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("请检查文本版本和换行符")
    text = raw.decode("utf8")
    train, valid = text[:307201], text[307201:405506]
    alphabet = sorted(set(train))
    ids = {c: i for i, c in enumerate(alphabet)}

    def pairs(part):
        tokens = torch.tensor([ids[c] for c in part])
        return tokens[:-1].reshape(-1, WIDTH), tokens[1:].reshape(-1, WIDTH)

    return pairs(train), pairs(valid), alphabet


class Letters(nn.Module):
    def __init__(self, cell, vocab):
        super().__init__()
        self.embed = nn.Embedding(vocab, 32)
        self.core = cell(32, 64, batch_first=True)
        self.readout = nn.Linear(64, vocab)

    def forward(self, x):
        states, _ = self.core(self.embed(x))  # 每个 48 字符窗口从零状态开始
        return self.readout(states)


@torch.no_grad()
def generate(model, alphabet):
    generator = torch.Generator().manual_seed(1)
    text = "ROMEO:"
    for _ in range(80):
        seq = torch.tensor([[alphabet.index(c) for c in text[-WIDTH:]]])
        p = model(seq)[0, -1].softmax(0)
        idx = int(torch.multinomial(p, 1, generator=generator))
        text += alphabet[idx]
    return text


@torch.no_grad()
def perplexity(model, valid):
    x, y = valid
    losses = [F.cross_entropy(model(a).transpose(1, 2), b, reduction="sum").item()
              for a, b in zip(x.split(BATCH), y.split(BATCH))]
    return math.exp(math.fsum(losses)/y.numel())


def train(cell, seed, train_data, valid, alphabet):
    torch.manual_seed(seed)
    order = torch.Generator().manual_seed(seed)
    model = Letters(cell, len(alphabet))
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    x, y = train_data
    history = []
    for epoch in range(EPOCHS):
        model.train()
        for ix in torch.randperm(len(x), generator=order).split(BATCH):
            loss = F.cross_entropy(model(x[ix]).transpose(1, 2), y[ix])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        model.eval()
        value = perplexity(model, valid)
        history.append(value)
        print(cell.__name__, seed, epoch+1, f"{value:.4f}", flush=True)
    print("参数", sum(p.numel() for p in model.parameters()))
    if seed == 0:
        print(repr(generate(model, alphabet)))
    return history


def draw(curves):
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 385" style="min-width:0" '
             'role="img" aria-label="前四轮在相同验证集上，每字符困惑度的均值">']

    def label(x, y, text):
        lines.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:32px">{text}</text>')

    ymax = 2*math.ceil(max(map(max, curves))/2)
    ymin = max(0, 2*math.floor(min(map(min, curves))/2)-2)
    base = 304
    y = lambda loss: base-233*(loss-ymin)/(ymax-ymin)
    for tick in (ymin, (ymin+ymax)/2, ymax):
        label(40, y(tick)+10, f"{tick:g}")
        lines.append(f'<path class="axis" d="M80 {y(tick)}h620"/>')
    for i in range(EPOCHS):
        label(144+156*i, 360, f"第{i+1}轮")
    for n, (name, color, values) in enumerate(zip(("RNN", "LSTM"), ("mk-b", "mk-w"), curves)):
        x = 243+n*207
        lines.append(f'<circle cx="{x-71}" cy="27" r="11" class="{color}"/>')
        label(x, 38, name)
        pos = [(144+i*156, y(v)) for i, v in enumerate(values)]
        for (xa, ya), (xb, yb) in zip(pos, pos[1:]):
            lines.append(f'<path class="{color}" d="M{xa} {ya-2.5}L{xb} {yb-2.5} '
                         f'v5L{xa} {ya+2.5}Z"/>')
        for a, b in pos:
            lines.append(f'<circle cx="{a}" cy="{b}" r="9" class="{color}"/>')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "perplexity.svg").write_text("".join(lines)+"</svg>\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.backends.mkldnn.enabled = False  # 避免部分 CPU 后端不支持单条变长 LSTM 推理
    training, validation, chars = data(args.input)
    print("词表、训练与验证窗口形状", len(chars), training[0].shape, validation[0].shape)
    curves = []
    for cls in [nn.RNN, nn.LSTM]:
        runs = [train(cls, seed, training, validation, chars) for seed in (0, 1)]
        mean = [(a+b)/2 for a, b in zip(*runs)]
        print("两次的平均困惑度", mean)
        curves.append(mean)
    draw(curves)
