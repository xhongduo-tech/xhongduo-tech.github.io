#!/usr/bin/env python3
"""在 CIFAR-10 首批前 1500 张图上训练 24 次，并生成 3.6.1 的验证集热力图。

用法：python tools/make_figs_3_6.py /path/to/cifar-10-binary.tar.gz
使用 NumPy 2.3.5，数据来自 https://www.cs.toronto.edu/~kriz/cifar.html
不提取到磁盘，只读取 data_batch_1.bin 的 1500 条，检查这部分的 SHA-256。
"""
import argparse
import hashlib
import itertools
import math
import tarfile
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "content/book/3-6/figs"
SOURCE = "cifar-10-batches-bin/data_batch_1.bin"
PREFIX_SHA = "1a897df19eda87a41823c083ed615fccb25feb72d5dc5ef4ad0caf26c5aad7c5"
RATES = [0.001, 0.01, 0.1]
CONFIGS = list(itertools.product(["SGD", "AdamW"], (0, 10), (0.0, 0.1)))


def load(archive):
    with tarfile.open(archive, "r|gz") as stream:
        for member in stream:
            if member.name == SOURCE and member.isfile():
                payload = stream.extractfile(member).read(1500 * 3073)
                break
        else:
            raise ValueError(f"找不到 {SOURCE}")
    if hashlib.sha256(payload).hexdigest() != PREFIX_SHA:
        raise ValueError("前 1500 条图像的校验值不同，请核对数据版本。")
    rows = np.frombuffer(payload, np.uint8).reshape(1500, 3073)
    y = rows[:, 0].astype(int)
    # 三色通道各自用 4×4 方块的平均亮度，降到 8×8。
    X = rows[:, 1:].reshape(-1, 3, 8, 4, 8, 4).mean(axis=(3, 5)).reshape(-1, 192)
    train = X[:1200]
    X = (X - train.mean(0)) / np.maximum(train.std(0), 1e-12)
    return X[:1200], y[:1200], X[1200:], y[1200:]


def forward(X, y, params):
    W, b, V, c = params
    H = np.maximum(X @ W + b, 0)
    Z = H @ V + c
    Z -= Z.max(1, keepdims=True)
    denom = np.exp(Z).sum(1, keepdims=True)
    loss = (np.log(denom[:, 0]) - Z[np.arange(len(y)), y]).mean()
    return loss, H, np.exp(Z) / denom


def learning_rate(step, peak, warmup, total=120):
    if step <= warmup:
        return peak * step / warmup
    progress = (step - warmup - 1) / (total - warmup - 1)
    return peak * (1 + math.cos(math.pi * progress)) / 2


def train(data, optimizer, warmup, decay, peak, seed=0):
    X, y, valid, labels = data
    rng = np.random.default_rng(seed)
    params = [rng.normal(size=(192, 32))*np.sqrt(2/192), np.zeros(32),
              rng.normal(size=(32, 10))/np.sqrt(32), np.zeros(10)]
    first = [np.zeros_like(a) for a in params]
    second = [np.zeros_like(a) for a in params]
    history = []
    step = 0
    for _ in range(6):
        for ix in rng.permutation(len(y)).reshape(20, 60):
            step += 1
            _, H, p = forward(X[ix], y[ix], params)
            p[np.arange(len(ix)), y[ix]] -= 1
            D = p / len(ix)
            hidden = (D @ params[2].T) * (H > 0)
            grads = [X[ix].T @ hidden, hidden.sum(0), H.T @ D, D.sum(0)]
            eta = learning_rate(step, peak, warmup)
            for k, (a, g) in enumerate(zip(params, grads)):
                if optimizer == "AdamW":
                    first[k] = 0.9*first[k] + 0.1*g
                    second[k] = 0.999*second[k] + 0.001*g*g
                    m = first[k] / (1-0.9**step)
                    v = second[k] / (1-0.999**step)
                    g = m / (np.sqrt(v) + 1e-8)
                if a.ndim == 2:
                    a *= 1 - eta*decay
                a -= eta*g
        a, _, _ = forward(X, y, params)
        b, _, probs = forward(valid, labels, params)
        hits = int((probs.argmax(1) == labels).sum())
        history.append((round(float(a), 4), round(float(b), 4), hits))
    return history


def label(x, y, value, cls="tc"):
    return f'<text x="{x}" y="{y}" style="font-size:24px" class="{cls}">{value}</text>'


def heatmap(matrix):
    rows = []
    for x, value in zip([87, 199, 288, 389, 519, 649],
                        ["优化器", "预热", "衰减", *RATES]):
        rows.append(label(x, 36, value, "tc tb"))
    for i, ((method, warm, wd), hits) in enumerate(zip(CONFIGS, matrix)):
        y = 51 + 49*i + (12 if i >= 4 else 0)
        for x, value in zip([87, 199, 288], [method, warm, wd]):
            rows.append(label(x, y+30, value))
        for j, count in enumerate(hits):
            x = 389 + 130*j
            intensity = np.clip((count-30)/90, 0.08, 1)
            rows.append(f'<rect class="ca" x="{x-61}" y="{y}" width="122" height="43" '
                        f'opacity="{intensity:.2f}" rx="4"/>')
            rows.append(label(x, y+30, count, "tc tb"))
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 460" '
           'style="min-width:0" role="img" aria-label="24 套训练配置在 300 张验证图中判对的张数。">'
           + "".join(rows) + '</svg>\n')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cifar-grid.svg").write_text(svg, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    data = load(args.archive)
    print("训练、验证类别计数", np.bincount(data[1]), np.bincount(data[3]))
    matrix = []
    for config in CONFIGS:
        row = []
        for peak in RATES:
            history = train(data, *config, peak)
            print(*config, peak, history)
            row.append(history[-1][-1])
        matrix.append(row)
    print(np.array(matrix))
    heatmap(matrix)
    for seed in range(5):
        scores = [train(data, "AdamW", warmup, 0.0, 0.01, seed)[-1][-1]
                  for warmup in (0, 10)]
        print("配对复查", seed, *scores, "差值", scores[1] - scores[0])


if __name__ == "__main__":
    main()
