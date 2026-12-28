#!/usr/bin/env python3
"""python tools/make_figs_4_3.py ud

用 4.1 的 UD English-EWT r2.19 训练集运行 SGNS。Python 3.12、NumPy 2.3.5。
脚本只发布近邻、控制条件和统计结果，不分发原文和权重。
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import json
from collections import Counter
from itertools import permutations
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
from make_figs_4_1 import load

ROOT = Path(__file__).resolve().parents[1]
PAIRS = {
    "plural": [("day", "days"), ("week", "weeks"), ("month", "months"), ("year", "years")],
    "past": [("go", "went"), ("come", "came"), ("give", "gave"), ("get", "got")],
    "possessive": [("i", "my"), ("we", "our"), ("he", "his"), ("they", "their")],
}


def examples(folder):
    sentences = [[word for _, word in words] for _, words in load(folder, "en_ewt")]
    counts = Counter(token for row in sentences for token in row)
    words = sorted((w for w, n in counts.items() if n >= 5), key=lambda w: (-counts[w], w))
    ids = {w: i for i, w in enumerate(words)}
    freq = np.array([counts[w] for w in words])
    keep = np.minimum(1, np.sqrt(0.001 * freq.sum() / freq))
    rng = np.random.default_rng(0)
    pairs = []
    n = 0
    for row in sentences:
        row = [ids[w] for w in row if w in ids and rng.random() < keep[ids[w]]]
        n += len(row)
        for i, a in enumerate(row):
            for b in row[i+1:i+3]:
                pairs += [(a, b), (b, a)]
    print("词表、保留词次、下采样后、正例", len(words), freq.sum(), n, len(pairs))
    return words, ids, freq, np.array(pairs)


def train(dim, freq, pairs, init_seed=1):
    init = np.random.default_rng(init_seed)
    rng = np.random.default_rng(2)
    center = init.uniform(-0.5/dim, 0.5/dim, (len(freq), dim))
    context = np.zeros_like(center)
    noise = freq ** 0.75
    cdf = np.cumsum(noise / noise.sum())
    cdf[-1] = 1
    losses = []
    for epoch in range(5):
        order = rng.permutation(len(pairs))
        loss = 0
        for offset in range(0, len(pairs), 256):
            pos = pairs[order[offset:offset+256]]
            a = pos[:, 0]
            neg = np.searchsorted(cdf, rng.random((len(a), 5)))
            b = np.column_stack([pos[:, 1], neg])
            u, v = center[a], context[b]
            z = np.einsum("id,ijd->ij", u, v)
            loss += np.logaddexp(0, z).sum() - z[:, 0].sum()
            residue = -1/(1+np.exp(-z))
            residue[:, 0] += 1
            # 同批的每项都从更新前的参数取梯度。按编号累加，重复行不被覆盖。
            lr = 0.04 - 0.035 * (epoch + offset/len(pairs)) / 5
            np.add.at(center, a, lr * np.einsum("ij,ijd->id", residue, v))
            np.add.at(context, b, lr * residue[:, :, None] * u[:, None, :])
        losses.append(round(float(loss)/len(pairs), 5))
    return center, losses


def evaluate(x, words, ids):
    x = x/np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-15)

    def rank(query, banned):
        scores = x @ (query / np.linalg.norm(query))
        scores[[ids[w] for w in banned]] = -np.inf
        return scores, np.argsort(-scores, kind="stable")

    neighbors = {}
    for anchor in ("book", "day", "days", "good", "service"):
        s, order = rank(x[ids[anchor]], [anchor])
        neighbors[anchor] = [(words[j], round(float(s[j]), 5)) for j in order[:5]]
    tasks = []
    for key, group in PAIRS.items():
        for (a, b), (c, d) in permutations(group, 2):
            query = x[ids[b]] - x[ids[a]] + x[ids[c]]
            row = {"kind": key, "query": [a, b, c], "answer": d}
            for name, q in (("offset", query), ("base", x[ids[c]])):
                _, order = rank(q, [a, b, c])
                row[name] = {"first": words[order[0]], "rank": int(np.where(order == ids[d])[0][0])+1}
            tasks.append(row)
    for name in ("offset", "base"):
        print(name, [(group, *(sum(t[name]["rank"]<=k for t in tasks if t["kind"] == group)
                               for k in (1, 5))) for group in PAIRS])
    return neighbors, tasks


def plot(neighbors):
    parts = []

    def text(x, y, value, style="tc"):
        parts.append(f'<text class="{style}" x="{x}" y="{y}" style="font-size:31px">{escape(value)}</text>')

    text(360, 40, "days 的五个近邻")
    for i, (w, sim) in enumerate(neighbors["days"]):
        y = 89 + 55*i
        text(175, y+11, w, "te")
        parts.append(f'<rect class="ca" x="198" y="{y-15}" width="{380*sim:.2f}" height="30" rx="4"/>')
        text(644, y+11, f"{sim:.3f}")
    for i in (0, 0.5, 1):
        x = 198 + 380*i
        parts.append(f'<path class="lnd" d="M{x} 61v278"/>')
        text(x, 374, str(i))
    text(360, 419, "余弦相似度")
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 441" style="min-width:0" '
           'role="img" aria-label="32 维静态词向量中与 days 最相近的五个词及余弦相似度。">'
           + "".join(parts) + '</svg>\n')
    path = ROOT / "content/book/4-3/figs"
    path.mkdir(exist_ok=True, parents=True)
    (path / "neighbors.svg").write_text(svg, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--init-seed", type=int, help="另换初始化，打印对照，不覆盖原档和插图")
    args = parser.parse_args()
    words, ids, freq, pairs = examples(args.folder)
    results = {}
    for dim in [32, 64]:
        seed = 1 if args.init_seed is None else args.init_seed
        x, losses = train(dim, freq, pairs, seed)
        neighbors, tasks = evaluate(x, words, ids)
        results[dim] = {"loss": losses, "neighbors": neighbors, "tasks": tasks}
        print(dim, losses, neighbors, tasks[:1])
    if args.init_seed is not None:
        for dim, trial in results.items():
            ranks = [t["offset"]["rank"] for t in trial["tasks"]]
            print("初始化、维度、首位、前五", args.init_seed, dim,
                  sum(r == 1 for r in ranks), sum(r <= 5 for r in ranks))
        return
    path = ROOT / "docs/experiments/4-3"
    path.mkdir(exist_ok=True, parents=True)
    (path / "sgns.json").write_text(json.dumps(results, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    plot(results[32]["neighbors"])


if __name__ == "__main__":
    main()
