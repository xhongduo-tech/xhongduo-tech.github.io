#!/usr/bin/env python3
"""python tools/make_figs_4_4.py ud [--neural]

4.1 的英文 UD 训练文件。计数模型用 Python 3.12 标准库。
--neural 一并跑 PyTorch 2.16.0 单线程 CPU 模型。输出仅含统计与模型采样。
"""
import argparse
from collections import Counter, defaultdict
import json
from math import exp, fsum, log
from pathlib import Path
from random import Random

from make_figs_4_1 import load

ROOT = Path(__file__).resolve().parents[1]
BOS, EOS, UNK = "<s>", "</s>", "<unk>"


def corpus(folder):
    sentences = [[w for _, w in words] for _, words in load(folder, "en_ewt")]
    assert len(sentences) == 11713
    count = Counter(w for row in sentences[:-2000] for w in row)
    known = {w for w, c in count.items() if c >= 5}
    assert not set(count).intersection({BOS, EOS, UNK})
    mapped = [[w if w in known else UNK for w in row]+[EOS] for row in sentences]
    parts = [mapped[:-2000], mapped[-2000:-1000], mapped[-1000:]]
    print("词表", len(known)+2)
    for rows in parts:
        print("句、事件、未知", len(rows), sum(map(len, rows)), sum(r.count(UNK) for r in rows))
    return sorted(known | {EOS, UNK}), parts


def events(rows):
    for row in rows:
        a = b = BOS
        for w in row:
            yield a, b, w
            a, b = b, w


def metrics(loss, n):
    return dict(n=n, nats=round(loss/n, 6), bits=round(loss/n/log(2), 6), ppl=round(exp(loss/n), 4))


def statistical(vocab, train, dev, test):
    tri = defaultdict(Counter)
    raw = Counter()
    for a, b, w in events(train):
        tri[a, b][w] += 1
        raw[w] += 1
    bi = defaultdict(Counter)
    for (a, b), counts in tri.items():
        for w in counts:
            bi[b][w] += 1
    uni = Counter(w for counts in bi.values() for w in counts)
    assert set(uni) == set(vocab)
    nt = {key: counts.total() for key, counts in tri.items()}
    nb = {key: counts.total() for key, counts in bi.items()}
    n1, nr = uni.total(), raw.total()
    occupied = sum(len(row) for (a, b), row in tri.items() if BOS not in (a, b))
    print("非零三元组、不含句首的非零三元组、稠密格数",
          sum(map(len, tri.values())), occupied, len(vocab)**3)

    def kn(a, b, w, d):
        value = uni[w] / n1
        for key, table, total in ((b, bi, nb), ((a, b), tri, nt)):
            if key in table:
                row = table[key]
                value = (max(row[w]-d, 0) + d * len(row) * value) / total[key]
        return value

    def plus_one(a, b, w):
        return (tri.get((a, b), {}).get(w, 0) + 1) / (nt.get((a, b), 0) + len(vocab))

    def evaluate(fn, rows):
        losses = [-log(fn(a, b, w)) for a, b, w in events(rows)]
        return metrics(fsum(losses), len(losses))

    candidates = {}
    for d in [0.25, 0.5, 0.75, 0.9]:
        for a, b in [(BOS, BOS), ("the", "book"), ("book", "book"), (EOS, EOS)]:
            assert abs(fsum(kn(a, b, w, d) for w in vocab)-1) < 1e-10
        candidates[d] = evaluate(lambda a,b,w: kn(a,b,w,d), dev)
    best = min(candidates, key=lambda d: candidates[d]["nats"])
    result = dict(dev=candidates, discount=best,
                  zeros=sum(not tri.get((a,b), {}).get(w) for a,b,w in events(test)),
                  unigram=evaluate(lambda a,b,w: raw[w]/nr, test),
                  plus_one=evaluate(plus_one, test),
                  kn=evaluate(lambda a,b,w: kn(a,b,w,best), test))
    rng = Random(0)
    samples = []
    for _ in range(3):
        row = [BOS, BOS]
        for _ in range(12):
            weights = [kn(row[-2], row[-1], w, best) for w in vocab]
            assert abs(fsum(weights)-1) < 1e-10
            row.append(rng.choices(vocab, weights=weights)[0])
            if row[-1] == EOS:
                break
        samples.append(row[2:])
    result["samples"] = samples
    print(result)
    return result


def neural(vocab, train, dev, test, recurrent):
    import torch
    import torch.nn as nn

    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    rng = Random(0)
    idx = {w: i for i, w in enumerate(vocab)}
    k = len(vocab)

    class Predictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.lookup = nn.Embedding(k+1, 32)
            if recurrent:
                self.body = nn.RNN(32, 64, batch_first=True)
            else:
                self.body = nn.Sequential(nn.Linear(64, 64), nn.Tanh())
            self.head = nn.Linear(64, k)

        def forward(self, data):
            # 首两项都是 BOS，位置 2 起为监督目标。填充复用输入专用的 k。
            tokens = self.lookup(data[:, :-1])
            if recurrent:
                hidden = self.body(tokens)[0][:, 1:]
            else:
                hidden = self.body(torch.cat((tokens[:, :-1], tokens[:, 1:]), dim=-1))
            keep = data[:, 2:] != k
            logits = self.head(hidden[keep])
            targets = data[:, 2:][keep]
            loss = nn.functional.cross_entropy(logits, targets, reduction="sum")
            return loss, len(targets)

    def batches(rows):
        rows = sorted(rows, key=len)
        for start in range(0, len(rows), 64):
            block = rows[start:start+64]
            width = len(block[-1])
            yield torch.tensor([[k,k]+[idx[w] for w in row]+[k]*(width-len(row)) for row in block])

    model = Predictor()
    opt = torch.optim.AdamW(model.parameters(), lr=0.004, weight_decay=0.01)
    result = {"parameters": sum(p.numel() for p in model.parameters()), "epochs": []}

    def run(rows, training):
        model.train(training)
        data = list(batches(rows))
        if training:
            rng.shuffle(data)
        total = n = 0
        with torch.set_grad_enabled(training):
            for batch in data:
                loss, length = model(batch)
                if training:
                    opt.zero_grad()
                    (loss/length).backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                total += loss.item()
                n += length
        return metrics(total, n)

    minimum = float("inf")
    for epoch in range(1, 6):
        record = dict(train=run(train, True), dev=run(dev, False))
        print("RNN" if recurrent else "NNLM", epoch, record)
        result["epochs"].append(record)
        if record["dev"]["nats"] < minimum:
            minimum = record["dev"]["nats"]
            best = {name: p.clone() for name,p in model.state_dict().items()}
            result["selected"] = epoch
    model.load_state_dict(best)
    result["test"] = run(test, False)
    print(result["parameters"], result["selected"], result["test"])
    return result


def plot(results):
    parts = []

    def text(x, y, value):
        parts.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:31px">{value}</text>')

    text(148, 40, "验证困惑度")
    text(435, 40, "前馈")
    text(635, 40, "循环")
    parts.append('<path class="vb" d="M338 29h48" style="stroke-width:5"/>')
    parts.append('<path class="vb2" d="M538 29h48" style="stroke-width:5"/>')
    for val in [120, 145, 170, 195, 220]:
        y = 365 - 2.75*(val-120)
        text(47, y+10, val)
        parts.append(f'<path class="lnd" d="M95 {y}h580"/>')
    for i in range(5):
        text(110+136*i, 407, i+1)
    text(395, 452, "训练轮次")
    for key, line, point in (("ff", "vb", "mk-b"), ("rnn", "vb2", "mk-w")):
        coords = []
        for i, epoch in enumerate(results[key]["epochs"]):
            x, y = 110+136*i, 365 - 2.75*(epoch["dev"]["ppl"]-120)
            coords.append(f"{x},{y:.2f}")
            if results[key]["selected"] == i+1:
                parts.append(f'<circle class="va" cx="{x}" cy="{y:.2f}" r="18"/>')
            parts.append(f'<circle class="{point}" cx="{x}" cy="{y:.2f}" r="5"/>')
        parts.append(f'<polyline class="{line}" points="{" ".join(coords)}" style="stroke-width:4"/>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 478" style="min-width:0" '
           'role="img" aria-label="前馈模型在第四轮、循环模型在第五轮取得各自最低的验证困惑度。">'
           + "".join(parts) + '</svg>\n')
    path = ROOT / "content/book/4-4/figs"
    path.mkdir(exist_ok=True, parents=True)
    (path / "selection.svg").write_text(svg, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--neural", action="store_true")
    args = parser.parse_args()
    vocab, parts = corpus(args.folder)
    result = dict(count=statistical(vocab, *parts))
    if args.neural:
        result["ff"] = neural(vocab, *parts, False)
        result["rnn"] = neural(vocab, *parts, True)
        path = ROOT / "docs/experiments/4-4"
        path.mkdir(exist_ok=True, parents=True)
        (path / "ppl.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
        plot(result)


if __name__ == "__main__":
    main()
