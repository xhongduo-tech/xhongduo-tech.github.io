#!/usr/bin/env python3
"""PYTHONHASHSEED=0 python tools/make_figs_4_6.py /path/to/eval

输入目录中放 psqm.tsv 和 tiny/{config.json,vocab.txt,model.safetensors}。
人评来源 Freitag et al. (2021) https://aclanthology.org/2021.tacl-1.87/
https://github.com/google/wmt-mqm-human-evaluation/tree/main/newstest2020/zhen
模型 https://huggingface.co/google/bert_uncased_L-2_H-128_A-2/tree/30b0a37ccaaa32f332884b96992754e246e48c5f
只发布聚合分数、少量逐项分数和图表。程序不下载数据或上传译文。
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
from random import Random
from statistics import correlation

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
from sacrebleu.metrics import BLEU, CHRF

ROOT = Path(__file__).resolve().parents[1]
HASHES = {
    "psqm.tsv": "3b0f670a23301b17fbead9f09f8d8fb59523ce9b0cfb3363f964c5fd2c1f93b5",
    "tiny/config.json": "508e1f01aae55d73355cbdd82609be2f43ba5a0d3428837adbe56cf8391f8b39",
    "tiny/vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "tiny/model.safetensors": "7fb69ad9f6866d8983183c930e33828f326470bf6ad8bbb2ad4ed957a92e9414",
}
NAMES = ("BLEU", "chrF", "BERTScore")


def load(folder, *, bleu_only=False):
    for name, digest in HASHES.items():
        if bleu_only and name.startswith("tiny/"):
            continue
        if hashlib.sha256((folder/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"校验不符 {name}")
    if not bleu_only and set(p.name for p in (folder/"tiny").iterdir()) != {Path(k).name for k in HASHES if k.startswith("tiny/")}:
        raise ValueError("请将指定的三个文件单独放入 tiny 文件夹")
    ratings = defaultdict(dict)
    doc, text = {}, {}
    with (folder/"psqm.tsv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            i = int(row["seg_id"])
            key = i, row["system"]
            assert row["rater"] not in ratings[key]
            ratings[key][row["rater"]] = int(row["score"])
            assert text.setdefault(key, row["target"]) == row["target"]
            assert doc.setdefault(i, row["doc"]) == row["doc"]
    systems = sorted({s for i,s in ratings})
    assert len(systems) == 10 and len(doc) == 2000
    for i in doc:
        assert len({frozenset(ratings[i,s]) for s in systems}) == 1
        assert len(ratings[i,systems[0]]) == 3
    omit = [i for i in sorted(doc) if any(not text[i,s].strip() for s in systems)]
    ids = [i for i in sorted(doc) if i not in omit]
    systems = [s for s in systems if not s.startswith("Human-")]
    return systems, doc, text, ratings, ids, omit


def ranks(x):
    count = Counter(x)
    mapping, n = {}, 0
    for value, freq in sorted(count.items()):
        mapping[value] = n + (freq+1)/2
        n += freq
    return list(map(mapping.get, x))


def compare(scores, doc):
    gold = ranks([r["votes"] for rows in scores.values() for r in rows])
    result = {}
    tallies = {}
    for metric in NAMES:
        predicted = ranks([r[metric] for rows in scores.values() for r in rows])
        by_doc = defaultdict(Counter)
        for i, rows in scores.items():
            for a,b in combinations(rows, 2):
                difference = a["votes"] - b["votes"]
                if difference == 0:
                    status = "human_tie"
                elif a[metric] == b[metric]:
                    status = "metric_tie"
                elif (a[metric]-b[metric])*difference > 0:
                    status = "agree"
                else:
                    status = "disagree"
                by_doc[doc[i]][status] += 1
        total = sum(by_doc.values(), Counter())
        tallies[metric] = by_doc
        n = total["agree"] + total["disagree"] + total["metric_tie"]
        assert n + total["human_tie"] == len(scores)*28
        result[metric] = dict(spearman=round(correlation(gold, predicted), 6), n=n, **total,
                              agreement=round((total["agree"]+total["metric_tie"]/2)/n, 6))
    # 每次抽整篇文档，保证两项指标、同一原句下的全部候选在同一轮一起出现。
    rng = Random(0)
    names = sorted(tallies["chrF"])
    rows = []
    for d in names:
        a, b = tallies["BERTScore"][d], tallies["chrF"][d]
        rows.append((a["agree"]-b["agree"]+(a["metric_tie"]-b["metric_tie"])/2,
                     a["agree"]+a["metric_tie"]+a["disagree"]))
    delta = []
    for _ in range(2000):
        num, den = zip(*rng.choices(rows, k=len(rows)))
        delta.append(sum(num)/sum(den))
    delta.sort()
    result["bootstrap_bert_minus_chrf"] = [round(delta[j], 6) for j in (49, 1949)]
    return result


def bleu_pairs(folder):
    """Cross-tabulate the same pairs under both references, without a model."""
    systems, _, text, ratings, ids, _ = load(folder, bleu_only=True)
    bleu = BLEU(lowercase=False, tokenize="13a", smooth_method="exp", effective_order=True)
    table = [[0] * 3 for _ in range(3)]
    for i in ids:
        votes = {s: sum(ratings[i, s].values()) for s in systems}
        scores = [{s: round(bleu.sentence_score(text[i, s], [text[i, ref]]).score, 6)
                   for s in systems} for ref in ("Human-A.0", "Human-B.0")]
        for a, b in combinations(systems, 2):
            difference = votes[a] - votes[b]
            if not difference:
                continue
            products = [difference * (score[a] - score[b]) for score in scores]
            row, col = [0 if d > 0 else 2 if d < 0 else 1 for d in products]
            table[row][col] += 1
    return table


def run(folder):
    from bert_score import BERTScorer
    systems, doc, text, ratings, ids, omit = load(folder)
    print("排除", omit, "保留", len(ids))
    bleu = BLEU(lowercase=False, tokenize="13a", smooth_method="exp", effective_order=True)
    chrf = CHRF(char_order=6, word_order=0, beta=2, whitespace=False)
    scorer = BERTScorer(model_type=str(folder/"tiny"), num_layers=2, device="cpu",
                        batch_size=32, nthreads=1, idf=False, rescale_with_baseline=False,
                        use_fast_tokenizer=False)
    result = dict(omitted=omit, kept=len(ids), docs=len(set(doc[i] for i in ids)), systems=systems)
    ref_text = "please do not change my due date"
    examples = ["please do change my due date", "keep my due date as it is", "please do not change"]
    _, _, f = scorer.score(examples, [ref_text]*len(examples), batch_size=32)
    result["toy"] = [[round(bleu.sentence_score(h,[ref_text]).score, 6),
                      round(chrf.sentence_score(h,[ref_text]).score, 6),
                      round(value, 6)] for h, value in zip(examples, f.tolist())]
    print("示例", result["toy"], flush=True)
    for ref in ("Human-A.0", "Human-B.0"):
        scores = defaultdict(list)
        for start in range(0, len(ids), 128):
            keys = [(i,s) for i in ids[start:start+128] for s in systems]
            hyps = [text[k] for k in keys]
            refs = [text[i,ref] for i,s in keys]
            _, _, f = scorer.score(hyps, refs, batch_size=32)
            for (i,s), h, r, value in zip(keys, hyps, refs, f.tolist()):
                scores[i].append(dict(system=s, votes=sum(ratings[i,s].values()),
                                      BLEU=round(bleu.sentence_score(h,[r]).score,6),
                                      chrF=round(chrf.sentence_score(h,[r]).score,6),
                                      BERTScore=round(value,6)))
        result[ref] = compare(scores, doc)
        result[ref]["example_1"] = scores[1]
        print(ref, {k:result[ref][k] for k in NAMES})
    result["packages"] = dict(bleu=str(bleu.get_signature()), chrf=str(chrf.get_signature()))
    return result


def plot(stats):
    parts = []

    def label(x, y, value):
        parts.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:31px">{value}</text>')

    label(360, 42, "同一原句下的加权一致率")
    for j, metric in enumerate(NAMES):
        y = 115 + 104*j
        label(102, y+10, metric)
        for n, ref in enumerate(("Human-A.0", "Human-B.0")):
            cy = y - 22 + 44*n
            label(218, cy+10, "AB"[n])
            p = stats[ref][metric]["agreement"]
            label(635, cy+10, f"{p:.2%}")
            parts.append(f'<rect class="{["cb","cw"][n]}" x="246" y="{cy-16}" '
                         f'width="{400*p:.1f}" height="32" rx="4"/>')
    parts.append('<path class="ln" d="M446 68v307"/>')
    label(446, 415, "50%")
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 434" style="min-width:0" '
           'role="img" aria-label="同一批中译英机器译文，分别用两份人工参考计算三个指标的加权一致率。">'
           + "".join(parts) + '</svg>\n')
    folder = ROOT / "content/book/4-6/figs"
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "agreement.svg").write_text(svg, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--bleu-pairs", action="store_true",
                        help="只需 psqm.tsv 和 sacrebleu，打印参考 A × B 判定表，同向、打平、反向")
    args = parser.parse_args()
    if args.bleu_pairs:
        table = bleu_pairs(args.folder)
        for row in table:
            print(*row)
        print("总数", sum(map(sum, table)), "直接翻转", table[0][2] + table[2][0])
        return
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    stats = run(args.folder)
    out = ROOT / "docs/experiments/4-6"
    out.mkdir(exist_ok=True, parents=True)
    (out / "scores.json").write_text(json.dumps(stats, indent=2)+"\n", encoding="utf-8")
    plot(stats)


if __name__ == "__main__":
    main()
