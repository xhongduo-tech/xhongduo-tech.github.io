#!/usr/bin/env python3
"""python tools/make_figs_4_1.py 语料目录

只用标准库，目录下放 UD r2.19 的两份训练集。来源与许可证见
https://github.com/UniversalDependencies/UD_Chinese-GSD/tree/r2.19
https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.19
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import zip_longest
from math import log10
from pathlib import Path
from statistics import linear_regression
from unicodedata import normalize

FILES = {
    "zh_gsd": "e49c17c615b3492073825a5c2abcd68b5087d58686db0f314553ba103d3c65e9",
    "en_ewt": "fa6b2c9fc048273ee52f9609bcdc5880df366b6b72847e01a353259ea78c2a37",
}


def clean(s, language):
    return normalize("NFC", s.casefold() if language == "en_ewt" else s)


def load(folder, language):
    payload = (folder / f"{language}-ud-train.conllu").read_bytes()
    if sha256(payload).hexdigest() != FILES[language]:
        raise ValueError("语料文件有变，请核对版本与换行符")
    records = []
    seen = set()
    blocks = payload.decode().strip().split("\n\n")
    for block in blocks:
        lines = block.splitlines()
        raw = next(s[9:] for s in lines if s.startswith("# text = "))
        key = clean(raw, language)
        if key in seen:
            continue
        seen.add(key)
        words = []
        for row in lines:
            if row.startswith("#"):
                continue
            idx, word, _, pos, *_ = row.split("\t")
            if idx.isdigit() and pos not in {"PUNCT", "SYM"}:
                words.append((language, clean(word, language)))
        records.append((raw, words))
    print(language, "句数、去重后、词次", len(blocks), len(records),
          sum(len(words) for _, words in records))
    return records


def plot(freq, growth):
    parts = []
    for left, title, label, xend, yend, series, style in (
        (68, "出现次数", "词频排名", 5, 5, enumerate(freq, 1), "vb"),
        (426, "累计词种", "已读词次", 6, 5, growth, "va")
    ):
        def text(x, y, s):
            parts.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:31px">{s}</text>')

        text(left + 130, 35, title)
        text(left + 130, 387, label)
        parts.append(f'<path class="axis" d="M{left} 68v228h260"/>')
        for power in (0, 2, 4):
            y = 296 - 228 * power / yend
            text(left - 29, y+10, ["1", "10²", "10⁴"][power//2])
            if power:
                parts.append(f'<path class="lnd" d="M{left} {y}h260"/>')
        for power in range(0, xend+1, 2):
            x = left + 260 * power / xend
            text(x, 339, ["1", "10²", "10⁴", "10⁶"][power//2])
        # 每个整数像素保留该列最后一个点。另保留首点。
        points = {}
        for n, value in series:
            x, y = 260 * log10(n) / xend, 228 * log10(value) / yend
            points[-1 if n == 1 else int(x)] = f"{left+x:.1f},{296-y:.1f}"
        parts.append(f'<polyline points="{" ".join(points.values())}" class="{style}" style="stroke-width:5"/>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 408" '
           'style="min-width:0" role="img" aria-label="双对数坐标下，频次随排名下降，词种随已读词次增加。">'
           + "".join(parts) + '</svg>\n')
    out = Path(__file__).resolve().parents[1] / "content/book/4-1/figs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "zipf.svg").write_text(svg, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    counts = Counter()
    growth = []
    zh, en = (load(folder, language) for language in ("zh_gsd", "en_ewt"))
    for rows in zip_longest(zh, en):
        for row in rows:
            if row is not None:
                for token in row[1]:
                    counts[token] += 1
                    growth.append((len(growth)+1, len(counts)))
    freq = sorted(counts.values(), reverse=True)
    print("词次、词种、只出现一次的词种", len(growth), len(counts), freq.count(1))
    print("高频词", counts.most_common(5))
    print("排名、频次", [(r, freq[r-1]) for r in (1, 10, 100, 1000, 10000)])
    print("词次、词种", [growth[n-1] for n in (10, 100, 1000, 10000, 100000)])
    for name, ordered in (("中文在前", zh + en), ("英文在前", en + zh)):
        seen = set()
        n = 0
        checks = []
        for _, words in ordered:
            for token in words:
                seen.add(token)
                n += 1
                if n in (10000, 100000):
                    checks.append(len(seen))
        assert seen == set(counts) and n == len(growth)
        print(name, "一万、十万、全部的词种", *checks, len(seen),
              "两点指数", round(log10(checks[1]/checks[0]), 3))
    ranks = range(10, 1001)
    print("排名 10 到 1000 的双对数回归斜率",
          linear_regression([log10(r) for r in ranks], [log10(freq[r-1]) for r in ranks]).slope)
    plot(freq, growth)


if __name__ == "__main__":
    main()
