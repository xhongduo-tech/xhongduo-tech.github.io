#!/usr/bin/env python3
"""python tools/make_figs_4_2.py 语料目录

依赖同目录 make_figs_4_1.py，数据说明见该脚本。Python 3.12，
tiktoken 0.14.0、tokenizers 1.0.0、sentencepiece 0.2.3。
首次载入两个预置编码需要联网，语料只在本机处理。
"""
import argparse
from collections import Counter
from io import BytesIO
from pathlib import Path

import sentencepiece as spm
import tiktoken
import tokenizers as hf

from make_figs_4_1 import FILES, load

SAMPLES = [
    "点积", "《点积入门》第二版还有两本吗？", "点积是多少？", "第二版", "第", "二版",
    " dot product", " prod", "uct", " product", "12345", "    x = 1\n", "\tx = 1\n",
    "é", "e\u0301", "🧑‍💻", "aaaaa", "", "a\nb"
]


def replace(seq, pair, new_id):
    out = []
    i = 0
    while i < len(seq):
        if i+1 < len(seq) and (seq[i], seq[i+1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


def train(sentences, rounds):
    rows = [list(s.encode()) for s in sentences]
    vocab = [bytes([i]) for i in range(256)]
    merges = {}
    for _ in range(rounds):
        counts = Counter(pair for row in rows for pair in zip(row, row[1:]))
        if not counts:
            break
        top = min(counts, key=lambda p: (-counts[p], p))
        next_id = len(vocab)
        merges[top] = next_id
        a, b = top
        vocab.append(vocab[a] + vocab[b])
        rows = [replace(row, top, next_id) for row in rows]
    return vocab, merges


def encode(text, merges):
    row = list(text.encode())
    while True:
        choices = ((merges[p], p) for p in zip(row, row[1:]) if p in merges)
        step = min(choices, default=None)
        if step is None:
            return row
        new_id, pair = step
        row = replace(row, pair, new_id)


def compare(zh, en):
    table = []
    for first in (32, 80, 128):
        sample = zh[:first] + en[:160-first]
        vocab, merges = train(sample, 128)
        ranks = {s: i for i, s in enumerate(vocab)}
        assert len(ranks) == len(vocab) == 384
        ref = tiktoken.Encoding(name="shop", pat_str=r"(?s).+", mergeable_ranks=ranks, special_tokens={})
        held = zh[-128:] + en[-128:]
        for sentence in sample + held + SAMPLES:
            ids = encode(sentence, merges)
            assert ids == ref.encode_ordinary(sentence)
            assert b"".join(vocab[i] for i in ids).decode() == sentence
        lengths = [len(encode(s, merges)) for s in held]
        table.append((first, sum(lengths[:128]), sum(lengths[128:])))
        counts = [sum(len(s.encode()) for s in group) for group in (sample[:first], sample[first:])]
        print("训练中文句数、中英字节、核对句数、留出中英词元", first, counts,
              len(sample + held + SAMPLES), table[-1][1:])
    return table


def libraries():
    for name in ("cl100k_base", "o200k_base"):
        codec = tiktoken.get_encoding(name)
        for s in SAMPLES:
            ids = codec.encode_ordinary(s)
            assert codec.decode(ids) == s
            print(name, repr(s), ids, [codec.decode_single_token_bytes(i).hex() for i in ids])
    for include in (True, False):
        vocab = {"[UNK]": 0, "pro": 1, "prod": 2, "##duct": 3}
        if include:
            vocab["##uct"] = 4
        codec = hf.Tokenizer(hf.models.WordPiece(vocab=vocab, unk_token="[UNK]")).compile()
        print(codec.tokenize("product"), codec.encode("product").ids)
    model = BytesIO()
    spm.SentencePieceTrainer.train(
        sentence_iterator=iter(SAMPLES * 5), model_writer=model, model_type="unigram",
        vocab_size=100, hard_vocab_limit=False, character_coverage=1.0,
        num_threads=1, shuffle_input_sentence=False, minloglevel=2)
    codec = spm.SentencePieceProcessor(model_proto=model.getvalue())
    for text in ("dot  product", "ＡＢＣ", "１２３４５"):
        ids = codec.encode(text)
        print(repr(text), codec.encode(text, out_type=str), codec.decode(ids))


def plot(rows):
    parts = []

    def label(x, y, s):
        parts.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:32px">{s}</text>')

    label(97, 43, "训练句数")
    label(96, 85, "中 / 英")
    label(378, 43, "各留出 128 句")
    label(631, 43, "词元数")
    scale = 340 / max(max(row[1:]) for row in rows)
    for j, (first, zh, en) in enumerate(rows):
        y = 123 + j * 106
        label(96, y+10, f"{first} / {160-first}")
        for n, val in enumerate([zh, en]):
            cy = y - 22 + 44*n
            label(203, cy+10, ["中", "英"][n])
            label(633, cy+10, val)
            parts.append(f'<rect class="{["cb", "cw"][n]}" x="230" y="{cy-15}" '
                         f'width="{scale*val:.1f}" height="30" rx="3"/>')
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 402" style="min-width:0" '
           'role="img" aria-label="三种中英训练比例下，同一组留出句子所需的词元数。">'
           + "".join(parts) + '</svg>\n')
    out = Path(__file__).resolve().parents[1] / "content/book/4-2/figs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "mix.svg").write_text(svg, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    libraries()
    groups = [[raw for raw, _ in load(folder, lang)] for lang in FILES]
    for group in groups:
        test = group[-128:]
        print("留出字节数", sum(len(s.encode()) for s in test))
        for name in ("cl100k_base", "o200k_base"):
            codec = tiktoken.get_encoding(name)
            print(name, sum(len(codec.encode_ordinary(s)) for s in test))
    plot(compare(*groups))


if __name__ == "__main__":
    main()
