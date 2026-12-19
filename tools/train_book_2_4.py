"""Compare two byte-pair learners on the same synthetic 100 MB catalogue."""
from collections import Counter, defaultdict
import argparse
import hashlib
from heapq import heappop, heappush
import json
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter


def catalogue():
    # Stream 100 copies of one 1 MB block. Keep token boundaries in both runs.
    block = b"".join(f"book{i:05} ".encode() for i in range(100_000))
    freqs = Counter()
    digest = hashlib.sha256()
    for _ in range(100):
        digest.update(block)
        freqs.update(block.split())
    assert sum((len(word)+1)*n for word, n in freqs.items()) == 100_000_000
    return freqs, digest.hexdigest()


def pairs(word):
    return zip(word, word[1:])


def replace(word, pair, new):
    out = []
    i = 0
    while i < len(word):
        if word[i:i+2] == pair:
            out.append(new)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


def full(freqs, steps):
    words = [tuple(w) for w in freqs]
    weights = list(freqs.values())
    trace = []
    visits = 0
    for step in range(steps):
        totals = Counter()
        for word, weight in zip(words, weights):
            for p in pairs(word):
                totals[p] += weight
        if not totals:
            break
        best = min(totals, key=lambda p: (-totals[p], p))
        trace.append((*best, totals[best]))
        visits += len(words)
        words = [replace(word, best, 256+step) for word in words]
    return trace, words, visits


def indexed(freqs, steps):
    words = [tuple(w) for w in freqs]
    weights = list(freqs.values())
    totals = Counter()
    owners = defaultdict(set)
    heap = []
    trace = []
    visits = 0

    def change(i, sign, touched):
        for p in pairs(words[i]):
            totals[p] += sign * weights[i]
            if sign > 0:
                owners[p].add(i)
            else:
                owners[p].discard(i)
            touched.add(p)

    seen = set()
    for i in range(len(words)):
        change(i, 1, seen)
    for p in seen:
        heappush(heap, (-totals[p], p))

    for step in range(steps):
        while heap:
            negative, best = heappop(heap)
            if totals[best] == -negative:
                break
        else:
            break
        trace.append((*best, -negative))
        affected = list(owners[best])
        visits += len(affected)
        touched = set()
        for i in affected:
            change(i, -1, touched)
            words[i] = replace(words[i], best, 256+step)
            change(i, 1, touched)
        for p in touched:
            if totals[p]:
                heappush(heap, (-totals[p], p))
    return trace, words, visits


def check(freqs, steps):
    a = full(freqs, steps)
    b = indexed(freqs, steps)
    assert a[:2] == b[:2]
    table = [bytes([j]) for j in range(256)]
    for x, y, _ in b[0]:
        table.append(table[x]+table[y])
    for raw, ids in zip(freqs, b[1], strict=True):
        assert raw == b"".join(table[i] for i in ids)


def test():
    assert replace((3, 3, 3), (3, 3), 256) == (256, 3)
    assert full({b"aaa": 4}, 1)[0] == [(97, 97, 8)]
    assert indexed({b"ba": 1, b"aa": 1}, 1)[0] == [(97, 97, 1)]
    for d in ({}, {b"a": 3}, {b"aaaaa": 7, b"aba": 3}, {b"bb": 1, b"aa": 1}):
        check(d, 15)
    rng = random.Random(0)
    for _ in range(100):
        check(Counter({bytes(rng.choices(range(5), k=rng.randint(1, 10))): rng.randint(1, 8)
                       for _ in range(16)}), 32)


def run(steps=96):
    start = perf_counter()
    freqs, sha = catalogue()
    prep = perf_counter() - start
    print("prepare", prep, flush=True)
    timing = {"full": [], "indexed": []}
    visits = {}
    reference = None
    for trial in range(3):
        methods = (full, indexed)
        for fn in methods[::(-1)**trial]:
            start = perf_counter()
            trace, words, visited = fn(freqs, steps)
            elapsed = perf_counter() - start
            timing[fn.__name__].append(elapsed)
            visits[fn.__name__] = visited
            if reference is None:
                reference = trace, words
            assert reference == (trace, words)
            print(trial, fn.__name__, elapsed, visited, flush=True)
    assert len(trace) == steps
    return dict(python=platform.python_version(), machine=platform.machine(),
                system=platform.system(), sha256=sha, types=len(freqs),
                count=sum(freqs.values()), prepare_seconds=prep, steps=steps,
                timings=timing, median_seconds={k: median(v) for k, v in timing.items()},
                replacement_word_visits=visits, trace=trace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    test()
    print("checks OK", flush=True)
    if args.out:
        if args.out.exists():
            parser.error("output exists")
        result = run()
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
