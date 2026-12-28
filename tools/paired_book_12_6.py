"""复核 12.6 的四组库存卡。先配提示，再按数字底稿或问题模板重排。"""
from collections import Counter
from itertools import product
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "docs/experiments/12-6/traces.jsonl"
rows = [json.loads(line) for line in path.read_text().splitlines()]
cards = [row for row in rows if row['uid'].startswith('stock-')]
lookup = {(row['uid'], row['seed'], row['mode']): row for row in cards}
assert len(lookup) == len(cards) == 120
pairs = {}
for i, j, seed in product(range(4), range(5), (17, 41, 83)):
    a, b = (lookup[f"stock-{i}{j}", seed, mode] for mode in ("plain", "guided"))
    assert a['gold'] == b['gold']
    pairs[i, j, seed] = int(a['ok']), int(b['ok'])

print("plain, guided", sorted(Counter(pairs.values()).items()))
for dim, size in ((0, 4), (1, 5)):
    gains = []
    for group in range(size):
        both = [pair for key, pair in pairs.items() if key[dim] == group]
        a, b = map(sum, zip(*both))
        gains.append(b-a)
        print(("numbers", "template")[dim], group, len(both), a, b, b-a)
    left = [(sum(gains)-x) / (60-len(both)) for x in gains]
    print("drop one", [round(x, 5) for x in left])
    # 对固定题族集合做有放回整组重抽，枚举所有有序样本，保留重复项。
    rates = [sum(sample)/60 for sample in product(gains, repeat=size)]
    print("resamples", len(rates), min(rates), mean(rates), max(rates))

# 同时改变两条轴。相同底稿或模板可以抽中多次，每格仍保留三个种子。
cells = [[sum(b-a for (x,y,_), (a,b) in pairs.items() if (x,y)==(i,j))
          for j in range(5)] for i in range(4)]
print("gain grid", cells)
hist = Counter()
for numbers in product(range(4),repeat=4):
    cols = [sum(cells[i][j] for i in numbers) for j in range(5)]
    hist.update(map(sum, product(cols,repeat=5)))
assert sum(hist.values()) == 4**4 * 5**5
assert sum(delta*n for delta,n in hist.items()) == 15 * sum(hist.values())
print("crossed", sum(hist.values()), "worse",sum(n for delta,n in hist.items() if delta<0),
      "tied",hist[0], "min/max gains", min(hist), max(hist))
