"""13.1 比较模型在固定作答名额和共同题目上的风险，不重训。"""
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
thresholds = {}
for fname in ("results", "shift-1", "shift-2"):
    raw = json.loads((ROOT / f"docs/experiments/13-1/{fname}.json").read_text())
    def read(arm):
        data = [r for r in raw['records'] if r['retrieve'] and r['arm'] == arm]
        assert len(data) == len({r['id'] for r in data}) == 100
        return {r['id']: r for r in data}
    a, b = read("answer"), read("abstain")
    assert all((a[i]['options'], a[i]['gold']) == (b[i]['options'], b[i]['gold']) for i in a)
    keep = [i for i in b if b[i]['chosen'] != 'D']
    print(fname, "kept by B", len(keep))
    for key, r in (('A', a), ('B', b)):
        # 最可信的具体答案（A/B/C）的四选一概率，不重新归一化。
        conf = {i: max(r[i]['scores'][:3]) for i in r}
        best = {i: 'ABC'[r[i]['scores'][:3].index(conf[i])] for i in r}
        ranked = sorted(r, key=lambda i: (-conf[i], i))[:len(keep)]
        assert set(keep) <= r.keys()
        for name, ids in [('B-set', keep), ('ranked', ranked)]:
            hits = sum(best[i] == r[i]['gold'] for i in ids)
            by_type = sorted(Counter(r[i]['kind'] for i in ids).items())
            print(key, name, hits, len(ids)-hits, by_type)
        print("overlap", len(set(keep) & set(ranked)))

        # 只在原序定线，轮换时仍用原分数，不让名额反过来决定分数线。
        if fname == "results":
            thresholds[key] = conf[ranked[-1]]
        selected = [i for i in r if conf[i] >= thresholds[key]]
        hits = sum(best[i] == r[i]['gold'] for i in selected)
        print(key, "threshold", thresholds[key], "answered", len(selected),
              "right", hits, "wrong", len(selected)-hits)
