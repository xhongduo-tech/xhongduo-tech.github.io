"""Repeat the two-store test under a fixed budget of 72,000 card presentations."""
import json
import sys
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn

from stores_book_14_5 import SEEDS, dataset, fit, score, split


def rerun(seed):
    torch.manual_seed(seed)
    training, exam = split(True)
    old, new = [dataset(training, s) for s in (0, 1)]
    tests = [dataset(exam, s) for s in (0, 1)]
    base = nn.Sequential(nn.Linear(3, 32), nn.ReLU(), nn.Linear(32, 1))
    fit(base, old, 500, 0.02)
    rows = []
    for count in (0, 20, 100, 300):
        batch = tuple(torch.cat([n, o[:count]]) for n, o in zip(new, old))
        steps, remainder = divmod(72000, len(batch[0]))
        assert remainder == 0
        model = fit(deepcopy(base), batch, steps, 0.01)
        rows.append(dict(seed=seed, replay=count, steps=steps, old_reads=count*steps,
                         new_reads=300*steps, old=score(model, tests[0]), new=score(model, tests[1])))
    breadth = []
    for subset in (0, 1, 2, 3, 4):
        repeated = tuple(o[20*subset:20*subset+20].repeat((5,) + (1,)*(o.ndim-1)) for o in old)
        batch = tuple(torch.cat((n, r)) for n, r in zip(new, repeated))
        model = fit(deepcopy(base), batch, 180, 0.01)
        breadth.append(dict(seed=seed, subset=subset, old=score(model, tests[0]),
                            new=score(model, tests[1])))
    return rows, breadth


if __name__ == "__main__":
    torch.set_num_threads(1)
    runs = [rerun(seed) for seed in SEEDS]
    rows = [row for group, _ in runs for row in group]
    breadth = [row for _, group in runs for row in group]
    for i in range(5):
        print("subset", i, [sum(r[k]["correct"] for r in breadth if r["subset"] == i)
                            for k in ("old", "new")])
    for count in (0, 20, 100, 300):
        group = [r for r in rows if r["replay"] == count]
        print(count, group[0]["steps"], [[r[k]["correct"] for r in group] for k in ("old", "new")])
    with Path(sys.argv[1]).open("x") as out:
        json.dump(dict(torch=str(torch.__version__), runs=rows, breadth=breadth), out, indent=2)
        out.write("\n")
