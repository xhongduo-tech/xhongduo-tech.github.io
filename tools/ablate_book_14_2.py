"""Remove direct access to the past in the last query of a hybrid's attention block."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
import recall_book_14_2 as task

full = F.scaled_dot_product_attention


def last_only(q, k, v, *, is_causal):
    all_rows = full(q, k, v, is_causal=is_causal)
    # One remaining softmax entry has weight 1. Earlier queries are unchanged.
    return torch.cat([all_rows[:, :, :-1], v[:, :, -1:]], 2)


def train_and_ablate(seed, order, ref):
    records = []
    ordinary = task.evaluate

    def paired(model, n):
        before = ordinary(model, n)
        with patch.object(F, "scaled_dot_product_attention", last_only):
            after = ordinary(model, n)
        assert before["total"] == after["total"]
        records.append(after)
        return before

    with patch.object(task, "evaluate", paired):
        baseline = task.run(seed, order)
    assert baseline["results"] == ref["results"]
    return dict(order=order, seed=seed, last_self_only=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = Path(__file__).resolve().parents[1]/"docs/experiments/14-2/recall.json"
    refs = json.loads(source.read_text())["runs"]
    rows = [train_and_ablate(r["seed"], r["order"], r) for r in refs if r["order"] in ("SA", "AS")]
    with args.out.open("x") as f:
        json.dump(rows, f, indent=1)
        f.write("\n")
    for o in ["SA", "AS"]:
        print(o, [sum(r["last_self_only"][i]["correct"] for r in rows if r["order"] == o)
                  for i in range(5)])
