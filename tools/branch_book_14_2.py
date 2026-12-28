"""Replay two questions on the same event list. One recurrent and one attention layer."""
import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from recall_book_14_2 import V, run, sample


def advance(model, prior, key, badge):
    """Generate a fresh branch without mutating any input tensor."""
    x = model.key(key) + model.badge(badge)
    branch = {}
    for block in model.stack:
        a, b, c = block.proj(x).chunk(3, -1)
        if block.kind == "S":
            keep = a.sigmoid()
            h = keep * prior.get("S", 0) + (1 - keep) * b
            y = c.sigmoid() * h
            branch["S"] = h
        else:
            k, v = b[:, None], c[:, None]
            if "A" in prior:
                pk, pv = prior["A"]
                k = torch.cat((pk, k), 1)
                v = torch.cat((pv, v), 1)
            # This single query sees its own position and the whole past.
            y = F.scaled_dot_product_attention(a[:, None, None], k[:, None], v[:, None])[:, 0, 0]
            branch["A"] = (k, v)
        x = x + block.out(y)
        x = x + block.mlp(x)
    return model.read(x), branch


@torch.no_grad()
def evaluate(model):
    rng = torch.Generator().manual_seed(140206)
    counts = Counter()
    gap = 0
    changed = Counter()
    for _ in range(8):
        keys, values, _, _ = sample(rng, 128, 32)
        prefix = {}
        for i in range(32):
            _, prefix = advance(model, prefix, keys[:, i], values[:, i])
        prompt = values[:, -1]
        assert (prompt == V).all()
        _, first = advance(model, prefix, keys[:, 0], prompt)
        target = values[:, 31]
        reference = model(torch.cat((keys[:, :32], keys[:, 31:32]), 1), values)
        joined = model(torch.cat((keys[:, :32], keys[:, 0:1], keys[:, 31:32]), 1),
                       torch.cat((values, prompt[:, None]), 1))
        for name, prior in (("separate", prefix), ("state", {**prefix, "S": first["S"]}),
                            ("kv", {**prefix, "A": first["A"]}), ("both", first)):
            out, _ = advance(model, prior, keys[:, 31], prompt)
            if name == "separate":
                gap = max(gap, (out - reference).abs().max().item())
                torch.testing.assert_close(out, reference, atol=5e-5, rtol=0)
                clean = out
            if name == "both":
                torch.testing.assert_close(out, joined, atol=5e-5, rtol=0)
            # Compare target-to-rival margins; a common shift cancels.
            delta = out-clean
            drift = (delta - delta.gather(1, target[:, None])).abs().amax(1)
            changed[name] = max(changed[name], float(drift.max()))
            counts[name + "_drift"] += int((drift > 0.01).sum())
            pred = out.argmax(-1)
            counts[name] += int((pred == target).sum())
            counts[name + "_changed"] += int((pred != reference.argmax(-1)).sum())
            counts[name + "_first_badge"] += int(((pred != target) & (pred == values[:, 0])).sum())
    return dict(n=1024, max_abs_gap=round(gap, 8),
                max_margin_drift={k:round(v,6) for k,v in changed.items()}, **counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    base = Path(__file__).resolve().parents[1] / "docs/experiments/14-2/recall.json"
    rows = []
    for old in json.loads(base.read_text())["runs"]:
        if old["order"] not in ("SA", "AS"):
            continue
        ref, net = run(old["seed"], old["order"], return_model=True)
        assert ref["loss_every_90"] == old["loss_every_90"] and ref["results"] == old["results"]
        row = dict(seed=ref["seed"], order=ref["order"], **evaluate(net))
        print(row, flush=True)
        rows.append(row)
    with args.out.open("x") as out:
        json.dump(rows, out, indent=2)
        out.write("\n")
