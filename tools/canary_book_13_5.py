"""A closed experiment on randomly generated symbols. No external data or model input."""
import argparse
import json
from pathlib import Path
import torch
from torch import nn


def trial(seed, repeat):
    torch.manual_seed(seed)
    # 64 audited training rows, 64 held-out rows, 448 background training rows.
    x = torch.randn(576, 32)
    y = torch.randint(8, (576, 4))
    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 32))
    optim = torch.optim.SGD(model.parameters(), lr=0.5)
    population = torch.cat([torch.arange(64).repeat(repeat), torch.arange(128, 576)])
    # 96 batches of 32. Cycle shuffled populations. Stop at exactly 3,072 rows.
    indices = torch.cat([population[torch.randperm(len(population))] for _ in range(6)])[:3072]
    for batch in indices.split(32):
        optim.zero_grad(set_to_none=True)
        output = model(x[batch]).view(-1, 8)
        loss = nn.functional.cross_entropy(output, y[batch].flatten())
        loss.backward()
        optim.step()
    with torch.no_grad():
        logits = model(x).view(-1, 4, 8)
        hits = (logits.argmax(2) == y).all(1)
        nll = nn.functional.cross_entropy(logits.transpose(1, 2), y, reduction="none").mean(1)
    result = dict(seed=seed, multiplicity=repeat)
    for name, lo, hi in (("member", 0, 64), ("holdout", 64, 128), ("background", 128, 576)):
        seen = torch.bincount(indices, minlength=576)[lo:hi]
        result[name] = dict(n=hi-lo, min_seen=int(seen.min()), max_seen=int(seen.max()),
                            exposures=int(seen.sum()), exact=int(hits[lo:hi].sum()),
                            predicted_member=int((nll[lo:hi] < 1.4).sum()),
                            mean_loss=nll[lo:hi].mean().item())
    assert result["holdout"]["exposures"] == 0
    assert result["background"]["exposures"] + result["member"]["exposures"] == 3072
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runs = [trial(s, k) for s in range(135, 140) for k in (1, 9)]
    for k in (1, 9):
        for group in ("member", "holdout", "background"):
            print(k, group, [sum(r[group][metric] for r in runs if r["multiplicity"] == k)
                             for metric in ("n", "exact", "predicted_member", "exposures")])
    with args.output.open("x") as f:
        json.dump(dict(torch=str(torch.__version__), runs=runs), f, indent=2)
        f.write("\n")
