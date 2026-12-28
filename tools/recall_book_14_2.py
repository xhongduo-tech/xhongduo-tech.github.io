"""Train two-block models on event/badge binding. No downloads or GPU required."""
import argparse
import json
from pathlib import Path
import time

import torch
from torch import nn
import torch.nn.functional as F

D = 32
K = 32
V = 8


def sample(g, batch, n):
    # Unique event keys per row. The same badge may belong to several events.
    ids = torch.rand(batch, K, generator=g).argsort(1)[:, :n]
    badges = torch.randint(V, (batch, n), generator=g)
    positions = torch.randint(n, (batch,), generator=g)
    rows = torch.arange(batch)
    keys = torch.cat((ids, ids[rows, positions, None]), 1)
    values = F.pad(badges, (0, 1), value=V)
    return keys, values, badges[rows, positions], positions


def selective(x, y, z):
    # Each coordinate independently retains a fraction a of the prior state.
    a = torch.sigmoid(x)
    b = (1-a)*y
    stride = 1
    while stride < a.size(1):
        keep = a[:, stride:]
        b = torch.cat((b[:, :stride], b[:, stride:] + keep*b[:, :-stride]), 1)
        a = torch.cat((a[:, :stride], keep*a[:, :-stride]), 1)
        stride *= 2
    return torch.sigmoid(z)*b


def test_scan():
    torch.manual_seed(14)
    for n in [1, 3, 5, 9, 17, 33]:
        x, y, z = torch.randn(3, 4, n, D, dtype=torch.float64, requires_grad=True).unbind(0)
        h = 0
        ref = []
        for i in range(n):
            a = torch.sigmoid(x[:, i])
            h = a*h + (1-a)*y[:, i]
            ref.append(torch.sigmoid(z[:, i])*h)
        ref = torch.stack(ref, 1)
        out = selective(x, y, z)
        torch.testing.assert_close(out, ref)
        for p,q in zip(torch.autograd.grad(out.sum(), (x,y,z)),
                       torch.autograd.grad(ref.sum(), (x,y,z))):
            torch.testing.assert_close(p, q)


class Block(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.proj = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 3*D))
        self.out = nn.Linear(D, D)
        self.mlp = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 2*D), nn.GELU(), nn.Linear(2*D, D))

    def forward(self, x):
        a,b,c = self.proj(x).chunk(3, -1)
        if self.kind == "S":
            y = selective(a, b, c)
        else:
            assert self.kind == "A"
            y = F.scaled_dot_product_attention(a[:, None], b[:, None], c[:, None],
                                               is_causal=True).squeeze(1)
        x = x + self.out(y)
        return x + self.mlp(x)


class Model(nn.Module):
    def __init__(self, order):
        super().__init__()
        self.key = nn.Embedding(K, D)
        self.badge = nn.Embedding(V+1, D)
        self.stack = nn.Sequential(*[Block(c) for c in order])
        self.read = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, V))

    def forward(self, k, v):
        x = self.key(k) + self.badge(v)
        return self.read(self.stack(x)[:, -1])


@torch.no_grad()
def evaluate(model, n):
    g = torch.Generator().manual_seed(140200+n)
    hits = torch.zeros(n, dtype=torch.long)
    totals = torch.zeros_like(hits)
    for _ in range(16):
        k, v, target, p = sample(g, 128, n)
        ok = model(k, v).argmax(-1) == target
        hits += torch.bincount(p[ok], minlength=n)
        totals += torch.bincount(p, minlength=n)
    return dict(n=n, correct=int(hits.sum()), by_position=hits.tolist(), total=totals.tolist())


def run(seed, order, *, return_model=False):
    torch.manual_seed(seed)
    data = torch.Generator().manual_seed(1000+seed)
    model = Model(order)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    curves = []
    t0 = time.perf_counter()
    for step in range(1, 901):
        n = [4, 8, 12][(step-1) % 3]
        k, v, target, _ = sample(data, 64, n)
        loss = F.cross_entropy(model(k, v), target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step % 90 == 0:
            curves.append(round(loss.item(), 6))
    elapsed = time.perf_counter()-t0
    model.eval()
    results = [evaluate(model, n) for n in (4, 8, 12, 16, 32)]
    print(seed, order, [r["correct"] for r in results], round(elapsed, 2), flush=True)
    record = dict(seed=seed, order=order, parameters=sum(x.numel() for x in model.parameters()),
                train_seconds=round(elapsed, 3), loss_every_90=curves, results=results)
    return (record, model) if return_model else record


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    test_scan()
    report = dict(torch=str(torch.__version__), runs=[])
    with args.out.open("x") as f:
        for seed in (14, 15, 16):
            for order in ("SS", "AA", "SA", "AS"):
                report["runs"].append(run(seed, order))
                f.seek(0)
                json.dump(report, f, indent=1)
                f.write("\n")
                f.truncate()
                f.flush()
