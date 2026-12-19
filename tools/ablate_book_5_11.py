"""A controlled attention experiment. CPU only. Python 3.12, PyTorch 2.16.0."""
import json
from pathlib import Path
import sys
import torch
from torch.nn.functional import softplus

N = 16
METHODS = ("full", "one", "first", "four", "eight", "pool", "by_id", "weighted", "recent", "write", "leaky")
SEEDS = (31, 41, 59)


def data(gen, batch, length, copies):
    # Every row gets exactly 'copies' matches, chosen uniformly without replacement.
    q = torch.randint(N, (batch,), generator=gen)
    x = torch.randint(N - 1, (batch, length), generator=gen)
    x += (x >= q[:, None]).long()
    slots = torch.rand(batch, length, generator=gen).argsort(1)[:, :copies]
    x.scatter_(1, slots, q[:, None].expand_as(slots))
    value = torch.randint(2, (batch, length), generator=gen).double() * 2 - 1
    mean = value.gather(1, slots).mean(1)
    last = value.gather(1, slots.max(1, keepdim=True).values).flatten()
    assert ((x == q[:, None]).sum(1) == copies).all()
    return q, x, value, mean, last


def scores(q, x, table, slope):
    t = torch.arange(1 - x.size(1), 1, dtype=torch.float64)
    return table[q[:, None], x] + slope * t


def train(seed, task):
    gen = torch.Generator().manual_seed(seed)
    table = torch.zeros((N, N), dtype=torch.float64, requires_grad=True)
    a = torch.tensor(-3., dtype=torch.float64, requires_grad=True)
    opt = torch.optim.Adam([table, a], lr=.08)
    history = []
    for step in range(600):
        q, x, v, mean, last = data(gen, 64, 64, 8)
        target = mean if task == "avg" else last
        slope = softplus(a) if task == "time" else 0.
        s = scores(q, x, table, slope)
        pred = (s.softmax(1) * v).sum(1)
        loss = ((pred - target)**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in (0, 99, 299, 599):
            history.append(float(loss.detach()))
    return table.detach(), float(softplus(a.detach())) if task == "time" else 0., history


def readouts(q, x, v, table, slope):
    n, length = x.shape
    s = scores(q, x, table, slope)
    p = s.softmax(1)
    full = (p*v).sum(1)
    out = {"full": full}
    mass = {}
    # Stable sort on a reversed sequence gives later items priority in ties.
    ranks = length - 1 - s.flip(1).argsort(dim=1, descending=True, stable=True)
    for name, k in (("one", 1), ("four", 4), ("eight", 8)):
        ix = ranks[:, :k]
        y = (s.gather(1, ix).softmax(1) * v.gather(1, ix)).sum(1)
        out[name] = y
        tail = 1 - p.gather(1, ix).sum(1)
        assert ((full-y).abs() <= 2*tail + 1e-12).all()
        mass[name] = float(tail.mean())
    out["first"] = v.gather(1, s.argmax(1, keepdim=True)).flatten()
    # Uniform eight-item blocks. All log(count) terms cancel.
    blocks = lambda t: t.reshape(n, -1, 8).mean(-1)
    out["pool"] = (blocks(s).softmax(1) * blocks(v)).sum(1)
    # Same-id mean with count correction but no age information.
    count = v.new_zeros(n, N).scatter_add_(1, x, torch.ones_like(v))
    total = v.new_zeros(n, N).scatter_add_(1, x, v)
    z = (table[q] + count.log()).softmax(1)
    out["by_id"] = (z * total/count.clamp_min(1)).sum(1)
    # Exponential age terms can be factored out of the per-ID score.
    # The recurrence maintains two numbers per ID, with no query available yet.
    sums, weights = torch.zeros_like(total), torch.zeros_like(total)
    decay = torch.exp(torch.tensor(-slope, dtype=torch.float64))
    ones = v.new_ones(n, 1)
    for t in range(length):
        sums.mul_(decay).scatter_add_(1, x[:, t:t+1], v[:, t:t+1])
        weights.mul_(decay).scatter_add_(1, x[:, t:t+1], ones)
    w = table[q].softmax(1)
    out["weighted"] = (sums*w).sum(1)/(weights*w).sum(1)
    torch.testing.assert_close(full, out["weighted"], atol=1e-12, rtol=0)
    if not slope:
        torch.testing.assert_close(full, out["by_id"], atol=1e-12, rtol=0)
    out["recent"] = (s[:, -8:].softmax(1)*v[:, -8:]).sum(1)
    # Orthogonal unit keys, beta=1. An update replaces only the addressed cell.
    for name, gate in (("write", 1.), ("leaky", .99)):
        state = v.new_zeros(n, N)
        for t in range(length):
            state.mul_(gate).scatter_(1, x[:, t:t+1], v[:, t:t+1])
        out[name] = state.gather(1, q[:, None]).flatten()
    return out, mass


def run():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results = []
    for seed in SEEDS:
        for task in ("avg", "last", "time"):
            w, slope, logs = train(seed, task)
            margins = w.diag() - w.masked_fill(torch.eye(N, dtype=torch.bool), -torch.inf).max(1).values
            run = dict(seed=seed, task=task, slope=slope, margin=float(margins.mean()),
                       min_margin=float(margins.min()), mse=logs, weights=w.tolist(), tests=[])
            for length, copies in ((64, 8), (512, 8), (512, 1)):
                seed_eval = 1000*length + copies
                q, x, v, mean, last = data(torch.Generator().manual_seed(seed_eval), 512, length, copies)
                target = mean if task == "avg" else last
                out, mass = readouts(q, x, v, w, slope)
                torch.testing.assert_close(out["write"], last, atol=0, rtol=0)
                agree = ((x == q[:, None]) & (v == last[:, None])).sum(1)
                pos = torch.where(x == q[:, None], torch.arange(length), -1).max(1).values
                errors = {name: float((out[name]-target).abs().mean()) for name in METHODS}
                diff = {name: float((out[name]-out["full"]).abs().mean()) for name in METHODS}
                fail = int((out["full"]-target).abs().argmax())
                ix = (x[fail] == q[fail]).nonzero().flatten()
                worst = dict(row=fail, query=int(q[fail]), slots=ix.tolist(), values=v[fail, ix].tolist(),
                             last_id=int(x[fail,-1]), pred={name: float(t[fail]) for name, t in out.items()}, target=float(target[fail]))
                run["tests"].append(dict(length=length, copies=copies, test_seed=seed_eval,
                    all_equal=int((agree == copies).sum()), recent_hit=int((pos>=length-8).sum()),
                    mae=errors, vs_full=diff, tail=mass, worst=worst))
            results.append(run)
    return dict(torch=str(torch.__version__), seeds=SEEDS, test_size=512, runs=results)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if path.exists():
        raise SystemExit("Output exists. Pick a new file.")
    report = run()
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
