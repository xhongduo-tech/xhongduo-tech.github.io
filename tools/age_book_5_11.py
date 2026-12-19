"""Re-use the trained score tables; intervene on the last matching position only."""
import json
from pathlib import Path
from statistics import mean
import sys
import torch


def evaluate(runs):
    torch.set_num_threads(1)
    gen = torch.Generator().manual_seed(51104)
    b, n = 512, 512
    q = torch.randint(16, (b,), generator=gen)
    noise = torch.randint(15, (b, n), generator=gen)
    noise += (noise >= q[:, None]).long()
    old = torch.rand(b, 384, generator=gen).argsort(1)[:, :7]
    noise.scatter_(1, old, q[:, None].expand_as(old))
    votes = torch.randint(2, (b,n), generator=gen).double()*2 - 1
    target = torch.randint(2, (b,), generator=gen).double()*2 - 1
    age = torch.arange(n-1, -1, -1, dtype=torch.float64)
    results = []
    for d in (8,24,48,96):
        ix = n-1-d
        x, v = noise.clone(), votes.clone()
        x[:,ix], v[:,ix] = q, target
        assert ((x==q[:,None]).sum(1)==8).all()
        assert (x[:,ix+1:]!=q[:,None]).all()
        for cap in (None,16):
            by_seed = []
            for r in runs:
                if r["task"]!="time":
                    continue
                w = torch.tensor(r["weights"], dtype=torch.float64)
                bias = age if cap is None else age.clamp_max(cap)
                p = (w[q[:,None],x] - bias * r["slope"]).softmax(1)
                pred = (p*v).sum(1)
                by_seed.append(dict(seed=r["seed"], mae=float((pred-target).abs().mean()),
                                    last_mass=float(p[:,ix].mean())))
            row = {key:mean(s[key] for s in by_seed) for key in ("mae","last_mass")}
            results.append(dict(age=d, cap=cap, by_seed=by_seed, **row))
            print(d, cap, f"{row['mae']:.5f}", f"{row['last_mass']:.5g}")
    return dict(seed=51104, rows=b, results=results)


if __name__=="__main__":
    source=Path(sys.argv[1])
    destination=Path(sys.argv[2])
    if destination.exists():
        raise SystemExit("Output exists. Pick a new file.")
    result=evaluate(json.loads(source.read_text())["runs"])
    destination.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
