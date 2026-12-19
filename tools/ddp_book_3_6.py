"""Two local CPU workers, a padding-only microbatch, one scalar classifier."""
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.nn.functional import binary_cross_entropy_with_logits


def worker(rank, root):
    torch.set_num_threads(1)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    root = Path(root)
    dist.init_process_group("gloo", init_method=(root/"init").as_uri(), world_size=2, rank=rank)
    try:
        model = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        ddp = DistributedDataParallel(model)
        result = {}
        regular = [4, 4] if rank == 0 else [1, 0]
        empty = [0, 0]
        choices = [("local_mean", regular), ("forgot_average", regular),
                   ("token_mean", regular), ("one_empty", [4, 4] if rank == 0 else empty),
                   ("both_empty", empty)]
        for name, rows in choices:
            total = torch.tensor(sum(rows))
            dist.all_reduce(total)
            if total.item() == 0:
                result[name] = {"skipped": True}
                continue
            if name == "local_mean":
                factor = 1/sum(rows)
            elif name == "forgot_average":
                factor = 1/total.item()
            else:
                factor = dist.get_world_size()/total.item()
            with torch.no_grad():
                model.weight.fill_(math.log(3))
            optimizer = torch.optim.SGD(ddp.parameters(), lr=.4)
            optimizer.zero_grad(set_to_none=True)
            for step, n in enumerate(rows):
                # Both workers enter the last backward, even if all its positions are padding.
                with ddp.no_sync() if step == 0 else nullcontext():
                    z = ddp(torch.ones(4,1,dtype=torch.float64)).flatten()
                    y = torch.full_like(z, float(rank == 0))
                    loss = binary_cross_entropy_with_logits(z, y, reduction="none")
                    (loss[:n].sum()*factor).backward()
            gradient = model.weight.grad.item()
            optimizer.step()
            result[name] = dict(gradient=gradient, weight=model.weight.item())
        (root/f"{rank}.json").write_text(json.dumps(result))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if path.exists():
        raise SystemExit("Choose a fresh output file")
    with TemporaryDirectory() as folder:
        torch.multiprocessing.spawn(worker, args=(folder,), nprocs=2, join=True)
        rows = [json.loads((Path(folder)/f"{r}.json").read_text()) for r in range(2)]
    assert rows[0] == rows[1]
    w = torch.tensor(math.log(3), dtype=torch.float64, requires_grad=True)
    y = torch.tensor([1.]*8+[0.], dtype=torch.float64)
    before = binary_cross_entropy_with_logits(w.expand_as(y), y)
    before.backward()
    for name, record in rows[0].items():
        if record.get("skipped"):
            continue
        reference = y if name != "one_empty" else y[:-1]
        new = torch.full_like(reference, record["weight"])
        record["after_loss"] = binary_cross_entropy_with_logits(new, reference).item()
    assert abs(rows[0]["token_mean"]["gradient"]-w.grad.item()) < 1e-12
    assert abs(rows[0]["one_empty"]["gradient"]+.25) < 1e-12
    assert rows[0]["both_empty"]["skipped"]
    report = dict(torch=str(torch.__version__), before_loss=before.item(), direct=w.grad.item(), ddp=rows[0])
    path.write_text(json.dumps(report, indent=2)+"\n")
