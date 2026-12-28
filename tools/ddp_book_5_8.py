"""第 5.8 章。python tools/ddp_book_5_8.py，两个本机 CPU 进程。"""
from contextlib import nullcontext
from datetime import timedelta
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


def run(rank, path):
    torch.set_num_threads(1)
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if sys.platform == "darwin" else "lo"
    dist.init_process_group("gloo", init_method=Path(path).as_uri(), rank=rank,
                            world_size=2, timeout=timedelta(seconds=30))
    try:
        net = torch.nn.Linear(1, 1, bias=False, dtype=torch.float64)
        with torch.no_grad():
            net.weight.zero_()
        ddp = DistributedDataParallel(net)
        x = torch.ones(3, 1, dtype=torch.float64)
        y = torch.full_like(x, -4 if rank == 0 else 2)
        for counts in [(1, 3), (0, 3), (0, 0)]:
            n = counts[rank]
            total = torch.tensor(n)
            dist.all_reduce(total)
            if not total.item():
                if rank == 0:
                    print(counts, "两边都跳过")
                continue
            for mode in (["本地平均"] if min(counts) else []) + ["先除", "后除"]:
                ddp.zero_grad(set_to_none=True)
                scale = dist.get_world_size() / total.item()
                if mode == "本地平均":
                    factor = 1 / n
                else:
                    factor = scale if mode == "先除" else 1
                for i, sl in enumerate([slice(0, 1), slice(1, 3)]):
                    with ddp.no_sync() if i == 0 else nullcontext():
                        losses = .5 * (ddp(x[sl]) - y[sl]).square()
                        keep = torch.arange(3)[sl] < n
                        (losses[keep].sum() * factor).backward()
                if mode == "后除":
                    net.weight.grad.mul_(scale)
                grad = net.weight.grad.item()
                ref = 1 if mode == "本地平均" else (4*counts[0] - 2*counts[1]) / sum(counts)
                assert abs(grad - ref) < 1e-12
                if rank == 0:
                    print(counts, mode, grad)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        torch.multiprocessing.spawn(run, args=(str(Path(folder)/"init"),), nprocs=2)
