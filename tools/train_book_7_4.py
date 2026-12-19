"""7.4 单进程参考、手写张量并行和 PyTorch TP API。
Python 3.12，PyTorch 2.16，macOS / Linux 本地 CPU Gloo 两进程，模型全由常数构造。
"""
import json
import platform
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module
from torch.multiprocessing import spawn


class Copy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, dy):
        dx = dy.clone()
        dist.all_reduce(dx)
        return dx


class Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        y = x.clone()
        dist.all_reduce(y)
        return y

    @staticmethod
    def backward(ctx, dy):
        return dy


def make(a,b):
    model = nn.Sequential(nn.Linear(2,4,bias=False), nn.ReLU(), nn.Linear(4,2,bias=False))
    with torch.no_grad():
        model[0].weight.copy_(a.T)
        model[2].weight.copy_(b.T)
    return model


def worker(rank, td):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    dist.init_process_group("gloo", init_method=(Path(td)/"group").as_uri(), rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu",(2,))
        x0 = torch.tensor([[3.,1.],[2.,2.]])
        a = torch.tensor([[1.,0.,1.,1.],[0.,1.,-1.,-2.]])
        b = torch.tensor([[1.,0.],[0.,1.],[2.,0.],[-1.,2.]])
        target = torch.tensor([[2.,1.],[0.,2.]])
        out = {}
        for mode in ("reference", "manual", "api"):
            x = x0.clone().requires_grad_()
            if mode == "manual":
                part_a = a.chunk(2, dim=1)[rank].clone().requires_grad_()
                part_b = b.chunk(2, dim=0)[rank].clone().requires_grad_()
                hidden = (Copy.apply(x)@part_a).relu()
                partial = hidden@part_b
                y = Sum.apply(partial)
            else:
                m = make(a,b)
                if mode == "api":
                    m = parallelize_module(m, mesh, {"0":ColwiseParallel(),"2":RowwiseParallel()})
                y = m(x)
            loss = (y-target).square().sum()/2
            loss.backward()
            if mode == "manual":
                ga,gb = part_a.grad, part_b.grad
            elif mode == "api":
                ga,gb = m[0].weight.grad.to_local().T, m[2].weight.grad.to_local().T
            else:
                ga,gb = m[0].weight.grad.T.chunk(2,1)[rank], m[2].weight.grad.T.chunk(2,0)[rank]
                ref = (y,x.grad,ga,gb)
            errors = [(v-r).abs().max().item() for v,r in zip((y,x.grad,ga,gb),ref,strict=True)]
            assert max(errors) < 1e-6, errors
            out[mode] = dict(y=y.tolist(), loss=loss.item(), dx=x.grad.tolist(), local_da=ga.tolist(),
                             local_db=gb.tolist(), errors_y_dx_da_db=errors)
            if mode == "manual":
                out[mode].update(hidden=hidden.tolist(),partial=partial.tolist())
        (Path(td)/f"{rank}.json").write_text(json.dumps(out))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("python3.12 tools/train_book_7_4.py result.json")
    with tempfile.TemporaryDirectory() as td:
        spawn(worker, (td,), nprocs=2, join=True)
        ranks = [json.loads((Path(td)/f"{i}.json").read_text()) for i in range(2)]
    result = dict(python=platform.python_version(), os=platform.system(), machine=platform.machine(),
                  torch=str(torch.__version__), world_size=2, backend="gloo", device="cpu", ranks=ranks)
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(ranks[0]["manual"],ranks[1]["manual"])
