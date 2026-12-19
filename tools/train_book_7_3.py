"""7.3 本地两进程，手写同步、DDP、FSDP2 和分片存档。
macOS / Linux，Python 3.12，PyTorch 2.16.0 CPU / Gloo。无需下载模型。
python3.12 tools/train_book_7_3.py result.json
"""
import json
import platform
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch import nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.multiprocessing import spawn
from torch.nn.parallel import DistributedDataParallel as DDP

ORDERS = [[3, 1], [2, 2], [5, 2], [4, 0], [6, 2], [1, 0], [4, 3], [3, 2]]


def setup(mode, mesh):
    m = nn.Sequential(nn.Linear(2, 4, bias=False), nn.Linear(4, 2, bias=False))
    with torch.no_grad():
        m[0].weight.copy_(torch.eye(2).repeat(2, 1))
        m[1].weight.zero_()
    if mode == "ddp":
        m = DDP(m)
    if mode == "fsdp2":
        for layer in m:
            fully_shard(layer, mesh=mesh, reshard_after_forward=True)
        fully_shard(m, mesh=mesh, reshard_after_forward=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.01, betas=(.9, .95),
                            weight_decay=0.1, foreach=False)
    return m, opt


def local_size(p):
    return p.to_local().numel() if hasattr(p, "to_local") else p.numel()


def vector(params):
    return torch.cat([p.full_tensor().flatten() if hasattr(p, "full_tensor") else p.flatten()
                      for p in params]).detach().clone()


def run_step(mode, model, opt, data, target):
    opt.zero_grad(set_to_none=True)
    chunks = 2 if mode == "ddp" else 1
    for i, (x, y) in enumerate(zip(data.chunk(chunks), target.chunk(chunks), strict=True)):
        with model.no_sync() if i+1 < chunks else nullcontext():
            loss = (model(x)-y).square().mean()/chunks
            loss.backward()
    if mode == "manual":
        for p in model.parameters():
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(dist.get_world_size())
    g = vector(p.grad for p in model.parameters())
    opt.step()
    w = vector(model.parameters())
    return g, w


def train(mode, mesh, data, target, path):
    m, opt = setup(mode, mesh)
    history = []
    for step in range(3):
        history.append(run_step(mode, m, opt, data, target))
        if mode == "fsdp2" and step == 1:
            state, optim = get_state_dict(m, opt)
            dcp.save({"model":state, "optim":optim}, checkpoint_id=path)
    size = dict(weights=sum(local_size(p) for p in m.parameters()),
                grads=sum(local_size(p.grad) for p in m.parameters()),
                moments=sum(local_size(opt.state[p][k]) for p in m.parameters()
                            for k in ("exp_avg", "exp_avg_sq")))
    replay = None
    if mode == "fsdp2":
        new, new_opt = setup(mode, mesh)
        state, optim = get_state_dict(new, new_opt)
        dcp.load({"model":state, "optim":optim}, checkpoint_id=path)
        set_state_dict(new, new_opt, model_state_dict=state, optim_state_dict=optim)
        _, after = run_step(mode, new, new_opt, data, target)
        replay = (after-history[-1][1]).abs().max().item()
        assert replay == 0
    return history, size, replay


def worker(rank, td):
    torch.set_num_threads(1)
    torch.manual_seed(0)
    dist.init_process_group("gloo", init_method=(Path(td)/"group").as_uri(), rank=rank,
                            world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        x = torch.tensor(ORDERS, dtype=torch.float32)
        y = torch.stack([x[:,0]-x[:,1], x[:,1]], 1)
        rows = {}
        for mode in ("reference", "manual", "ddp", "fsdp2"):
            a, b = (x,y) if mode == "reference" else (x.chunk(2)[rank], y.chunk(2)[rank])
            result, counts, replay = train(mode, mesh, a, b, str(Path(td)/"snapshot"))
            if mode == "reference":
                reference = result
            diffs = [(v-w).abs().max().item() for pair, goal in zip(result, reference, strict=True)
                     for v,w in zip(pair, goal, strict=True)]
            rows[mode] = dict(first_grad=result[0][0].tolist(), local_elements=counts,
                              max_abs_grad_diff=max(diffs[0::2]), max_abs_weight_diff=max(diffs[1::2]),
                              final_weights=result[-1][1].tolist(), replay_weight_diff=replay)
            assert max(diffs) < 1e-5, (mode,diffs)
        (Path(td)/f"{rank}.json").write_text(json.dumps(rows))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("python3.12 tools/train_book_7_3.py result.json")
    with tempfile.TemporaryDirectory() as td:
        spawn(worker, (td,), nprocs=2, join=True)
        ranks = [json.loads((Path(td)/f"{i}.json").read_text()) for i in range(2)]
    result = dict(python=platform.python_version(), os=platform.system(), machine=platform.machine(),
                  torch=str(torch.__version__), world_size=2, backend="gloo", device="cpu",
                  orders=ORDERS, ranks=ranks)
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    for mode, values in ranks[0].items():
        print(mode, values["local_elements"], values["max_abs_grad_diff"],
              values["max_abs_weight_diff"], values["replay_weight_diff"])
    print(ranks[0]["reference"]["first_grad"])
