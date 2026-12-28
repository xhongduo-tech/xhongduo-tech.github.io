"""7.9 无外部数据，单机两进程，真实退出后恢复。Python 3.12，PyTorch 2.16 CPU。
python3.12 tools/train_book_7_9.py result.json
只在临时目录读写本次生成的检查点。不要用没有验证来源的存档替换它们。
"""
import hashlib
import json
import platform
import random
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn.functional as F
from torch import nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from torch.multiprocessing import spawn

WORLD, PAUSE, TOTAL = 2, 4, 8
BOS, EOS, V = 0, 1, 24
# 0 开始，1 结束，2/3 借出与归还，4..11 书号，12..15 数量，16..23 读者编号。
# 归还记录多一项读者号。固定顺序的两张离线表，每类 32 张不同订单。
DATA = [[tuple([BOS, 2+k, 4+i//4, 12+i%4] + ([16+i%8] if k else []) + [EOS])
         for i in range(32)] for k in (0, 1)]


def pack(rows):
    x, y, tags = [], [], []
    for j, row in enumerate(rows):
        x.extend(row[:-1])
        y.extend(row[1:])
        tags.extend([j]*(len(row)-1))
    t = torch.tensor(tags)
    mask = (t[:, None] == t[None, :]).tril()
    return torch.tensor(x), torch.tensor(y), mask


class Reader:
    def __init__(self):
        self.rng = random.Random(79)
        self.cursor = [0, 0]

    def take(self, rank):
        ids = []
        for _ in range(4):
            k = int(self.rng.random() >= 0.75)
            ids.append((k, self.cursor[k]))
            self.cursor[k] += 1
        # 各进程按相同状态规划全局四条，交错领取两条。
        local = ids[rank::WORLD]
        return [32*k+i for k,i in local], pack([DATA[k][i] for k,i in local])


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, 16)
        self.qkv = nn.Linear(16, 48, bias=False)
        self.drop = nn.Dropout(0.25)
        self.out = nn.Linear(16, V, bias=False)

    def forward(self, x, mask):
        h = self.embed(x)
        q, k, v = self.qkv(h).chunk(3, -1)
        att = torch.softmax((q @ k.T/4).masked_fill(~mask, -torch.inf), -1)
        return self.out(h+self.drop(att @ v))


def setup():
    torch.manual_seed(790)
    model = Tiny()
    mesh = init_device_mesh("cpu", (WORLD,))
    fully_shard(model, mesh=mesh, reshard_after_forward=True)
    opt = torch.optim.AdamW(model.parameters(), lr=.01, foreach=False)
    lr = torch.optim.lr_scheduler.StepLR(opt, step_size=3, gamma=.5)
    return model, opt, lr, Reader()


def local_state(model, opt):
    params = list(model.parameters())
    def flatten(arrays):
        return torch.cat([a.to_local().detach().clone().reshape(-1) for a in arrays])
    return dict(weights=flatten(params),
                moments=flatten([opt.state[p][k] for p in params for k in ("exp_avg", "exp_avg_sq")]),
                counts=torch.stack([opt.state[p]["step"].clone() for p in params]),
                rng=torch.get_rng_state())


def step(rank, model, opt, lr, reader):
    ids, (x, y, mask) = reader.take(rank)
    opt.zero_grad(set_to_none=True)
    raw = F.cross_entropy(model(x, mask), y, reduction="sum")
    count = torch.tensor(y.numel())
    dist.all_reduce(count)
    # FSDP 按进程平均。为每个有效位置赋相同权重。
    (raw*(WORLD/count.item())).backward()
    opt.step()
    value = raw.detach()
    dist.all_reduce(value)
    row = dict(ids=ids, local=y.numel(), total=count.item(), loss=value.item()/count.item(),
               lr=opt.param_groups[0]["lr"], cursor=reader.cursor.copy())
    lr.step()
    return row


def save(path, rank, model, opt, lr, reader):
    m, o = get_state_dict(model, opt)
    dcp.save({"model": m, "optimizer": o}, checkpoint_id=path/"dcp")
    torch.save(dict(step=PAUSE, cpu=torch.get_rng_state(), mix=reader.rng.getstate(),
                    cursor=reader.cursor, schedule=lr.state_dict()), path/f"{rank}.pt")
    dist.barrier()
    if rank == 0:
        sizes = {str(p.relative_to(path)): p.stat().st_size for p in path.rglob("*") if p.is_file()}
        digests = {k: hashlib.sha256((path/k).read_bytes()).hexdigest() for k in sizes}
        (path/"manifest.tmp").write_text(json.dumps(dict(sizes=sizes, sha256=digests)))
        (path/"manifest.tmp").replace(path/"manifest.json")
    dist.barrier()


def verified(path):
    receipt = json.loads((path/"manifest.json").read_text())
    return all((path/k).is_file() and hashlib.sha256((path/k).read_bytes()).hexdigest() == value
               for k, value in receipt["sha256"].items())


def restore(path, rank, variant):
    assert verified(path)
    model, opt, lr, reader = setup()
    m, o = get_state_dict(model, opt)
    dcp.load({"model": m, "optimizer": o}, checkpoint_id=path/"dcp")
    set_state_dict(model, opt, model_state_dict=m, optim_state_dict=o)
    meta = torch.load(path/f"{rank}.pt", weights_only=True)
    assert meta["step"] == PAUSE
    # StepLR 当前的学习率存在优化器组中，离下一次降速还差几步存在调度器中。
    if variant != "schedule_reset":
        lr.load_state_dict(meta["schedule"])
    if variant != "data_reset":
        reader.rng.setstate(meta["mix"])
        reader.cursor = meta["cursor"]
    if variant == "adam_reset":
        opt.state.clear()
    if variant != "dropout_reset":
        torch.set_rng_state(meta["cpu"])
    else:
        torch.manual_seed(9000+rank)
    return model, opt, lr, reader


def worker(rank, root, phase):
    torch.set_num_threads(1)
    p = Path(root)
    path = p/"step4"
    dist.init_process_group("gloo", init_method=(p/phase).as_uri(), rank=rank, world_size=WORLD)
    try:
        if phase == "run":
            machine = setup()
            torch.manual_seed(9000+rank)
            rows = []
            for i in range(1,TOTAL+1):
                rows.append(step(rank, *machine))
                if i == PAUSE:
                    save(path, rank, *machine)
                    # 以下完整权重仅作外部验收，恢复过程不读取。
                    full = {key: t.full_tensor().detach().clone() for key,t in machine[0].state_dict().items()}
                    if rank == 0:
                        torch.save(full, p/"judge.pt")
            torch.save(dict(rows=rows, **local_state(*machine[:2])), p/f"expected{rank}.pt")
        else:
            target = torch.load(p/f"expected{rank}.pt", weights_only=True)
            results = {}
            for variant in ("restore", "data_reset", "dropout_reset", "adam_reset",
                            "schedule_reset"):
                machine = restore(path, rank, variant)
                rows = [step(rank, *machine) for _ in range(PAUSE, TOTAL)]
                diffs = {k: (v.double()-target[k].double()).abs().max().item()
                         for k,v in local_state(*machine[:2]).items()}
                same = rows == target["rows"][PAUSE:]
                assert (variant == "restore") == (diffs["weights"] == 0.)
                if variant == "restore":
                    assert same and max(diffs.values()) == 0.
                elif variant == "schedule_reset":
                    ref = target["rows"][PAUSE:]
                    assert rows[:2] == ref[:2]
                    assert rows[2]["loss"] == ref[2]["loss"] and rows[2]["lr"] != ref[2]["lr"]
                    assert rows[3]["loss"] != ref[3]["loss"]
                results[variant] = dict(rows_identical=same, after_step8=diffs, rows=rows)
            (p/f"report{rank}.json").write_text(json.dumps(dict(continuous=target["rows"], cases=results)))
    finally:
        dist.destroy_process_group()


@torch.no_grad()
def single(p):
    model = Tiny().eval()
    state = model.state_dict()
    dcp.load({"model": state}, checkpoint_id=p/"step4"/"dcp", no_dist=True)
    model.load_state_dict(state)
    judge = torch.load(p/"judge.pt", weights_only=True)
    assert all(torch.equal(v,judge[k]) for k,v in state.items())
    # 三张独立订单，同时逐条和拼接计算。更换前单，不应影响第二单。
    rows = [DATA[0][0], DATA[1][0], DATA[1][1]]
    def run(rs, causal=False):
        x, _, mask = pack(rs)
        if causal:
            mask = torch.ones_like(mask).tril()
        return model(x, mask)
    diff = (torch.cat([run([row]) for row in rows])-run(rows)).abs().max().item()
    changed = [DATA[0][31], *rows[1:]]
    deltas = [(run(rows, c)[4:]-run(changed, c)[4:]).abs().max().item() for c in (False, True)]
    assert diff < 1e-5 and deltas[0] == 0. and deltas[1] > 0.
    return dict(parameters=sum(t.numel() for t in state.values()), from_two_shards_equal=True,
                packed_vs_separate=diff, masked_change=deltas[0], unmasked_change=deltas[1])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("python3.12 tools/train_book_7_9.py result.json")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as root:
        p = Path(root)
        path = p/"step4"
        path.mkdir()
        for phase in ("run", "resume"):
            spawn(worker, args=(root, phase), nprocs=WORLD, join=True)
        check = single(p)
        ranks = [json.loads((p/f"report{i}.json").read_text()) for i in range(WORLD)]
        sizes = json.loads((path/"manifest.json").read_text())["sizes"]
        (path/"1.pt").unlink()
        assert not verified(path)
    result = dict(python=platform.python_version(), os=platform.system(), machine=platform.machine(),
                  torch=str(torch.__version__), backend="gloo", removed_rank1_rejected=True,
                  world_size=WORLD, sizes=sizes, single=check, ranks=ranks)
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(check, sizes)
