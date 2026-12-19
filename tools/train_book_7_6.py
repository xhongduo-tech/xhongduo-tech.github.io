"""7.6 三个本地 Gloo 进程，前向计算一次因果环形注意力。
只在构造输入和核对完整参考时使用整张数据，各轮只传键、值块。无梯度、无丢弃。
Python 3.12，PyTorch 2.16.0，macOS 或 Linux。
"""
import json
import math
import platform
import sys
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from torch.multiprocessing import spawn

P = 3


def layout(n, name):
    ix = torch.arange(n)
    if name == "contiguous":
        return ix.chunk(P)
    pieces = ix.chunk(2*P)
    return [torch.cat((pieces[i], pieces[2*P-1-i])) for i in range(P)]


def ring(rank, q, kv, positions):
    n, d = q.shape
    m = q.new_full((n,), -torch.inf)
    z = q.new_zeros(n)
    numer = q.new_zeros((n,d))
    owners, valid, masked = [], 0, 0
    for turn in range(P):
        owner = (rank-turn) % P
        owners.append(owner)
        allowed = positions[rank][:,None] >= positions[owner][None,:]
        valid += int(allowed.sum())
        masked += int((~allowed.any(dim=1)).sum())
        scores = (q@kv[0].T / math.sqrt(d)).masked_fill(~allowed, -torch.inf)
        nxt = torch.maximum(m, scores.max(dim=1).values)
        # 即便某行到目前为止全被遮住，也不能算 -inf - (-inf)。
        safe = torch.where(nxt.isfinite(), nxt, torch.zeros_like(nxt))
        adjust = torch.exp(m-safe)
        probs = torch.exp(scores-safe[:,None])
        z = z*adjust + probs.sum(dim=1)
        numer = numer*adjust[:,None] + probs@kv[1]
        m = nxt
        if turn+1 < P:
            received = torch.empty_like(kv)
            jobs = [dist.P2POp(dist.isend,kv,(rank+1)%P),
                    dist.P2POp(dist.irecv,received,(rank-1)%P)]
            for job in dist.batch_isend_irecv(jobs):
                job.wait()
            kv = received
    assert (z > 0).all()
    return numer/z[:,None], owners, valid, masked


def run(rank, name, q, k, v, partition):
    positions = layout(len(q), partition)
    rows = positions[rank]
    kv = torch.stack((k[rows],v[rows]))
    y, owners, valid, masked = ring(rank, q[rows], kv, positions)
    scores = (q@k.T)/math.sqrt(q.shape[1])
    mask = torch.ones_like(scores,dtype=torch.bool).triu(1)
    reference = scores.masked_fill(mask,-torch.inf).softmax(dim=1)@v
    err = (reference[rows]-y).abs().max().item()
    assert err < 1e-12
    return dict(case=name, partition=partition, positions=(rows+1).tolist(), visits=owners,
                valid_pairs=valid, fully_masked_block_rows=masked,
                sent_bytes=(P-1)*kv.numel()*kv.element_size(), max_abs_err=err, output=y.tolist())


def worker(rank, td):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    dist.init_process_group("gloo", init_method=(Path(td)/"group").as_uri(), rank=rank, world_size=P)
    try:
        q = torch.ones(6,1)
        k = torch.arange(6).reshape(-1,1)*math.log(2)
        v = torch.arange(1,7,dtype=q.dtype).reshape(-1,1)
        results = [run(rank, "six",q,k,v,"contiguous")]
        gen = torch.Generator().manual_seed(0)
        q,k,v = torch.randn(3,12,4,generator=gen).unbind(0)
        for style in ("contiguous","zigzag"):
            results.append(run(rank,"twelve",q,k,v,style))
        (Path(td)/f"{rank}.json").write_text(json.dumps(results))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if len(sys.argv)!=2:
        raise SystemExit("python3.12 tools/train_book_7_6.py result.json")
    with tempfile.TemporaryDirectory() as td:
        spawn(worker,(td,),nprocs=P,join=True)
        ranks = [json.loads((Path(td)/f"{r}.json").read_text()) for r in range(P)]
    result = dict(python=platform.python_version(), os=platform.system(), machine=platform.machine(),
                  torch=str(torch.__version__), world_size=P, backend="gloo", device="cpu", ranks=ranks)
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    for case in zip(*ranks, strict=True):
        print(case[0]["case"], case[0]["partition"], [x["valid_pairs"] for x in case],
              "最大误差",max(x["max_abs_err"] for x in case),"每人发送",case[0]["sent_bytes"])
    print("第四格",ranks[1][0]["output"][1])
