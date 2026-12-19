"""7.7 本机 CPU / Gloo，各进程的原始结果与计时。
python3.12 tools/train_book_7_7.py local.json
PyTorch 2.16.0。文件协调进程加入，Gloo 仅在本机通信，不下载、上传任何模型。
"""
import json
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.multiprocessing import spawn


def examples(rank, p):
    report = {}
    x = torch.tensor([rank+1],dtype=torch.int64)
    b = x.clone()
    dist.broadcast(b, src=0)
    report["broadcast"] = b.item()
    r = x.clone()
    dist.reduce(r,dst=0)
    report["reduce"] = r.item() if rank == 0 else None
    s = x.clone()
    dist.all_reduce(s)
    report["all_reduce"] = s.item()
    g = [torch.empty_like(x) for _ in range(p)]
    dist.all_gather(g,x)
    report["all_gather"] = [v.item() for v in g]
    block = 10*rank+torch.arange(1,p+1)
    y = torch.empty_like(x)
    dist.reduce_scatter_single(y, block)
    report["reduce_scatter"] = y.item()
    z = torch.empty_like(block)
    dist.all_to_all_single(z,block)
    report["all_to_all"] = z.tolist()
    assert report["broadcast"] == 1
    assert report["all_reduce"] == sum(range(1,p+1))
    assert report["reduce"] in (None,report["all_reduce"])
    assert report["all_gather"] == list(range(1,p+1))
    assert report["all_to_all"] == [10*i+rank+1 for i in range(p)]
    assert report["reduce_scatter"] == sum(report["all_to_all"])
    return report


def timed(rank, p, size, chunks, reps):
    x = torch.empty(size//4, dtype=torch.float32)
    parts = x.chunk(chunks)
    # 每轮重置，轮内同一向量就地反复求和。此处的倍数可由 FP32 精确表示。
    expected = p*(p+1)//2*p**(reps-1)
    samples = []
    for sample in range(-3,11):
        x.fill_(rank+1)
        dist.barrier()
        start = time.perf_counter_ns()
        for _ in range(reps):
            for part in parts:
                dist.all_reduce(part)
        elapsed = (time.perf_counter_ns()-start)/reps/1000
        if sample>=0:
            samples.append(round(elapsed,4))
        assert torch.all(x==expected)
    return samples


def worker(rank, p, td, cases):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(Path(td)/"group").as_uri(),rank=rank,world_size=p)
    try:
        values = examples(rank,p)
        times = [timed(rank,p,*case) for case in cases]
        (Path(td)/f"{rank}.json").write_text(json.dumps(dict(example=values, samples_us=times)))
    finally:
        dist.destroy_process_group()


def group(p):
    cases = [(4,1,20), (4096,1,20), (262144,1,10), (4194304,1,4), (4194304,16,4)]
    with tempfile.TemporaryDirectory() as td:
        spawn(worker,(p,td,cases),nprocs=p,join=True)
        ranks = [json.loads((Path(td)/f"{i}.json").read_text()) for i in range(p)]
    results = []
    for j,(size,chunks,reps) in enumerate(cases):
        times = [max(row) for row in zip(*(r["samples_us"][j] for r in ranks),strict=True)]
        median = statistics.median(times)
        stat = dict(bytes=size,chunks=chunks,reps=reps,slowest_us=times,median_us=median,
                    algorithm_GBs=round(size/median/1000,6))
        print(p,size,chunks,median,stat["algorithm_GBs"],flush=True)
        results.append(stat)
    return dict(size=p, ranks=ranks, results=results)


if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("python3.12 tools/train_book_7_7.py result.json")
    result = dict(python=platform.python_version(), torch=str(torch.__version__), os=platform.system(),
                  machine=platform.machine(), backend="gloo", dtype="float32", groups=[group(2),group(4)])
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
