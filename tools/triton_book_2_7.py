"""Check Triton add/softmax with TRITON_INTERPRET=1 or measure on a CUDA device."""
import argparse
import json
import os
from pathlib import Path
import platform
import statistics
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(a, b, out, size, BLOCK: tl.constexpr):
    offsets = tl.program_id(0)*BLOCK + tl.arange(0, BLOCK)
    valid = offsets < size
    left = tl.load(a+offsets, mask=valid, other=0.)
    right = tl.load(b+offsets, mask=valid, other=0.)
    tl.store(out+offsets, left+right, mask=valid)


@triton.jit
def softmax_kernel(x, out, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offsets = row*cols+col
    logits = tl.load(x+offsets, mask=col < cols, other=-float("inf"))
    weights = tl.exp(logits-tl.max(logits, axis=0))
    result = weights/tl.sum(weights, axis=0)
    tl.store(out+offsets, result, mask=col < cols)


def cases(rows, cols, device):
    assert 0 < cols <= 4096 and 0 < rows*cols < 2**31
    x = torch.randn(rows, cols, device=device)
    y = torch.randn_like(x)
    x[0, 0] = 1000.
    if rows > 1:
        x[1].fill_(-1000.)
    if rows > 2:
        x[2].zero_()
    n = x.numel()
    for kind, count in (("add", 3), ("softmax", 2)):
        # Guard cells past the logical last element must stay intact.
        block = triton.next_power_of_2(cols)
        storage = torch.full((n+max(block, 256),), -12345., device=device)
        out = storage[:n].view_as(x)
        ref = torch.empty_like(x)
        if kind == "add":
            def custom():
                add_kernel[(triton.cdiv(n, 256),)](x, y, out, n, BLOCK=256)

            def builtin():
                torch.add(x, y, out=ref)
        else:
            def custom():
                softmax_kernel[(rows,)](x, out, cols, BLOCK=block)

            def builtin():
                torch.softmax(x, dim=1, out=ref)
        custom()
        builtin()
        torch.testing.assert_close(out, ref, rtol=1e-5, atol=1e-6)
        assert storage[n:].eq(-12345.).all().item()
        if kind == "softmax":
            torch.testing.assert_close(out.sum(1), torch.ones(rows, device=device))
        yield (dict(kind=kind, rows=rows, cols=cols, elements=n, logical_bytes=count*n*4,
                    max_absolute_error=float((out-ref).abs().max())),
               {"triton": custom, "torch": builtin})


def measure(functions, nbytes, peak):
    for fn in functions.values():
        for _ in range(10):
            fn()
    torch.cuda.synchronize()
    samples = {k: [] for k in functions}
    for i in range(11):
        for name in list(functions)[::(-1 if i % 2 else 1)]:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            for _ in range(20):
                functions[name]()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end)/20)
    result = {}
    for name, values in samples.items():
        ms = statistics.median(values)
        gbps = nbytes/(ms*1e6)
        result[name] = dict(times_ms=values, median_ms=ms, effective_GB_s=gbps,
                            fraction_of_peak=gbps/peak if peak else None)
    return result


def evaluate(benchmark, peak):
    cpu = os.environ.get("TRITON_INTERPRET") == "1"
    if benchmark and cpu:
        raise ValueError("Never use interpreter timings for GPU estimates")
    if not cpu and not torch.cuda.is_available():
        raise ValueError("Set TRITON_INTERPRET=1 before invoking Python for CPU checks")
    torch.manual_seed(27)
    torch.set_num_threads(1)
    device = "cpu" if cpu else "cuda"
    report = dict(python=platform.python_version(), torch=str(torch.__version__),
                  triton=triton.__version__, interpreter=cpu, peak_GB_s=peak,
                  device="CPU" if cpu else torch.cuda.get_device_name(), checks=[])
    for rows, cols in [(1, 1), (3, 5), (4, 64), (7, 257), (9, 1000)]:
        for record, _ in cases(rows, cols, device):
            report["checks"].append(record)
    if benchmark:
        report["timings"] = []
        for rows, cols in [(8192, 1000), (32768, 1024)]:
            for record, functions in cases(rows, cols, device):
                record.update(measure(functions, record["logical_bytes"], peak))
                report["timings"].append(record)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--peak-gbps", type=float, help="Rated memory bandwidth in decimal GB/s")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.peak_gbps is not None and (not args.benchmark or not 0 < args.peak_gbps < float("inf")):
        p.error("provide a positive, finite GB/s figure with --benchmark")
    data = json.dumps(evaluate(args.benchmark, args.peak_gbps), indent=2)
    if args.out:
        with args.out.open("x") as f:
            f.write(data+"\n")
    print(data)
