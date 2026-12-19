"""7.8 可选 GPU 实验。Linux + NVIDIA CUDA + 匹配的 PyTorch 与 Triton。
python3 tools/triton_book_7_8.py trace.json
仅前向、单卡、输入连续。计时包括两个输出的分配，峰值用 PyTorch 活跃分配量。
"""
import statistics
import sys

import torch
import triton
import triton.language as tl

from train_book_7_8 import residual


@triton.jit
def _norm(X, R, W, Y, Z, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    inside = j < WIDTH
    i = row * WIDTH + j
    a = tl.load(X+i, mask=inside, other=0.).to(tl.float32)
    b = tl.load(R+i, mask=inside, other=0.).to(tl.float32)
    w = tl.load(W+j, mask=inside, other=0.).to(tl.float32)
    z = a+b
    inv = tl.rsqrt(tl.sum(z*z, axis=0)/WIDTH + 1.e-6)
    tl.store(Y+i, z*inv*w, mask=inside)
    tl.store(Z+i, z, mask=inside)


def fused(x, r, w):
    assert x.ndim == 2 and r.shape == x.shape
    rows, width = x.shape
    assert rows > 0 and 1 <= width <= 8192 and w.shape == (width,)
    assert rows*width < 2**31
    assert x.dtype in (torch.float32, torch.float16, torch.bfloat16)
    for t in (x, r, w):
        assert t.device == x.device and t.is_cuda and t.is_contiguous()
        assert t.dtype == x.dtype and not t.requires_grad
    with torch.cuda.device(x.device):
        y, z = torch.empty_like(x), torch.empty_like(x)
        _norm[(rows,)](x, r, w, y, z, width, triton.next_power_of_2(width), num_warps=4)
    return y, z


def inputs(rows, width, dtype):
    x = torch.randn(rows, width, device="cuda", dtype=dtype)
    r = torch.randn_like(x)
    r[0].copy_(-x[0])
    w = torch.randn(width, device="cuda", dtype=dtype)
    return x, r, w


def correctness():
    cases = [(torch.float32, 1.e-5), (torch.float16, 1.e-3)]
    if torch.cuda.is_bf16_supported():
        cases.append((torch.bfloat16, 8.e-3))
    for dtype, tol in cases:
        for width in (1, 3, 509, 4096, 8192):
            args = inputs(16, width, dtype)
            (y, z), (a, b) = fused(*args), residual(*args)
            torch.testing.assert_close(z, b, rtol=0, atol=0)
            torch.testing.assert_close(y, a, rtol=tol, atol=tol)
            assert torch.count_nonzero(y[0]).item() == 0
            print(dtype, width, "max abs error", (y-a).abs().max().item())


def measure(fn, args, repeats=100):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start.record()
    for _ in range(repeats):
        fn(*args)
    end.record()
    end.synchronize()
    return start.elapsed_time(end)*1000/repeats, torch.cuda.max_memory_allocated()-baseline


@torch.no_grad()
def main(trace):
    print(torch.__version__, torch.version.cuda, triton.__version__, torch.cuda.get_device_name())
    torch.manual_seed(708)
    correctness()
    args = inputs(2048, 4096, torch.float16)
    functions = [residual, fused]
    for f in functions:
        for _ in range(20):
            f(*args)
    samples = {f: [] for f in functions}
    for _ in range(10):
        for f in functions:
            samples[f].append(measure(f, args))
        functions.reverse()
    for f, rows in samples.items():
        times, peaks = zip(*rows)
        print(f.__name__, "median us", statistics.median(times), "max active extra bytes", max(peaks), rows)
    from torch.profiler import profile, ProfilerActivity, record_function
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                 profile_memory=True, record_shapes=True) as prof:
        for f in functions:
            with record_function(f.__name__):
                f(*args)
        torch.cuda.synchronize()
    prof.export_chrome_trace(trace)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("python3 tools/triton_book_7_8.py trace.json")
    main(sys.argv[1])
