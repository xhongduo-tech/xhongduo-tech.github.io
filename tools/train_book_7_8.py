"""7.8 逐项核对算子的值。CPU 单线程，无外部数据。
python3.12 tools/train_book_7_8.py result.json
"""
import json
import platform
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


def residual(x, r, w):
    z = x.float() + r.float()
    y = z * torch.rsqrt((z*z).mean(-1, keepdim=True) + 1.e-6) * w.float()
    return y.to(x.dtype), z.to(x.dtype)


def check(a, b, tol=1.e-5):
    torch.testing.assert_close(a.double(), b.double(), rtol=tol, atol=tol)
    return (a.double() - b.double()).abs().max().item()


def norm_test():
    rows = []
    for width in (3, 509, 4096):
        for t, tol in [(torch.float32, 1.e-5), (torch.float16, 1.e-3), (torch.bfloat16, 8.e-3)]:
            x = torch.randn(16, width).to(t)
            r = torch.randn_like(x)
            r[0] = -x[0]
            w = torch.randn(width).to(t)
            y, z = residual(x, r, w)
            zd = x.double()+r.double()
            yd = F.rms_norm(zd, (width,), w.double(), eps=1.e-6)
            rows.append(dict(width=width, dtype=str(t), cancel=check(y[0], yd[0]),
                             output=check(y, yd, tol), residual=check(z, zd, tol)))
    return rows


def attention(size=37, width=16, block=8):
    q, k, v = torch.randn(3, size, width)
    m = torch.full((size, 1), -torch.inf)
    l = torch.zeros_like(m)
    u = torch.zeros_like(q)
    for start in range(0, size, block):
        end = min(size, start+block)
        scores = q @ k[start:end].T / width**.5
        scores.masked_fill_(torch.arange(start, end) > torch.arange(size)[:, None], -torch.inf)
        new = torch.maximum(m, scores.amax(-1, keepdim=True))
        a = torch.exp(m-new)
        p = torch.exp(scores-new)
        u = u*a + p @ v[start:end]
        l = l*a + p.sum(-1, keepdim=True)
        m = new
    scores = q.double() @ k.double().T / width**.5
    scores.masked_fill_(torch.ones_like(scores, dtype=torch.bool).triu(1), -torch.inf)
    ref = torch.softmax(scores, -1) @ v.double()
    return check(u/l, ref)


def cross_entropy(n=17, h=32, vocab=103, block=16):
    x, w = torch.randn(n, h), torch.randn(vocab, h)
    labels = torch.randint(vocab, (n,))
    lse = torch.full((n,), -torch.inf)
    for shard in w.split(block):
        lse = torch.logaddexp(lse, torch.logsumexp(x @ shard.T, -1))
    loss = lse - (x*w[labels]).sum(-1)
    ref = F.cross_entropy(x.double() @ w.double().T, labels, reduction="none")
    return check(loss, ref)


def cross_entropy_backward():
    """重算七个词表分块，将输入与投影的梯度分别和双精度自动微分对照。"""
    g = torch.Generator().manual_seed(70803)
    x, w = torch.randn(17, 32, generator=g), torch.randn(103, 32, generator=g)
    labels = torch.arange(17) * 6
    labels[:3] = torch.tensor([15, 16, 102])
    labels[-1] = 102
    weights = torch.arange(1., 18.) / sum(range(1, 18))
    lse = torch.full((17,), -torch.inf)
    for table in w.split(16):
        lse = torch.logaddexp(lse, torch.logsumexp(x @ table.T, dim=1))
    dx = torch.zeros_like(x)
    dw = torch.empty_like(w)
    wrong = torch.zeros_like(x)
    for i, table in enumerate(w.split(16)):
        logits = x @ table.T
        start = 16*i
        ids = start + torch.arange(len(table))
        truth = labels[:, None] == ids
        for dest, z in [(dx, lse), (wrong, torch.logsumexp(logits, dim=1))]:
            dlogit = (torch.exp(logits - z[:, None]) - truth.float()) * weights[:, None]
            dest += dlogit @ table
            if dest is dx:
                dw[start:start+len(table)] = dlogit.T @ x

    xd = x.double().requires_grad_()
    wd = w.double().requires_grad_()
    loss = F.cross_entropy(xd @ wd.T, labels, reduction="none")
    (loss * weights.double()).sum().backward()
    bad = (wrong.double() - xd.grad).abs().max().item()
    assert bad > .01
    return dict(seed=70803, input=check(dx, xd.grad), weight=check(dw, wd.grad),
                local_denominator=bad)


def grouped():
    sizes = [2, 0, 3]
    x, w = torch.randn(5, 8), torch.randn(3, 8, 4)
    pieces = [a @ b for a, b in zip(x.split(sizes), w, strict=True)]
    padded = torch.stack([F.pad(a, (0, 0, 0, max(sizes)-len(a))) for a in x.split(sizes)])
    answer = torch.bmm(padded.double(), w.double())
    return check(torch.cat(pieces), torch.cat([a[:n] for a, n in zip(answer, sizes, strict=True)]))


def branch_probe():
    def branch(x):
        if x.sum() > 0:
            return x*2
        return x-1

    def select(x):
        return torch.where(x.sum() > 0, x*2, x-1)

    fail = None
    try:
        torch.compile(branch, backend="eager", fullgraph=True)(torch.ones(1))
    except torch._dynamo.exc.Unsupported as error:
        fail = type(error).__name__
    traced = torch.compile(select, backend="eager", fullgraph=True)
    tests = [torch.tensor([1.]), torch.tensor([-2.]), torch.tensor([0.])]
    for x in tests:
        torch.testing.assert_close(traced(x), branch(x))
    return dict(backend="eager", branch_error=fail, selected=[traced(x).item() for x in tests])


def compiled():
    x, r, w = torch.randn(32, 509), torch.randn(32, 509), torch.randn(509)
    fn = torch.compile(residual, fullgraph=True, backend="inductor")
    y, z = fn(x, r, w)
    a, b = residual(x, r, w)
    return dict(backend="inductor", y=check(y, a), z=check(z, b))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("python3.12 tools/train_book_7_8.py result.json")
    torch.set_num_threads(1)
    torch.manual_seed(708)
    result = dict(torch=str(torch.__version__), python=platform.python_version(), os=platform.system(),
                  machine=platform.machine(), threads=torch.get_num_threads(), seed=708, device="cpu",
                  norm=norm_test(), attention=attention(), cross_entropy=cross_entropy(),
                  grouped=grouped(), compiled=compiled(), branch=branch_probe(),
                  backward=cross_entropy_backward())
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
