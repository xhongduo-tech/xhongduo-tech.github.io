---
title: 启用激活重算后，损失没变，梯度却对不上
summary: 用两段真实 PyTorch 反向传播隔离随机掩码和可变配置，再用有限差分证明一条梯度混用了两次计算的中间值。给重算区间建立独立的验收方法。
points:
  - 验证随机状态能否在反向时恢复
  - 复现元数据相同但数值已变的中间结果
  - 检查重算的副作用与实际节省
src: "[PyTorch 2.8 激活检查点](https://docs.pytorch.org/docs/2.8/checkpoint.html) · [PyTorch 2.8 实现](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/utils/checkpoint.py) · [PyTorch 可复现性说明](https://docs.pytorch.org/docs/2.8/notes/randomness.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [ai-servers/amp-boundary, ai-servers/ddp-unused, ai-servers/async-checkpoint]
tags: [激活重算, 梯度, 随机状态, 显存, PyTorch]
---

## 为多塞一批数据，改变了哪一段计算

显存吃紧时，可以在前向传播后少保存一部分反向所需的中间结果，等到反向时再根据保留的输入重算。这项技术通常叫激活检查点。它和[把训练状态写到存储系统]({{base}}/project/ai-servers/async-checkpoint/)解决的是不同问题。前者把一次迭代中的内存占用换成计算，后者负责故障后的恢复。

假设调通了重算，首轮的前向损失和基线完全相同，训练到第二轮却开始分叉。先不要扩大批量。在相同参数、相同输入和相同随机种子下做一次反向传播，检查更新前的梯度。前向结果仍由第一次计算产生，只有反向才会真正消费重算出来的值。第一轮损失一致，对这部分错误几乎没有检验能力。

## 两次经过同一段随机操作

构造一个随机门控。64 个输入位置各自生成一个 0 或 2 的掩码值，与输入相乘后平方求和。若一个位置第一次被保留，第二次被丢弃，平方节点的反向传播就可能拿到零。更糟的是，这两次的掩码形状、数据类型和所在设备完全一致。

{{fig:recompute-mask|上方第一次前向生成掩码，反向需要再次生成相应中间值。保留随机状态的路径能取回原掩码，另一条路径可能在同一位置作出不同选择。格子是原理示意。}}

下例在 Python 3.12.16、PyTorch 2.8.0 的 CPU 上运行，使用即时执行和 `use_reentrant=False`。每组从同一随机种子重新开始。记录掩码的副本仅用于诊断，这些额外张量会影响内存占用，不能拿这段程序测量可节省多少显存。

```bash
python - <<'PY'
import torch
from torch.utils.checkpoint import checkpoint

def run(mode):
    torch.manual_seed(93)
    x = torch.linspace(.1, 1., 64, requires_grad=True)
    masks = []
    def block(t):
        mask = (torch.rand_like(t) > .5).to(t.dtype)*2
        masks.append(mask.detach().clone())
        return (t*mask).square().sum()
    if mode == "直接":
        loss = block(x)
    else:
        loss = checkpoint(block, x, use_reentrant=False, preserve_rng_state=(mode == "保留"))
    loss.backward()
    expected = 2 * x.detach() * masks[-1].square()
    torch.testing.assert_close(x.grad, expected, atol=0, rtol=0)
    assert (masks[0] != masks[-1]).sum().item() == ((x.grad != 2*x.detach()*masks[0].square()).sum().item())
    return loss.detach(), x.grad, masks

ref, grad, _ = run("直接")
for tag in ("直接", "保留", "丢弃"):
    value, local, masks = run(tag)
    diff = (grad != local).sum().item()
    print(tag, len(masks), bool(value == ref), diff,
          torch.equal(masks[0], masks[-1]))
    assert (diff == 0) == (tag != "丢弃")
PY
```

```output
直接 1 True 0 True
保留 2 True 0 True
丢弃 2 True 36 False
```

每行依次输出运行方式、进入门控的次数、前向结果是否与直接执行相等、梯度不同的位置数和首尾掩码是否相同。本机第三行中 36 个位置的梯度不同。相同的随机种子只保证三次试验从同一个起点开始。若没有在一次迭代内部专门还原状态，第二次进入门控仍会继续消费后面的随机序列。

这个例子还能核对梯度的具体来源。设第一次掩码为 m，第二次为 n。平方节点需要的输入和乘法节点要用的掩码都随张量重算恢复，所以得到的是 2n²x。正确梯度应当是 2m²x。输入全部大于零，掩码只取 0 和 2，这里掩码不同的位置与梯度错误的位置一一对应。程序分别对数值和位置数量做了断言。

PyTorch 2.8 的激活检查点默认保存和恢复随机状态。文档提示，它会处理 CPU 和按输入推断的一种额外设备类型。函数内部临时把张量移到事先没有考虑的设备，不能由此保证完全等价。开启 `torch.compile` 时，文档还说明即使传入不保留随机状态的选项，该执行路径仍会保留。上述第三行不能直接当作编译模式的预期。

## 没有随机性，也可能拿到从未算过的梯度

现在去掉随机操作，换成一个可变配置对象。前向把输入乘以配置中的比例，再平方。第一次执行时比例为 2，输入为 3，损失是 36。前向结束后，模拟调度器把共享配置改成 5。反向再读取它时，形状、类型和设备没有变化，只有数值发生改变。

下面显式使用默认一致性检查。动态版本在进入函数时读取当前配置，固定版本使用事先取得的不可变标量。两次都在前向和反向之间修改外部对象。

```bash
python - <<'PY'
import torch
from torch.utils.checkpoint import checkpoint

def run(frozen):
    cfg = {"scale": 2.}
    first = cfg["scale"]
    x = torch.tensor(3., requires_grad=True)
    def block(t):
        k = first if frozen else cfg["scale"]
        return (t*k).square()
    y = checkpoint(block, x, use_reentrant=False, determinism_check="default")
    cfg["scale"] = 5.
    y.backward()
    return y.item(), x.grad.item()

print("动态读取", run(False))
print("固定配置", run(True))
assert run(True) == (36., 24.)
PY
```

```output
动态读取 (36.0, 60.0)
固定配置 (36.0, 24.0)
```

动态版本输出 (36, 60)，固定版本输出 (36, 24)。如果从头到尾都用 2，导数应为 2 × 2² × 3 = 24。如果从头到尾都用 5，导数应该是 150。60 来自哪里？

{{fig:recompute-mixed|前向记录的乘法仍然使用系数 2。平方节点在反向时读到重算的中间值 15，先得局部导数 30，再乘 2，得到 60。}}

非重入路径保留前向计算图。这个例子里，最开始的乘法使用 Python 标量 2，反向仍然带着这个系数。平方节点需要的输入则从重算中恢复，此时得到的是 5 × 3 = 15。两者拼在一起，梯度正好是 2 × 15 × 2 = 60。

默认检查比较重算张量的形状、类型和设备，无法识别这里的值已经改变。把可变引用换成固定标量就能通过这份例子。若参数本身需要训练，则不能随意复制并切断计算图。需要让区间显式依赖正确的可微输入，同时保证前向到反向之间的版本一致。

## 用独立的数值差分再算一次

对这个光滑标量函数，在输入 3 的左右各挪动十万分之一。两次都用第一次的比例计算，以左右差值除以两点间距，得到原始目标的数值导数。再对照上面推导的混合结果。这个小程序只依赖 Python 标准库，适合作为检查参考路径是否定义正确的第一步。

```python
from itertools import product

def derivative(first, replay, x=3):
    def original(t):
        return (first*t)**2
    numeric = (original(x+1e-5) - original(x-1e-5)) / 2e-5
    mixed = 2 * (replay*x) * first
    return round(numeric, 4), mixed

for a, b in product([2,5], repeat=2):
    print(a, b, derivative(a, b))
```

```output
2 2 (24.0, 24)
2 5 (24.0, 60)
5 2 (150.0, 60)
5 5 (150.0, 150)
```

两种比例碰巧相等时，数值导数与混合公式吻合。比例互换后，两种错误组合都给出 60。若用数值差分检查随机门控，还要固定每次调用的随机状态，否则有限差分同时测到了两套掩码的变化。实际大模型可抽取少数参数和确定的输入做方向导数检查，避免对所有参数逐个扰动。

## 怎样选择安全的重算区间

优先划出输入依赖明确的纯计算段。更新路由统计、推进数据游标、写入缓存或发送外部事件的操作要单独检查。非重入路径可以在恢复所有必需中间值后提前停止，因此函数中不同位置的副作用未必都执行两遍。仅在末尾加一个计数器，可能漏掉已经重算过的前半段。

用三个条件验收第一步。输入固定时前向输出与参考一致。反向完成后逐层梯度在预先设定的容差内。更新完成后参数、优化器状态和下一批使用的随机序列仍可对齐。任一项失败，就缩短重算段，并按次序关掉随机门控、共享可变配置和外部状态写入。

最后才比较收益。在相同批量、精度和并行策略下，分别测稳态的峰值活跃内存、分配器保留内存和完整优化更新耗时。重算可能挤占原来用于通信重叠的时间。这里实测的只是 CPU 上的梯度行为，没有估计 GPU 显存节约量或训练吞吐。
