---
title: 这一轮没有用到的分支，权重为什么仍然在变
summary: 两个训练进程分别走不同分支，下一轮又同时绕过同一个参数。实测空梯度与零张量怎样改变 SGD 动量、权重衰减和实际更新。
points:
  - 区分本地未用和全局未用
  - 逐步核对反向与优化器的状态
  - 用动量和衰减的四组对照缩小范围
src: "[PyTorch 2.8 DDP 未使用参数](https://docs.pytorch.org/docs/2.8/generated/torch.nn.parallel.DistributedDataParallel.html) · [Optimizer.zero_grad 的两种行为](https://docs.pytorch.org/docs/2.8/generated/torch.optim.Optimizer.zero_grad.html) · [SGD 公式与动量初值](https://docs.pytorch.org/docs/2.8/generated/torch.optim.SGD.html) · [SGD 2.8 实现](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/optim/sgd.py)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [ai-servers/ddp-denominator, ai-servers/uneven-join, ai-servers/expert-exchange]
tags: [分布式训练, 条件分支, 未使用参数, 梯度, 动量]
---

## 一条没有参与前向的支路

一个共享主干后接两条任务分支。训练时，某个批次里只有一种任务，另一条分支根本没有被调用。工程师在路由统计里确认了零命中，却发现那一支的权重仍然发生变化。是路由统计漏记了输入，还是优化器做了额外更新？

先问两个问题。零命中发生在一个进程还是整个数据并行组？反向传播之后，这个参数的 `grad` 字段里是空值，还是一块所有数值恰好都为零的张量？两个问题只要有一个含糊，就可能把完全不同的训练行为归为同一种异常。

## 第一轮，本地没有调用也会收到梯度

搭建一个只有两个标量参数 a 与 b 的模型，初值都为 1。每次前向只选择一条分支。第一轮，进程 0 返回 a 乘 1，进程 1 返回 b 乘 4，直接对返回的标量做反向传播。

PyTorch 的数据并行 DDP 在启用 `find_unused_parameters=True` 时，会从前向返回的张量沿计算图识别本次不产生梯度的参数，准备归约。对 b 而言，进程 0 没有局部贡献，进程 1 的贡献是 4。经过两个进程的默认平均，两边在同步后都看到 2。仅凭本地分支没有调用，不能要求本地参数保持不变。

{{fig:unused-local|第一轮只有进程 1 处理分支 b，归约后两个副本都得到梯度 2。第二轮所有进程都走分支 a，b 的当前数据梯度没有新的来源。}}

第二轮开始前先清除上一步留下的梯度。两边都改走 a，没有任何一个进程重新计算 b。这个时候，清除梯度的方法决定了后续优化器究竟接收到什么。

## 同一笔旧动量，空值和零各会怎样

这次用 PyTorch 的 SGD，学习率为 0.1，动量系数为 0.5，权重衰减为 0.2，不使用 Nesterov 和阻尼。第一轮 b 的数据梯度是 2，加入权重衰减后为 2 + 0.2 × 1 = 2.2。按此优化器的约定，第一次动量缓冲区直接用 2.2 初始化。更新后的 b 为 0.78。

第二轮若梯度字段为空，SGD 在构造待更新参数列表时跳过 b。权重和动量缓冲区都保留原值。若梯度是一块零张量，这个参数仍然进入更新过程。当前数据梯度为零，衰减项为 0.2 × 0.78 = 0.156，旧动量贡献 0.5 × 2.2 = 1.1。两项合计 1.256，把权重继续推到 0.6544。

{{fig:unused-step|在完全一样的第一轮之后，唯一改变的是第二轮开始时清除梯度的方式。右侧列出了处理完第二轮后的参数值和动量状态。}}

先用标准库把两个因素逐个关掉。每行给出动量系数、权重衰减、第二轮梯度为空时的权重、第二轮梯度为零时的权重。采用精确分数，额外验证两种权重的差是否等于旧动量和衰减项乘学习率。

```python
from fractions import Fraction as F

def step(weight, buffer, gradient, momentum, decay):
    if gradient is None:
        return weight, buffer
    update = gradient + weight*decay + buffer*momentum
    return weight - update/10, update

for mu, wd in [(F(0), F(0)), (F(1,2), F(0)), (F(0), F(1,5)), (F(1,2), F(1,5))]:
    w, v = step(F(1), F(0), F(2), mu, wd)
    held, _ = step(w, v, None, mu, wd)
    used, _ = step(w, v, F(0), mu, wd)
    print(mu, wd, float(held), float(used))
    assert held-used == (w*wd+v*mu)/10
```

```output
0 0 0.8 0.8
1/2 0 0.8 0.7
0 1/5 0.78 0.7644
1/2 1/5 0.78 0.6544
```

第一行把两个因素都关了，即使清理方法已经改变，权重也没有可见差异。所以只有一轮的单元测试、无状态的优化器，或只检查数据梯度为零的测试，都可能漏掉分支冻结行为发生的改变。

## 用两个真实进程重放

下面的 Bash 程序使用 Python 3.12.16、PyTorch 2.8.0、CPU 张量和 Gloo，在本机启动两个进程通信。需要本机允许进程间通信。第一轮特意让 b 在全局有梯度，确保清零路径存在一块可以复用的梯度存储。第二轮只改变 `zero_grad(set_to_none=...)` 的参数。

每条输出依次列出清理开关和两轮结果。每轮的三个字段为同步后的 b 梯度、完成更新后的权重和动量缓冲区。只有两个进程记录的全部字段相同才会输出。

```bash
(
set -eu
work=$(mktemp -d)
cd "$work"
if [ "$(uname)" = Darwin ]; then export GLOO_SOCKET_IFNAME=lo0; fi
cat > unused.py <<'PY'
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.multiprocessing import spawn
from torch.nn.parallel import DistributedDataParallel as DDP

class Branch(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.a = torch.nn.Parameter(torch.ones(()))
        self.b = torch.nn.Parameter(torch.ones(()))

    def forward(self, use_b):
        return self.b*4 if use_b else self.a*1

def trial(rank, clear):
    net = DDP(Branch(), find_unused_parameters=True)
    opt = torch.optim.SGD(net.parameters(), lr=.1, momentum=.5, weight_decay=.2)
    b = net.module.b
    timeline = []
    for branch in [rank == 1, False]:
        opt.zero_grad(set_to_none=clear)
        net(branch).backward()
        grad = b.grad.item() if b.grad is not None else None
        opt.step()
        buf = opt.state[b]["momentum_buffer"].item()
        timeline.append((grad, round(b.item(), 4), round(buf, 4)))
    return timeline

def worker(rank, uri):
    dist.init_process_group("gloo", init_method=uri, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    for clear in [True, False]:
        pair = [None, None]
        dist.all_gather_object(pair, trial(rank, clear))
        assert pair[0] == pair[1]
        if rank == 0:
            print(clear, pair[0])
    dist.destroy_process_group()

if __name__ == "__main__":
    spawn(worker, args=(Path("store").resolve().as_uri(),), nprocs=2)
PY
python unused.py
)
```

```output
True [(2.0, 0.78, 2.2), (None, 0.78, 2.2)]
False [(2.0, 0.78, 2.2), (0.0, 0.6544, 1.256)]
```

两组实测都从 (2.0, 0.78, 2.2) 开始。第二轮清空引用，看到 `None`，参数保持不变。第二轮原地清零，看到 0，参数正好变成 0.6544。两进程权重始终一致。此处变化发生在参数被送进优化器的阶段，不能用网络不稳定解释。

还有一个值得保留的反例。把两轮都改成只使用 a，b 从未拥有梯度缓冲区。`set_to_none=False` 只会清理已经存在的梯度，未必给每个从未使用的参数新建一块零张量。此时示例中直接索引 b 的动量缓冲区也不再成立，应先检查它是否存在。测试条件分支时必须至少覆盖「先参与、再闲置」和「始终闲置」两种历史。

## 如何在真实训练中定位一条分支

先固定两个很小、已知路由方向的批次。每步至少留下五种信息。

| 位置 | 需要的记录 | 能区分的问题 |
| --- | --- | --- |
| 本地前向 | 每个分支真实执行次数 | 路由是否按预期选择 |
| 全局汇总 | 该分支在所有进程上的总参与数 | 其他进程是否仍在训练它 |
| 反向完成 | 梯度字段是否为空，非空时记录范数 | 没收到梯度与收到零值 |
| 优化器前后 | 参数差和动量等状态差 | 当前数据、历史状态与衰减的影响 |
| 下一次激活 | 梯度和首次更新幅度 | 闲置期间遗留的状态是否影响恢复 |

若全局未参与的分支仍有非零梯度，检查是否与其他路径共享参数、是否存在额外正则项，或是否跨多个微批累积了此前的贡献。若梯度字段为空而权重仍变，查看更新是否来自另一套优化器、模型同步或后续覆盖。

这里依赖参数在两次迭代中改变参与集合。不要把它直接改成声称图结构固定的 `static_graph=True`。保留 DDP 的分支检查也有计算代价，应先验证行为，再决定是否能通过重组批次简化。若模型只让某台设备持有某个专家，归约组与本例不同，还要沿[专家交换路径]({{base}}/project/ai-servers/expert-exchange/)检查真实到达该专家的任务量。

## 把「闲置」写成明确的更新契约

业务若希望闲置分支连优化器状态也完全冻结，验收就要同时比较参数和状态。若希望它在未命中期间仍接受统一衰减，则要确认实际优化器是否会跳过空梯度。不同优化器的动量、步数与衰减定义各有差异，本例的 0.6544 仅适用于这里的 SGD 设定。接入分片优化器或自定义通信逻辑后，重新跑同一对分支顺序，逐项复算对应状态。
