---
title: DDP 的最后一批只剩一张卡，下一轮还会走在一起吗
summary: 让两名工作者分别读完两批与一批。DDP 的 join 让所有人正常退出，权重也完全相同。再喂一批零输入，找出把模型推向不同方向的旧状态。
points:
  - 比较两种尾批分母
  - 验证模型广播与动量差异
  - 设计下一轮的恢复检查
src: "[PyTorch 2.8 的 DDP.join](https://docs.pytorch.org/docs/2.8/generated/torch.nn.parallel.DistributedDataParallel.html) · [DDP 的 Join 钩子与最终同步](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/parallel/distributed.py) · [SGD 的动量约定](https://docs.pytorch.org/docs/2.8/generated/torch.optim.SGD.html)"
verified: 2026-12-28
updated: 2026-12-28
math: true
ran: Python 3.12.16
see_also: [ai-servers/worker-shards, ai-servers/sampler-recovery, ai-servers/amp-boundary, ai-servers/collective-order]
tags: [不等长输入, 分布式训练, DDP, SGD, 动量]
---

## 数据先读完的人去了哪里

把一份顺序读取的数据分给两个训练进程。第一份有两批，第二份只有一批。进程 1 读完后直接退出，进程 0 在最后一次反向时还要和它做梯度归约。假如只把进程组超时从一分钟延长到十分钟，能等来那份已经不存在的梯度吗？

PyTorch 的分布式数据并行 DDP 提供 `join()` 上下文。提前读完的进程会配合执行与 DDP 内部通信匹配的操作，直到其余进程也读完。离开上下文前，DDP 再把最后完成者的模型同步给其他进程。这样能让不等长的训练循环收尾。还要回答两个独立的问题。

- 尾批只剩下一名工作者时，它的一个样本相对前面的样本应该占多少权重？
- 已经停止运行训练循环的进程，是否也执行了最后一次优化器更新？

{{fig:join-tail|第二次更新只有进程 0 执行优化器。进程 1 仍配合 DDP 通信，离开上下文时收到模型。下一轮开始前，两个优化器的历史长度已经不同。}}

## 两种分母都能解释，目标却不同

每批只有一个样本，假设每个样本产生单位梯度，先不考虑动量。第一个进程最后独自处理一个样本。若仍除以初始进程数 2，该样本的系数与第一轮各个样本相同，都是 0.5。若除以实际在场数 1，这一步的总权重与第一步相同，单个尾样本却有两倍权重。

在 `divide_by_initial_world_size=True` 的默认配置中，DDP 采用前一种分母。设为 `False` 会根据尚有输入的进程数调整。下面用四份不同长度的数据手算两种规则。列表中每一项代表该进程所有样本对各步梯度的系数之和。这里累加的只是系数，没有把训练轨迹简化为线性模型的承诺。

```python
def simulate(lengths, active_denominator):
    totals = [0.] * len(lengths)
    for t in range(max(lengths)):
        active = [i for i, n in enumerate(lengths) if n > t]
        divisor = len(active) if active_denominator else len(lengths)
        for i in active:
            totals[i] += 1 / divisor
    return totals

lengths = [4, 4, 2, 1]
for rule in (False, True):
    weights = simulate(lengths, rule)
    print("在场" if rule else "初始", [round(w, 3) for w in weights], "合计", sum(weights))
assert sum(simulate(lengths, False)) == sum(lengths) / len(lengths)
assert sum(simulate(lengths, True)) == max(lengths)
```

```output
初始 [1.0, 1.0, 0.5, 0.25] 合计 2.75
在场 [1.583, 1.583, 0.583, 0.25] 合计 4.0
```

最后两个步骤只剩前两名工作者。按在场人数除时，每个尾样本的系数从四分之一变成二分之一。前两名工作者的累计权重都从 1 升到约 1.583。若长文档恰好总被分给它们，数据切分规则就间接改变了训练目标。

这个例子每批等大，所有样本权重相同。批内有效词元数不等时，进程分母本身还不够。也不要在 `join` 区域里随意多放一次求全局词元数的 `all_reduce`。提前结束的进程没有执行你的业务代码，默认 DDP 钩子并不知道多出来的操作。

## 一次零梯度更新把差异暴露出来

采用初值为零的单参数模型，损失直接取线性层输出之和。学习率为 1，SGD 动量为 0.5，没有权重衰减。进程 0 的输入依次为 2 和 4，进程 1 只有 4。第一步平均梯度为 3。按 PyTorch 的 SGD 约定，第一步动量缓冲区直接取 3，权重变成 −3。

第二步按初始人数除，梯度为 2。进程 0 的动量变成 $0.5 \times 3 + 2 = 3.5$，权重变成 −6.5。进程 1 没有运行这次 `opt.step()`。最终同步后它的权重也变成 −6.5，自己的动量仍是 3。

{{fig:join-probe|同一个模型参数配上两个不同的旧动量。给两边完全相同的零梯度，下一次更新差出 0.25。将动量对齐后，差值消失。}}

下面的完整实验需要装有 PyTorch 2.8.0 且支持 Gloo 的 Python。本机用 Python 3.12.16 执行，两个进程都在 CPU 上。每组对照重新初始化一个模型。第三组专门让进程 0 把动量发送给另一个进程，只为隔离这个变量。

```bash
(
set -eu
work=$(mktemp -d)
cd "$work"
if [ "$(uname)" = Darwin ]; then export GLOO_SOCKET_IFNAME=lo0; fi
cat > join.py <<'PY'
from pathlib import Path
from datetime import timedelta
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.multiprocessing import spawn

def run(rank, initial, repair):
    model = DDP(torch.nn.Linear(1, 1, bias=False))
    weight = model.module.weight
    with torch.no_grad():
        weight.zero_()
    opt = torch.optim.SGD(model.parameters(), lr=1., momentum=0.5)

    def step(value):
        opt.zero_grad(set_to_none=True)
        model(torch.tensor([[float(value)]])).sum().backward()
        opt.step()

    with model.join(divide_by_initial_world_size=initial):
        for x in ([2, 4] if rank == 0 else [4]):
            step(x)

    v = opt.state[weight]["momentum_buffer"]
    before = weight.item(), v.item()
    if repair:
        dist.broadcast(v, src=0)
    step(0)
    return before, weight.item()

def worker(rank, uri):
    dist.init_process_group("gloo", rank=rank, world_size=2,
                            init_method=uri, timeout=timedelta(seconds=30))
    for initial, repair in [(True, False), (False, False), (True, True)]:
        data = [None, None]
        dist.all_gather_object(data, run(rank, initial, repair))
        assert data[0][0][0] == data[1][0][0]
        assert (data[0][1] == data[1][1]) == repair
        if rank == 0:
            print(initial, repair, data)
    dist.destroy_process_group()

if __name__ == "__main__":
    spawn(worker, args=(Path("store").resolve().as_uri(),), nprocs=2)
PY
python join.py
)
```

```output
True False [((-6.5, 3.5), -8.25), ((-6.5, 3.0), -8.0)]
False False [((-8.5, 5.5), -11.25), ((-8.5, 3.0), -10.0)]
True True [((-6.5, 3.5), -8.25), ((-6.5, 3.0), -8.25)]
```

输出前两列分别是是否按初始进程数除、是否在离开 `join` 后同步动量。后面依进程编号列出「探针前的权重与动量、探针后的权重」。第三行仍打印修复前的动量，便于确认它和第一行来自相同的起点。

## 为什么拿零输入做探针

探针复用相同的训练步骤，给模型输入 0，反向得到一个值为零的梯度张量。第一次对照在探针前的动量为 3.5 与 3。新梯度虽然都为 0，旧动量各自衰减一半，仍然会推动权重变化。−6.5 再减去 1.75 与 1.5，得到 −8.25 和 −8。两边的通信与输入都正常。

如果把探针改为只执行 `zero_grad(set_to_none=True)` 随后直接调用优化器，没有反向生成零梯度张量，参数梯度可能是 `None`，这个 SGD 会跳过它。两边仍然相等，探针失效。所以测试里要明确区分「产生了一份为零的梯度」和「本步没有梯度」。

第二行换成按在场进程数除。进程 0 最后一批梯度变为 4，动量变为 5.5。进程 1 仍停留在 3。再走一步之后，差值扩大到 1.25。仅改分母无法补齐缺失的优化器状态。最后一行恢复统一动量，两边重新得到 −8.25，为因果判断补上一个对照。

## 训练服务应在哪里收口

**先把输入耗尽和节点失联分开。** 这里两个进程都活着，能够参与通信。一个节点真正掉线时，`join` 没有远端可以配合，应按[进程失败与恢复]({{base}}/project/ai-servers/elastic-restart/)处理。

若训练循环中含有额外的集合操作，例如模型前向包含 `SyncBatchNorm`，PyTorch 文档要求打开 `throw_on_early_termination=True`。有人耗尽时让所有参与者报告异常，由外层共同结束这一段。不能指望默认钩子补齐任意自定义通信。对于可提前确定长度的数据，先验证每个进程实际会生成的批次数，往往比在训练尾部加更多同步更容易排障。

本例有意让进程 0 拿到更长的输入。反过来分配，照抄 `src=0` 就会把旧动量发给执行了最后更新的人。两端虽然再次相同，轨迹却都错了。若下一轮还要训练，应明确哪个进程或哪套分片持有最后一次有效更新，按同一个逻辑步核对并恢复优化器、调度器、混合精度缩放器和数据位置。分片优化器要用其支持的状态收集与还原路径，不能广播一份局部分片充当全量状态。

最终验收保留一条不中断的参考轨迹，分别比对退出时的权重、优化器历史、下一次更新后的参数。把长短两份输入交换进程再跑一轮。若问题从「一启动就挂」变成「每个 epoch 结束后慢慢跑偏」，先建立这三个检查点，再决定是否调查底层通信。
