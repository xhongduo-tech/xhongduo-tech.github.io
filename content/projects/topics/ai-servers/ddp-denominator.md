---
title: 两卡梯度完全相同，为什么偏离整批训练
summary: 固定九个有效词元，枚举四个微批的切分方法。用两个真实 Gloo 进程跑交叉熵、梯度累积与类别加权，逐次检查相对于单进程整批的梯度。
points:
  - 识别微批、进程和有效标签三层权重
  - 处理全忽略微批与全空更新
  - 用单进程交叉熵校验分布式梯度
src: "[PyTorch 2.8 交叉熵定义](https://docs.pytorch.org/docs/2.8/generated/torch.nn.CrossEntropyLoss.html) · [PyTorch 2.8 DDP 与 no_sync](https://docs.pytorch.org/docs/2.8/generated/torch.nn.parallel.DistributedDataParallel.html) · [集合通信与 all_reduce](https://docs.pytorch.org/docs/2.8/distributed.html)"
verified: 2026-12-28
updated: 2026-12-28
math: true
ran: Python 3.12.16
see_also: [ai-servers/amp-boundary, ai-servers/uneven-join, ai-servers/ddp-unused]
tags: [分布式训练, 梯度累积, 词元权重, 交叉熵, DDP]
---

## 各卡一致，和参考实现一致吗

两台训练进程都跑完两次微批的反向传播。比较参数，两边逐个相同。把同样的标签合并到一个进程里重新计算，更新方向却变了。排查时先记录每个微批真正参加损失计算的词元数，再比较反向传播里的除数。

这类问题常出现在指令微调。提示词、填充位置和不需要训练的回复前缀可以被标为忽略。同样形状的张量，监督信号可能只占两行，也可能覆盖整个序列。若每个微批先算内部平均，再让每个微批享有相同权重，较短回复的单个词元便获得更多影响力。

## 一个梯度可以直接写出来的分类器

令每个位置的两个类别分数是 `[w, 0]`，初始 w 为零，两类的预测概率各为一半。采用不带平滑的类别索引交叉熵。正确标签为 0 时，损失对 w 的导数为 −0.5。标签为 1 时，导数为 +0.5。被忽略的标签不参与分子和分母。

先准备三个 0 和六个 1。希望每个有效词元等权时，整批梯度是 (−1.5 + 3) / 9 = 1/6。把前三个 0 都交给进程 0，分别占两个微批的 1 和 2 个位置。其余六个 1 交给进程 1，每个微批占满 3 个位置。

{{fig:denom-batches|灰格是被忽略的位置。上方进程只有三个有效词元，下方有六个。先按微批求均值会让两种标签各占一半，整批目标却要求它们的权重之比为一比二。}}

把这些有效词元按同一顺序排成一列，在八个可切位置选三个切口，得到 56 种非空的四段切法。先做一个纯 Python 的自测。同样的损失，如果只改变切口，在每种组织方式下应该得到同一个梯度。

```python
from fractions import Fraction as F
from itertools import combinations

grads = [-F(1,2)]*3 + [F(1,2)]*6
expected = sum(grads)/len(grads)
bad = set()
for cuts in combinations(range(1, len(grads)), 3):
    edges = [0, *cuts, len(grads)]
    blocks = [grads[a:b] for a, b in zip(edges, edges[1:])]
    local = sum(sum(g)/len(g) for g in blocks) / len(blocks)
    merged = sum(sum(g) for g in blocks)/sum(map(len, blocks))
    assert merged == expected
    bad.add(local)
print(expected, min(bad), max(bad), len(bad))
```

```output
1/6 -1/4 3/8 17
```

按微批分别求平均再平均，得到了 17 个不同的值，最小值为负，最大值为正。三个负梯度各自占据独立一段，六个正梯度挤在最后一段，就会得到 −1/4。这个偏差足以改变优化方向。分子与分母分别累加后再相除，全部切法回到 1/6。

## 算上 DDP 已经做过的除法

设一次优化更新需要 R 个进程，每个进程有若干微批。把第 r 个进程上所有微批的有效损失之和记为 Sᵣ，全局有效词元数为 N。希望得到各地损失总和除以 N 的梯度。普通固定进程数 DDP 在归约后按进程数平均，因此本地反向系数应当是 R/N。

$$
\frac{1}{R}\sum_{r=1}^{R}\nabla\left(\frac{R}{N}S_r\right)
=\frac{\sum_r\nabla S_r}{N}.
$$

同一更新窗口里的各微批共用一个 N。已经把所有微批的监督位置计入分母，就不要再除一次累积步数。若启用了交叉熵的类别权重，PyTorch 对类别索引目标的均值分母按有效标签的权重求和。本例用的权重都是固定正数，不向模型学习分母。

{{fig:denom-sync|每个进程先送入自己的有效质量，求和得到 9。局部损失分别乘 2/9，DDP 在最后一次反向时再按两进程平均。}}

## 用两进程和整批交叉熵逐次核验

以下在 Python 3.12.16、PyTorch 2.8.0 的 CPU 版执行路径上实跑，使用 Gloo 和本机两个进程。需要 Bash、可用的 Gloo 后端与本地进程间通信。程序在临时目录写入文件，以便多进程按模块启动。所有标签均为构造，独立参考路径把它们摊平，一次执行 PyTorch 的交叉熵均值。

第一种故障模式给每个微批等权，其他模式用损失之和乘全局系数。第一次前向和反向都放在 `no_sync` 里，第二次反向才同步累积梯度。每一行依次打印一个进程拿到的梯度与单进程整批梯度，程序还检查两个进程的结果完全一致。

```bash
(
set -eu
work=$(mktemp -d)
cd "$work"
if [ "$(uname)" = Darwin ]; then export GLOO_SOCKET_IFNAME=lo0; fi
cat > denominator.py <<'PY'
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.multiprocessing import spawn
from torch.nn.functional import cross_entropy as ce
from torch.nn.parallel import DistributedDataParallel as DDP

def trial(rank, case):
    data = torch.tensor([[[0,-100,-100], [0,0,-100]],
                         [[1,1,1], [1,1,1]]])
    if case == "空微批":
        data[0,0] = -100
    if case == "全空":
        data.fill_(-100)
    coeff = torch.tensor([2.,1.]) if case == "加权" else torch.ones(2)
    y = data[rank]
    mass = coeff[y[y != -100]].sum()
    dist.all_reduce(mass)
    if mass.item() == 0:
        return "跳过"

    model = DDP(torch.nn.Linear(1, 1, bias=False))
    w = model.module.weight
    with torch.no_grad():
        w.zero_()
    for i, labels in enumerate(y):
        with (model.no_sync() if i == 0 else nullcontext()):
            z = model(torch.ones(3,1))
            logits = torch.cat([z, torch.zeros_like(z)], dim=1)
            if case == "微批平均":
                loss = ce(logits, labels) / len(y)
            else:
                loss = ce(logits, labels, weight=coeff, reduction="sum")*2/mass
            loss.backward()

    ref = torch.zeros_like(w, requires_grad=True)
    column = ref.expand(data.numel(), 1)
    logits = torch.cat([column, torch.zeros_like(column)], dim=1)
    ce(logits, data.flatten(), weight=coeff).backward()
    if case != "微批平均":
        torch.testing.assert_close(w.grad, ref.grad)
    return round(w.grad.item(), 6), round(ref.grad.item(), 6)

def worker(rank, uri):
    dist.init_process_group("gloo", init_method=uri, world_size=2, rank=rank,
                            timeout=timedelta(seconds=30))
    for mode in ["微批平均", "词元平均", "空微批", "加权", "全空"]:
        pair = [None, None]
        dist.all_gather_object(pair, trial(rank, mode))
        assert pair[0] == pair[1]
        if rank == 0:
            print(mode, pair[0])
    dist.destroy_process_group()

if __name__ == "__main__":
    spawn(worker, args=(Path("store").resolve().as_uri(),), nprocs=2)
PY
python denominator.py
)
```

```output
微批平均 (0.0, 0.166667)
词元平均 (0.166667, 0.166667)
空微批 (0.25, 0.25)
加权 (0.0, 0.0)
全空 跳过
```

第一行中，两个进程都拿到了零，没有一张卡在通信层面落后，训练目标却偏了。改成全局有效词元加权后，两边都回到 1/6。第三行把进程 0 的第一个微批全部忽略，剩下两个负梯度、六个正梯度，整批值恰好是 1/4。局部求和得到零的微批仍然可以参加相同的反向流程。

第四行把标签 0 的权重设成 2，负梯度贡献变为 −3，正梯度贡献仍是 3，此时正确结果又变成零。一个看似与故障模式相同的数字，背后可以是完全不同的目标。最后把全部标签都忽略，所有进程依据同一个全局判断跳过更新。不要让一侧先返回，另一侧进入集合通信。

## 换成训练任务时，怎样识别误差来源

先选一个不会随机改写输入的小批次，关掉随机失活与数据增强，保存实际送入损失函数的目标。在因果语言模型里，还要确认标签移位后哪些位置真正产生预测损失。把同一批有效位置分别按均匀切分、长短集中、某个微批全空三种方式组织，比较同步后、裁剪前的梯度。先核对全局有效质量，再比每层的最大绝对误差。

若实际系统无法提前持有整个累积窗口，可以先反向累计未归一化的损失和，完成最终平均归约后，按同一窗口的 R/N 调整梯度。使用混合精度时还要对齐[逆缩放和裁剪顺序]({{base}}/project/ai-servers/amp-boundary/)，注意大额未归一化损失可能先溢出。记录模型更新次数、调度器和优化器状态，特别是全空窗口是否真的没有推进它们。

本例假设所有进程执行相同次数的微批，归约使用固定进程数的默认平均。接入自定义通信钩子、只在子组内归约，或使用[不等长输入的 join]({{base}}/project/ai-servers/uneven-join/)时，需要重新确认每个系数和额外的通信是否有对应参与者。若业务本来希望每个会话等权，则应先按会话定义损失，再做全局平均。先确定训练目标，才能判断分母究竟算错在何处。
