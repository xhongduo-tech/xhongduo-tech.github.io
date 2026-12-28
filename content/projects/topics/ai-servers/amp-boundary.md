---
title: 恢复后损失曲线平了，梯度在哪一步被缩小
summary: 把累积、归约、逆缩放和裁剪分别放到正确的时刻。用两个 CPU 进程复现裁剪提前、非有限梯度、缩放器恢复不一致三种问题，并手算权重变化。
points:
  - 分解一次有效更新的尺度
  - 在 Gloo 上复现五组对照
  - 逐项核验断点续训的缩放器与步数
src: "[PyTorch 2.8 混合精度示例](https://docs.pytorch.org/docs/2.8/notes/amp_examples.html) · [GradScaler 源码](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/amp/grad_scaler.py) · [DDP 的 no_sync 约定](https://docs.pytorch.org/docs/2.8/generated/torch.nn.parallel.DistributedDataParallel.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [ai-servers/sampler-recovery, ai-servers/uneven-join, ai-servers/collective-order, ai-servers/async-checkpoint]
tags: [梯度累积, 混合精度, DDP, 梯度裁剪, 恢复]
---

## 先做一道量纲检查

一个参数，初值 0，学习率 1，用没有动量的 SGD。两个进程各看两个微批，每批一个标量。局部损失等于参数乘输入，梯度就是输入本身。进程 0 依次看到 1 和 2，进程 1 依次看到 3 和 4。期望每份样本等权，因此最终梯度为 2.5。若限制梯度范数不超过 2，一次更新后权重应接近 −2。

训练器把损失乘以 8，目的是让反向计算中的小量落在更合适的数值范围。四个样本贡献的梯度随之放大。若在应用阈值 2 时忘了梯度还处于八倍尺度，最后参数会走到哪里？

{{fig:amp-order|进程内先按两批等权累积，DDP 做进程间平均。虚线处分叉，两条路径都执行了同一个阈值的裁剪，最终更新却相差八倍。}}

两个进程分别积出 12 和 28，平均后得到 20。正确做法是用 20 除以 8，得到 2.5，再裁到 2。若先将 20 裁到 2，随后仍除以 8，真实梯度只剩 0.25。表面上梯度都没超过阈值，实际执行的上限却是设定值的八分之一。若训练中缩放因子又在变化，这相当于给真实梯度上限附加了一个随时间改变的倍率。

## 两个进程，五次重新开始

以下实验在本机 Python 3.12.16、PyTorch 2.8.0、CPU 和 Gloo 上运行。用 `GradScaler("cpu")` 直接控制缩放过程，模型和梯度保持 FP32，故意构造一次无穷输入。这样能隔离优化器是否迈步、缩放器是否回退，不涉及 GPU 半精度内核或自然溢出概率。请在已安装上述包的终端复制整段。

第一批的**前向也放进** `no_sync()`，第二批退出该上下文，让 DDP 汇总两批累积的梯度。每个进程每批都恰好只有一个有效样本，所以可将每批损失除以 2。变长序列请先处理[有效词元的分母]({{base}}/project/ai-servers/sampler-recovery/)。实验每轮都重新建模，用同一组初始条件比较。

```bash
(
set -eu
work=$(mktemp -d)
cd "$work"
if [ "$(uname)" = Darwin ]; then export GLOO_SOCKET_IFNAME=lo0; fi
cat > amp.py <<'PY'
from pathlib import Path
from datetime import timedelta
from contextlib import nullcontext
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.multiprocessing import spawn

def trial(rank, case):
    model = DDP(torch.nn.Linear(1, 1, bias=False))
    with torch.no_grad():
        model.module.weight.zero_()
    param = model.module.weight
    optim = torch.optim.SGD(model.parameters(), lr=1.0)
    scale = 16. if case == "split" and rank else 8.
    amp = torch.amp.GradScaler("cpu", init_scale=scale)
    for i in range(2):
        with (model.no_sync() if i == 0 else nullcontext()):
            x = float(rank * 2 + i + 1)
            if case == "overflow" and rank == 1 and i == 0:
                x = float("inf")
            loss = model(torch.tensor([[x]])).sum() / 2
            amp.scale(loss).backward()
    if case == "early":
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    amp.unscale_(optim)
    if case in ("ok", "overflow") and torch.isfinite(param.grad).all():
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
    amp.step(optim)
    amp.update()
    return round(param.item(), 4), amp.get_scale()

def worker(rank, uri):
    dist.init_process_group("gloo", rank=rank, world_size=2,
                            init_method=uri, timeout=timedelta(seconds=30))
    expected = {
        "ok": [(-2., 8.)] * 2,
        "early": [(-0.25, 8.)] * 2,
        "overflow": [(0., 4.)] * 2,
        "no_clip": [(-2.5, 8.)] * 2,
        "split": [(-4.25, 8.), (-2.125, 16.)],
    }
    for case, want in expected.items():
        pair = [None, None]
        dist.all_gather_object(pair, trial(rank, case))
        assert pair == want, pair
        if rank == 0:
            print(case, pair)
    dist.destroy_process_group()

if __name__ == "__main__":
    spawn(worker, args=(Path("store").resolve().as_uri(),), nprocs=2)
PY
python amp.py
)
```

```output
ok [(-2.0, 8.0), (-2.0, 8.0)]
early [(-0.25, 8.0), (-0.25, 8.0)]
overflow [(0.0, 4.0), (0.0, 4.0)]
no_clip [(-2.5, 8.0), (-2.5, 8.0)]
split [(-4.25, 8.0), (-2.125, 16.0)]
```

输出每行从左到右对应两个进程。二元组是优化器尝试更新后的权重、缩放器更新后的因子。裁剪内部有数值保护，表中权重取到小数点后四位。

| 对照 | 观察 | 可以据此排除什么 |
| --- | --- | --- |
| `ok` 与 `early` | 权重分别为 −2 和 −0.25 | 样本、学习率和通信组相同，差异由裁剪位置产生 |
| `overflow` | 两边权重都为 0，因子从 8 退到 4 | 这次反向已经执行，优化器没有应用它 |
| `no_clip` | 两边权重都是 −2.5 | 不裁剪时，统一缩放没有改变参考梯度 |
| `split` | 权重变成 −4.25 和 −2.125 | 归约完成不能证明两端完成了相同更新 |

## 一个进程溢出，谁应该跳步

在 `overflow` 组，进程 1 第一批的输入为无穷。即使第一批暂不通信，非有限梯度仍进入累积缓冲区。第二批恢复同步后，两个进程都能在对应梯度上观察到非有限值。`unscale_` 还记录这次检查结果。本例不再对异常梯度做裁剪，但会让两端执行 `step` 与 `update`，由缩放器跳过底层 SGD 并按默认回退系数 0.5 调整。

这个结论依赖于两边确实共享了含有异常值的那份梯度。若训练器另有本地参数、不同优化器持有不同参数组，或某条通信钩子提前改变了梯度，不能由这个实验推断所有优化器都会做出相同决定。只在一边提前 `continue` 还有可能让其他进程等不到下一次通信。

排查时把数据批次、反向次数、尝试更新次数、真正应用更新的次数分开记。用优化器更新钩子或明确的计数器核实实际步数。常规优化器执行成功也可能返回 `None`，不能仅凭 `scaler.step` 的返回值判断跳步。学习率调度和滑动平均若定义为「每次参数更新推进一次」，也要对齐该计数。业务若采用已处理词元数作为调度依据，则另记词元进度。

## 仅一个缩放器恢复错了

最后一组关掉裁剪，与 `no_clip` 直接比较。进程 0 恢复的因子为 8，进程 1 为 16。它们贡献的缩放梯度是 12 和 56，归约均值为 34。两个进程都读到 34。随后各自用本地因子还原，才出现 4.25 与 2.125 两个不同答案。此时把已经还原的梯度再平均一次也得不到参考值 2.5。不同进程的样本权重早在归约时就被改变了。

{{fig:amp-split|两条支路经过一次相同的归约，再分别除以自己的缩放因子。对照组统一使用 8，恢复异常组只有第二个进程的缩放因子改变。}}

恢复验收不能只比较模型输出。在一个完整的更新边界，保存并核对模型、优化器、缩放器的 `state_dict` 与调度进度。用同一小批输入做一步恢复后的更新，比较前向、同步后未还原的梯度、还原后的梯度范数和权重差。若在累积窗口中间保存，尚未同步的各进程本地梯度和微批位置同样影响后续结果。只保存缩放器无法把它们变回来。

## 先对各卡裁剪，连方向也会变

另一个修法是让各进程先把本地梯度裁到阈值，再参与平均。此时即便去掉混合精度，算法也会变化。用二维向量做一次纯 Python 对照，两份本地梯度分别沿横轴和纵轴。

```python
from math import hypot

def clip(g, cap):
    scale = cap / max(cap, hypot(*g))
    return tuple(x * scale for x in g)

def mean(a, b):
    return tuple((u + v) / 2 for u, v in zip(a, b))

a, b = (6, 0), (0, 2)
after = clip(mean(a, b), 2)
before = mean(clip(a, 2), clip(b, 2))
for g in (after, before):
    print(tuple(round(v, 4) for v in g),
          "长度", round(hypot(*g), 4), "方向比", round(g[0]/g[1], 4))
assert after[0] > 2 * after[1] and before == (1, 1)
```

```output
(1.8974, 0.6325) 长度 2.0 方向比 3.0
(1.0, 1.0) 长度 1.4142 方向比 1.0
```

全局平均再裁剪，方向比保留为 3 比 1。各自裁剪再平均，两轴却成了 1 比 1。若目标是对全局平均梯度限幅，局部裁剪改变了目标。参数被分片存放时，单卡上能读到的梯度范数也可能只是全局范数的一部分，需要使用该分片框架支持的全局范数计算方式。

## 交给下一次排障的最小记录

在每个累积窗口结束时，记录本轮参与更新的有效数量、还原前的缩放因子、还原后且裁剪前的全局范数、是否跳步和下一轮因子。窗口内保持缩放因子不变。对同一优化器每次更新只做一次显式逆缩放，放在所有相关梯度累积完成之后。监测会触发主机同步的读数可在诊断模式下采集，计时基准另跑。

若权重在训练结束时相同，再走一步才分叉，继续检查[不等长输入后的优化器状态]({{base}}/project/ai-servers/uneven-join/)。那里即使所有梯度都有限、缩放器也没有分歧，只靠同步模型仍然会留下一个待触发的差异。
