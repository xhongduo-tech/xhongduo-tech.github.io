---
title: 两次归约都成功，为什么各卡读到不同的损失
summary: 在两个 Gloo 进程里让同形张量交换次序，再注入形状不匹配。沿进程组的本地序号找出第一处业务分歧，划清同步检查、主机屏障与真实设备执行的边界。
points:
  - 复现静默错配与显式报错
  - 按组对齐调用的业务含义
  - 区分没到场、已提交与已完成
src: "[PyTorch 2.8 分布式通信与调试](https://docs.pytorch.org/docs/2.8/distributed.html) · [2.8 的集合通信检查实现](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/csrc/distributed/c10d/ProcessGroupWrapper.cpp) · [NCCL 集合通信契约](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [ai-servers/collective-audit, ai-servers/sampler-recovery, ai-servers/uneven-join, llm-inference/parallel-comm]
tags: [分布式训练, Gloo, 集合通信, PyTorch, 日志]
---

## 两张表都说求过和

一条训练流水线每步都要汇总有效词元数和损失之和。第 42 步，进程 0 有 10 个有效词元，损失记作 100 个计量单位。进程 1 的两项是 20 和 200。为排除浮点误差，先把两个量都写成相同形状的 64 位整数。等所有人都报告归约完成，损失之和应为 300，除以 30 个词元得到 10。

现在只改一处。进程 1 的代码先汇总损失，再汇总词元。两端都调用两次 `all_reduce`，操作都是求和，类型和元素数完全相同。**通信库能看到第几次调用，不能从一块内存读出「损失」这个业务名称。**

{{fig:order-crossed|每一行是一轮归约。第一轮得到 210，第二轮得到 120。两个进程收到的数列相同，记入本地字段时却正好互换。}}

进程 0 把 210 当作词元、120 当作损失，得到 0.5714。进程 1 则算出 1.75。若只在进程 0 打印日志，曲线看起来甚至像一次强烈的收敛。更隐蔽的是，两边把两个字段相加都得到 330，恰好与原始输入总和相等。用总和做校验也发现不了错配。

## 让同一段程序分别通过、算错和报错

以下是完整的本机实验。使用 Python 3.12.16、PyTorch 2.8.0 的 CPU 版本能力与 Gloo。在安装好对应包的终端中执行，程序在新建的临时目录里保存脚本、会合文件和每个进程的结果。每组实验重新建组，避免上一组异常影响下一组。没有发起跨节点训练。

`DETAIL` 在导入 PyTorch 前打开。这个版本会在受支持的进程组上为集合操作增加一致性检查。最后一例让参与进程都到场，却给第一轮传入不同数量的元素。程序只把报告含有 `mismatch` 的预期异常计作拦截，超时、初始化失败或其他异常会原样抛出。保留调试开关，别把形状不同的那组拿去没有检查的生产通信域试跑。

```bash
(
set -eu
work=$(mktemp -d)
cd "$work"
if [ "$(uname)" = Darwin ]; then export GLOO_SOCKET_IFNAME=lo0; fi
cat > order.py <<'PY'
import os
os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"

from pathlib import Path
from datetime import timedelta
import torch
import torch.distributed as dist
from torch.multiprocessing import spawn

def worker(rank, uri, case):
    dist.init_process_group("gloo", rank=rank, world_size=2,
                            init_method=uri, timeout=timedelta(seconds=30))
    try:
        dist.monitored_barrier(timeout=timedelta(seconds=10),
                               wait_all_ranks=True)
        names = ["tokens", "loss"]
        local = [10, 100] if rank == 0 else [20, 200]
        choice = [1, 0] if case == "swap" and rank else [0, 1]
        result = {}
        for i in choice:
            size = 2 if case == "shape" and rank == 1 and i == 0 else 1
            x = torch.full((size,), local[i], dtype=torch.int64)
            try:
                dist.all_reduce(x)
            except RuntimeError as exc:
                if case != "shape" or "mismatch" not in str(exc).lower():
                    raise
                Path(f"{case}-{rank}").write_text("拦截形状差异")
                return
            result[names[i]] = int(x[0])
        pair = result["tokens"], result["loss"]
        want = [(210, 120), (120, 210)] if case == "swap" else [(30, 300)] * 2
        assert case != "shape" and pair == want[rank]
        Path(f"{case}-{rank}").write_text(str(pair))
    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    for case in ("ok", "swap", "shape"):
        uri = Path("store-" + case).resolve().as_uri()
        spawn(worker, args=(uri, case), nprocs=2)
        print(case, *(Path(f"{case}-{i}").read_text() for i in (0, 1)))
PY
python order.py
)
```

```output
ok (30, 300) (30, 300)
swap (210, 120) (120, 210)
shape 拦截形状差异 拦截形状差异
```

输出里的每个二元组按本地的「词元、损失」排序。正常组两边完全一致。交换组通过了运行时检查，却没有一边正确。形状组在这个环境中两边均报告不一致。若别的版本给出不同错误文字，应先核对堆栈是否指向同一处调用，再调整断言，不能把所有异常都判为通过。

`monitored_barrier` 放在第一轮之前，只验证两个进程都执行到了这段主机代码。这里使用 Gloo，`wait_all_ranks=True` 让组内的零号进程尽可能汇总未到场者。它没有验证接下来的张量内容，也没有替 NCCL 验证一条 GPU 流上的工作是否完成。

## 给通信补回业务名称

排查现有训练器时，通常不能把大张量搬回主机逐项比较。先在调用点生成一条小记录。将启动代次、组名、组的有序成员和进程编号写进日志头。组内每发起一次集合操作，本地序号递增。记录训练步、微批号、操作类型、稳定的业务名，以及形状、类型和归约方式。若用根进程，还要说明编号是全局还是组内的。

组名需要两端预先约定。同一批成员可能同时有训练组和检查点组，两条通信流各有序号。重启后的进程即使沿用原编号，也不能接着旧序号做比较。多线程提交时，应在产生实际提交顺序的地方记录，不能先从多个线程分别打印，再靠墙上时钟拼回先后。

下列小程序只比较同一组、同代、同序列起点的两个本地日志。简化记录的四项是归约方式、业务字段、训练步和元素数。日志末尾缺一项时保留缺失，不武断地宣告程序跳过了调用。

```python
def first_bad(logs):
    # 每个列表是同一次启动、同一个进程组中的本地顺序
    for i in range(max(map(len, logs))):
        values = [rows[i] if i < len(rows) else None for rows in logs]
        if any(v is None for v in values):
            return i, "记录不齐", values
        if len(set(values)) != 1:
            return i, "语义冲突", values
    return None

tokens = ("sum", "tokens", 42, 1)
loss = ("sum", "loss", 42, 1)
next_loss = ("sum", "loss", 43, 1)
ref = [tokens, loss]
for other in (ref, [loss, tokens], [tokens], [tokens, next_loss]):
    print(first_bad([ref, other]))
```

```output
None
(0, '语义冲突', [('sum', 'tokens', 42, 1), ('sum', 'loss', 42, 1)])
(1, '记录不齐', [('sum', 'loss', 42, 1), None])
(1, '语义冲突', [('sum', 'loss', 42, 1), ('sum', 'loss', 43, 1)])
```

第四次比较中，两个进程的第二次调用都叫 `loss`，但一个属于第 42 步，另一个已经取到第 43 步。只比较操作名或地址都解释不了这种偏移。反过来，若两端有意处理不同训练样本，不要要求两边样本编号相同。比较规则应针对这个集合操作的契约，不能把求和的等形要求机械套给允许不等长分片的其他接口。

{{fig:order-timeline|同一操作在主机侧可见的阶段与设备完成点。先找最后一个所有进程都越过的边界，再决定下一次把探针放在哪里。}}

## 超时只指向发现问题的人

设第一个报警的是进程 6，堆栈停在梯度归约。先从所有进程取最后一条完成记录与下一条开始记录，再检查最早没有越过相同边界的是谁。

| 第一个分歧 | 可以先验证的解释 | 下一次只改变什么 |
| --- | --- | --- |
| 一个进程还没写进入记录 | 取数慢、提早退出、某条分支没有进入 | 用相同形状的本地合成批次替换输入 |
| 两边都进入，业务键不同 | 条件日志、验证步骤或空批改变次序 | 固定发起顺序，用零贡献替代缺项 |
| 同一操作已发起，一端未观测到完成 | 设备前序工作未结束、通信故障或错误延后暴露 | 缩小到这一个组，隔离计算与传输 |
| 已完成且记录一致，更新仍分叉 | 局部归一化、缩放器或优化器状态不同 | 比较归约前后梯度、状态和更新后的权重 |

如果代码发起异步操作，主机函数返回与目标张量在另一条设备流上可用是两个时刻。核对后端对 `Work.wait()` 的约定以及消费者所在的流。定位时可在少数怀疑位置加入明确的设备完成边界，记录它对原始时序的扰动。不要拿插满同步点的耗时替代正常训练性能。

跨机复现先在所有进程按相同顺序建好独立 Gloo 诊断组。在取数完成、前向结束、反向开始等少数全员必经的位置二分。若只在报警进程单方面插一个屏障，诊断代码本身就会制造新的不匹配。调试信息量较大，限制到能重现的最短区间，并保存每个节点未经混排的原始日志。

## 修完后要留下一个能再次失败的试验

把待汇总字段按事先约定的固定顺序组装。可缺失的计数用零贡献补足，另报有效数量。若缺的是必须采集的损失，直接让验收失败，不要用零把异常伪装成性能改善。将交换字段、缺一轮和跨步错位三种坏输入都放进日志测试。正常结果必须是两端都得到 30 和 300，不能只看进程正常退出。

若序号一致而训练结束步不同，接着读[不等长输入与动量]({{base}}/project/ai-servers/uneven-join/)。若顺序和结果一致、性能仍差，再用[集合通信验收]({{base}}/project/ai-servers/collective-audit/)区分消息规模、链路与等待时间。
