---
title: 预取已经读到第三十六条，为什么恢复还要从第十二条开始
summary: 把采样器、预取队列、梯度累积和已发布存档放回一条时间线，再将四个工作者缩成三个，验证全局次序与尾批策略，再用两个进程复现样本齐全却走反一步的训练。
points:
  - 区分已读取、已更新与已保存
  - 更换工作者数量后重建批次
  - 用两个本机进程复现梯度反向
src: "[PyTorch 2.8 数据加载与分布式采样](https://docs.pytorch.org/docs/2.8/data.html) · [torchrun 的重启与成员变化](https://docs.pytorch.org/docs/2.8/elastic/run.html) · [DDP 的梯度平均、累积和通信钩子](https://docs.pytorch.org/docs/2.8/generated/torch.nn.parallel.DistributedDataParallel.html)"
verified: 2026-12-27
updated: 2026-12-27
math: false
ran: Python 3.12.16
see_also: [ai-servers/elastic-restart, ai-servers/reshard-layout, ai-servers/async-checkpoint, ai-servers/host-cpu-mem]
tags: [数据预取, DistributedSampler, 梯度累积, 训练恢复]
---

## 为什么训练少看了一批书

在一个文档训练任务里，程序每十二条样本完成一次更新。断电前，数据线程已经从打乱后的清单里取出了三十六条，计算线程更新了两次，最后成功保存的模型却还在第一次更新结束的位置。恢复负责人看见数据线程的最后一条记录，把接班者设为从清单偏移 36 继续。程序能运行，损失曲线也没有明显跳变。

漏掉了什么？读回的权重只吸收了前十二条。接下来的十二条虽然曾经用于更新，结果却随进程消失。再往后的十二条只被取进队列，尚未影响参数。恢复时应当从偏移 12 重算。若直接从 36 开始，中间二十四条都不会进入这份最终模型。

先把三条进度分别命名为已读取、已更新和已持久化。每条进度都用**下一项在逻辑输入清单里的位置**表示，不用最后一个文档自己的编号。打乱以后编号不按大小排列，一份文档还可能因采样策略出现多次。

{{fig:sampler-cursors|一次完整更新消耗十二项。当前读到了三十六项，计算推进到二十四项，能与已发布权重配套的游标只有十二。}}

## 为什么把数据加载器一起保存也未必够

PyTorch 的 DataLoader 可以由多个工作进程提前加载批次。预取因子控制每名工作者预先准备的批次数量。假设两名数据工作者各提前准备两批，最多会有多批工作处在读取、转换或等待交接的过程中。采样器已经交出一串索引，并不表明模型已经使用过这些记录。

把数据线程当前的位置保存下来，只能说明下一次取数从哪里开始。若要从这个位置无损继续，还要恢复之前交出但尚未交付的记录、在途队列顺序及数据转换状态。另一种更容易检查的做法是，只在完整优化器更新边界记录已消费位置。允许丢弃预取并重新构造对应输入，用多读一部分数据换取更简单的恢复语义。

如果数据源不能随意回读，例如外部消息流，应先确定它的保留期、读取偏移和提交规则。把源端偏移早于模型存档提交，可能让之后无法重新取得的输入消失。需要单独设计可重放的输入日志或在存储层保留必要副本，不能把本页的可随机访问列表直接推广过去。

## 从四份工作变为三份

原来四个计算进程各取三项，恢复时只剩三个计算进程。若希望每次更新仍然使用同一组十二条样本，可以让每个新进程取四项。对每个全局批次按新进程数间隔抽取，合并时再按原位置交织，便可复原同一条全局顺序。

下方实验用标准库生成一份固定的乱序输入。它演示的是一种显式的全局批次协议，没有调用框架的采样器。故意构造的错误版本沿用每名旧工作者已经消费三条的局部偏移，却把数据切成三份。结果跳过的全局位置只有九项，前面已经提交的最后三项又被喂给模型。

```python
from random import Random
from itertools import chain

order = list(range(48))
Random(19).shuffle(order)

def split(batch, world):
    assert len(batch) % world == 0
    return [batch[r::world] for r in range(world)]

def join(rows):
    return list(chain.from_iterable(zip(*rows, strict=True)))

cursor, fetched = 12, 36
target = order[cursor:cursor+12]
old = split(target, 4)
new = split(target, 3)
assert join(old) == join(new) == target
print("旧", old)
print("新", new)
bad = [order[r::3][3:7] for r in range(3)]
duplicate = set(join(bad)) & set(order[:cursor])
print("沿用局部偏移", len(duplicate), "项重复")
print("沿用读取偏移", fetched - cursor, "项遗漏")

end = list(range(10))
padded = end + end[:(-len(end)) % 3]
trimmed = end[:len(end)//3*3]
print("三份补齐", split(padded, 3))
print("三份截断", split(trimmed, 3))
```
```output
旧 [[1, 14, 34], [11, 27, 19], [13, 31, 38], [42, 46, 0]]
新 [[1, 42, 31, 19], [11, 14, 46, 38], [13, 27, 34, 0]]
沿用局部偏移 3 项重复
沿用读取偏移 24 项遗漏
三份补齐 [[0, 3, 6, 9], [1, 4, 7, 0], [2, 5, 8, 1]]
三份截断 [[0, 3, 6], [1, 4, 7], [2, 5, 8]]
```

这里的数据没有重复编号，才可以用集合交集检查重复。若一个样本被有意采多次，应该比较每次出现的位置、来源和记录标识。按编号做集合去重，会把真正缺失的一次采样和合法的再次采样同时掩盖。

{{fig:sampler-world|同一批十二个位置，原先每行三个，恢复后每行四个。若只记住局部消费了三条，新布局实际跳过九个全局位置。}}

## 两处丢尾开关容易混在一起

设一轮有十项，交给三个副本。为使每个副本收到等量索引，可以补两项凑成十二，也可以丢一项变为九。PyTorch 的 DistributedSampler 用自己的 drop_last 选项控制副本之间的整除问题。在打乱数据时，应在每轮创建加载器迭代器之前设置相应的 epoch，让各副本基于一致的轮次重建排列。

DataLoader 还有另一个同名选项，控制单个批次装不满时怎么办。若前一步把十条截成九条，每个副本得到三条，本地批大小设为二，再要求扔掉不满的一批，每个副本又只会使用两条，全局真正得到六条。你原来打算舍弃一条，最终却少了四条。对可迭代数据集和多工作者加载还要检查每个工作者各自分配到的结尾。

因此在重建下一轮计划前，先核对本轮总的逻辑采样次数、补齐重复项、过滤条件与真正交给优化器的条数。如果更换副本数后希望连补齐项都保持不变，应先生成固定的全局清单，再在内部重排所有者，避免按新副本数悄悄重写清单。

## 还需要恢复哪些随机性

假设图像预处理根据工作者的本地随机数随机裁剪。恢复后相同记录被交给另一个进程，即使样本编号正确，也可能得到另一块图像。可以让变换所需的随机性由全局种子、轮次、该记录在清单里的出现位置和变换名称共同决定。若需要同一张图生成两种视角，再把视角编号纳入输入。

若必须在梯度累积的中途保存，只有样本游标还不够。要么将已经累积的梯度、缩放状态和还差多少微批一起恢复，要么明确回退到上一次完整更新，重算整个未提交批次。对比损失时还要确认各进程实际有效词元数是否相同。局部批大小一致也可能包含不同数量的填充，按进程做简单平均会改变梯度权重。

## 每条样本都对，为什么梯度会掉头

两条记录各补到三个位置。第一条只有一个有效目标，贡献的梯度是 −4。第二条三个位置都有效，各贡献 2。按有效位置等权，四项合起来的梯度应为 2，除以 4 得 **0.5**。若各进程先算本地均值，再由默认的分布式数据并行 DDP 平均，结果是 −4 和 2 的均值 **−1**。用正学习率做一步普通梯度下降，两次更新竟然朝相反方向。

在下面的实验中，单个参数乘输入，损失直接取有效输出之和。这样每个位置的输入就等于它贡献的梯度，容易手算。第一种算法除以本地有效数，零个有效位置时把除数设为一。第二种算法先在整个数据并行组求有效数之和，再让每个进程把本地总损失乘以进程数、除以全局有效数。默认 DDP 对梯度求平均时，正好抵消多乘的那个进程数。

下面整段可在已安装 PyTorch 2.8.0、支持 Gloo 的终端运行。用一个新临时目录保存脚本和会合文件，父进程等两个子进程都退出。本机实测用 macOS、Python 3.12.16 和 CPU。每行依次是两个进程的有效数、先算局部均值的梯度、全局等权的梯度。

```bash
(
set -eu
work=$(mktemp -d)
cd "$work"
echo "实验目录 $work"
if [ "$(uname)" = Darwin ]; then export GLOO_SOCKET_IFNAME=lo0; fi
cat > token_mean.py <<'PY'
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from pathlib import Path
from datetime import timedelta
from torch.multiprocessing import spawn

def run(rank, size, rendezvous):
    dist.init_process_group("gloo", rank=rank, world_size=size,
                            timeout=timedelta(seconds=60),
                            init_method=rendezvous)
    assert size == 2
    model = DDP(torch.nn.Linear(1, 1, bias=False))
    x = torch.tensor([[-4.], [0.], [0.]] if rank == 0 else [[2.]] * 3)
    for counts in [(1, 3), (0, 3), (0, 0)]:
        n = counts[rank]
        total = torch.tensor(n)
        dist.all_reduce(total)
        if total.item() == 0:
            if rank == 0:
                print(counts, "整组跳过")
            continue
        grads = []
        for scale in (1 / max(n, 1), size / total.item()):
            model.zero_grad(set_to_none=True)
            loss = model(x)[:n].sum() * scale
            loss.backward()
            grads.append(model.module.weight.grad.item())
        assert grads == ([-1., .5] if total.item() == 4 else [1., 2.])
        if rank == 0:
            print(counts, *grads)
    dist.destroy_process_group()

if __name__ == "__main__":
    spawn(run, args=(2, Path("pair").resolve().as_uri()), nprocs=2)
PY
python token_mean.py
)
```

```output
(1, 3) -1.0 0.5
(0, 3) 1.0 2.0
(0, 0) 整组跳过
```

第二行最容易在恢复后的尾批出现。第一名工作者没有有效目标，但它仍执行前向和反向，空切片的和沿原计算图传回零梯度，另一名工作者也能完成归约。若第一名直接跳到下一步，其他进程可能在本轮等待。第三行才允许全组共同跳过。这一轮不应调用优化器更新，带动量或权重衰减的优化器即使得到零梯度也可能修改参数。

这段修正以**每个有效目标等权**为前提。若任务明确要每份文档等权，长文不应自动占更多份额。若按类别加权，先确认损失函数实际使用的分母。若注册了自定义通信钩子，要查它返回的是和还是均值，重复乘进程数会把更新放大。

累积多个微批时，分母还要覆盖同一次更新里的全部微批。例如前一批只有一个有效位置、后一批有九个，分别求均值再各乘一半，前一批那个位置的权重是后一批单个位置的九倍。可以提前数出整个累积窗口的有效位置，或先累积求和梯度，在最后一次同步后按总数缩放，再做梯度裁剪。使用 DDP 的 `no_sync()` 时，未同步微批的前向也要放进上下文，最后一个微批恢复同步。

## 做一份有反例的交接记录

沿[全书第 7.9.2 节]({{base}}/book/7-9/s2/)先核对有效目标数量，再记录已发布步号、清单版本、已消费偏移、下一批的全局出现位置和各副本的权重。先在同一规模恢复一次，再改为三个工作者，最后故意从预取位置恢复。应能明确指出第一处不一致发生在读取编号、数据变换还是更新后的参数。

如果数据切分与样本全部一致，结果仍有微小数值差异，还需检查不同归约树和算子顺序的影响。验收时分别列出逻辑样本是否完全一致、张量偏差是否在预定范围内、收敛行为是否可接受。将三项分开，才不会因容许浮点误差而放过一次真实的漏读。
