---
title: 异步分布式存档：提交、暂存和可恢复之间隔了几步
summary: 把 PyTorch DCP 的两次等待放回训练时间线，复现参数被提前覆盖的混合快照，估算主机暂存和落盘吞吐，再用缺分片演练决定哪个版本可以恢复。
points:
  - 区分暂存完成与写出完成
  - 快照一致性和主机预算
  - 坏存档、发布记录与回读
src: "[PyTorch 官方异步检查点教程](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html) · [DCP 2.8 保存入口](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/checkpoint/state_dict_saver.py) · [DCP 2.9 暂存与响应对象](https://docs.pytorch.org/docs/2.9/distributed.checkpoint.html) · [2.8 的异常定义](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/distributed/checkpoint/api.py) · [Python Future](https://docs.python.org/3.12/library/concurrent.futures.html#future-objects)"
verified: 2026-12-27
updated: 2026-12-27
math: false
ran: Python 3.12.16
see_also: [ai-servers/checkpoint-loading, ai-servers/memory-pressure, ai-servers/io-depth, ai-servers/numa-transfer]
tags: [PyTorch, DCP, 检查点, 异步暂存]
---

## 最新的目录，能不能作为恢复点

训练作业在第 420 步中断。共享存储里有三个目录，分别写着 300、400、420。最后一个目录刚刚创建，里面只有部分文件。400 的文件数量看起来完整，恢复后第一步损失却与没有中断的对照明显不同。究竟应该从哪一步接着跑？

只看目录名无法回答这个问题。设备上的张量还在变化，后台线程正在搬运数据，分布式写入还要等待其他进程。文件出现在目录中、保存调用返回、检查点可被另一组进程完整读回，是不同的事件。一个能用来恢复的版本需要同时通过两类检查，**里面的数据是否对应同一次逻辑更新，以及承诺的内容是否真的写到了指定后端。**

这也和推理交付有关。训练检查点可能包含优化器和训练专用状态。若推理流水线从中抽取权重，应该首先使用经过验证的源版本，再单独核对分片转换、分词器与模型配置。完成 DCP 存档不能自动推出它已经是可直接加载的推理制品。

## 两次等待守住两个边界

PyTorch 的分布式检查点工具 DCP 支持异步保存。官方教程里，常规异步保存把数据写出交给后台处理，准备暂存数据的步骤仍可能占用调用线程。使用支持异步暂存的 `DefaultStager` 时，教程给出一个返回 `AsyncSaveResponse` 的示例，分别暴露 `staging_completion` 与 `upload_completion`。官方教程将 `async_stager` 参数与 `DefaultStager` 标为 PyTorch 2.9 引入。下文实测用 2.8.0 的默认文件系统写入器，拿到的是单个 Future，不能直接访问这两个字段。

第一道边界是暂存完成。后台正在把将要保存的状态转成与训练写入隔离的副本。在完成之前，不允许下一次更新覆盖它仍需读取的内容。官方示例把等待放在下一轮反向计算之后、`optimizer.step()` 之前，以便让设备到主机的拷贝与一部分计算重叠。

这条放置规则取决于实际的写入点。某个模块在前向中更新运行统计、训练代码原地修改了缓冲区，或数据迭代器已经推进时，等到优化器更新之前可能太晚。把模型、优化器、调度器、随机状态和数据游标逐一列出，找出每一项第一次可能被下一轮改写的时刻。需要提前复制的状态必须在那个时刻前隔离。

第二道边界是写出完成。即使暂存已经安全，后台还要序列化、写入并完成存储后端对应的保存协议。教程通过等待上一次的 `upload_completion.result()` 控制在途检查点数量，并在最终退出前等待最后一次保存。必须处理异常，不能仅看 Future 已经结束就登记成功。使用 `DefaultStager` 时还应在最后一次写出结束后关闭它，按版本文档调用 `close()` 或用上下文管理器管理资源。至于写成功后断电、跨区域故障能否恢复，还取决于文件系统和存储服务的持久化保证。

{{fig:checkpoint-stages|设备参数最早能在暂存隔离后更新。下一次保存能否复用缓冲、何时可以对外发布，则还要看后台写出和应用的验证流程。}}

## 制造一个文件齐全的坏快照

假设两个逻辑分片都在第 400 步完成更新。第一个分片已经复制到主机，第二个还在排队。第 401 步原地更新两个分片，随后第二个分片才被复制。两个文件可能都成功落盘，内容却来自不同训练步。检查文件数量或验证每个文件的字节完整性，都不能单独发现这个错误。

下面用两个可变列表模拟设备上的状态。它不依赖 PyTorch，也没有并发不确定性。我们显式安排读写顺序，保证每次都能触发这个竞态。每个分片里除了一个模型值，还保存用于测试的逻辑步号。真实张量通常没有这个冗余字段，需要用应用清单和恢复试验补上。

```python
def stage(wait):
    live = [[400, 17], [400, 51]]
    saved = {0: tuple(live[0])}
    if wait:
        saved[1] = tuple(live[1])
    for item in live:
        item[0] += 1
        item[1] += 2
    if not wait:
        saved[1] = tuple(live[1])
    return saved

def complete(step, saved):
    return set(saved) == {0, 1} and all(
        s == step for s, value in saved.values())

versions = {
    300: {0: (300, 12), 1: (300, 38)},
    400: stage(False),
    420: {0: (420, 20)},
}
print("未等待", versions[400])
print("等待后", stage(True))
print("候选恢复步", max(s for s, v in versions.items() if complete(s, v)))
assert complete(400, stage(True))
assert not complete(400, versions[400])
assert not complete(420, versions[420])
```
```output
未等待 {0: (400, 17), 1: (401, 53)}
等待后 {0: (400, 17), 1: (400, 51)}
候选恢复步 300
```

这段程序只检查两个特定不变量，不是通用的 DCP 检验器。分布式保存时，一个逻辑张量可以跨多个进程，一台设备可以写出多份文件，部分内容也可能由指定进程统一保存。恢复端应该依据保存计划与元数据描述的逻辑内容核对覆盖，不能指望每个进程都对应一份同名文件。

## 两次任务都显示完成，只有一次写成功

用一个已有的普通文件占住本应创建目录的位置。这样无需拔盘、改权限或填满存储，就能稳定触发一次失败。另一份存档写到同一临时目录下的新路径，作为正对照。两次都只保存一个步号。

以下在 Python 3.12.16、PyTorch 2.8.0 的 CPU 环境运行，没有初始化进程组。框架会提示按单进程执行。用终端运行整段命令，临时目录在实验结束时自动清理。

```bash
python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import torch.distributed.checkpoint as dcp

with TemporaryDirectory() as root:
    for ok in [True, False]:
        path = Path(root) / ("valid" if ok else "blocked")
        if not ok:
            path.write_text("regular file")
        state = {"step": torch.tensor(400)}
        job = dcp.async_save(state, checkpoint_id=path)
        try:
            job.result(timeout=30)
        except dcp.CheckpointException:
            assert not ok and job.done()
            print("写出失败", job.done(), "拒绝发布")
        else:
            check = {"step": torch.tensor(-1)}
            dcp.load(check, checkpoint_id=path)
            assert ok and check["step"].item() == 400
            print("写出成功", job.done(), "读回", check["step"].item())
PY
```

```output
写出成功 True 读回 400
写出失败 True 拒绝发布
```

两行的 `True` 都是 `done()` 的返回值。失败的任务同样已经结束，只有取回结果时才能在这条路径上看到写出异常。PyTorch 2.8.0 的 `CheckpointException` 直接继承 `BaseException`，仅写 `except Exception` 捕获不到它。这里按已知异常类型处理反例，其他错误继续抛出，避免把无关故障算成实验通过。

如果等待超时，只说明调用方到时还没有拿到结果，后台工作仍可能继续。不要据此覆盖同名路径、复用写出缓冲或发布新版本。实际作业需要为每次尝试分配不同标识，在控制器确认任务终态后再清理。这个单进程实验没有覆盖同伴进程失联，也没有测量暂存与训练重叠的收益。

## 为什么异步保存最后还是会卡住

设一台主机上有四个进程，每个进程实际暂存 6 GiB。一次检查点的主机副本就要 24 GiB。若两次请求的暂存期重叠且各自持有完整副本，仅这些缓冲就可能达到 48 GiB，尚未计算序列化临时空间、应用堆和操作系统缓存。长期复用锁页缓冲可以降低反复申请成本，却也意味着这部分内存可能一直被占用。

如果这台机器分到的持续写出带宽是 2 GiB/s，每次 24 GiB 至少需要 12 秒。训练每 8 秒触发一次保存，平均输入为每秒 3 GiB。即使后台从不空闲，每轮也会多出 8 GiB 未写完的数据。允许无限并发只能把等待暂时搬进内存。限制为一次在途，下一次请求就可能在前一份完成前遇到背压。

{{fig:checkpoint-backlog|每轮新增 24 GiB 数据，八秒内只写走 16 GiB。若不限制在途请求，连续三个周期末仍分别积压 8、16、24 GiB。}}

把暂存时长、训练可重叠时间和存储写出时间分开记录。若暂存需要 900 毫秒，到下一次参数修改前只有 600 毫秒的独立计算，至少有 300 毫秒会挡在更新前。若设备拷贝和训练本身争用内存带宽，还要比较打开保存前后的计算时长。沿[全书第 7.7.3 节的等待分析]({{base}}/book/7-7/s3/)追踪最慢参与者，单看主进程的 API 返回时间很容易漏掉同步等待。

## 做一次真正的恢复验收

为每次保存分配独立版本目录。等参与者完成保存协议，核对预期的状态种类和版本信息，再由应用发布候选记录。发布操作必须使用目标存储支持的一致性语义，不能把本地文件重命名的行为直接套到对象存储上。保留上一份已验证版本，直到新版本通过独立读回。

在测试环境里分别模拟暂存阶段中断、写出缺一个分片、保存完成却未更新候选记录。启动一组全新的恢复进程，从明确发布的版本读取模型、优化器和数据位置。固定下一批数据及随机条件，与不中断的对照运行比较下一步损失、关键参数和更新后的学习率。允许的数值偏差要结合并行布局和计算精度预先确定。

最后检查失败路径。若最新候选读取异常，日志必须能指出缺少或不一致的状态，以及退回到哪一份已验证存档。把真正能恢复的步号与训练最新步号之差写进监控。让保存调用很快返回很有价值，但只有这条差值能回答机器突然失去时，团队究竟要重算多少工作。
