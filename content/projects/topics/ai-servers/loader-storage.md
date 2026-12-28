---
title: 交付五批数据只有 160 KiB，为什么共享内存却可能要 80 MiB
summary: 从两段连续切片追到它们背后的整块存储。对比保留视图、分别复制和合并组批，再把工作进程、预取与训练器仍持有的批次放进同一份容量表。
points:
  - 测量逻辑张量与底层存储
  - 计算共享空间和对象数量
  - 在容器中区分共享区、文件描述符与主机内存
src: "[PyTorch 2.8 存储与视图](https://docs.pytorch.org/docs/2.8/storage.html) · [进程间张量共享策略](https://docs.pytorch.org/docs/2.8/multiprocessing.html) · [DataLoader 的预取实现](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/utils/data/dataloader.py) · [Linux tmpfs](https://docs.kernel.org/filesystems/tmpfs.html) · [Docker 的运行参数](https://docs.docker.com/engine/containers/run/)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [ai-servers/worker-shards, ai-servers/memory-pressure, ai-servers/cpu-quota, ai-servers/io-depth]
tags: [共享内存, DataLoader, 张量视图, 容器, 文件描述符]
---

## 截取一小段，谁还留着整个录音

语音训练器从长录音中取两个相邻片段，每段只有 256 个单精度采样点。开发者保留这两段张量，删掉对原始录音的引用，再把结果交给训练进程。按每个数 4 字节计，两份结果加起来才 2048 字节。把加载器的工作进程数从一提高到四，容器却开始报告工作进程异常退出，GPU 显存仍然很空。

先明确交接方式。本文考察的是自定义组批逻辑直接返回 CPU 张量列表，列表里保留原有切片。如果默认组批已经将等长片段堆叠到一块新存储，交付出去的对象会不同。排查时要在 `collate_fn` **之后**检查实际返回结构，不能只在数据集的取样函数里看形状。

张量由类型、形状、步幅、偏移等信息描述。真正存放数值的存储对象可以被多个张量共享。下图故意让两个片段有一部分重叠，更容易区分「逻辑上算了几次」和「底层保留了几份」。

{{fig:storage-views|一份 1 MiB 的缓冲里，两段视图分别从第 512、640 个元素开始。两个张量的首地址不同，但都依赖同一份存储。下半图只放大相关区间。}}

## 用真实张量检查一次存储

以下实验使用 Python 3.12.16 与 PyTorch 2.8.0，在 CPU 上构造一个大小为 1 MiB 的数组。每行的三项分别为按张量累加的逻辑字节、去重后的底层存储字节、不同存储对象数量。所有张量同时存活，且都是同一进程内的非空 CPU 张量。这里用存储地址做短时去重，不能拿它跨进程认同一个对象，也不应拿它跟踪释放后的地址复用。

```bash
python - <<'PY'
import torch

def ledger(xs):
    owners = {}
    for x in xs:
        s = x.untyped_storage()
        owners[s.data_ptr()] = s.nbytes()
    return (sum(x.numel() * x.element_size() for x in xs),
            sum(owners.values()), len(owners))

buf = torch.arange(1024 * 256, dtype=torch.float32)
a = buf[512:768]
b = buf[640:896]
assert a.data_ptr() != b.data_ptr()
assert a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
for label, xs in [("切片", [a, b]), ("连续", [a.contiguous(), b.contiguous()]),
                  ("独立", [a.clone(), b.clone()]), ("合并", [torch.stack([a, b])])]:
    print(label, ledger(xs))
assert ledger([a, b]) == (2048, 1048576, 1)
assert ledger([torch.stack([a, b])]) == (2048, 2048, 1)
PY
```

```output
切片 (2048, 1048576, 1)
连续 (2048, 1048576, 1)
独立 (2048, 2048, 2)
合并 (2048, 2048, 1)
```

这个实验有三个容易看错的地方。

1. 两份切片都已连续，`contiguous()` 可以直接返回原来的张量。连续只描述当前视图如何遍历内存，无法保证它拥有恰好够用的独立存储。
2. 两个视图的逻辑大小合计 2048 字节。若只数不重复的采样点，两个区间的并集只有 384 个元素，共 1536 字节。可保留这两个视图仍会让 1048576 字节的底层缓冲存活。三个数都正确，回答的问题不同。
3. 分别 `clone` 与统一 `stack` 都让新结果不再依赖整条原始录音。前者生成两份小存储，后者在这个例子中只需一份。若下游依赖视图之间的原地修改联动，改成拷贝会改变行为，必须测试结果语义。

PyTorch 的进程间张量传递会处理底层存储与视图信息。要进一步确认一次传送会带出哪些对象，可以沿该版本的[张量归约与重建代码](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/multiprocessing/reductions.py)查看 CPU 路径。上面的输出只度量存储，没有测量内核分配、跨进程搬运或容器的实际峰值。

## 一份暂存预算怎样从 48 MiB 走到 80 MiB

每一批从 16 份互相独立的 1 MiB 录音中各取上述两个片段。假设不同批次之间也不共享底层缓冲。此时逻辑大小为 32 KiB，保留的底层存储为 16 MiB。设置两个工作进程，每个预取两批。若四批都完成并等待消费，而训练器还持有上一批，就会同时出现五批数据。

`prefetch_factor` 与工作进程数的乘积是调度在途任务时的一项限制。它既不保证所有这些任务已经完成，也不包括训练器额外保留的所有旧引用。下面模拟一个特定的高水位场景，按等待交付和消费端持有的批数相加。输出的四项分别是存活批数、逻辑 KiB、存储 KiB、独立存储对象数。

```python
def budget(workers, prefetch, held, mode):
    pairs = 16
    logical = pairs * 2 * 1024
    if mode == "views":
        stored, handles = pairs * 2**20, pairs
    elif mode == "clones":
        stored, handles = logical, pairs * 2
    elif mode == "stack":
        stored, handles = logical, 1
    else:
        raise ValueError(mode)
    live = workers * prefetch + held
    return live, live * logical // 1024, live * stored // 1024, live * handles

for w, p, keep, mode in [(2, 1, 1, "views"), (2, 2, 0, "views"),
                         (2, 2, 1, "views"), (2, 2, 1, "clones"),
                         (2, 2, 1, "stack")]:
    print(w, p, keep, mode, budget(w, p, keep, mode))
```

```output
2 1 1 views (3, 96, 49152, 48)
2 2 0 views (4, 128, 65536, 64)
2 2 1 views (5, 160, 81920, 80)
2 2 1 clones (5, 160, 160, 160)
2 2 1 stack (5, 160, 160, 5)
```

{{fig:storage-live|每个长方块代表一批保留的底层存储。假设共享区总额为 64 MiB，四批已经用完净空间，第五批来自消费端没有释放的上一份引用。}}

五批视图合计 160 KiB，背后却挂着 80 MiB 的存储。逐条复制把净字节降下来了，但同时存活的小存储数增到 160。批内一次堆叠让这个数降到 5。对象数可提示句柄压力，不能直接等同于某个进程打开的文件描述符数。内核还会按页分配，元数据、映射、通信队列及同时存在的新旧副本都会影响峰值。

反过来，若所有批次都从同一份共享大缓冲切出，简单把单批存储乘五会重复计费。将五个批次放入同一轮去重，检查是否仍有五组独立所有者。若片段改成私有副本，还要确认原始录音在加载者的缓存里是否仍然存活。问题可能只是从共享区转移到工作进程的私有内存。

## 区分三种限制

Docker 运行参数文档说明，在该环境未指定共享区大小时，默认值为 `64m`。其他容器运行时、挂载和编排策略可能不同。不要从示例反推线上配置。下面是 Linux 容器里的只读核查路径，本机 macOS 未测这些 Linux 指标。

| 观察对象 | 首先查什么 | 还不能下的结论 |
| --- | --- | --- |
| 共享内存挂载 | 在目标挂载命名空间查看 `df -h /dev/shm`，同步量使用量与挂载上限 | 进程收到总线错误并不能单独证明共享区已满 |
| 文件描述符 | 对照进程自己的 `/proc/PID/limits` 与 `/proc/PID/fd` 下的实时数量 | 登录终端的软上限未必是目标进程的上限 |
| 主机与容器内存 | 对照相应控制组的 `memory.current`、`memory.events` 与等待压力 | 扩大共享区容量不会凭空增加可用物理内存 |

Linux 常见的 `file_descriptor` 策略会为被共享的存储保留文件描述符。macOS 不支持这种策略。改用 `file_system` 也需要共享内存，并要考虑异常退出后的清理。若问题来自存储数量，先比较少量大存储与许多小存储的效果，再判断是否需要改变共享配置。控制组的分层归因见[主机内存压力]({{base}}/project/ai-servers/memory-pressure/)。

## 一次只改变一个归因条件

固定样本出现编号、每批数量与预处理结果。先把每个工作进程的预取因子从 2 降为 1，记录高水位与训练步等待。随后恢复预取，仅将切片列表改为堆叠，核对样本内容与顺序。最后保持堆叠，检查消费端是否把整批张量追加到日志、指标或历史缓存。若保留批数随步号持续增长，降低预取只能延后失败。

验收同时看训练吞吐、样本一致性、共享区余量、描述符高水位和主机内存。若停用多进程后问题消失，它只说明故障与这条数据路径有关。剩下的工作是找出哪一份引用跨过了原本应该释放的边界。
