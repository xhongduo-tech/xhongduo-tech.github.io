---
title: CPU 还空着，为什么数据进程已经建不出新线程
summary: 从 Linux 控制组的任务上限追踪到线程池和 DataLoader。用两个同步屏障实测线程复用，核对主进程与加载进程的算子线程设置，再算一次滚动更新的最小余量。
points:
  - 沿控制组层级核算任务名额
  - 实测线程池重用与多个池的同时驻留
  - 区分算子并行度与操作系统线程数
src: "[Linux cgroup v2 的 PID 控制器](https://docs.kernel.org/admin-guide/cgroup-v2.html) · [pthread_create 的 EAGAIN](https://man7.org/linux/man-pages/man3/pthread_create.3.html) · [PyTorch 2.8 数据工作进程](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/utils/data/_utils/worker.py) · [PyTorch 线程环境变量](https://docs.pytorch.org/docs/2.8/threading_environment_variables.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [ai-servers/cpu-quota, ai-servers/worker-shards, ai-servers/fd-budget, ai-servers/memory-pressure]
tags: [线程池, 任务上限, cgroup v2, DataLoader, 主机诊断]
---

## 第三个副本只在发布时启动失败

服务平时运行两份副本，CPU 使用率维持在较低水平。每次滚动发布，预热中的新副本偶尔报线程创建失败。等旧进程彻底退出，再启动相同镜像又能成功。给容器增加 CPU 时间预算，现象没有明显改变。

先分开三个指标。允许一个控制组消耗多少处理器时间，允许它在哪些核心上运行，以及允许它同时拥有多少个内核任务。线程等待网络和队列时几乎不消耗处理器时间，却没有因此释放自己的任务编号。一台几乎空闲的主机仍有可能在建立下一条线程时触及限制。

## 先问谁在限制新任务

Linux cgroup v2 的 PID 控制器按内核所用的线程标识计数。通常一个四线程进程就会在这里占用四个位置，包括主线程。`pids.current` 反映该控制组及其后代当前的任务数量，`pids.max` 给出这一层的上限，`max` 表示本层没有设置有限值。

检查叶子组还不够。一次新建会同时增加它自己与所有祖先的计数。假设一个服务子组目前用了 38 个位置，上限 64，同一实例的父组用了 102 个，上限 112。父组的 102 已经包含这 38 个，不能再相加。新增任务最多只能占这两层剩余名额里的较小值，即 10 个。

{{fig:pid-chain|叶子组还剩 26 个位置，父组却只剩 10 个。父组的其他 64 个任务也会占用总额度。上一级没有本地上限，不能解除下层的限制。}}

以下把每个新增进程建模成一个主线程和若干个独立的固定线程池。所有池都达到设定规模，主线程不充当池内工作者，其余任务数保持不变。输入是构造的控制组快照，单位为内核任务数。程序不修改任何系统配置。

```python
def capacity(groups, change):
    margins = {}
    for name, used, limit in groups:
        if limit is not None:
            margins[name] = limit-used
    cap = min(margins.values(), default=float("inf"))
    return margins, cap-change

chain = [("服务",38,64), ("实例",102,112), ("上级",305,None)]
for processes, pools, threads in [(2,2,3), (2,2,2), (1,1,3)]:
    added = processes * (1 + pools*threads)
    print(added, capacity(chain, added))
print("收紧后", capacity([("服务",38,32)], 1))
```

```output
14 ({'服务': 26, '实例': 10}, -4)
10 ({'服务': 26, '实例': 10}, 0)
4 ({'服务': 26, '实例': 10}, 6)
收紧后 ({'服务': -6}, -7)
```

一次增加两个进程，每个进程两个池，每池三条工作线程，需要 14 个位置，比父组余量多 4 个。每池减到两条，理论上恰好用完 10 个位置。若启动时还要临时创建一条日志线程，仍然可能失败。最后一行演示把上限降低到当前用量以下。Linux 文档指出管理操作可以出现这种状态，不能据此认为旧任务会被主动终止。

## 服务发出八份工作，一定需要八条线程吗

先看 Python 自己管理的线程池。把四个工作项提交到同一个拥有四个工作槽位的池。每个工作项取得原生线程编号后到达第一道同步屏障，再到第二道屏障等待主线程放行。这样可以确认四个工作项曾经同时处于未完成状态，避免快速任务被一个线程连续处理，看起来像池里只有一条线程。

下面直接运行 Python 3.12.16。第一组保持同一个池，连续做两轮。第二组同时保持两个池处于打开状态，每个池两条线程，先后执行任务。等待均设置了超时，代码只创建少量本机线程。

```python
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, get_native_id

def probe(pool, n):
    barrier = Barrier(n+1, timeout=10)
    def block():
        tid = get_native_id()
        barrier.wait()
        barrier.wait()
        return tid
    tasks = [pool.submit(block) for _ in range(n)]
    barrier.wait()
    assert not any(f.done() for f in tasks)
    barrier.wait()
    return {f.result() for f in tasks}

with ThreadPoolExecutor(max_workers=4) as pool:
    a = probe(pool, 4)
    b = probe(pool, 4)
    print("每轮参与", len(a), len(b), "两轮合并", len(a | b))

with ThreadPoolExecutor(max_workers=2) as left, ThreadPoolExecutor(max_workers=2) as right:
    a = probe(left, 2)
    b = probe(right, 2)
    print("两个池", len(a), len(b), "共同编号", len(a & b))
```

```output
每轮参与 4 4 两轮合并 4
两个池 2 2 共同编号 0
```

第一组每轮都真实使用了四个原生线程编号，两轮合起来仍然只有四个。第二组的两只池没有共用工作线程。左池的任务已经完成，但池还没有退出，右池开始工作时左边的线程可以继续存活。只从正在执行的业务任务数推算线程峰值，很容易漏掉闲置池。

{{fig:pid-pools|同一线程池分两轮复用四条线程。两个独立池即使先后工作，只要尚未关闭，也可能同时保有各自的工作线程。}}

这个测试确认了所选 Python 执行器在本机的行为。原生线程编号可以在退出后复用，所以只对生命周期明确重叠的对象判断是否相同。`threading` 里的管理对象数量也不保证覆盖所有扩展库自行创建的原生线程。上线时仍要看操作系统实际计数。

## 主进程设置三条算子线程，加载器跟着用三条吗

模型宿主里还同时存在进程池和算子内部的线程池。PyTorch 2.8 的数据工作进程入口在启动时调用 `torch.set_num_threads(1)`。用本机 CPU 上的两个数据工作进程读回这个设置，就能排除「主进程线程数乘工作进程数」这一简单推断。

以下需要 Bash、Python 3.12.16 和 PyTorch 2.8.0。脚本把类定义放到临时模块里，让 spawn 模式能重新导入。数据集只读工作进程编号和 `torch.get_num_threads()`。当不使用额外工作进程时，用 −1 表示主进程。

```bash
(
set -eu
work=$(mktemp -d)
cd "$work"
if [ "$(uname)" = Darwin ]; then export GLOO_SOCKET_IFNAME=lo0; fi
cat > worker_threads.py <<'PY'
import torch
from torch.utils.data import Dataset, DataLoader, get_worker_info

class Probe(Dataset):
    def __len__(self):
        return 6

    def __getitem__(self, index):
        w = get_worker_info()
        return (w.id if w else -1, torch.get_num_threads())

if __name__ == "__main__":
    torch.set_num_threads(3)
    for workers in (0, 2):
        loader = DataLoader(Probe(), num_workers=workers, batch_size=None,
                            multiprocessing_context="spawn" if workers else None)
        print(workers, sorted({tuple(x) for x in loader}), torch.get_num_threads())
PY
python worker_threads.py
)
```

```output
0 [(-1, 3)] 3
2 [(0, 1), (1, 1)] 3
```

第一行没有独立工作进程，读取函数在主进程执行，看到的设置为 3。第二行两个工作进程都报告 1，最后一列主进程仍为 3。这个数字描述 PyTorch 算子内部的 CPU 并行设置。它不包括数据传输线程、队列辅助线程和其他库自行启动的工作者，也不保证进程此刻只有一条原生线程。

因此要把每个池的实际所有者写出来。若使用 OpenMP 或 Intel MKL，分别记录相应线程配置和实际加载的运行库。PyTorch 的环境变量说明中，MKL 的线程设置在相应场景下优先于 OMP 设置。若图像解码器还有独立线程池，仅修改这两个变量就未必改变故障。

## 让故障与证据在同一个时间窗里出现

在 Linux 预发布环境里，先从目标进程的 `/proc/<pid>/cgroup` 与挂载信息找到可观察的 cgroup v2 路径。容器命名空间可能只暴露树的一部分，需要宿主侧指标补齐父级。发布前后分别记录每一层的 `pids.current`、`pids.max` 与 `pids.events` 中 max 的增量。读取事件时确认内核版本和挂载选项，默认的子树累计与仅记录本地事件的模式不能混为一谈。

把采样点贴到新进程建立、首次解码、第一次算子调用、旧副本停止接单和旧进程退出。通过进程状态里的 Threads 以及 `/proc/<pid>/task/` 对照，区分真正退出和只是在等待。如果旧副本不再接单却保留了所有线程，发布重叠预算必须延伸到实际退出时刻。

`pthread_create` 返回 EAGAIN 也可能来自资源不足、用户级进程数限制、主机线程或 PID 上限。若控制组事件没有对应增长，应继续检查这些限制以及线程栈等内存需求。最后保持 CPU 时间配额不变，只减少一次并发预热的进程数或一个明确的线程池，核对报错位置、最高任务数和启动时延。线程能创建后若仍出现周期性停顿，再沿[CPU 配额]({{base}}/project/ai-servers/cpu-quota/)检查另一层限制。
