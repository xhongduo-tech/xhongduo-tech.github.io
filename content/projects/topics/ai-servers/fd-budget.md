---
title: 模型加载到一半，为什么连下一只文件都打不开
summary: 让临时子进程主动触及自己的文件描述符上限，再重放两组加载窗口。比较 288 份小张量的底层存储，查清文件数、字节数与同时持有的句柄为何会分离。
points:
  - 复现进程级 EMFILE 并区分系统级限制
  - 按资源存活区间计算同时持有峰值
  - 核对多进程传递张量的共享方式
src: "[Linux getrlimit 与 RLIMIT_NOFILE](https://man7.org/linux/man-pages/man2/getrlimit.2.html) · [Linux open 错误码](https://man7.org/linux/man-pages/man2/open.2.html) · [Python resource](https://docs.python.org/3.12/library/resource.html) · [PyTorch 2.8 多进程共享策略](https://docs.pytorch.org/docs/2.8/multiprocessing.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [ai-servers/loader-storage, ai-servers/checkpoint-loading, ai-servers/pid-pressure]
tags: [文件描述符, 主机诊断, EMFILE, 多进程, PyTorch]
---

## 文件只有几十个，错误却说打开太多

服务刚启动时只打开一套权重分片，健康检查也能正常响应。开始预取第二套权重后，先在加载器里出现 `Too many open files`，接着一条与模型文件无关的连接也失败了。重启后恢复一段时间，提高预取并发后再次出现。

操作系统向进程发放文件描述符，描述符表里除了普通文件，还可能有套接字、管道以及共享存储的句柄。一个文件可以被多次打开，一次打开的描述符也能被复制。目录里有多少路径、累计打开过多少次、故障瞬间还拿着多少描述符，三个数字回答不同的问题。

在 Linux 上，`RLIMIT_NOFILE` 的软限制规定了新分配的文件描述符编号上界，允许的编号小于该值。`open` 遇到进程级限制会返回 EMFILE，系统范围的打开文件限制则对应 ENFILE。先保存具体错误码和报错进程，别只依据一行翻译后的错误文本。

## 让一个临时进程走到边界

下面在 macOS 的 Python 3.12.16 上实跑，仅需支持 `resource.RLIMIT_NOFILE` 的 Unix 环境。父进程启动一个独立 Python 子进程，把**子进程自己**的软限制降为 16，硬限制保持原值。程序只重复打开系统空设备，循环有明确上界，结束后所有句柄都会释放。若原限制已低于 16，应先换到适合实验的隔离环境。

第一组连续执行两百次打开和关闭。第二组每开一次都保存描述符，直到系统拒绝下一次打开。随后只放回一个名额，立即再试一次。

```python
import resource
import subprocess
import sys

code = """
import errno, os, resource
kind = resource.RLIMIT_NOFILE
soft, hard = resource.getrlimit(kind)
assert soft == resource.RLIM_INFINITY or soft >= 16
resource.setrlimit(kind, (16, hard))
held = []
for _ in range(200):
    fd = os.open(os.devnull, os.O_RDONLY)
    os.close(fd)
print("及时关闭通过")
try:
    for _ in range(16):
        held.append(os.open(os.devnull, os.O_RDONLY))
except OSError as exc:
    assert exc.errno == errno.EMFILE
    print("保持打开", len(held), errno.errorcode[exc.errno])
    old = held.pop()
    os.close(old)
    next_fd = os.open(os.devnull, os.O_RDONLY)
    print("编号重用", old == next_fd)
    os.close(next_fd)
finally:
    for fd in held:
        os.close(fd)
"""
before = resource.getrlimit(resource.RLIMIT_NOFILE)
r = subprocess.run([sys.executable, "-I", "-S", "-c", code],
                   text=True, capture_output=True, check=True)
print(r.stdout.rstrip())
print("父进程未改变", before == resource.getrlimit(resource.RLIMIT_NOFILE))
```

```output
及时关闭通过
保持打开 13 EMFILE
编号重用 True
父进程未改变 True
```

在本机子进程中，标准输入、输出和错误三个位置已被占用，另外拿到 13 个描述符后触及软限制。父进程的设置没有变化。相同编号可以在关闭后被重新使用，说明排查日志还要带上获取与关闭的时间，不能仅凭编号认定两个观测指向同一个对象。

实际服务可能继承额外文件、监听套接字和日志输出，剩余数量会不同。即使脚本和容器镜像相同，调度器、启动服务与交互式终端也可能给出不同限制。应查询报错进程自己的有效值。

{{fig:fd-table|子进程把自身软限制设成 16，已有三个标准描述符。关闭其中一个后来获得的句柄，下一次打开又能复用该位置。两百次及时关闭不需要两百个槽位。}}

## 故障只持续了一个时间格

设一台加载进程在整个测试期间持有 30 个长期描述符。两批权重各要打开 16 个分片，在第 14 个时间单位又要临时建立 6 个交接句柄。把本例中的进程软限制设想为 64。先忽略达到上限后的拒绝行为，计算应用请求的峰值需求。

用左闭右开的区间记录每组资源的持有期。在起点增加、终点扣除，把同一时刻的净变化合在一起。示例假设同一刻交接时先执行释放，再获取新资源。若真实程序先开后关，同一时间戳下还要保存更细的顺序。

```python
from collections import Counter

def high_water(intervals):
    changes = Counter()
    for start, end, count in intervals:
        assert start < end
        changes[start] += count
        changes[end] -= count
    total = 0
    out = []
    for t in sorted(changes):
        total += changes[t]
        out.append((t, total))
    return out, max(n for _, n in out)

server = [(0, 30, 30), (3, 15, 16), (11, 24, 16), (14, 17, 6)]
for batches in [server, [*server[:2],(15,24,16),server[3]]]:
    print(high_water(batches))
```

```output
([(0, 30), (3, 46), (11, 62), (14, 68), (15, 52), (17, 46), (24, 30), (30, 0)], 68)
([(0, 30), (3, 46), (14, 52), (15, 52), (17, 46), (24, 30), (30, 0)], 52)
```

第一组在第 14 个时间单位需要 68 个，直到 15 才降到 52。实际受限进程无法完整拿到这 68 个，采到的峰值也可能始终不超过 64。把第二批起点从 11 移到 15，其他数量和释放时刻不变，最大需求就降到 52。推迟第二批可能增加加载延迟，要在同一条启动时间线上核对收益与代价。

{{fig:fd-window|第一组两批分片在交接阶段同时存活，额外六个句柄把需求推过 64。第二组延后第二批的开始，重叠消失。数值是应用计划需求。}}

单次越线并不证明存在泄漏。若每轮工作结束都回到同一基线，重点检查预取深度与交接重叠。如果空闲基线逐轮上升，才进一步沿异常退出、取消或对象引用查找没有释放的资源。大幅延长采样间隔，会把这里短暂出现的尖峰直接跳过去。

## 同样 9 KiB 数据，可能有多少份底层存储

PyTorch 2.8 的多进程文档描述了 CPU 张量的共享策略。`file_descriptor` 方式在传递共享存储时会保留描述符，许多相互独立的小存储可能同时占据大量位置。文档也说明 macOS 不支持这一方式。本机能直接验证底层存储数量和可用策略，不能把这些数字声称为 Linux 进程实测的描述符消耗。

下例创建 12 批、每批 24 个张量，每个只有 8 个单精度元素。第二组在批内先打包，再拆为视图。第三组反复引用第一批作为对照。所有张量在统计时都保持存活，避免释放后地址重用。

```bash
python - <<'PY'
import torch
from torch.multiprocessing import get_all_sharing_strategies

def stats(batches):
    flat = [x for group in batches for x in group]
    unique = {x.untyped_storage().data_ptr(): x.untyped_storage() for x in flat}
    return len(flat), len(unique), sum(s.nbytes() for s in unique.values())

x = [[torch.zeros(8) for _ in range(24)] for _ in range(12)]
y = [list(torch.stack(g).unbind()) for g in x]
print("独立对象", stats(x))
print("打包再分视图", stats(y))
print("重复引用", stats([x[0]]*12))
print("可选共享方式", sorted(get_all_sharing_strategies()))
PY
```

```output
独立对象 (288, 288, 9216)
打包再分视图 (288, 12, 9216)
重复引用 (288, 24, 768)
可选共享方式 ['file_system']
```

前两组都给应用 288 个张量，底层数据同为 9216 字节，独立存储却从 288 份变成 12 份。第三组仍然列出了 288 个引用，实际只指向 24 份。最后一行是本机支持的共享方式，Linux 环境可能还列出 `file_descriptor`。要定位真实进程，可另查 `torch.multiprocessing.get_sharing_strategy()`。

批内打包会引入复制与临时峰值，切成视图后还可能让整批存储被某个迟迟没释放的小对象拖住。[底层存储实验]({{base}}/project/ai-servers/loader-storage/)展示了这个反方向的问题。应对照同一吞吐目标，记录独立存储数、共享空间和句柄峰值，避免只把压力转移到主机内存。

## 把报错对应到具体持有者

在 Linux 的受控测试中，可以读取目标进程的 `/proc/<pid>/limits` 和 `/proc/<pid>/fd/`，按普通文件、套接字、管道与共享对象分类计数。分别在预取前、批次重叠、队列排空和取消后取样。调度进程、数据工作进程与模型进程各有自己的描述符表，不能把它们相加后直接与一个进程的软限制比较。

最后做三次对照。保持数据总量不变，只减少同时在途的批数。保持批数不变，只合并小存储。再主动取消加载，检查句柄是否回到稳定基线。记录峰值、启动时间和失败位置，确认故障随哪一个因素移动。更换共享方式或提高进程限制之前，还要单独核对主机级文件资源和共享存储清理机制。
