---
title: 四个副本映射一份权重，主机内存该算几份
summary: 直接用 PyTorch 映射临时文件，分辨张量视图、独立副本、私有写入和共享写入。再用逐页清单解释 RSS、PSS 与进程外的文件缓存。
points:
  - 检查原地操作究竟改到了哪一层
  - 从页映射手算共享分摊
  - 验证少量散写怎样触及大量页面
src: "[PyTorch 2.8 torch.from_file](https://docs.pytorch.org/docs/2.8/generated/torch.from_file.html) · [Linux mmap 共享与私有映射](https://man7.org/linux/man-pages/man2/mmap.2.html) · [Linux 进程映射的 smaps](https://man7.org/linux/man-pages/man5/proc_pid_smaps.5.html) · [Linux proc 内存字段](https://docs.kernel.org/filesystems/proc.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [ai-servers/checkpoint-loading, ai-servers/memory-pressure, ai-servers/loader-storage, ai-servers/shard-coverage]
tags: [内存映射, 写时复制, RSS, PSS, 权重加载]
---

## 四份常驻内存，为什么机器没用掉那么多

在同一台服务器上启动四个模型进程，各自打开同一份 8 GiB 权重。假设所有文件页都已驻留，每个进程各映射一遍，机器上没有其他映射使用者。逐进程查看 RSS，单看这一片区域，四行都可能接近 8 GiB。相加是 32 GiB。如果底层页面完全共享，实际被这四份映射共同使用的物理页总量却只对应 8 GiB。

现在让每个进程在自己的映射上原地修改少量参数。如果映射允许私有写入，就可能出现独立副本。逐进程的 RSS 依然是 8 GiB，系统的物理内存压力却增加了。要区分这两种状态，需要知道映射指向的文件、权限、实际驻留的页面和后续写入方式。

## 从四个字节开始

用 `torch.from_file` 建立由文件映射支持的 CPU 张量。`size` 的单位是元素数，下面特意选择一个字节的 `uint8`。每组建立两次映射，再从第一份映射取出一段普通切片和一个显式复制的张量。切片原地加 1，复制品原地加 7，同时观察第二份映射与文件内容。

本机用 Python 3.12.16、PyTorch 2.8.0 实跑。程序只操作新建的临时文件。共享写入会修改原文件，不能把示例路径直接换成生产权重。

```bash
python - <<'PY'
import tempfile
from pathlib import Path
import torch

with tempfile.TemporaryDirectory() as tmp:
    for shared in [False, True]:
        path = Path(tmp, f"{int(shared)}.bin")
        path.write_bytes(bytes([10,20,30,40]))
        def load():
            return torch.from_file(str(path), shared=shared, size=4, dtype=torch.uint8)
        first, other = load(), load()
        view, copy = first[1:3], first[1:3].clone()
        view.add_(1)
        copy.add_(7)
        print(shared, first.tolist(), other.tolist(), list(path.read_bytes()), copy.tolist())
        assert other.tolist() == list(path.read_bytes()) == load().tolist()
        assert (first.tolist() == other.tolist()) == shared
        del first, other, view, copy
PY
```

```output
False [10, 21, 31, 40] [10, 20, 30, 40] [10, 20, 30, 40] [27, 37]
True [10, 21, 31, 40] [10, 21, 31, 40] [10, 21, 31, 40] [27, 37]
```

每行依次是共享开关、第一份映射、第二份映射、从路径读取的文件和复制张量。私有写入改变了第一份映射里的 20 与 30，第二份映射和文件仍然保留原内容。共享写入则能从其他映射和文件读取相同变化。复制品在两次实验中都是 27 和 37，与原映射后来的写入相互独立。

{{fig:mapped-views|第一份映射的视图与它共用存储，复制品另有存储。私有写入只改变这一侧的可见数据，共享写入影响第二份映射和文件。}}

这个程序在同一进程中建立两次独立映射，验证的是内容可见性。它没有测跨机共享、文件崩溃持久性或 GPU 数据迁移。刚写入的字节能从路径读回，也不足以证明设备断电后一定保留。共享映射下若多方同时写入，还需要单独定义同步和发布协议。

## RSS 为什么不告诉你共享率

RSS 关心某个进程映射里有多少页面当前驻留。PSS 则把每个驻留页面按它被映射的次数分摊，再累加到对应的映射。下面做一个理想化的小账本，只考虑两进程、每进程每页一个映射、全部驻留且页大小相同，忽略系统其他使用者。

起始两边都看到 A、B、C、D 四个物理页。进程 0 在私有映射上改写 B，映射切到自己的 b。此时 A、C、D 三页共享，另有 B、b 两页各自只被一个进程使用。每个进程的 RSS 仍为四页，PSS 却从两页变成三乘一半再加一，等于 2.5 页。

{{fig:mapped-rss|两边都访问四个位置。只有进程 0 私有改写 B 后，PSS 合计增加一页。两边分别改写不同位置时，合计再增加一页。}}

标准库程序把每个字母当作物理页身份，大小写不同代表不同页面。所有 PSS 按精确分数求和，每次都断言合计等于当前被映射的不同物理页数。最后两行另做一个散写算例。

```python
from collections import Counter
from fractions import Fraction as F

def sample(groups):
    counts = Counter(v for row in groups for v in row)
    rss = [len(row) for row in groups]
    pss = [sum(F(1, counts[p]) for p in row) for row in groups]
    assert sum(pss) == len(counts)
    return rss, [float(x) for x in pss], len(counts)

for rows in [[list("ABCD")]*2, [list("AbCD"), list("ABCD")],
             [list("AbCD"), list("AxCD")], [list("AbCD"), list("ABcD")]]:
    print(sample(rows))

for width in (4096, 16384):
    pages = {offset//width for offset in range(0, 1024*1024, 4096)}
    print(width, len(pages), len(pages)*width)
```

```output
([4, 4], [2.0, 2.0], 4)
([4, 4], [2.5, 2.5], 5)
([4, 4], [2.5, 2.5], 5)
([4, 4], [3.0, 3.0], 6)
4096 256 1048576
16384 64 1048576
```

第三种情况很值得单独看。两个进程都私有改写了同一位置，各自得到 b 与 x。此时原文件中的 B 已经不再被这两份映射引用，被映射的物理页总数仍为五。原先的 B 却有可能继续留在文件页缓存里，作为可以被内核回收的干净页。仅用这两行 PSS 相加，也不能解释整台机器的每一个物理页。

第四种情况两个进程改写不同位置，原来的 B 仍被第二个进程读取，原来的 C 也仍被第一个进程读取。所有旧页继续参与映射，新增两页，合计为六。同样是两个进程、每边一次写入，改在相同位置还是不同位置就能改变这份账本。

## 只改 256 个字节，也可能碰到一整兆字节的页面

程序最后假设一段 1 MiB 区间起点按页对齐，从零开始每隔 4096 字节写一个字节。共 256 次修改。按 4 KiB 页面算，每次落在不同页上，一共触及 256 页。换成 16 KiB 页，四次才跨一页，仍然触及全部 64 页。

若原先这些页全部共享，第一次私有写入都需要取得独立页面，那么被触及的总页容量达到 1 MiB。若把同样的 256 个字节集中写到区间开头，只会触及一页。这个算式只描述地址覆盖范围，不能据此断言某个内核必然发生 256 次缺页或复制 1 MiB。页面是否已私有、页大小、映射方式和透明大页行为都会改变结果。

这正是排查权重转换时值得记录的细节。少量标量分散在每个通道或每个分片的不同位置，即使写入字节很少，也可能触发大量私有化。反过来，完整创建新张量会有明确的额外存储需求，却可能让只读权重继续在多个副本之间共享。应同时核对峰值和长期常驻量。

## 在服务器上验证这份账本

选择一份只读测试权重，先由一个进程加载并实际触及相同位置，再增加第二个独立映射。Linux 上按 `/proc/<pid>/smaps` 的设备、文件节点、路径与偏移定位目标区域。记录 Size、Rss、Pss、Shared_Clean、Private_Dirty 和 Anonymous。私有干净页并不自动代表已经写过，只有一个进程映射的文件页也可能被单独计入。

然后在隔离的私有副本做两组数量相同的写入，一组连续、一组稀疏。比较相同访问范围下的 PSS 与私有脏页增量。若变化在第一次触页时已经发生，先排除只是把以前没驻留的页读进来。若只在原地更新后出现，继续追踪是模型转换、参数合并还是额外拷贝创建了新存储。

最后将进程视角和[容器内存压力]({{base}}/project/ai-servers/memory-pressure/)放在同一采样窗口看，保留文件缓存、匿名页、主机暂存和设备显存的不同口径。四个进程映射同一份主机文件，不能推出四张卡也会共用一份设备权重。要回答实际容量问题，必须逐层核实哪些字节仍然共享，哪些已经在新的存储中有了自己的副本。
