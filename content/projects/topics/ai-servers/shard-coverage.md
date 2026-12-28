---
title: 写入量和文件长度都够了，权重分片怎么还缺一段
summary: 实际向临时分片做乱序写入、重复写入与错版本写入。按完成区间恢复有效覆盖，再在打开文件上移除旧路径，说明为何清理目录后仍能读出旧内容。
points:
  - 区分传输总量、逻辑长度和有效覆盖
  - 根据已完成写入求缺口
  - 验证路径变化与打开句柄的不同寿命
src: "[Python 3.12 文件偏移读写](https://docs.python.org/3.12/library/os.html) · [Linux lseek 与文件空洞](https://man7.org/linux/man-pages/man2/lseek.2.html) · [Linux stat 块数](https://man7.org/linux/man-pages/man3/stat.3type.html) · [Linux unlink](https://man7.org/linux/man-pages/man2/unlink.2.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [ai-servers/checkpoint-loading, ai-servers/checkpoint-publish, ai-servers/mapped-weights, ai-servers/storage-io]
tags: [权重分片, 并发下载, 断点恢复, 稀疏文件, 磁盘占用]
---

## 一份已经显示百分之百的分片

一份权重被拆成三段并行读取。第一段成功后，完成通知在重连中丢了，调度器重发了第一段。第三段也顺利写入，第二段仍然缺失。这时加载器看到累计成功写入量已经等于期望长度，文件大小也完全正确，于是提前把分片交给了模型。

这种错误有一个很简单的实验，不需要真正的大文件。准备十二个字节，约定每四个字节是一段，第一段全为 A，第二段全为 B，第三段全为 C。比较相同的三次写入能产生多少种最终内容。

## 让每一次写入自己携带偏移

在 Python 3.12.16 的 Unix 环境中，用 `os.pwrite` 向指定偏移写入，不依赖共享文件游标。每次调用返回实际写入的字节数。读回时用 `os.pread`，明确从偏移零开始。下面只在临时文件上执行，三轮开始前都把文件截到零长。

第一轮重复写第一段。第二轮调换顺序，但写齐三个不同位置。第三轮三个位置都写完整，中间一段却来自错误的版本。

```python
import os
import tempfile

reference = b"AAAABBBBCCCC"
with tempfile.TemporaryFile() as fp:
    for jobs in [[(0,b"AAAA"),(0,b"AAAA"),(8,b"CCCC")],
                 [(8,b"CCCC"),(0,b"AAAA"),(4,b"BBBB")],
                 [(0,b"AAAA"),(4,b"XXXX"),(8,b"CCCC")]]:
        fp.truncate(0)
        total = sum(os.pwrite(fp.fileno(), data, pos) for pos, data in jobs)
        size = os.fstat(fp.fileno()).st_size
        actual = os.pread(fp.fileno(), size, 0)
        print(total, size, actual, actual == reference)
```

```output
12 12 b'AAAA\x00\x00\x00\x00CCCC' False
12 12 b'AAAABBBBCCCC' True
12 12 b'AAAAXXXXCCCC' False
```

前三列分别为累计写入量、当前文件长度和实际内容。第一轮末次写入从位置 8 开始，一直延伸到 12，逻辑长度自然达到 12。中间四个未写位置读回为零。第三轮虽然每一段都有字节，却无法通过与已知参考内容的比较。只有第二轮符合全部条件。

{{fig:shard-overlap|三条路径各写十二个字节。第一行在相同偏移重复写，第二行乱序但完整，第三行覆盖完整却混入另一份内容。}}

示例每次写入只有四个字节，本机全部一次完成。真实系统必须处理短写。比如计划从偏移 1024 写 4096 个字节，系统只返回 1024，就只能把 [1024, 2048) 标为本次写入完成。余下部分要继续从 2048 写入，记录返回的实际长度。若没有取得进展或遇到错误，则进入有界的失败处理，不能不断重复一个空写入。

## 哪一份进度可以拿来恢复

为每个文件版本保留一组左闭右开区间。先按起点排序，当前区间与上一段相交或首尾相接时合并。两个相同的完成记录只贡献一次有效覆盖。最后从零走到目标长度，找出相邻区间之间、文件头和文件尾的空缺。

下面的标准库程序把记录写成 `(起点, 实际完成长度)`。第一组对应上面的重复写入，第二组对应乱序完整写入，第三组让相邻分片重叠一个字节。

```python
def measure(writes, length):
    coverage = []
    total = 0
    for start, count in sorted(writes):
        if start < 0 or count < 0 or start+count > length:
            raise ValueError("写入越界")
        if count == 0:
            continue
        total += count
        if not coverage or start > coverage[-1][1]:
            coverage.append([start, start+count])
        else:
            coverage[-1][1] = max(coverage[-1][1], start+count)
    gaps, cursor = [], 0
    for a, b in coverage:
        if cursor < a:
            gaps.append((cursor,a))
        cursor = b
    if cursor < length:
        gaps.append((cursor,length))
    return total, sum(b-a for a,b in coverage), gaps

for seq in [[(0,4),(0,4),(8,4)],[(0,4),(8,4),(4,4)],[(0,6),(5,7)]]:
    print(measure(seq, 12))
```

```output
(12, 8, [(4, 8)])
(12, 12, [])
(13, 12, [])
```

第一组总量 12，独立覆盖只有 8，缺口正是 [4, 8)。第三组总量 13，比文件还大，独立覆盖依然只有 12。若两方对重叠字节的内容不一致，区间并集无法确定最终保留哪一份。并行下载时可给任务分配不重叠的所有权，重叠或重放时还应核对稳定的来源版本和实际内容。

合并区间解决的是覆盖问题。若还要支持进程或机器重启，需要区分三种状态。已收到网络响应，已写入本地文件，已按约定持久化并能够安全恢复。只有在相应数据满足恢复条件后，才能发布对应进度。进度落后可能引起重复读取，进度超前则会让恢复程序永远跳过未保存的范围。

## 中间全是零，磁盘上一定有空洞吗

操作系统允许从超过当前文件末尾的位置开始写入。中间空白范围读回零，底层文件系统是否为这段区域分配物理块却需要单独观察。在支持稀疏文件的系统上，逻辑长度可能远大于分配量。相反，文件系统也可能已经分配了空间，读回仍然全是零。

再做一组本地文件实验。向一个新文件的首尾各写四个字节，逻辑长度为 4 MiB。查看 `st_size` 与 `st_blocks`，在当前 macOS 测试环境按每块 512 字节换算。Linux 的 stat 文档也以 512 字节为这里的计数单位，不能直接拿文件系统推荐的 I/O 块大小相乘。其他平台应查明本机定义。

```python
import os
import tempfile
from pathlib import Path

size = 4*1024*1024
with tempfile.TemporaryDirectory() as d:
    path = Path(d, "weights.part")
    with path.open("w+b", buffering=0) as fp:
        fp.write(b"HEAD")
        fp.seek(size-4)
        fp.write(b"TAIL")
        os.fsync(fp.fileno())
        stat = os.fstat(fp.fileno())
        print("长度", stat.st_size, "分配少于长度", stat.st_blocks*512 < stat.st_size)
        fp.seek(size//2)
        print("中间内容", list(fp.read(4)))
        path.unlink()
        fp.seek(size-4)
        print("旧路径存在", path.exists(), "原文件还能读", fp.read())
        path.write_bytes(b"NEW")
        print("新路径", path.read_bytes(), "原文件长度", os.fstat(fp.fileno()).st_size)
```

```output
长度 4194304 分配少于长度 False
中间内容 [0, 0, 0, 0]
旧路径存在 False 原文件还能读 b'TAIL'
新路径 b'NEW' 原文件长度 4194304
```

本机第一行显示分配量没有小于逻辑长度，第二行仍然读到四个零。换一个文件系统，第一行可能变成 True。两种情况下应用实际提交的数据都只有首尾八个字节。用 `SEEK_DATA` 和 `SEEK_HOLE` 检查物理布局也有实现差异，Linux 文档允许文件系统报告比实际更粗略的布局。业务恢复不能以空洞扫描代替完成记录。

## 清理了路径，还有谁在读

程序后半段保持原文件打开，删除自己的临时路径，再从老句柄读尾部，仍然得到 TAIL。随后在相同路径创建只含 NEW 的新文件。新路径的读者看到三个字节，原来的打开句柄仍指向 4 MiB 的对象。

{{fig:shard-unlink|同一目录项先后指向两份对象。删除旧路径后，旧进程仍持有原文件，新打开动作则只会取得后来创建的文件。}}

这解释了一类维护问题。滚动更新期间，旧服务继续用已打开的权重，部署程序已经把旧路径从目录中移走。只遍历目录可能低估仍被持有的文件空间。先在受控环境检查旧进程的打开文件与映射，再核对文件系统的可用块数。快照、共享块和延迟回收也会影响实际空间变化，不能仅凭这个测试断言每次释放都一定立即反映在磁盘读数里。

## 给交付程序的验收样本

至少保留五份输入。乱序但完整的分片应该通过。重复一段并缺一段，即使长度与总量都吻合也必须拒绝。完整覆盖却混入旧内容，应由可信版本与内容校验拒绝。合法的全零张量必须保留，避免把零值误作未下载。旧文件还在使用时发布新版，原有读取和新打开的读取都只能各自看到一套自洽结果。

把这些结果和[存档发布边界]({{base}}/project/ai-servers/checkpoint-publish/)连起来检查。分片覆盖、完整内容、持久化状态与整套模型的版本发布是四个独立条件。只有第一项有缺口时，按区间补齐才是恰当的恢复动作。
