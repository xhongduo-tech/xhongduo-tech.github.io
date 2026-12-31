---
title: 空闲 8 GiB，为什么还放不下 5 GiB
date: 2026-12-28
status: done
summary: 重放两次分配和一次释放，对照首次适配、最佳适配和理想紧凑布局。找到真正卡住临时工作区的那段地址。
stack: [Python, 标准库]
tags: [显存管理, 外部碎片, 内存池, 工作区]
chapters: ["7.1","9.2"]
ran: Python 3.12
lab:
  predict:
    question: "空闲区分别有 6、4、2 GiB。按首次适配先放入 4 GiB，再申请连续的 5 GiB 能成功吗？"
    choices: ["能", "不能"]
    answer: 1
    explain: "第一笔占用 6 GiB 空闲区的一部分，剩下 2、4、2 GiB。总共还有 8 GiB，但最大的连续空间只有 4 GiB。"
  order: 19
  topic: ai-servers
  related: memory-pressure
  minutes: 25
---
## 在十六个格子里分配工作区

假设训练作业的设备内存池只有一段固定地址范围，大小 16 GiB。每格 1 GiB，有两个长期存活的张量 X 和 Y 夹在空闲区之间。为看清外部碎片，我们规定每次申请必须占连续的格子。已分配对象不能搬家，不向池外扩容，也没有额外对齐开销。

```text
地址     0123456789abcdef
初始     ......XX....YY..
先放 A   AAAA..XX....YY..
另一放法 ......XXAAAAYY..
```

点号表示空闲。第一个请求 A 要 4 GiB，紧接着申请临时工作区 B，大小为 5 GiB。两者的生命周期重叠。新分配都从选定空洞的低地址一端开始。

**首次适配**从左向右找到第一个放得下 A 的空洞，留下 2、4、2 GiB。**最佳适配**选择足够大的空洞中最小的一个，遇到并列取低地址。它正好填满中间的四格，留下 6、2 GiB。两种策略空闲总量相同，能接受的下一个请求却不同。

<div data-bench="arena-gaps"></div>

图中的三条柱表示**放完 A 后最大可连续申请量**。第三条是假设可以无代价压紧剩余对象得到的上界。改变 B 只改变准入判断，不会让既有空洞变大。将“释放 Y”从 0 改到 1，表示 A 分配前先回收 Y 并合并相邻空间。此时空洞为 6 和 8 GiB，两种策略都会先选左侧。

## 直接在字符串上找空洞

脚本给每一格保留地址。分配失败时保留现场，不覆盖原有对象。真实分配器通常以区间或块表表示状态，这里用十六字符的小模型便于逐步检查。

```python
import re

def gaps(layout):
    return [(m.start(), len(m.group()))
            for m in re.finditer(r"\.+", layout)]

def allocate(layout, n, label, best=False):
    if n < 1 or len(label) != 1 or label == ".":
        raise ValueError("块大小或标记不合法")
    fits = [p for p in gaps(layout) if p[1] >= n]
    if not fits:
        return None
    start, _ = min(fits, key=lambda p: p[1]) if best else fits[0]
    return layout[:start] + label*n + layout[start+n:]

def inspect(a=4, b=5, release=0):
    pool = "......XX....YY.."
    if release:
        pool = pool.replace("Y", ".")
    for best in (False, True):
        state = allocate(pool, a, "A", best)
        assert state is not None
        largest = max(size for _, size in gaps(state))
        ok = allocate(state, b, "B", best) is not None
        assert ok == (b <= largest)
        yield state, largest, state.count("."), ok

for drop in (0, 1):
    for row in inspect(release=drop):
        print(*row)
assert all(r[-1] for r in inspect(4, 4))
assert not any(r[-1] for r in inspect(4, 7))
```

```output
AAAA..XX....YY.. 4 8 False
......XXAAAAYY.. 6 8 True
AAAA..XX........ 8 10 True
AAAA..XX........ 8 10 True
```

## 区分三种分配失败

把默认值设为基线，保持 A 为四格且不释放 Y。B 改为七格，两种策略都失败，但压紧后有八格。B 再改为九格，连理想压紧也救不了。最后把 B 改为六格，确认最佳适配恰好放下，首次适配仍失败。

**验收**　把 A 改为两格，B 改为六格。先画出两种布局再看读数。首次适配切掉左端两格，最大空洞只剩四格。最佳适配正好吃掉尾部两格，保住了左端六格。这一次策略有效，不能保证它对所有未来顺序都最优。

排查真实失败时，先确认限制落在主机还是设备，再核对申请大小、分配器可复用块、池外可申请量和仍被异步操作引用的块。分配器可能扩容、映射不连续的物理页或采用分级尺寸，本实验只对应有连续区间要求的固定池。另看[主机内存压力]({{base}}/project/ai-servers/memory-pressure/)与[分页 KV 的块内浪费]({{base}}/project/kv-blocks/)，两类现象的修复手段不同。
