---
title: 同样的上下文，为什么第 17 个 token 要多一块显存
date: 2026-12-26
status: done
summary: 逐请求分配 KV 块，比较真实有效负载、末块空槽与静态预留，找出最容易漏算的一次取整。
stack: [Python, 标准库]
tags: [PagedAttention, KV cache, 分页, GQA]
chapters: ["5.7", "9.2"]
ran: Python 3.12
lab:
  predict:
    question: "每块容纳 16 个 token，每个占 128 KiB。请求从 16 长到 17 个 token，要多分配多少显存？"
    choices: ["128 KiB", "2 MiB"]
    answer: 1
    explain: "第 17 个 token 要独占一个新块。分配量增加 16 × 128 KiB，其中 15 个槽暂时空着。"
  order: 4
  topic: llm-inference
  related: paged-attention
  minutes: 22
  source: "2309.06180"
---
## 整块分配的代价

三条请求各自持有 15、16、17 个历史 token。模型有 32 层、每层 8 个 KV 头、每头 128 维，K 和 V 每个数都占 2 字节。每个 token 在全部层上需要 2 × 32 × 8 × 128 × 2 = 131072 字节，也就是 128 KiB。这里计算的是单份完整 KV，不考虑分片、共享或量化元数据。

若每块放 16 个 token，三个请求分别占 1、1、2 块。第 17 个 token 令第三条请求独占了第二块，尾部有 15 个空槽。第一条请求还有 1 个空槽，合计空出 16 个。若先把三个长度相加再除以 16，只会算出 3 块。

## 改变块长和最后一条请求

<div data-bench="kv-blocks"></div>

把第三条请求从 16 调到 17。有效负载只增加了 128 KiB，分配量增加了 2 MiB。再将块长调到 8，每个请求分别用 2、2、3 块，分配量降到 7 MiB。与之对照，若为每个请求预留 64 个位置，三条共计 24 MiB。

## 复算并断言边界

```python
def ledger(lengths, block):
    used = sum(lengths)
    blocks = sum((n + block - 1) // block for n in lengths)
    slots = blocks * block
    assert 0 <= slots - used <= len(lengths)*(block-1)
    return blocks, used / 8, slots / 8, (slots - used) / 8

for block in (8, 16, 32):
    print(block, ledger([15, 16, 17], block))
assert ledger([15, 16, 16], 16)[0] + 1 == ledger([15, 16, 17], 16)[0]
```

```output
8 (7, 6.0, 7.0, 1.0)
16 (4, 6.0, 8.0, 2.0)
32 (3, 6.0, 12.0, 6.0)
```

## 怎样选择块长

小块减小了单条请求末端浪费的上界，同时增加了块表条目。这里的 8 和 16 是实验参数，生产环境要以实际内核支持的块长为准。共享完整前缀可能让多条请求的逻辑块指向同一物理块，届时要按唯一物理块计费。还要把预先建好的缓存池容量与活跃请求占用分开。

**验收**　把第三条请求改为 33，块长维持 16。应看到 5 块、10 MiB 分配量与 2 MiB 空槽。画出每一块的归属，再到 [PagedAttention 原文与重点批注]({{base}}/article/2309.06180/)核对逻辑块、物理块和共享条件。
