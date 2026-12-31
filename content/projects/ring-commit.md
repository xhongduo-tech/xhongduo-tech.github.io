---
title: 一口气写回四个词元，哪条历史会被提前覆盖
date: 2026-12-28
status: done
summary: 模拟滑动窗口的环形缓存。对照逐行提交与整块先写，计算避免覆盖所需的最小暂存量。
stack: [Python, 标准库]
tags: [KV Cache, 滑动窗口, 并行预填充, 生命周期]
chapters: ["5.7","9.2","9.4"]
ran: Python 3.12
lab:
  predict:
    question: "窗口宽 4 格，一次先写 3 个新位置。至少要暂存几格旧值才能算对第一行？"
    choices: ["2 格", "3 格"]
    answer: 0
    explain: "首行已经不需要最早的一格，但还要读位置 1 和 2。先保存这两格，就能防止整批写入提前覆盖历史。"
  order: 22
  topic: llm-inference
  related: rope-window
  minutes: 30
  source: "2310.06825"
---
## 末尾的缓存完全正确，第一行却算错了

把最近四个位置保存在四个物理槽中。逻辑位置从 0 开始，写入槽号等于位置对 4 取余。窗口宽度为 4，包含当前词元。现在已有 0、1、2、3，下一批同时到达 4、5、6。

逐行参考实现先写 4，查询 4 需要 1、2、3、4，恰好都在。整批先写会把 0、1、2 替换为 4、5、6。因果掩码能阻止查询 4 看到 5 和 6，却不能让被覆盖的 1、2 重新出现。

| 查询位置 | 应可见的键 | 整批写完才能读到的有效键 | 缺失 |
|---|---|---|---|
| 4 | 1、2、3、4 | 3、4 | 1、2 |
| 5 | 2、3、4、5 | 3、4、5 | 2 |
| 6 | 3、4、5、6 | 3、4、5、6 | 无 |

两种执行结束时四个槽的内容完全一样。只检查最后一行或最终缓存，测试都能通过。

<div data-bench="ring-commit"></div>

## 找到必须多保留的旧键

设窗口宽度 W，当前块长 B 不超过 W。若历史已满，下一块从位置 t 开始，整批覆盖的旧位置为 t−W 到 t−W+B−1。第一项本来就已滑出，剩下 B−1 项仍被早期查询需要。

假设预留 S 格临时区。在整批写入之前，优先复制**较新的**受威胁旧键，因为它们被更多行复用。若还差 d 格，第一行少 d 项，第二行少 d−1 项，以此类推，缺失引用总数为 d×(d+1)/2。每格存同一位置的键和值，图中计数按位置统计。

## 用集合枚举每一行

脚本给每个键写上逻辑位置，专门核查注意力掩码所需的键是否仍在。用两种起点重复运行，第二次不从槽零开始，防止实现仅在块和环边界对齐时正确。

```python
def lost(width, batch, scratch, start=None):
    start = width if start is None else start
    if not (start >= width >= batch >= 1 and scratch >= 0):
        raise ValueError("需要填满历史，块长不能大于窗口")
    ring = [None]*width
    for i in range(start-width, start):
        ring[i % width] = i
    future = range(start, start+batch)
    doomed = [ring[i % width] for i in future][1:]
    keep = set(doomed[-scratch:]) if scratch else set()
    for i in future:
        ring[i % width] = i
    storage = keep.union(ring)
    for q in future:
        needed = set(range(q-width+1, q+1))
        yield sorted(needed-storage)

for s in (0, 1, 2):
    print(s, list(lost(4, 3, s)))
for w in (4, 8, 16):
    for b in range(1, w+1):
        for s in range(w+1):
            d = max(0, b-1-s)
            for start in (w, 2*w+1):
                misses = list(lost(w, b, s, start))
                assert sum(map(len, misses)) == d*(d+1)//2
                assert not misses[-1]
```

```output
0 [[1, 2], [2], []]
1 [[1], [], []]
2 [[], [], []]
```

## 用一格暂存检验复制顺序

**验收**　默认三行，只多留一格。拷贝位置 2 后仅第一行缺位置 1。若把脚本的切片换成取最早一项，就会保住 1、丢掉 2，前两行各缺一次引用。内存相同，复制顺序改变了缺失次数。若要求严格等价，任何缺失都必须判失败。

可选择分小块写回、延迟覆盖，或提供足量临时空间。实验中的最小暂存量仅针对整批先写的策略。把窗口从四增至十六、保持块长不变且历史已满，这个数不会下降。

真实缓存还涉及多头、多层、位置旋转和并发读写。继续看[回绕位置与旋转编码]({{base}}/project/llm-inference/rope-window/)，将“逻辑位置是否正确”和“对应键值能否读到”拆成两条断言。
