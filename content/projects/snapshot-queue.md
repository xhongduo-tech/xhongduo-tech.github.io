---
title: 多留一份存档缓冲，训练能少等几秒
date: 2026-12-28
status: done
summary: 让六次保存挤进一条写入队列。改变槽位、计算间隔和写盘速度，分清训练阻塞、最终落盘与故障恢复点。
stack: [Python, 标准库]
tags: [异步存档, 反压, 训练恢复, 主机内存]
chapters: ["7.3","7.9","7.11"]
ran: Python 3.12
lab:
  predict:
    question: "每 4 秒提交一份存档，写盘要 7 秒。暂存槽从 2 增至 4，最后一份会更早发布吗？"
    choices: ["更早发布", "时间不变"]
    answer: 1
    explain: "写盘始终串行。第一份在第 4 秒开始写，六份连续写完仍是第 46 秒。增加槽位只减少了训练端的等待。"
  order: 18
  topic: ai-servers
  related: async-checkpoint
  minutes: 30
---
## 六次提交，共用一个写入器

训练每完成一段计算就保存一次，连续保存六次。每段有效计算用 4 秒，每份不可变快照占主机内存 8 GiB，写入器需要 7 秒才能写出一份并完成发布。为单独观察排队，先把暂存复制耗时设为零。复制完成后，训练可以立刻继续改动参数。

主机只留两个槽，正在写的也占一个。若两槽都满，训练进程就停在提交处，直到最早的写入完成。等到槽位后再提交，下一段计算从此刻开始。不能把计划产生快照的时刻预先写死成 4、8、12、16、20、24 秒。

## 错开的第三次和第四次

| 代次 | 到达提交点 | 占到槽位 | 开始写出 | 发布完成 |
|---|---:|---:|---:|---:|
| 1 | 4 | 4 | 4 | 11 |
| 2 | 8 | 8 | 11 | 18 |
| 3 | 12 | 12 | 18 | 25 |
| 4 | 16 | 18 | 25 | 32 |
| 5 | 22 | 25 | 32 | 39 |
| 6 | 29 | 32 | 39 | 46 |

第三代在第 12 秒到达，第一代已经完成，可以立刻占槽。第四代到达时，第二代还要写两秒，第三代也占着槽，因此训练第一次停下。最后一次提交成功在第 32 秒，队列真正排空还要再等 14 秒。

<div data-bench="snapshot-queue"></div>

把两个槽设为基线，再增至四个。提交时刻提前到第 24 秒，尾部仍到第 46 秒。多出的 16 GiB 让训练更早交还控制权，但写入器从第 4 秒起一直没闲过。

## 写一个有上限的队列

这里用队首完成时间释放槽位。恰好在到达时完成的写入可以立即腾出空间。记录每一代的四个时刻，故障恢复只认最后一列。实际系统还要在发布前确认分片齐全且能够读取。

```python
from collections import deque

def log_saves(slots=2, interval=4, write=7, count=6):
    if min(slots, interval, write, count) < 1:
        raise ValueError("槽数、代数和用时都必须为正")
    queue = deque()
    sent = published = 0
    for _ in range(count):
        ready = sent + interval
        while queue and queue[0] <= ready:
            queue.popleft()
        sent = queue.popleft() if len(queue) == slots else ready
        start = max(sent, published)
        published = start + write
        queue.append(published)
        assert len(queue) <= slots and ready <= sent <= start
        yield ready, sent, start, published

for slots in (1, 2, 3, 4):
    rows = list(log_saves(slots))
    wait = sum(sent - ready for ready, sent, _, _ in rows)
    print(slots, wait, rows[-1][1], rows[-1][3])
print([sum(end <= crash for *_, end in log_saves())
       for crash in (24, 25, 32)])
assert list(log_saves(1, 7, 7))[-1] == (42, 42, 42, 49)
```

```output
1 15 39 46
2 8 32 46
3 1 25 46
4 0 24 46
[2, 3, 4]
```

## 把短跑结论带到长任务前

**验收**　用四个槽，把代数从 6 增至 60，保持其余默认值。第一次阻塞发生在第几代？写出第 7、8、9 代的四个时刻，检查下一段计算从哪里开始。再将写入时间减到 4 秒。此时一个槽已够，恰好完成的事件顺序决定模拟器会不会虚报阻塞。

第九代在第 36 秒就绪，要等到第 39 秒第五代完成发布。按原计划，快照每四秒到达一份，写入器每七秒才消化一份。有限槽位终将填满。想长期不阻塞，可增大保存间隔、减少每份写入量或提高持续写入带宽。若打算跳过中间代次，需另算可接受的最大重放步数。

对照[异步存档的两个完成时刻]({{base}}/project/ai-servers/async-checkpoint/)和[分片发布实验]({{base}}/project/ai-servers/checkpoint-publish/)，给日志补上暂存完成、不可变清单发布和回读三类事件。机器掉电后，在内存里排队的几份都不算恢复点。
