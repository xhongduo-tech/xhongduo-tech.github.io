---
title: 把存档推迟四十毫秒，下一步训练能提前吗
date: 2026-12-28
status: done
summary: 两条流共用一个出口。用逐毫秒回放检查传输完成时刻，找出既不拖慢训练、又能按时交付存档的发车时间。
stack: [Python, 标准库]
tags: [AllReduce, 检查点, 带宽共享, 尾延迟]
chapters: ["7.3","7.7","7.9"]
ran: Python 3.12
lab:
  predict:
    question: "梯度独占链路要 80 ms，存档要 40 ms。第 80 ms 才开始存档，能赶上 130 ms 期限吗？"
    choices: ["能", "不能"]
    answer: 0
    explain: "两段传输正好错开，存档在 120 ms 完成。此时梯度也能在 90 ms 的计算结束前传完。"
  order: 17
  topic: ai-servers
  related: checkpoint-contention
  minutes: 25
---
## 先标出训练的最后期限

一段反向计算还要跑 90 ms。此时梯度桶已就绪，需要向外发送 960 MB，优化器得等反向计算和发送都完成才能开始。另一边，上一次保存的参数已经复制到主机，需要写出 480 MB。写存档可以晚一点开始，但必须在第 130 ms 结束。

两条流共用同向出口，实效带宽按 12 GB/s 算。这里用十进制单位，1 ms 能发 12 MB。960 MB 是已经按通信算法换算过的**链路字节数**。独占时梯度只需 80 ms，可以完全藏在反向计算里。问题出在另一条流进来以后。

约定两条流同时活跃就均分带宽，任何一条结束，另一条立即得到整个出口。忽略启动成本、其他租户和拥塞控制的过渡过程。所有时刻都相对梯度开始发送计量。

## 把两条流画到同一张表

| 时间段（ms） | 梯度发送量（MB） | 存档发送量（MB） | 结束时尚欠梯度（MB） |
|---|---:|---:|---:|
| 0 到 20 | 240 | 0 | 720 |
| 20 到 100 | 480 | 480 | 240 |
| 100 到 120 | 240 | 0 | 0 |

默认存档在第 20 ms 加入。优化器到第 120 ms 才能开始，晚了 30 ms。先设为基线，再把存档开始时刻调到 60 ms。此时先结束的是梯度。两条流的总字节数没有变化，训练却能更早进入下一步。

<div data-bench="link-overlap"></div>

## 不用分段公式，直接记账

下面每个循环只走 1 ms，先登记本毫秒有哪些活跃流，再决定两条流各能发送多少。所有可选大小都是半速每毫秒发送量的整数倍，因此不会在半个时间格内切换带宽。若换成任意字节大小，应改用精确完成事件推进时钟。

```python
def transfer(start, size=480, compute=90):
    if min(start, compute) < 0 or size <= 0 or size % 6:
        raise ValueError("需要非负时刻和正的 6 MB 整数倍")
    left = [960, size]
    ends = [None, None]
    t = 0
    while any(left):
        running = [i for i, ready in enumerate((0, start))
                   if t >= ready and left[i]]
        t += 1
        for i in running:
            left[i] -= min(left[i], 12 // len(running))
            if not left[i]:
                ends[i] = t
    return *ends, max(ends[0], compute)

for launch in (0, 20, 40, 60, 80, 100):
    print(launch, transfer(launch))
ok = [t for t in range(101) if transfer(t)[1] <= 130
      and transfer(t)[2] == 90]
print(min(ok), max(ok))
assert transfer(40) == (120, 120, 120)
assert transfer(80, 960)[0] == 80
```

```output
0 (120, 80, 120)
20 (120, 100, 120)
40 (120, 120, 120)
60 (100, 120, 100)
80 (80, 120, 90)
100 (80, 140, 90)
70 90
```

## 找出可行区间

当存档在 40 到 80 ms 之间加入，梯度剩余量不超过 480 MB。每推迟 1 ms，梯度就多独占 1 ms，少用 2 ms 的半速传输。于是梯度完成时刻等于 160 减去开始时刻。要在 90 ms 前或恰好完成，存档至少等到第 70 ms 才能发。若等梯度发完再写，存档独占需要 40 ms，最迟可以到第 90 ms 开始。

**验收**　把存档增到 960 MB。即使完全不浪费带宽，出口也至少要忙 160 ms，两个期限不可能同时满足。再把反向计算改成 120 ms，观察能否解决问题。增加计算时间能隐藏梯度等待，却不能改变 130 ms 内能发出的字节总量。

下次从训练日志取数时，先看 [检查点与训练通信的竞争]({{base}}/project/ai-servers/checkpoint-contention/)。若两条流走不同网卡、不同方向，或有独立限速策略，应先用单流与双流对照验证共享假设。保留存档发布与回读时间，别把链路最后一个字节到达当成已可恢复。
