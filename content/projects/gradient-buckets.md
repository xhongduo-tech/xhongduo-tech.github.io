---
title: 把四次梯度同步合成一次，训练会快多少
date: 2026-12-27
status: done
summary: 沿着四组梯度的就绪时间排出通信队列。改变启动开销和最慢进程，找出合桶反而推迟更新的条件。
stack: [Python, 标准库]
tags: [DDP, AllReduce, 梯度分桶, 通信重叠]
chapters: ["7.3", "7.7"]
ran: Python 3.12
lab:
  predict:
    question: "有效带宽 2 GB/s，通信启动开销从 1 增至 18 ms。哪种分桶能最早开始更新？"
    choices: ["拆成 4 桶", "合成 2 桶"]
    answer: 1
    explain: "拆成 4 桶要启动 4 次，最后一桶到 130 ms 才完成。2 桶能在 109 ms 完成，还能与计算重叠。"
  order: 11
  topic: ai-servers
  related: collective-audit
  minutes: 25
---
## 从优化器等了多久开始算

四个数据并行进程各自产生四组梯度，每组 16 MB。反向计算用时 55 ms，各组在所有进程上就绪的时刻依次为 10、25、40、55 ms。通信可以和剩余计算重叠，优化器必须等最后一次同步结束才能更新。

把相邻的组装进同一个桶，等整桶就绪才发。每个进程只有一条串行通信流，所有进程都按相同桶序执行。即便第二桶先就绪，也要等第一桶发完。我们要比较的是更新最早能开始的时刻，计时从反向计算开始。

## 换算每个进程真正发送的字节

在理想的四进程环形 AllReduce 中，先分块归约，再收集结果。每阶段发送三轮，每轮是本桶的四分之一，所以每个进程合计发送桶大小的 1.5 倍。假设收发能全双工重叠，带宽按单向有效发送速率算。用十进制单位，2 GB/s 等于 2 MB/ms。一组 16 MB 换成二进制容量约为 15.26 MiB。若配置项以 MiB 计，直接填 16 会多算 777,216 字节。

默认一个小桶发送 24 MB，加 1 ms 固定开销，共需 13 ms。它在第 10 ms 就绪，第 23 ms 完成，比下一组就绪还早 2 ms。四个小桶结束于 23、38、53、68 ms。通信累计忙了 52 ms，真正露在反向计算之后的只有 13 ms。

<div data-bench="gradient-buckets"></div>

设为基线，把启动开销改成 18 ms。四小桶的结束时刻变成 40、70、100、130 ms。两桶方案每桶用时 42 ms，最终停在 109 ms。只用一个桶虽然省了启动次数，却要等到第 55 ms 才能发送，结束于 121 ms。这里最优的是中间选项。

## 用事件表检验调度

慢进程选项只推迟第一组的就绪时间。可以把它想成一个独立分支在等数据，其他分支照常结束。每桶取组内最晚就绪时刻与链路空闲时刻的较大值，再加传输时间。

```python
def trace(groups, bandwidth=2, launch=1, delay=0):
    ready = [10 + delay, 25, 40, 55]
    assert groups in (1, 2, 4) and bandwidth > 0
    finish = 0
    events = []
    for i in range(0, 4, groups):
        available = max(ready[i:i + groups])
        start = max(finish, available)
        finish = start + launch + 24 * groups / bandwidth
        events.append((available, start, finish))
    return events

for setup, delay in [(1, 0), (18, 0), (1, 42)]:
    ends = [trace(g, launch=setup, delay=delay)[-1][2]
            for g in (1, 2, 4)]
    print(setup, delay, ends)
assert trace(1, delay=42)[1] == (25, 65, 78)
assert trace(4, bandwidth=4)[0] == (55, 55, 80)
```

```output
1 0 [68.0, 80.0, 104.0]
18 0 [130.0, 109.0, 121.0]
1 42 [104.0, 102.0, 104.0]
```

## 把实验带回训练任务

**验收**　恢复默认值，只将第一组额外延迟设为 42 ms。第二组早在 25 ms 就绪，为什么要到 65 ms 才启动？把第一桶的开始和结束时刻标到时间线上，再解释为什么合成两桶能提前 2 ms 更新。保持第一组晚到 42 ms，再把启动开销从 1 调到 4 ms。此时四桶、两桶、一桶分别用 116、108、107 ms。原来赢了 2 ms 的方案，现在输在了哪里？

在真实跟踪里，对齐各进程的桶编号、就绪事件、集合通信实际起止和优化器起点。先排除预热期间的分桶变化，再比较稳定步骤。若带宽随消息大小变化，把各桶耗时替换为同拓扑的实测值。集合通信若占用计算资源，还要重新测量就绪时刻。这里的固定开销和带宽都是教学输入。

对照 [PyTorch 分布式训练论文](https://arxiv.org/abs/2006.15704) 中的梯度分桶与计算重叠，再看[多卡通信验收]({{base}}/project/ai-servers/collective-audit/)中两种带宽口径。已经按算法带宽计算整桶耗时时，再乘 1.5 会重复计费。
