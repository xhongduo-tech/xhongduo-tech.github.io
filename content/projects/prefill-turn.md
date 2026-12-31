---
title: 长提示切多小，才能让正在播放的字幕不断流
date: 2026-12-28
status: done
summary: 一个会话在等下一词，另一条请求刚交来长提示。给每轮调度收取固定时间，找出兼顾字幕间隔与新请求首词的最大块。
stack: [Python, 标准库]
tags: [分块预填充, TTFT, 生成间隔, 调度]
chapters: ["9.4","9.8","11.7"]
ran: Python 3.12
lab:
  predict:
    question: "每轮最多 256 个 token，启动用 3 ms。提示增长到 1536 个 token，首词还能在 100 ms 内出来吗？"
    choices: ["可以", "会超时"]
    answer: 1
    explain: "六轮计算需要 96 ms，再加每轮的启动和解码共 5 ms，首词要等 126 ms。字幕间隔仍是 21 ms。"
  order: 21
  topic: llm-inference
  related: scheduler
  minutes: 25
  source: "2403.02310"
---
## 两个用户共用一个推理实例

字幕会话 A 在第零毫秒刚发出一个词元，之后每轮产生一个。新请求 B 在这一刻带着 1024 个输入词元到达。A 希望相邻输出间隔不超过 25 ms，B 希望首个词元在 100 ms 内返回。

调度器把 B 切成若干块，每轮先为 A 留一个解码位置，再塞入 B 的一块。两人的结果在本轮结束时一起交付。最后一块完成就能从末位置的分布采样 B 的第一个词元。实验到此停止，不再模拟两路一起解码。

时间由三项组成。每轮调度启动固定付 3 ms，A 的单步计算占 2 ms，B 的预填充每 16 个词元占 1 ms。假设两阶段顺序执行。默认每轮限额为 256 个**预填充**词元，不含已预留给 A 的一个位置。

## 一轮最长多久，总共又要几轮

| 块上限 | 轮数 | A 最大间隔 | B 首词时刻 |
|---:|---:|---:|---:|
| 64 | 16 | 9 ms | 144 ms |
| 128 | 8 | 13 ms | 104 ms |
| 256 | 4 | 21 ms | 84 ms |
| 512 | 2 | 37 ms | 74 ms |
| 1024 | 1 | 69 ms | 69 ms |

把 256 设为基线。改用 512 后，新请求少等 10 ms，但字幕会话有两轮都要等 37 ms。若只在日志里记录新请求的首词，就看不出正在播放的用户经历了什么。

<div data-bench="prefill-turn"></div>

## 逐轮回放最后一个残块

把提示长度改成 1056。第五轮只有 32 个词元，耗时 7 ms。若把 5 乘以首轮耗时，会误算成 105 ms。实际在第 91 ms 就拿到首词。脚本同时检查各轮消耗的输入之和，防止不足一块的尾部被静默丢掉。

```python
def timeline(length=1024, chunk=256, launch=3):
    if min(length, chunk) <= 0 or launch < 0:
        raise ValueError("无效的调度参数")
    clock = 0
    for start in range(0, length, chunk):
        took = min(chunk, length-start)
        cost = launch + 2 + took/16
        clock += cost
        yield took, cost, clock

def report(*args):
    trace = list(timeline(*args))
    gaps = [d for _, d, _ in trace]
    assert sum(row[0] for row in trace) == args[0]
    return max(gaps), trace[-1][2], sum(gaps)/len(gaps)

for length in (1024, 1056, 1536):
    eligible = []
    for size in (64, 128, 256, 320, 512, 1024):
        gap, ttft, _ = report(length, size, 3)
        if gap <= 25 and ttft <= 100:
            eligible.append(size)
    print(length, eligible)
print(list(timeline(1056))[-1])
assert report(1056, 256, 3) == (21, 91, 18.2)
```

```output
1024 [256, 320]
1056 [256, 320]
1536 []
(32, 7.0, 91.0)
```

## 先解约束，再调参数

默认条件下，每轮扣掉 5 ms 后，字幕给预填充留下 20 ms，所以最多插入 320 个词元。新请求的输入工作共需 64 ms，100 ms 的预算还够付七轮固定费用。只要块长不小于 147，1024 个词元就能在七轮内处理完。

**验收**　将每轮启动增加到 6 ms，保持 1024 个输入。块上限为 256 时，A 最长等 24 ms，B 在第 96 ms 到达。改成 320 后仍需四轮，B 没有更快，A 却要等 28 ms。解释为什么此时最大的可选合规块只有 256。

真正的合批内核可能重叠执行，单步成本也会随历史长度改变。可把[调度器专题]({{base}}/project/llm-inference/scheduler/)中的迭代日志按会话拆开，记录每轮实际处理的词元数，用实测耗时替换脚本中的 cost。若还有音频编码、传输和播放缓冲，应在端到端回放里另留预算。
