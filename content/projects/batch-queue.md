---
title: 四条请求共用两个槽位，谁先结束
date: 2026-12-26
status: done
summary: 对同一批长短请求逐轮排程，看固定批次和连续补位如何改变等待时间与槽位利用率。
stack: [Python, 标准库]
tags: [连续批处理, 调度, 延迟, 吞吐]
chapters: ["9.4", "9.8", "15.2"]
ran: Python 3.12
lab:
  predict:
    question: "固定批次跑 10 轮，每轮 10 ms。连续补位只跑 8 轮，但每轮多花 2.5 ms。谁先完成？"
    choices: ["连续补位更快", "同时完成"]
    answer: 1
    explain: "两者都是 100 ms。即便最后一条请求的完成时间相同，排在后面的短请求仍可能更早拿到结果。"
  order: 6
  topic: inference-deployment
  related: nvidia-tuning
  minutes: 25
  source: "2403.02310"
---
## 把空闲槽位也记进账本

四条请求 A、B、C、D 同时到达，按队列顺序分别还需生成 8、2、2、2 个 token。机器有两个槽位。假设预填充已经完成，所有 KV 都能放下，每一轮每个活跃槽位产出一个 token，不抢占。先用轮数计时。

固定批次先把 A 和 B 一起放进来。B 在第 2 轮结束，A 在第 8 轮结束。第二个槽位空了 6 轮，C 和 D 到第 9 轮才能开始。若每轮都能补位，B 一结束就能引入 C，接着是 D。

| 策略 | A 完成 | B 完成 | C 完成 | D 完成 | 总轮数 |
| --- | --- | --- | --- | --- | --- |
| 固定批次 | 8 | 2 | 10 | 10 | 10 |
| 连续补位 | 8 | 2 | 4 | 6 | 8 |

## 观察最晚完成的请求

<div data-bench="batch-queue"></div>

这里只把“完成”定义为最后一个 token 生成的时刻，假设输出能立即发出。固定批次共用 20 个槽位轮次完成 14 个 token，利用率 70%。补位后只用 16 个槽位轮次，利用率 87.5%。C、D 的获益比 A 明显。将 A 的长度改成 2，长短不均消失，补位还会节省轮次吗？

## 用队列模拟

```python
def run(lengths, refill):
    remaining = list(lengths)
    active, end = [], [0] * len(remaining)
    tick = cursor = 0
    while active or cursor < len(remaining):
        if refill or not active:
            while len(active) < 2 and cursor < len(remaining):
                active.append(cursor)
                cursor += 1
        tick += 1
        for i in active:
            remaining[i] -= 1
            if remaining[i] == 0:
                end[i] = tick
        active = [i for i in active if remaining[i]]
    return end, tick, sum(lengths) / (2*tick)

for refill in (False, True):
    print(run([8, 2, 2, 2], refill))
assert run([2]*4, True) == run([2]*4, False)
```

```output
([8, 2, 10, 10], 10, 0.7)
([8, 2, 4, 6], 8, 0.875)
```

## 怎样移到实际部署

设固定批次每轮 10 ms，连续补位因额外调度每轮需要 13 ms。总时间从 100 ms 变成 104 ms，吞吐反而下降，但 C、D 仍分别在 52、78 ms 完成。请求的完成时间分布和总吞吐必须分别看。加入真实的新请求还要付预填充成本，它也可能拖慢已在解码的请求。

**验收**　把单轮开销设到恰好平手的位置。默认长度下，连续补位每轮最多可以多花 2.5 ms。再把队列改为 8、8、2、2，验证即使长度有差异，两种排程也可以完全一样。用[调度器专题]({{base}}/project/llm-inference/scheduler/)中的队列条件判断哪种请求顺序更值得重点压测。
