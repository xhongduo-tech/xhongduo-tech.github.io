---
title: P99 变好了，为什么更多用户没收到回答
date: 2026-12-26
status: done
summary: 用 100 个可逐条核对的请求，检查超时剔除、分位数定义和按时完成率如何影响发布判断。
stack: [Python, 标准库]
tags: [P99, 服务质量, 延迟, SLO, 超时]
chapters: ["9.8", "12.1", "15.2"]
ran: Python 3.12
lab:
  predict:
    question: "取消阈值从 500 放宽到 2500 ms，成功请求的 P99 变慢。1 秒内完成的请求会变少吗？"
    choices: ["反而变多", "会变少"]
    answer: 0
    explain: "原先被取消的 3 条 800 ms 请求现在都能按时完成。按时完成率从 96% 升到 99%，成功样本的 P99 却从 120 升到 800 ms。"
  order: 7
  topic: inference-deployment
  related: acceptance
  minutes: 20
  source: "2401.09670"
---
## 固定请求集合，再看报表

一个离线回放集有 100 条请求。96 条需要 120 ms，3 条需要 800 ms，还有 1 条需要 2000 ms。旧版本允许等到 2500 ms，新版本在 500 ms 时取消未完成请求。假设修改超时不会影响其他请求的服务时间，恰好等于超时阈值也算成功。

按“只统计成功请求”的口径，旧版 P99 取排序后第 99 项，为 800 ms。新版只剩 96 条，P99 取第 96 项，为 120 ms。乍看节省了 680 ms，可是那 4 个慢请求都从报表里消失了。

## 同时追踪两个分母

<div data-bench="deadline-audit"></div>

这里采用最近秩定义，对 n 个成功样本取排序后第 ceil(0.99n) 项，从 1 开始计数。零个成功样本时分位数未定义。按时完成率使用全部 100 条请求作分母，只有成功且延迟不超过目标的请求才进入分子。

默认把目标设为 1000 ms，旧版有 99 条按时完成，新版只有 96 条。若目标改为 300 ms，两版都只有 96 条按时完成。此时按时率没有变化，但可用性仍然下降。

## 让遗漏的样本显形

```python
from math import ceil

def report(samples, timeout, deadline):
    ok = sorted(t for t in samples if t <= timeout)
    p99 = ok[ceil(99*len(ok)/100)-1] if ok else None
    timely = sum(t <= deadline for t in ok)
    return p99, len(ok), timely, len(samples) - len(ok)

times = [120]*96 + [800]*3 + [2000]
for limit in (2500, 500, 100):
    print(limit, report(times, limit, 1000))
assert report(times, 800, 800)[2] == 99
```

```output
2500 (800, 100, 99, 0)
500 (120, 96, 96, 4)
100 (None, 0, 0, 100)
```

## 把判据写进发布检查

假定门槛为成功率至少 99%，且至少 99% 的请求在一秒内成功。新版在两个指标上都未达标。若从线上日志只拿到了成功样本，不能给被取消的任务臆造真实完成时间。保留超时终止事件、请求 ID 和起始时间，另用长超时回放估计潜在延迟。

**验收**　把阈值改为 800 ms。应得到 P99 为 800 ms、成功 99 条、超时 1 条。再说明仅凭这 100 条记录为什么不能承诺长期的 99% 服务水平。生产报告还应分开首 token、后续生成和端到端延迟，按输入与输出长度分层。可对照 [DistServe 的服务容量定义]({{base}}/article/2401.09670/)理解同时满足多项要求时的有效吞吐。
