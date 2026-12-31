---
title: 智能体只发出一个任务，外部系统为何执行了两次
date: 2026-12-27
status: done
summary: 回放写入已生效、响应却丢失的调用。改变退避和幂等记录保留期，用实际副作用次数判定重试是否安全。
stack: [Python, 标准库]
tags: [工具调用, 幂等, 退避, 长期评测, 轨迹]
chapters: ["10.2", "10.13", "9.8"]
ran: Python 3.12
lab:
  predict:
    question: "第 0 ms 写入，最后一次重试恰在 600 ms 到达。去重记录保留 600 ms 够吗？"
    choices: ["刚好够", "仍会重复写入"]
    answer: 1
    explain: "示例在到期时立即清除记录。第 600 ms 已经查不到原键，延长到 640 ms 才能覆盖这次重试。"
  order: 16
  topic: inference-deployment
  related: agent-traces
  minutes: 25
---
## 一次成功回复能遮住几次写入

智能体请求给工单追加一条跟进记录。服务端在第 0 ms 提交，回复却丢失了。调用方只能看到超时，于是继续尝试。最后一次拿到了成功回复，轨迹被打上绿色对勾。去外部系统按工单编号查，发现跟进记录有两条。

把这个过程缩成一个可重放的时间表。设前四次回复丢失，第一次重试在 40 ms，之后每个间隔翻倍。所有请求都到达，处理时间相对间隔忽略不计。这里的间隔已经包括等待与退避，所以请求依次到达 0、40、120、280、600 ms。

## 重试时带上同一个操作编号

服务端以调用方和操作编号共同查找原结果。第一次写入时原子地保存操作结果与副作用。命中记录就返回原结果，不延长有效期。记录保存 600 ms 时，第一次结果在区间 [0, 600) 内有效，恰在第 600 ms 到达的重试会再次执行。

<div data-bench="replay-key"></div>

把保留期从 600 调到 640 ms。请求仍然发出五次，副作用却从两次降为一次。再把初始间隔从 40 调到 80 ms，最后一次重试到了 1200 ms。有些系统把退避调长以减轻负载，却没有重新核对去重记录的保留期。

## 从写入日志重建事实

下面给每次真正生效的写入分配一个回执编号。前几次回复已丢失，客户端只收到最后一张回执。三组实验都有一条成功响应，无法据此区分外部状态。验收时从服务端日志提取同一次意图对应的写入时刻 `writes`，清点独立提交。这里的回执按提交顺序编号，实际系统不能从编号大小推断写入次数。

```python
def replay(base=40, losses=4, ttl=600, stable=True):
    records, writes, responses = {}, [], []
    for attempt in range(losses+1):
        t = base * (2**attempt - 1)
        key = "job-7" if stable else f"job-7-{attempt}"
        if key not in records or t >= records[key][0]:
            writes.append(t)
            records[key] = t + ttl, len(writes)
        if attempt == losses:
            responses.append(records[key][1])
    return writes, responses

for ttl in (120, 600, 640):
    print(ttl, replay(ttl=ttl))
assert replay(ttl=601)[0] == [0]
assert replay(base=80, ttl=640)[0] == [0, 1200]
assert replay(ttl=640, stable=False)[0] == [0, 40, 120, 280, 600]
assert replay(losses=0)[0] == [0]
```

```output
120 ([0, 120, 280, 600], [4])
600 ([0, 600], [2])
640 ([0], [1])
```

## 真正上线前要拆开的三个故障

**编号丢失**　智能体重启后从任务账本恢复原操作编号。如果重新生成编号，服务端没有办法知道这是同一次意图。用户确实要求再做一次时又需要新编号，不能只按请求正文做永久去重。

**编号复用**　给相同编号换一份正文。服务端应检查保存的请求摘要或关键参数，对不一致的请求报告冲突。把旧结果直接回给新意图，也会造成静默错误。

**写入和登记分离**　若业务写入已提交而去重记录没有写成，即使保留期很长也会重做。外部工具没有原子能力时，先查回执或对账，将不确定状态留给恢复流程。这个串行模型不能证明跨服务恰好执行一次。

**验收**　设初始间隔为 40 ms，只丢前三次回复。最后一次到达 280 ms。把保留期分别改为 280 和 281 ms，预期写入次数为 2 和 1。真实留存预算还要算上排队、离线恢复和延迟到达。参照 [AWS 的幂等 API 实践](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/)与[任务轨迹验收]({{base}}/project/inference-deployment/agent-traces/)，把重复写入率与任务完成率一起记录。
