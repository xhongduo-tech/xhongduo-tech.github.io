---
title: 一张卡的带宽够喂饱多少条请求
date: 2026-12-26
status: done
summary: 固定解码一步的权重流量，用计算量和带宽各算一次时间下界，判断升级哪一项可能有用。
stack: [Python, 标准库]
tags: [Roofline, 吞吐, 带宽, 批处理]
chapters: ["7.1", "7.8", "9.4"]
ran: Python 3.12
lab:
  predict:
    question: "读权重用 8 ms，每条请求计算用 0.16 ms。批大小从 16 增至 64，单步仍能在 8 ms 内完成吗？"
    choices: ["可以", "不能"]
    answer: 1
    explain: "64 条请求的计算就需要 10.24 ms。即使读权重和计算完全重叠，也要等较慢的一项结束。"
  order: 2
  topic: ai-servers
  related: hw-to-inference
  minutes: 18
  source: ""
---
## 同一批权重能用几次

用一台假设的机器做容量初筛。设可用算力上限为 100 TFLOP/s，显存带宽上限为 2 TB/s。两处都是十进制单位。稠密模型有 80 亿个参与矩阵乘法的参数，每个参数 2 字节。每条请求在一步中生成 1 个 token。

假设一次批处理恰好从显存读取一遍权重，在计算单元内复用；忽略 KV、激活、采样与通信。一次乘加计两次浮点运算。于是读 16 GB 至少要 8 ms，而处理 B 条请求至少需要 16 × B GFLOP，即 0.16 × B ms。两种资源可以重叠，取较大者作为理想下界。

## 让两条线相交

<div data-bench="batch-roof"></div>

先固定 B = 16，把算力翻倍。计算下界从 2.56 ms 降至 1.28 ms，较大者仍为 8 ms。再把 B 改成 64，此时算力翻倍才可能缩短理想步时。想清楚这个问题再继续，为什么 64 条请求的吞吐上界更高，单条请求的等待时间反而可能更长？

## 用单位检查计算

```python
def bounds(batch, tflops=100, bandwidth=2):
    parameters = 8_000_000_000
    memory_ms = 1000 * parameters * 2 / (bandwidth * 10**12)
    math_ms = 1000 * parameters * 2 * batch / (tflops * 10**12)
    step = max(memory_ms, math_ms)
    return memory_ms, math_ms, step, 1000 * batch / step

for b in (16, 50, 64):
    print(b, *bounds(b))
assert bounds(16, 200)[2] == bounds(16)[2]
assert bounds(64, 200)[2] < bounds(64)[2]
```

```output
16 8.0 2.56 8.0 2000.0
50 8.0 8.0 8.0 6250.0
64 8.0 10.24 10.24 6250.0
```

## 为什么实测会落在上界之下

算力与带宽之比是 50 FLOP/字节。本例每读取 2 字节权重得到 2B 次运算，所以转折点为 50 条请求。拉长上下文时，额外读取的历史键值会降低实际算术强度。在小批量下，矩阵形状、启动延迟也可能让带宽达不到假设上限。若权重常驻更快的缓存，连“一步恰好读一遍显存”的前提也要重估。

**验收**　分别记录 B = 16、50、64 时的单步延迟和每秒生成量。按公式预测的吞吐平台是 6250 token/s。若观测超过它，先核对计时是否等待了设备完成，再核对精度、实际参数量、生成步数与单位。模型下界不能直接作为服务承诺。
