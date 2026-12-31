---
title: 量化以后，两个候选为什么打平了
date: 2026-12-26
status: done
summary: 给同一组向量加入离群值，比较共享尺度和分组尺度，检查一个小误差何时改变排序。
stack: [Python, 标准库]
tags: [INT8, 量化, 离群值, 误差]
chapters: ["7.2", "9.3"]
ran: Python 3.12
lab:
  predict:
    question: "将 0.44 和 0.46 单独分组，用最大值定尺度。位宽从 8 降到 4，还能分出大小吗？"
    choices: ["能", "不能"]
    answer: 1
    explain: "4 位有符号对称量化的正上限是 7。两项都舍入到 7，分组也没能保住这次排序。"
  order: 5
  topic: llm-inference
  related: quantization
  minutes: 20
  source: "2208.07339"
---
## 先算候选的名次

第一组有两个候选，分数为 0.44 和 0.46；第二组是 0.8 和一个较大的值 M。我们的目标是保住第一组里的先后顺序。取对称有符号整数范围 −Q 到 Q，Q = 2 的 b−1 次方减 1。对一组数取绝对值最大值除以 Q 得到尺度 s。量化时除以 s 并舍入，反量化时乘回 s。恰好半格时向远离零的方向取整。

四个数共享尺度，M = 8，b = 8 时，s = 8/127。两个候选都落到整数 7，重建值同为 56/127。若下游固定选第一名，同分时取靠前的项，就会选走原来较差的候选。

## 只改尺度的作用范围

<div data-bench="scale-error"></div>

把第一组单独量化，尺度变成 0.46/127。此时 0.44 变成整数 121，0.46 正好是 127，名次恢复。再试 4 位。即使独立设定尺度，两项也都映射到 7。用更细的分组并不能保证排序完全保留。

## 用整数码核对

```python
from math import floor, copysign

def quant(xs, bits):
    qmax = 2**(bits - 1) - 1
    step = max(map(abs, xs)) / qmax or 1.0
    codes = [int(copysign(floor(abs(x) / step + .5), x)) for x in xs]
    decoded = [q * step for q in codes]
    assert all(abs(x-y) <= step/2 + 1e-12 for x, y in zip(xs, decoded))
    return codes[:2], decoded[1] > decoded[0]

for bits in (8, 4):
    print(bits, quant([.44, .46, .8, 8], bits), quant([.44, .46], bits))
```

```output
8 ([7, 7], False) ([121, 127], True)
4 ([0, 0], False) ([7, 7], False)
```

## 从反例推到判据

在同一尺度、无截断的情况下，每个数的重建误差不超过半格。两数原始差距若严格大于一格，其先后次序就不会消失。反过来，差距不足一格的两数若刚好分处舍入边界两侧，仍能分开。这是充分条件。

**验收**　将 M 设为 4、位宽设为 8，计算两个整数码并解释为何 0.02 小于一格却能分开。答案为 14 和 15。记录同分率、尺度存储开销与误差，三者缺一就难以比较方案。这是标量量化教学实验，实际 [LLM.int8()]({{base}}/article/2208.07339/) 对异常维使用更高精度的计算路径，不能直接用这里的分组结果预测模型精度。
