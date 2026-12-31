---
title: 草稿被拒绝后，为什么不能直接再抽一次
date: 2026-12-27
status: done
summary: 只用三个候选词，逐项算出保留和补发的概率。验证接受率相同时，两种回退规则怎样给出不同的输出分布。
stack: [Python, 标准库]
tags: [投机解码, 拒绝采样, 概率分布, 总变差距离]
chapters: ["9.1", "9.5"]
ran: Python 3.12
lab:
  predict:
    question: "目标分布是 60%、30%、10%，草稿改为 60%、20%、20%。拒绝草稿后该补哪一项？"
    choices: ["只补 B", "重新抽完整分布"]
    answer: 0
    explain: "已接受部分占 60%、20%、10%，只有 B 还缺 10 个百分点。再按目标分布抽样会多给 A 和 C。"
  order: 13
  topic: llm-inference
  related: spec-basics
  minutes: 20
  source: "2211.17192"
---
## 哪些票已经发给了用户

在相同上下文里，大模型希望下一个词按 A、B、C 的比例 60%、30%、10% 出现。草稿模型却给出 30%、20%、50%。把概率想成每一百份里应有的质量，下面的票数都是理论期望。

草稿提出词 i 的概率为 qᵢ，大模型的目标为 pᵢ。接受概率取 1 与 pᵢ/qᵢ 中的较小者。于是 A、B 全部接受，C 只接受五分之一。最后保留 30 张 A、20 张 B 和 10 张 C。已有 60 张票发出，还剩 40 张要补。草稿概率为零的词永远不会被提议，不需要拿零当分母。

## 把缺口当作回退分布

<div data-bench="residual-sampling"></div>

若剩余的 40 张再按大模型原本的比例抽，平均补进 24 张 A、12 张 B、4 张 C。结果变成 54%、32%、14%。C 的 10 张配额已经用完，又多领了 4 张。

正确回退只看目标还缺多少。A 缺 30，B 缺 10，C 缺 0。除以缺口总量 40，得到条件分布 75%、25%、0%。按它补抽才能恢复原分布。两种方案的草稿接受率都是 60%。只监控接受率，完全看不出第二步做错了。

## 独立算出两条路径的概率

程序用有理数沿每个草稿分支分配质量。总变差距离取逐项绝对差之和的一半。对于 A 这个事件，两种分布相差 6 个百分点，已经达到这里的最大事件概率差。

```python
from fractions import Fraction as F

def compare(a, b):
    assert min(a, b, 100-a-b) >= 0
    p = [F(x, 100) for x in (60, 30, 10)]
    q = [F(x, 100) for x in (a, b, 100-a-b)]
    keep = [y * min(1, x/y) if y else F(0) for x, y in zip(p, q)]
    reject = 1 - sum(keep)
    missing = [max(F(0), x-y) for x, y in zip(p, q)]
    assert sum(missing) == reject
    refill = [x/reject for x in missing] if reject else [F(0)]*3
    fixed = [x + reject*y for x, y in zip(keep, refill)]
    naive = [x + reject*y for x, y in zip(keep, p)]
    assert fixed == p and sum(naive) == 1
    distance = sum(abs(x-y) for x, y in zip(naive, p))/2
    return [float(100*x) for x in naive], float(100*distance)

for a in range(101):
    for b in range(101-a):
        compare(a, b)
for case in [(30, 20), (60, 30), (0, 0)]:
    print(case, compare(*case))
```

```output
(30, 20) ([54.0, 32.0, 14.0], 6.0)
(60, 30) ([60.0, 30.0, 10.0], 0.0)
(0, 0) ([54.0, 27.0, 19.0], 9.0)
```

## 验收两个容易漏掉的端点

**完全一致**　把草稿改成 60%、30%、10%。此时没有拒绝事件，程序应跳过归一化。先做除法再判断，会在这个最简单的样本上出错。

**只提议 C**　把 A 和 B 都调为零。10% 的提议保留，另外 90% 的质量应按 2 比 1 分给 A、B。盯住 C 的最终频率，用它识别错误回退。

对照[投机解码原文与推导]({{base}}/article/2211.17192/)，将这一步推广到连续多个位置时，目标和草稿都要以相同的已接受前缀为条件，并使用两端真正用来抽样的分布。各自完成温度调整、截断和归一化后，再计算接受率和回退时的缺口。这里验证的是概率守恒，不能由此推算设备加速比。
