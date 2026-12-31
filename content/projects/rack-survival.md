---
title: 两份副本放在哪里，掉一柜后才能恢复
date: 2026-12-27
status: done
summary: 枚举两座机柜、四台主机的 64 种故障状态，比较分片同柜、跨柜和禁止跨柜拼接三种恢复规则。
stack: [Python, 标准库]
tags: [故障域, 分片, 容灾, 可靠性]
chapters: ["7.9", "7.11", "9.8"]
ran: Python 3.12
lab:
  predict:
    question: "若机柜不会整体失效，主机仍各自有 10% 故障概率。允许拼接时，跨柜放副本还会提高恢复率吗？"
    choices: ["不会", "会"]
    answer: 0
    explain: "这个模型只剩相互独立的主机故障。两种摆法下，每个分片的两份副本同时失效的概率都为 1%。"
  order: 12
  topic: ai-servers
  related: failure-domain
  minutes: 25
---
## 先定义怎样才算恢复成功

一份检查点由 X、Y 两个分片组成。每片有两个校验通过、代次一致的副本。A、B 两柜各有两台主机，每台只能放一片。恢复程序需要 X 和 Y 各一份。暂时忽略搬运耗时，只问数据是否齐全。

| 放置方案 | A 柜两台主机 | B 柜两台主机 | 整个 A 柜离线 |
| --- | --- | --- | --- |
| 同片同柜 | X、X | Y、Y | 找不到 X |
| 同片跨柜 | X、Y | X、Y | 可读 B 柜的完整一套 |

还有一个常被漏掉的条件。若 A 柜只剩 X，B 柜只剩 Y，允许跨柜拼接就能恢复。若恢复程序要求在同一柜内读齐，两柜各有空间也无济于事。

## 用同一批随机事件比较三条规则

假设在一次随机检查时，每柜整体不可读的概率为 r。另给每台主机一个独立的本地异常标记，概率为 h。六个标记互相独立。柜失效时，柜内两台主机即使本地健康也读不到。默认的 10% 用来放大差异，不代表生产故障率。

<div data-bench="rack-survival"></div>

两柜都正常的概率为 (1−r)²。这时每片的两份副本至少一份可读的概率为 1−h²。两片用的是互不重叠的主机，联合成功率为 (1−h²)²。同片同柜方案到此为止。

同片跨柜且允许拼接时，恰有一柜正常也可能恢复。这组额外状态的概率为 2r(1−r)(1−h)²。保持恢复程序不变，分散副本多出的 14.58 个百分点全部来自这组状态。若禁止跨柜拼接，先算单柜能独立读齐的概率 (1−r)(1−h)²，再算至少一柜读齐的概率。固定分散放置，允许拼接相比只能柜内恢复的收益为 93.9681% − 92.6559% = 1.3122 个百分点。

## 逐状态枚举，与闭式结果交叉核对

先抽取两个柜级标记，再抽四个主机标记。代码用分数做精确运算，六个布尔量的 64 种组合概率之和必须为 1。枚举时保留失效柜里的主机状态，避免漏掉概率质量。

```python
from fractions import Fraction as F
from itertools import product
from math import prod

def survival(rack=10, host=10):
    r, h = F(rack, 100), F(host, 100)
    rates = [r, r, h, h, h, h]
    total, sums = 0, [0, 0, 0]
    for flags in product([False, True], repeat=6):
        prob = prod(p if bad else 1-p for bad, p in zip(flags, rates))
        total += prob
        a, b, c, d = [not (flags[i//2] or flags[i+2]) for i in range(4)]
        ok = [(a or b) and (c or d),
              (a or c) and (b or d),
              (a and b) or (c and d)]
        for i, success in enumerate(ok):
            if success:
                sums[i] += prob
    assert total == 1
    assert sums[0] == (1-r)**2 * (1-h*h)**2
    assert sums[1] - sums[0] == 2*r*(1-r)*(1-h)**2
    assert sums[2] == 1 - (1-(1-r)*(1-h)**2)**2
    return [round(100 * float(v), 4) for v in sums]

for r, h in [(10, 10), (0, 10), (10, 0)]:
    print(r, h, survival(r, h))
```

```output
10 10 [79.3881, 93.9681, 92.6559]
0 10 [98.01, 98.01, 96.39]
10 0 [81.0, 99.0, 99.0]
```

## 区分数据仍在和服务按时恢复

**验收**　关闭柜级故障。解释为什么两种放置方案都得到 98.01%，而只允许柜内恢复降至 96.39%。列出恰好只剩两台主机、必须跨柜拼接的两组状态。每组概率都是 0.9² × 0.1²。

实际验收还要把分片在截止时间前送到目标节点，核对优化器、随机状态与样本游标。共同上游断电会同时影响两柜，不能用独立事件相乘。可结合 [Kubernetes 拓扑分布约束](https://kubernetes.io/docs/concepts/scheduling-eviction/topology-spread-constraints/)检查标签及放置，再从存档清单反查每片所在主机。只数每柜的 Pod 数，两种方案都恰好是两个。
