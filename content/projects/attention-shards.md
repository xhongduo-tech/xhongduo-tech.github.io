---
title: 两张卡各算一半注意力，合并时该信谁
date: 2026-12-28
status: done
summary: 固定一行分数，移动切分点。让局部均值、整行参考和按概率质量合并同时出图，再给其中一张卡传入全掩码。
stack: [Python, 标准库]
tags: [分块注意力, 归一化, 上下文并行, 数值稳定性]
chapters: ["5.2","7.6","7.8"]
ran: Python 3.12
lab:
  predict:
    question: "四项分数相同，值为 1、3、7、9。两张卡各分两项，直接平均局部结果会暴露错误吗？"
    choices: ["不会", "会"]
    answer: 0
    explain: "两边的权重总量恰好相等，局部结果 2 和 8 平均后正好是 5。改成一项对三项才看得出差异。"
  order: 20
  topic: llm-inference
  related: online-softmax
  minutes: 30
  source: "1805.02867"
---
## 两个看起来都对的局部结果

把同一条查询对应的四个键按位置切给两张卡。为便于手算，每个值向量只有一个分量。先让四个分数全相等，值依次是 1、3、7、9。左卡拿一个位置，右卡拿三个。整行均匀分配概率，输出为 5。

左卡在自己的范围内做 softmax 得 1，右卡得到 19/3。两张卡都正确地把权重归一到了 1，直接平均却得到 11/3。漏掉的信息是，左卡实际只应占整行的四分之一。

把切分点移到第二项之后，局部平均恰好正确。先设为基线，再把末项分数提高 2。此时两卡有效长度仍相等，输出却再次分离。原因是什么？

<div data-bench="attention-shards"></div>

## 把分母带回来

实际输入的四个分数都是一万，最后一个再加上调节量。不能直接求一万的指数。每张卡把自己的最大分数记作 m，先从每个分数里减去 m 再取指数，得到的和记为 d。局部输出记作 y。

两卡交换最大值后选其中较大的 M。原来以 m 为基准的 d 要乘上 exp(m−M)，才是两卡可比较的权重。把每个局部 y 乘以这个权重求和，最后除以权重总和。所有指数的自变量都不大于零。空分片对两个和都贡献零，无须给它定义一个虚假的最大值。

当调节量为 2，切分点为 2，两块的公共权重分别是 2×exp(−2) 与 1+exp(−2)。左卡实际只占约 19.25%。若仍按一半处理，就会过分偏向较小的值。

## 拿整行输出检验分块归约

Python 版本保留带权和，直到最后才做除法。用整行实现作参照，额外验证交换左右顺序和把四项分成更多块。脚本还单测了整行都被屏蔽的情形，这里约定抛出异常。若业务要求输出零向量，要在接口中另行明确。

```python
from math import exp, fsum, isclose

def summarize(rows):
    if not rows:
        return None
    m = max(s for s, _ in rows)
    return (m, fsum(exp(s-m) for s, _ in rows),
            fsum(exp(s-m)*v for s, v in rows))

def merge(x, y):
    if x is None or y is None:
        return x or y
    m = max(x[0], y[0])
    a, b = exp(x[0]-m), exp(y[0]-m)
    return m, a*x[1]+b*y[1], a*x[2]+b*y[2]

def output(state):
    if state is None:
        raise ValueError("整行不可见")
    return state[2]/state[1]

def compare(cut=1, delta=0, hidden=0):
    rows = list(zip([10000]*3 + [10000+delta], [1, 3, 7, 9]))
    rows = rows[:4-hidden]
    x, y = summarize(rows[:cut]), summarize(rows[cut:])
    avg = [output(z) for z in (x, y) if z]
    gold = output(summarize(rows))
    joint = output(merge(x, y))
    assert isclose(joint, gold, abs_tol=1e-12, rel_tol=0)
    assert merge(y, x) == merge(x, y)
    state = None
    for pair in rows:
        state = merge(state, summarize([pair]))
    assert isclose(output(state), gold, abs_tol=1e-12, rel_tol=0)
    return gold, sum(avg)/len(avg), joint

for args in [(1, 0, 0), (2, 0, 0), (2, 2, 0), (2, 2, 2)]:
    print(*(round(x, 5) for x in compare(*args)))
try:
    output(merge(None, None))
except ValueError:
    print("整行不可见")
else:
    raise AssertionError("应拒绝空行")
```

```output
5.0 3.66667 5.0
5.0 5.0 5.0
7.45992 5.3808 7.45992
2.0 2.0 2.0
整行不可见
```

## 从反例推回内核测试

**验收**　保持最后一项加 2，把末尾屏蔽数设为 2。右卡没有有效项，合并结果应为 2。再把切分点改成 1，局部平均也正好等于 2。这个测试能排除空块错误，却不能单独发现错误的等权归约。务必保留最初的 1 对 3 切分。

并行实现还要在多种归约顺序下测数值误差。若输出有多个分量，带权和换成向量，分母仍为标量。对照[分块注意力的归约公式]({{base}}/project/llm-inference/online-softmax/)，检查真实内核的累加精度和掩码生效顺序。这里验证的是数学结果，尚未测量跨卡通信时间。
