---
title: 两类任务都进步了，月报为何反而掉十分
date: 2026-12-28
status: done
summary: 把两个月的请求拆成查询与跨会话执行。锁定业务权重重算通过率，分开报告模型变化和流量变化。
stack: [Python, 标准库]
tags: [智能体评测, 分层抽样, 分布漂移, 辛普森悖论]
chapters: ["10.13","12.1","12.4"]
ran: Python 3.12
lab:
  predict:
    question: "六月两类任务的通过率都是上升的。若跨会话任务占比从 15% 增至 50%，总通过率还会下降吗？"
    choices: ["可能下降", "一定上升"]
    answer: 0
    explain: "六月两类通过率为 95% 和 50%。沿用五月权重可得 88.25%，各占一半只有 72.5%，低于五月的 82.5%。"
  order: 25
  topic: inference-deployment
  related: drift-audit
  minutes: 25
---
## 从四个分母开始查

旧版与新版各有两千条任务。五月查询为主，六月开始接入需要跨会话执行的复杂任务。评测团队沿用相同验收规则。看起来新版把每一类都做得更好，仪表板却从 82.5% 跌到了 72.5%。

| 任务 | 五月通过 / 总数 | 六月通过 / 总数 | 组内通过率变化 |
|---|---:|---:|---:|
| 查询 | 1530 / 1700 | 950 / 1000 | 90% → 95% |
| 跨会话执行 | 120 / 300 | 500 / 1000 | 40% → 50% |
| 合计 | 1650 / 2000 | 1450 / 2000 | 82.5% → 72.5% |

两种任务的失败代价和难度并不相同。若要判断哪一版更适合五月的流量，可以做一次反事实计算。把六月的组内成功率放回五月的 1700 和 300 条任务上，期望成功数为 1615 加 150，共 1765。固定旧权重后，新版为 88.25%，比旧版高 5.75 个百分点。

## 沿同一条路径拆开差值

从旧版实况走到新版实况，先只替换组内成功率，再只替换流量权重。第一步增加 5.75 个百分点，第二步减少 15.75 个百分点，合计下降 10 个百分点。

<div data-bench="case-weight"></div>

把六月跨会话占比从 50% 调低。新版综合成功率等于 95% 减去 45 个百分点乘以跨会话占比。设它等于旧版的 82.5%，得到约 27.78%。因此从 25% 到 30% 就能观察到月报由升转降，而两组的通过率没有改变。

## 用逐条记录核对加权计算

脚本先生成确定性的二元记录，再按实际任务数汇总。每月样本量为两千，调节器给出的每一档都能恰好构造整条记录。实际流量里若某组缺席，不能用零填补缺失的通过率。

```python
def outcomes(hard_share, simple_rate, hard_rate):
    hard = 20*hard_share
    for count, rate in [(2000-hard, simple_rate), (hard, hard_rate)]:
        assert count > 0 and count*rate % 100 == 0
        passed = count*rate//100
        yield [1]*passed + [0]*(count-passed)

def rate(groups):
    return sum(map(sum, groups))*100/sum(map(len, groups))

def audit(old_share=15, new_share=50, new_hard=50):
    may = tuple(outcomes(old_share, 90, 40))
    june = tuple(outcomes(new_share, 95, new_hard))
    replay = 0
    for earlier, later in zip(may, june):
        replay += len(earlier)*sum(later)/len(later)
    return rate(may), replay/20, rate(june)

for weight in (15, 25, 30, 50):
    a, b, c = audit(15, weight)
    print(weight, a, b, c, (b-a)+(c-b))
assert audit(50, 50) == (65, 72.5, 72.5)
```

```output
15 82.5 88.25 88.25 5.75
25 82.5 88.25 83.75 1.25
30 82.5 88.25 81.5 -1.0
50 82.5 88.25 72.5 -10.0
```

## 用下一月的流量做决策

**验收**　交换分解顺序。先把旧版放到六月的五五开流量上，此时只有 65%。先换流量损失 17.5 个百分点，再换组内成绩增加 7.5 个百分点。净变化不变，两项贡献却变了。报告要提前写清所采用的权重。

将六月跨会话通过率降到 30%，旧权重下的新版本仍有 85.25%。即便固定流量后的总分提高，跨会话执行已经从 40% 降到 30%。若它是核心能力，应给该组单列退化门槛。

最后检查两个月的复杂任务是否同样困难，评委版本、执行权限、等待回执的时长是否相同。这里只拆掉已观测到的任务比例变化，组内差异仍可能来自任务变难或判分变化。结合[固定样本与滚动样本复测]({{base}}/project/inference-deployment/drift-audit/)，把配对回放结果与真实业务月报并排展示。
