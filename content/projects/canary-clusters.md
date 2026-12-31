---
title: 只复制一次回放日志，升级证据怎么变强了
date: 2026-12-28
status: done
summary: 对同一批任务分别按行和按会话计票，复算两个精确双侧概率。用一次日志重放，检查灰度报告是否虚增了有效样本数。
stack: [Python, 标准库]
tags: [配对评测, 灰度发布, 伪重复, McNemar]
chapters: ["10.13","12.4","12.7"]
ran: Python 3.12
lab:
  predict:
    question: "同一批 80 个会话，每个会话的记录从两份减为一份。按会话去重后的检验结果会变吗？"
    choices: ["会变", "不变"]
    answer: 1
    explain: "独立会话仍为 80 个，分出胜负的仍是 9 对 3。只有误把重复行当成独立样本时，结论才会跟着副本数走。"
  order: 23
  topic: inference-deployment
  related: paired-canary
  minutes: 30
---
## 第一个告警来自没有新流量的一天

对同一批任务离线回放新旧版本。每个会话只有一个验收结论，两版都通过的有 60 个，都没通过的有 8 个。另有 12 个结论不同，其中 9 个只有新版通过，3 个只有旧版通过。按会话计，旧版通过 63 个，新版通过 69 个，净增 6 个，占全部 80 个的 7.5%。

周二，采集任务把周一的日志又导入一遍。两版通过率和差值都没变，平台却突然显示“差异显著”。先不要看模型，检查一次实验究竟投了几票。

## 把十二个方向摆到桌上

只看结果变化的会话。零假设规定每个方向的概率都是一半，且会话相互独立。十二次里至少九次朝新版倾斜，或至多三次朝新版倾斜，共有 598 种情况，分母为 4096。双侧概率约为 14.600%。

每个会话被原样记录两次后，若错误地当成二十四次独立试验，观察到十八次新版获胜的双侧概率只剩 2.266%。重复那一行的方向由第一行完全决定，因此第二次计算的独立性条件已经被破坏。

<div data-bench="canary-clusters"></div>

先设为基线，再把每个会话的副本数改成 1。图中副本数包含原记录。两条柱用百分数表示双侧概率。改变副本数时，按会话去重的结果必须保持不变。净改善用全部会话计，另列在图下方。

## 在入口处拒绝相互矛盾的重复记录

实验用会话编号配对，元组后两位依次是旧版和新版的结果。两个副本如果不一致，就停下来排查。若实际是同一任务独立重跑，应保留尝试编号，并重新设计组内汇总规则。

```python
from math import comb

def two_sided(wins, losses):
    n = wins+losses
    tail = sum(comb(n, j) for j in range(min(wins, losses)+1))
    return min(1, 2*tail/2**n)*100

def audit(records):
    unique = {}
    for key, old, new in records:
        if unique.setdefault(key, (old, new)) != (old, new):
            raise ValueError("同一会话出现了不同结果")
    assert unique

    def test(pairs):
        return two_sided(sum(x < y for x, y in pairs),
                         sum(x > y for x, y in pairs))

    return test([(x, y) for _, x, y in records]), test(unique.values())

def simulate(wins=9, copies=2):
    pairs = [(1, 1)]*60 + [(0, 0)]*8
    pairs += [(0, 1)]*wins + [(1, 0)]*(12-wins)
    return audit([(i, x, y) for i, (x, y) in enumerate(pairs)]*copies)

for copies in (1, 2, 3):
    print(copies, *(round(p, 3) for p in simulate(9, copies)))
assert two_sided(0, 0) == two_sided(6, 6) == 100
assert two_sided(9, 3) == two_sided(3, 9)
try:
    audit([(7, 0, 1), (7, 1, 0)])
except ValueError:
    print("冲突副本已拦截")
else:
    raise AssertionError("冲突未被发现")
```

```output
1 14.6 14.6
2 2.266 14.6
3 0.393 14.6
冲突副本已拦截
```

## 哪些证据才值得重新发布报告

**验收**　把新版独赢数改成 10，每会话一份记录。此时按会话算的双侧概率约 3.857%。区别在于有一个原来由旧版独赢的会话，现在改由新版独赢。先找出这条记录的任务、输入快照和验收规则，再接受新的统计结果。

双侧概率不代表新版变差的概率。实际评测中要提前选定采样单位、检验规则和业务能容忍的退化，并检查不同会话是否仍共享用户、模板或环境故障。若存在共享原因，要上移分组层级。对照[配对灰度专题]({{base}}/project/inference-deployment/paired-canary/)，把这次故障注入加入评测流水线，验证重放同一批文件不会改变报告。
