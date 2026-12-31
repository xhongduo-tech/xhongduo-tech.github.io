---
title: 固定八项任务，分辨新模型和新评委的影响
date: 2026-12-26
status: done
summary: 将同一批新旧回答交叉判分，从四次记录里抽取不同数量的尝试，比较覆盖率、重复成功率与按组重采样的差值范围。
stack: [Python, 标准库]
tags: [智能体, 验证器, 覆盖率, Bootstrap]
chapters: ["10.13", "12.1", "12.6", "12.7"]
ran: Python 3.12.16
lab:
  predict:
    question: "固定每题的四份答卷，抽两份改成抽四份。“至少一次成功”的比例会怎么变？"
    choices: ["不会降低", "可能降低"]
    answer: 0
    explain: "多抽两份不会丢掉已经命中的答案。换成“每次都成功”后，多抽反而可能暴露失败。"
  order: 10
  topic: inference-deployment
  related: judge-crossover
  minutes: 30
  source: "2510.00915"
---

## 制作一份可以重新判卷的底稿

假设运营组每月检查同一批智能体任务，每项任务交给两个模型各执行四次。每份产物由人工复核，并分别交给旧、新两套自动评委。保持问题、工具环境和最终产物固定，才能让两位评委面对完全相同的证据。

这里的八行都是**合成标签**，没有对真实用户作业打分。每行第一项为任务所属组，后六项依次为人工复核旧模型、人工复核新模型、旧模型配旧评委、旧模型配新评委、新模型配旧评委、新模型配新评委。每项四位，从左到右对应同一模型的四次独立复位尝试，1 代表通过，0 代表失败。两位评委在同一个位置看到的是同一份产物。

<div data-bench="judge-panel"></div>

## 从一次尝试切到四次

```bash
python judge-panel.py --k 1
python judge-panel.py --k 2 --repeat 5000
python judge-panel.py --k 4
```

先保留默认的两次预算。四次里若只有一次成功，不放回抽两次，命中它的组合有三种，总组合有六种。至少成功一次的概率是二分之一，两次都成功的概率是零。两项指标分别对应有可靠筛选机制和要求每次交付都稳定的场景。

```python
from math import comb
from random import Random
from statistics import mean
import argparse, json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--k", type=int, choices=range(1, 5), default=2)
p.add_argument("--repeat", type=int, default=2000)
p.add_argument("--input", type=Path)
a = p.parse_args()
if not 100 <= a.repeat <= 10000:
    p.error("repeat must be 100..10000")

# 每行依次是任务所属组、两份人工标签、四个交叉判分结果。
table = [
    ["A", "1111", "1111", "1110", "1111", "1110", "1111"],
    ["A", "1100", "1110", "1100", "1110", "1100", "1111"],
    ["B", "0011", "0000", "0011", "0011", "0000", "0010"],
    ["B", "0110", "0110", "0110", "0111", "0110", "1110"],
    ["C", "1000", "1100", "1000", "1010", "1000", "1110"],
    ["C", "1110", "1111", "1110", "1111", "1111", "1111"],
    ["D", "0100", "0000", "0100", "0110", "0000", "0100"],
    ["D", "0000", "0010", "0000", "0100", "0010", "1010"],
]
if a.input:
    try:
        table = json.loads(a.input.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        p.error(f"cannot read panel: {exc}")

def valid_row(row):
    return (isinstance(row, list) and len(row) == 7
            and isinstance(row[0], str) and bool(row[0].strip())
            and all(isinstance(s, str) and len(s) == 4 and set(s) <= set("01")
                    for s in row[1:]))

if not isinstance(table, list) or not table or not all(map(valid_row, table)):
    p.error("每行应为非空组名和六个四位 01 字符串，所有行放在数组中")

def coverage(seq, k):
    return 1 - comb(seq.count("0"), k) / comb(4, k)

rates = [mean(r[i].count("1") / 4 for r in table) for i in range(1, 7)]
print("人工与自动通过率", [round(v, 4) for v in rates])
print("至少一次", [round(mean(coverage(r[i], a.k) for r in table), 4)
                  for i in (1, 2)])
print("全部成功", [round(mean(comb(r[i].count("1"), a.k) /
                  comb(4, a.k) for r in table), 4) for i in (1, 2)])
groups = {}
for group, old, new, *_ in table:
    groups.setdefault(group, []).append(coverage(new, a.k) - coverage(old, a.k))
rng = Random(1729)
values = list(groups.values())
draws = []
for _ in range(a.repeat):
    sample = rng.choices(values, k=len(values))
    draws.append(mean(v for row in sample for v in row))
draws.sort()
print("差值百分位", [round(draws[int(q*(len(draws)-1))], 4)
                  for q in (.025, .975)])
```
```output
人工与自动通过率 [0.4688, 0.5, 0.4375, 0.6562, 0.4062, 0.6875]
至少一次 [0.6875, 0.6458]
全部成功 [0.25, 0.3542]
差值百分位 [-0.2917, 0.125]
```

## 判断哪一项结论站得住

只比较旧系统的 43.75% 和新系统的 68.75%，看起来提高了 25 个百分点。用人工标签重新数，模型本身只从 15/32 提高到 16/32。继续把每题尝试数改成二，至少一次通过的比例反而下降。这批数据里，新版的成功更集中在一部分任务上。

脚本按照组标识把同源任务放在一起抽，一个组被抽中就带上其中的全部任务，每轮计算新减旧的覆盖率。最后输出第 2.5 和第 97.5 百分位的经验次序统计量，使用向下取整下标。四个组只适合演示方法。即使将重抽次数提高到一万，也不会凭空增加独立样本。

## 换成自己的判卷结果

`--input panel.json` 接受 UTF-8 编码的二维数组，行格式与脚本里的 table 一致。输入前必须另存任务版本、回答标识、四次尝试的先后、人工裁决理由与评委版本。若某份判决缺失，先核对缺失原因，不能填成零凑满四项。输入程序的是经过核验的宽表，程序本身无法判断两名评委是否真的看了同一份回答。

**验收**　先把全部自动标签改成对应人工标签，四个自动均值应两两相同。再把所有任务放到同一组，观察差值区间为何缩成一点，说明这种退化意味着什么。最后沿[交叉判卷]({{base}}/project/inference-deployment/judge-crossover/)、[多次成功口径]({{base}}/project/inference-deployment/agent-coverage/)和[长期漂移审计]({{base}}/project/inference-deployment/drift-audit/)写一份能追溯到原始产物的验收记录。
