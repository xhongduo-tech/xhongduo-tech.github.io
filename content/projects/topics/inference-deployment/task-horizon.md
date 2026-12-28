---
title: 用 METR 的 1044 条记录重算任务时间跨度
summary: 从固定版本的公开评测里选出一个模型与工具环境，把人类完成时间分桶，再拟合成功率。比较逐次计数、逐题权重与删去短任务时，50% 和 80% 的交点怎样变化。
points:
  - 区分人类任务时长与智能体运行时间
  - 从原始记录到分桶曲线逐步复算
  - 识别权重与样本范围带来的外推
src: "[METR，Measuring AI Ability to Complete Long Tasks](https://arxiv.org/abs/2503.14499) · [METR 方法、适用范围与数据署名](https://metr.org/time-horizons/) · [本页使用的固定版本原始记录](https://github.com/METR/eval-analysis-public/blob/52cb829c7a2efb2d659285c4b1768d191d97f8d2/reports/time-horizon-1-1/data/raw/runs.jsonl) · [METR 分析代码与字段说明](https://github.com/METR/eval-analysis-public)"
verified: 2026-12-28
updated: 2026-12-28
math: true
ran: Python 3.12.16
see_also: [inference-deployment/agent-coverage, inference-deployment/drift-audit, inference-deployment/latency-censoring]
tags: [智能体评测, 时间跨度, METR, 逻辑回归, 任务权重]
---

## 先把坐标轴读对

「模型能处理七分钟的任务」至少有三种读法。它能持续运行七分钟，七分钟之内能完成委托，或它能解决某些人类专家需要约七分钟完成的任务。METR 的任务时间跨度采用第三种视角，并进一步指定一个成功概率。在指定任务套件上，用人类完成任务的时长预测智能体成功概率，再找曲线经过目标概率时对应的时长。

所以这条曲线的横轴不需要智能体实际跑了多久。一个人用时半小时、智能体只用两分钟拿到答案的任务，仍然落在人类半小时附近。要评估用户从提交到结果到达的等待，应另做[按真实经过时间统计的分析]({{base}}/project/inference-deployment/latency-censoring/)。

## 冻结公开快照

本页对 METR 公开的 Time Horizon 1.1 数据做独立汇总和教学拟合，来源见 METR 2025 年论文及其公开仓库。选定提交 `52cb829c7a2efb2d659285c4b1768d191d97f8d2`，取 `reports/time-horizon-1-1/data/raw/runs.jsonl`，按 `model == "gpt_4o_inspect"` 过滤。保留该快照中的全部匹配行，包括一条带有使用限制错误标记的记录，直接读取已有的二值评分。

本机共读入 24008 行，选中 1044 行，对应 228 道任务、79 个任务族，显示名称为 GPT-4o (Inspect)。其中 780 条的 `human_source` 为 baseline，264 条为 estimate。因此横轴也含有对人类时长的估计。下文没有重新执行模型，没有复刻官方完整的筛选、拟合和区间估计流程，所得交点只用于复查分析方法。数据归 METR，图表和汇总在本页重新计算。METR 的公开方法页列明了[署名许可](https://creativecommons.org/licenses/by/4.0/)。

把人类分钟数 h 按 2 的幂划分。桶 k 覆盖从 2 的 k 次方到 2 的 k+1 次方，右端点不含。例如第 3 桶为 8 到 16 分钟。每行的桶号等于 `floor(log2(h))`，对不足一分钟的记录要向负无穷取整。

{{fig:horizon-bins|柱高表示每个时长桶内已记录的通过比例，横轴为分钟数的二进制对数分桶。不同桶的样本量与每题的尝试次数并不相等。}}

第一段程序保留逐桶汇总，无需网络。若要从原始数据重新验证，可从页首固定版本下载原始 JSONL，把环境变量 `METR_RUNS` 设为该文件路径，使用 Python 3.12.16 运行下面两段程序。程序会额外核对每桶的尝试数、成功数、题数和逐行拟合结果。这里两种运行方式均已在本机测试，断言全部通过。

```python
from collections import defaultdict
import json
import math
import os

runs = [24,102,150,72,42,10,24,36,72,84,72,72,40,48,128,52,16]
wins = [24,102,150,72,40,9,18,16,33,38,22,14,7,0,2,2,1]
tasks = [4,17,25,12,7,2,6,9,18,21,18,18,10,12,32,13,4]

def aggregate(path):
    bins = defaultdict(list)
    with open(path, encoding="utf-8") as fp:
        for line in fp:
            r = json.loads(line)
            if r["model"] == "gpt_4o_inspect":
                k = math.floor(math.log2(r["human_minutes"]))
                bins[k].append((r["score_binarized"], r["task_id"]))
    assert sorted(bins) == list(range(-6, 11))
    for i, (_, rows) in enumerate(sorted(bins.items())):
        assert len(rows) == runs[i] and sum(y for y, _ in rows) == wins[i]
        assert len(set(name for _, name in rows)) == tasks[i]

if path := os.environ.get("METR_RUNS"):
    aggregate(path)
for lo, hi in [(-6, 0), (0, 3), (3, 6), (6, 11), (-6, 11)]:
    a = slice(lo + 6, hi + 6)
    print(lo, hi, sum(tasks[a]), sum(wins[a]), sum(runs[a]),
          round(sum(wins[a])/sum(runs[a]), 4))
```

```output
-6 0 67 397 400 0.9925
0 3 33 67 132 0.5076
3 6 57 74 228 0.3246
6 11 71 12 284 0.0423
-6 11 228 550 1044 0.5268
```

每行是起止桶号、题数、成功次数、尝试次数和成功比例。从一分钟到八分钟，33 道题共 132 次尝试，成功 67 次。即使这组的平均比例恰好接近一半，也不能把组中点直接当成交点。更短和更长的记录同样在约束曲线的形状。

## 拟合一条能手算交点的曲线

令横坐标为 `x = log2(h)`，用逻辑函数把直线变成 0 到 1 之间的概率。每个桶暂时用对数中点 `k + 0.5` 代表它的全部记录。

$$
p(x)=\frac{1}{1+\exp[-(a+bx)]},\qquad
h_q=2^{(\log(q/(1-q))-a)/b}
$$

这里的 log 是自然对数。斜率 b 小于零时，时长翻倍意味着横坐标加一，成功的赔率乘以 `exp(b)`。取 q 为 0.5，分子中的对数项为零。取 q 为 0.8，该项变为 ln 4，所求人类时长会更短。

程序用两参数的牛顿迭代。每组有 m 次尝试、s 次成功，当前预计有 mp 次成功。残差 `s - mp` 进入截距方向，乘以 x 后进入斜率方向。用 `mp(1-p)` 构造二阶权重，解一个二元线性方程，反复更新两个参数。最后把交点代回概率函数独立检查。实现只针对这份数值范围有限的数据，不处理完全分离或极端指数溢出。

```python
from math import exp, log

n = [24,102,150,72,42,10,24,36,72,84,72,72,40,48,128,52,16]
y = [24,102,150,72,40,9,18,16,33,38,22,14,7,0,2,2,1]
obs = [(k+.5, m, s) for k, m, s in zip(range(-6, 11), n, y)]

def fit(rows):
    a = b = 0.
    for _ in range(50):
        g0 = g1 = h00 = h01 = h11 = 0.
        for x, count, wins in rows:
            p = 1 / (1+exp(-a-b*x))
            w = count*p*(1-p)
            g0 += wins - count*p
            g1 += (wins - count*p)*x
            h00 += w
            h01 += w*x
            h11 += w*x*x
        det = h00*h11 - h01*h01
        if det < 1e-12:
            raise ValueError("没有可辨识的有限斜率")
        da, db = (g0*h11-g1*h01)/det, (g1*h00-g0*h01)/det
        a, b = a+da, b+db
        if max(abs(da), abs(db)) < 1e-10:
            return a, b
    raise ValueError("未收敛")

for label, data in [("逐次", obs), ("每桶同权", [(x, 1, s/m) for x, m, s in obs]),
                    ("仅一分钟以上", obs[6:])]:
    a, b = fit(data)
    assert b < 0
    roots = []
    for target in (.5, .8):
        x = (log(target/(1-target))-a)/b
        assert abs(1/(1+exp(-a-b*x))-target) < 1e-8
        roots.append(round(2**x, 3))
    print(label, round(a, 4), round(b, 4), roots)

import json
import os
from math import log2

if path := os.environ.get("METR_RUNS"):
    with open(path, encoding="utf-8") as fp:
        raw = [r for r in map(json.loads, fp) if r["model"] == "gpt_4o_inspect"]
    for field, check in [(None, (7.280, 1.530)), ("equal_task_weight", (6.965, 1.374)),
                         ("invsqrt_task_weight", (6.991, 1.267))]:
        rows = []
        for r in raw:
            w = 1 if field is None else r[field]
            rows.append((log2(r["human_minutes"]), w, w*r["score_binarized"]))
        a, b = fit(rows)
        assert (round(2**(-a/b), 3), round(2**((log(4)-a)/b), 3)) == check
```

```output
逐次 1.8072 -0.6308 [7.284, 1.588]
每桶同权 1.5643 -0.5682 [6.742, 1.243]
仅一分钟以上 1.2081 -0.4991 [5.354, 0.781]
```

每行给出截距、斜率和按分钟计的两个交点，顺序为 50%、80%。第一次每条尝试占一票，按桶中心近似的交点约为 7.284 和 1.588 分钟。改成每个时长桶都占一票，少量长任务的权重上升，两项变为 6.742 和 1.243。

{{fig:horizon-roots|三组数据共用同一条人类时长轴。第三行只保留一分钟以上的记录，80% 交点却小于一分钟，已经落到该行训练范围之外。}}

第三次仅保留一分钟以上的记录。0.781 分钟的数值能让公式成立，却不能说明这一范围里实测过八成成功。输出交点时应一起展示参与拟合的时长范围、邻近样本和估计不确定性。若斜率接近零，小幅参数波动就可能让交点跨过许多数量级。

## 去掉分桶近似以后

启用原始文件校验时，第二段程序还会使用每条记录的真实横坐标独立拟合三遍。没有正则项，样本范围不变。第一行与分桶近似的差反映横坐标压缩造成的影响，后两行只换权重。

| 单条记录的权重 | 50% 交点，分钟 | 80% 交点，分钟 |
| --- | ---: | ---: |
| 固定为 1 | 7.280 | 1.530 |
| 原文件 equal_task_weight | 6.965 | 1.374 |
| 原文件 invsqrt_task_weight | 6.991 | 1.267 |

一分钟以下的 67 道题占 228 道题的约 29%，却贡献了约 38% 的尝试。逐次等权更看重重跑次数多的题。改成逐题或按多样性调整的权重，目标总体随之变化。这里恰好 50% 交点对分桶相对稳定，换一个模型或分桶边界未必如此。

## 用在自己的回归集上

先固定任务版本、工具配置、终止条件和二值验收方式。给每个任务记录人类时长的来源，保留无法完成与超时的试验。对同一个版本先做三次敏感性检查，分别剔除估计时长、改变题目权重、逐个拿掉任务族。每次都报告交点是否落在本次观测范围内。

再比较两个系统。重跑次数不会自动增加独立任务的数量。同一模板的变体可能一起失败，若要评估抽样不确定性，可按共同任务族成组重抽，保持两套系统的配对关系，记录无法拟合或越界的重抽比例。本页只报告固定快照上的点估计，没有给出置信区间。不能凭相差几秒就断言另一套系统的长任务能力更强。
