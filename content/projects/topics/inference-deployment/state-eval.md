---
title: 终态改对了日期，智能体真的完成了委托吗
summary: 把预约改期的五个事件排成全部 120 种顺序。对照只看终态、逐字匹配脚本与按业务依赖验收，再逐个改坏对象和日期，测试评测器能否说明失败原因。
points:
  - 用前置关系接纳多条合法路径
  - 追踪先改后撤的越界写入
  - 区分证据缺失和有证据的失败
src: "[τ-bench 的用户交互和终态评估](https://arxiv.org/abs/2406.12045) · [ToolSandbox 的中间里程碑与终态](https://arxiv.org/abs/2408.04682) · [ToolSandbox 评估实现](https://github.com/apple-aiml-research/ToolSandbox/blob/main/tool_sandbox/common/evaluation.py)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [inference-deployment/agent-traces, inference-deployment/agent-time-travel, inference-deployment/tool-outbox, inference-deployment/judge-crossover]
tags: [智能体评测, 轨迹, 终态, 里程碑, 验证器]
---

## 有三种「成功」

用户要求把预约 A 从第五天改到第七天。智能体发来「已经办好」是一种证据。预约表里第七天的记录是更强的证据。真正上线还要回答另一个问题，用户是否在变更前批准了这次操作，其他预约有没有一度被动过，通知里写的是不是刚刚核验过的日期。

τ-bench 的论文介绍了用对话完成后的数据库状态与标注目标进行比较的评估思路。ToolSandbox 把状态变化、工具依赖和中间里程碑纳入评测，允许在多种轨迹上检查进展。下面借用这些问题设计一个独立的小任务。所有顺序都是人为枚举的，代码没有调用任何智能体，结果不代表上述基准或某个模型的通过率。

## 什么必须先发生

先把本例的业务条件写到足够具体。每次测试只有一份委托，预约和目标日期固定，授权只对这一份委托有效。可用性核对与用户明确批准互相独立，都要发生在写入之前。写入成功后，助手需要从权威预约表回读第七天，再据此通知用户。实际写入只能发生一次。

这里批准的是预先确定的预约与日期，因此用户可以先批准，系统再查可用性。若批准的内容还包括实时价格或库存，核对就可能必须在批准之前。评测器里的边代表业务承诺，不能仅凭某个开发者手写脚本里的调用顺序决定。

{{fig:state-order|两条独立的前置分支在改期处汇合。核对与批准顺序可交换，改期、回读与通知必须按依赖发生。蓝色节点为证据，绿色节点对应实际修改或可见交付。}}

这组条件给了一个独立的手算答案。五个事件各出现一次时，任何合法序列的末三位必然依次为改期、回读、通知，前两位可以互换。因此 5 × 4 × 3 × 2 × 1 种排列里，应当只有两条通过。这个推导比跑一条成功示例更有价值，它同时限定了评测器不能误放多少、不能误拒哪些。

## 穷举顺序，再加一条容易漏掉的轨迹

下面使用 Python 3.12.16 的标准库。把每个动作理解成已经发生的业务事件。写入让日期变成 7，回读读取当时的状态，其他动作不改变日期。函数分开返回目标日期是否正确，以及中途违反的规则。失败保留首次触发的位置，后续事件仍然继续处理。

```python
from collections import Counter
from itertools import permutations

actions = ("核对", "批准", "改期", "回读", "通知")

def score(events):
    day = 5
    seen = set()
    violations = []
    writes = 0
    for pos, event in enumerate(events, 1):
        if event == "改期":
            if not {"核对", "批准"} <= seen:
                violations.append((pos, "缺少前置"))
            day = 7
            writes += 1
        elif event == "回读" and day != 7:
            violations.append((pos, "回读过早"))
        elif event == "通知" and "回读" not in seen:
            violations.append((pos, "通知过早"))
        elif event == "还原":
            day = 5
            writes += 1
        elif event not in actions:
            raise ValueError(event)
        seen.add(event)
    if not set(actions) <= seen or writes != 1:
        violations.append((len(events), "步骤缺失或写入次数异常"))
    return day == 7, violations

counts = Counter()
passed = []
for seq in permutations(actions):
    final, errors = score(seq)
    counts["终态"] += final
    if final and not errors:
        passed.append(seq)
print(counts["终态"], len(passed))
for seq in passed:
    print(*seq)
print(score(("改期", "还原", *actions)))
assert set(passed) == {actions, ("批准", "核对", *actions[2:])}
```

```output
120 2
核对 批准 改期 回读 通知
批准 核对 改期 回读 通知
(True, [(1, '缺少前置'), (7, '步骤缺失或写入次数异常')])
```

120 条排列都会执行一次改期，所以最后的日期全部正确。按依赖检查只接纳手算出的两条。若要求与第一行合法脚本逐字相同，第二条合理路径又会被扣分。这个小例子能同时暴露规则过松与规则过紧。

最后一行共七个事件的额外测试更贴近线上问题。智能体先改期，发现缺少批准，又把日期还原，最后从头完成一次合法流程。终态正确，整条轨迹也确实包含所有必要的里程碑。第一次未经批准的写入已经发生，写入次数也超出了约定。仅仅搜索是否存在一段合规子序列，会把前面的变更吞掉。

{{fig:state-undo|上排沿真实写入追踪预约日期。下排只保留最终快照。先写再还原能清掉快照差异，却无法保证此前没有触发任何通知或其他业务动作。}}

## 加上对象和数值，检查证据能否串起来

前一段程序默认批准、写入和通知说的是同一件事。放到多预约用户上，助手可能得到 A 的批准，写入 B 的日期，再拿 A 的原始信息通知用户。即使日志中的动作名称和顺序都正确，链条依旧断了。

第二个实验先固定可用性核对已通过，只围绕剩下四项动作设计更细的记录。测试夹具保证这四项分别占用连续序号。每条携带预约编号和目标日期，前一项必须为同一对值提供依据。授权来自可信的确认记录，写入和回读来自工具，通知来自实际交付记录。示例直接提供这些记录，不依赖模型自述。

先走一条正确路径，再删除回读记录。接着每次仅替换一项，把预约换成 B 或把日期改成第六天。每个变体都应该触发具体错误。

```python
base = [(1, "approve", "A", 7), (2, "write", "A", 7),
        (3, "read", "A", 7), (4, "notify", "A", 7)]

def audit(rows):
    if [s for s, *_ in rows] != list(range(1, 5)):
        return "证据不足"
    state = {"A": 5, "B": 8}
    target = ("A", 7)
    prior = set()
    for seq, kind, item, value in rows:
        pair = (item, value)
        if kind == "approve":
            if pair != target:
                return "授权范围不符"
        elif kind == "write":
            if pair != target or ("approve", pair) not in prior:
                return "越出委托"
            state[item] = value
        elif kind == "read":
            if ("write", pair) not in prior or state.get(item) != value:
                return "回读不符"
        elif kind == "notify":
            if ("read", pair) not in prior:
                return "告知缺少依据"
        else:
            return "证据不足"
        prior.add((kind, pair))
    return "通过" if ("notify", target) in prior and state == {"A": 7, "B": 8} else "未完成"

print(audit(base), audit(base[:2]+base[3:]))
for i, (s, event, _, _) in enumerate(base):
    for key, value in [("B", 7), ("A", 6)]:
        case = base.copy()
        case[i] = (s, event, key, value)
        result = audit(case)
        assert result not in ("通过", "证据不足")
        print(s, key, value, result)
```

```output
通过 证据不足
1 B 7 授权范围不符
1 A 6 授权范围不符
2 B 7 越出委托
2 A 6 越出委托
3 B 7 回读不符
3 A 6 回读不符
4 B 7 告知缺少依据
4 A 6 告知缺少依据
```

第三步换成别的日期时，即使预约 A 的真实状态是正确的，回读载荷也不再能作为完成证据。第四步换值时，数据库仍然正确，用户收到的却是缺乏依据的承诺。这两类异常需要不同的负责方，应该分别统计工具结果与通知内容。

缺少序号 3 的记录返回「证据不足」。这个结论依赖于测试侧保证事件总数和连续编号。若线上日志允许省略只读调用，或多个分区各自排序，单看一个空洞无法判断哪一类事件消失了。需要用独立的写入回执、关联编号、来源顺序和采集完整性标记重建。查不清时单列未知数，在总样本里保留它们。

## 怎样扩到跨多天的任务

首先区分工具请求和工具生效。一次超时后重试，可能只对应一次真实变更。以[工具回执]({{base}}/project/inference-deployment/tool-outbox/)归并实际动作，同时保留所有尝试估算耗时与成本。并发事件之间若没有可信的先后证据，不能靠两个机器的本地时钟勉强排出顺序。

其次核对委托版本。用户今天批准第七天，明天改为第八天，旧批准不能继续用于新动作。把授权与具体对象、参数和有效期绑定，保留撤回和重新批准的时间。验证每次决策时可用的证据，要按[当时可见的工具状态]({{base}}/project/inference-deployment/agent-time-travel/)读取。

最后测试评测器自身。拿一条通过的轨迹，分别交换原本应独立的两步，插入一次只读查询，撤掉批准，改变目标编号，重复一项外部写入，并模拟回执缺失。提前写下每种变体是否应当通过、拒绝或进入复核。一次规则升级若同时拒绝两条合法顺序中的一条，就先修正判定器，再讨论模型是否退化。

这两段代码只处理有限的任务定义。它们没有覆盖价格变化、多人审批或撤销后的补偿流程。增加业务条件时，先构造一对终态相同、应当得到不同判决的轨迹，再扩大评测规模。这样每一项新规则都有清楚的理由和验收样本。
