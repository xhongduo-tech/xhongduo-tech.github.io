---
title: 路由器选中了专家，为什么这个词元没有得到计算
summary: 在 Switch Transformers 的真实路由器上把专家容量设成两项，改变组内顺序和分组边界。检查首选编号、实际派发掩码与稀疏层输出为何会给出不同计数。
points:
  - 区分首选概率与实际接纳
  - 按输入顺序重放专家容量冲突
  - 用非零对照核验实际专家调用
src: "[Switch Transformers 原论文](https://arxiv.org/abs/2101.03961) · [Transformers 4.57.3 的 Switch 路由与稀疏层实现](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/switch_transformers/modeling_switch_transformers.py) · [PyTorch 2.8 argmax 的并列处理](https://docs.pytorch.org/docs/2.8/generated/torch.argmax.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [llm-inference/moe-inference, ai-servers/expert-exchange, ai-servers/ddp-unused]
tags: [混合专家, Switch Transformers, 路由, 容量上限, 批处理]
---

## 两个专家各有两个位置，四个词元够不够放

一组里一共四个词元，两个专家最多各接收两个。直觉上总容量恰好等于需求，所有词元都应该能完成计算。实际路由统计却出现三个词元首选专家 0，一个首选专家 1。若每个词元只允许选择一个专家，且没有改派机制，专家 1 的空位就不能自动接住专家 0 的溢出。

先固定一种可以逐行核对的实现。本文使用 Transformers 4.57.3 里的 `SwitchTransformersTop1Router`。每个输入位置得到两个专家分数，按概率最高的一项生成独热选择，再沿输入组内的位置维度做累计计数，超过该专家容量的派发位置被清零。其他系统可能采用不同的优先级、容量规划或完全不丢分支，这里的结论只针对这一条执行路径。

## 让门控分数一眼就能读懂

取四个二维输入。A 为 [1, 0]，B 为 [2, 0]，C 为 [8, 0]，D 为 [0, 3]。将路由器的线性层设为单位矩阵，输入就是原始专家分数。前三个词元都更偏好第 0 个专家，其中 C 的两个分数相差最大，偏好最明确。

当输入顺序为 A、B、C、D，专家 0 在三个位置上的累计需求分别为 1、2、3。容量只有 2，因此第三个词元 C 在这一层不会获得专家派发。它即使有最高的首选概率，也无法在这段实现里自动挤掉前面的 A。

{{fig:capacity-rows|左边列出两个专家的原始分数，中间累积每个专家的需求，右边表示容量检查后的实际派发。第三行虽然首选专家 0，最后两个掩码位都是零。}}

下面以 Python 3.12.16、PyTorch 2.8.0、Transformers 4.57.3 在 CPU 上运行这个内部路由模块。程序关闭随机扰动，指定评估模式，直接设置权重，不下载模型。输出依次列出每个测试位置的最大输入值、首选编号、实际接纳编号，以及直接对派发掩码取最大值下标的结果。这里用 −1 表示没有专家接纳。

```bash
python - <<'PY'
import torch
from transformers import SwitchTransformersConfig
from transformers.models.switch_transformers.modeling_switch_transformers import (
    SwitchTransformersTop1Router,
)

cfg = SwitchTransformersConfig(d_model=2, num_experts=2, expert_capacity=2,
                                router_bias=False, router_jitter_noise=0.)
r = SwitchTransformersTop1Router(cfg).eval()
with torch.no_grad():
    r.classifier.weight.copy_(torch.eye(2))
    x = torch.tensor([[[1.,0.],[2.,0.],[8.,0.],[0.,3.]]])
    for part in (x, x[:, [2,0,1,3]], x.reshape(2,2,2)):
        mask, prob, scores = r(part)
        wanted = scores.argmax(dim=-1)
        chosen = mask.argmax(dim=-1).masked_fill(mask.sum(dim=-1)==0, -1)
        print("位置值", part.amax(dim=-1).tolist())
        print("首选", wanted.tolist(), "实际", chosen.tolist())
        print("直接取最大下标", mask.argmax(dim=-1).tolist())
PY
```

```output
位置值 [[1.0, 2.0, 8.0, 3.0]]
首选 [[0, 0, 0, 1]] 实际 [[0, 0, -1, 1]]
直接取最大下标 [[0, 0, 0, 1]]
位置值 [[8.0, 1.0, 2.0, 3.0]]
首选 [[0, 0, 0, 1]] 实际 [[0, 0, -1, 1]]
直接取最大下标 [[0, 0, 0, 1]]
位置值 [[1.0, 2.0], [8.0, 3.0]]
首选 [[0, 0], [0, 1]] 实际 [[0, 0], [0, 1]]
直接取最大下标 [[0, 0], [0, 1]]
```

第一组的第三个词元 C 被跳过。第二组把 C 移到最前，首选编号序列仍然是 0、0、0、1，发生溢出的也仍然是第三个位置。跟踪输入身份就能看到，原来匹配最强的 C 现在获得了计算，排在第三位的 B 被跳过。

第三组把原始四个词元重新组织为两组，每组两个。第一组 A、B 都给专家 0，第二组 C、D 分别给专家 0 和 1。这时计数在新组重新开始，四个词元全部被接纳。这里同时增加了两组可用的容量预算。不能据此得出「只要改一下批形状就可以免费修复溢出」的结论。

## 一个看起来完整的编号数组

派发掩码是每个位置对应的两位向量。真正交给专家 0 的词元对应 [1, 0]，交给专家 1 的对应 [0, 1]，没有获得派发的位置是 [0, 0]。对最后一种情况调用 `argmax`，两个元素并列最大，PyTorch 返回第一个最大值的位置 0。

这就造成一个诊断陷阱。如果只统计上面第三行的编号，未派发位置会被误算到专家 0。首选三项，统计也三项，看起来所有请求都到了。正确计数要从实际派发掩码按专家求和，同时分别统计每行没有任何接纳的数量。

{{fig:capacity-mask|对两位掩码只保留最大值下标会将两种不同状态合并。把每行的接纳数一同保留，才能区分专家 0 和未派发。}}

再往下检查真实的稀疏前馈模块。为了让输出可解释，把内部各专家替换为恒等映射，但保留实际路由、容量筛选、索引和门控缩放。所有输入都是非零向量。若某个位置确实得到专家处理，在这个特定夹具里，门控加权后的输出仍然非零。

```bash
python - <<'PY'
import torch
from transformers import SwitchTransformersConfig
from transformers.models.switch_transformers.modeling_switch_transformers import (
    SwitchTransformersSparseMLP,
)

cfg = SwitchTransformersConfig(d_model=2, num_experts=2, expert_capacity=2,
                                router_bias=False, router_jitter_noise=0.)
m = SwitchTransformersSparseMLP(cfg, expert_class=lambda c: torch.nn.Identity()).eval()
with torch.no_grad():
    m.router.classifier.weight.copy_(torch.eye(2))
    x = torch.tensor([[[1.,0.],[2.,0.],[8.,0.],[0.,3.]]])
    out, (_, ids) = m(x)
    print("返回编号", ids.tolist())
    print("非零输出", out.abs().sum(-1).gt(0).tolist())
    assert out[0,2].abs().sum().item() == 0
PY
```

```output
返回编号 [[0, 0, 0, 1]]
非零输出 [[True, True, False, True]]
```

返回编号仍然有三个 0。第三个位置在稀疏前馈分支的输出却全为零。该版本的稀疏层先构造一个零张量，只向实际接纳的位置写入专家结果，再乘以门控权重。这一实验没有经过外层残差连接，不能据此说这个词元从整条模型序列里被删除。真实专家也可能输出合法的零向量，线上仍应以派发表和实际调用计数为准。

## 枚举全部二十四种顺序

固定四个词元的偏好不变，按组内次序接受每个专家最早到来的若干项。下面用标准库枚举全部 24 种排列，逐一改变专家容量。每行四个数字分别是 A、B、C、D 在全部排列中被跳过的次数，最后是总次数。

```python
from collections import Counter
from itertools import permutations

tokens = {"A":(0,1), "B":(0,2), "C":(0,8), "D":(1,3)}

def skipped(order, cap):
    count = Counter()
    for i in order:
        expert, _ = tokens[i]
        count[expert] += 1
        if count[expert] > cap:
            yield i

for capacity in (1,2,3):
    lost = Counter(x for p in permutations(tokens) for x in skipped(p, capacity))
    print(capacity, [lost[k] for k in tokens], sum(lost.values()))
quality_first = sorted(tokens, key=lambda t:-tokens[t][1])
print(quality_first, list(skipped(quality_first, 2)))
```

```output
1 [16, 16, 16, 0] 48
2 [8, 8, 8, 0] 24
3 [0, 0, 0, 0] 0
['C', 'D', 'B', 'A'] ['A']
```

容量为 1 时，三个竞争者每次有两个被跳过，合计 48 次。容量为 2 时，三者各有八次排在本专家的最后，D 始终获准。容量为 3 时没有溢出。等权枚举只能说明三种身份在所有排列中受到的影响。若真实批次按长度或到达时间排列，某些业务位置总在后面，溢出可以长期集中在它们身上。

最后一行人为改为按两项分数的间距从大到小排。此例每个输入都恰好有一个零分，另一个分量就是间距。C 和 B 优先取得第 0 个专家的两个位置，被跳过的变成 A。这个排序是用于比较的另一种策略，不是前面真实模块的默认逻辑。即使两种策略的接纳总量一致，也会改变被送去计算的内容。

## 在引擎里按什么顺序验收

先取一小组固定输入，记录每一层的分组边界、原始词元身份、首选专家、容量筛选后的分配、真正到达专家的行数与最终合并位置。按组统计需求、接纳、溢出和空闲容量。对这里的一对一路由，应有总接纳数加未接纳数等于有效词元数。若有多个候选专家，要另外统计每个词元保留了多少分支。

再对同一组输入做位置交换、组边界调整和容量放宽三项对照。首选未变、派发改变，先查容量规则。派发不变、专家到达的内容改变，沿[分段交换]({{base}}/project/ai-servers/expert-exchange/)查行号还原。专家输出一致、最终结果不同，再核对门控权重和合并。把首选直方图、实际执行量和最终任务质量同时保留下来，才能判断增加容量、调整路由或优化通信究竟解决了哪一层问题。
