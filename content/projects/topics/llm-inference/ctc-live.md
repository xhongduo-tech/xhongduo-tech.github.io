---
title: 「看」与「看看」之间，流式解码要记住什么
summary: 给同一条识别路径换三千多种切分，找到拼接多字与少字的成因。用穷举、PyTorch 损失和前缀递推交叉核验，区分逐帧最佳路径与总概率最大的文本。
points:
  - 保留分包边界上的原始符号
  - 用全部对齐路径校验识别结果
  - 分开积累以空白和标签结尾的概率
src: "[Graves 等，CTC 原论文](https://www.cs.toronto.edu/~graves/icml_2006.pdf) · [PyTorch 2.8 的 CTCLoss](https://docs.pytorch.org/docs/2.8/generated/torch.nn.CTCLoss.html)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [llm-inference/stft-causality, llm-inference/stream-edit, llm-inference/beam-parents, llm-inference/sequence-scoring]
tags: [流式识别, CTC, 前缀搜索, 重复标签, 序列评分]
---

## 两段文字拼不回原意

识别器先返回「去看」，接着返回「看展」。拼起来是「去看看展」。如果产品把接缝处重复的字折叠掉，就会变成「去看展」。两句都符合语法，应该选哪一个？

先把问题收窄到使用 CTC 的语音系统。CTC 允许输出序列比输入时间步短，也允许同一个字在许多步上持续占优。把每步预测的原始标签排起来，称为一条路径。除了可见标签，路径中还包含不产生文字的空白符。这里用下划线表示空白，汉字各作为一个标签。

从路径还原文字时，先合并**连续相同**的标签，再去掉空白。于是 `看看` 表示一个持续的「看」，`看_看` 才表示两个「看」。如果只拿到两段已经渲染的文字，原始接缝是否存在空白的信息已经丢失。

{{fig:ctc-seam|两条路径在各自段内都能解成「去看」与「看展」。上方两个看跨边界相连，下方在两者之间还有一步空白。}}

## 贪心解码的跨包状态

假设编码器已经给出了固定且不重叠的帧序列，每步只取概率最大的一个标签。维护一个前一帧原始标签 `prev`。当前标签既非空白又与前一帧不同，就输出它。无论是否输出，都要把当前标签写入 `prev`。一整包只有空白，虽然没有可见输出，仍然可能改变下一包的结果。

下面用 Python 3.12.16 测试三种接缝。再枚举只含「看」「展」和空白的所有六步路径，每条路径从五个位置分别切一次，验证连续处理等价于整条处理。

```python
from itertools import product

def stream(parts):
    prev = "_"
    out = []
    for part in parts:
        for token in part:
            if token != "_" and token != prev:
                out.append(token)
            prev = token
    return "".join(out)

for chunks in [("去看", "看展"), ("去看_", "看展"), ("看", "_", "看")]:
    reset = "".join(stream([p]) for p in chunks)
    local = [stream([p]) for p in chunks]
    print(chunks, "连续", stream(chunks), "重置", reset, "再折叠", stream(local))

cases = errors = 0
for x in product("看展_", repeat=6):
    want = stream([x])
    for n in range(1, 6):
        assert stream([x[:n], x[n:]]) == want
        errors += (stream([x[:n]]) + stream([x[n:]]) != want)
        cases += 1
print(cases, "种切分中，重置后有", errors, "种改变结果")
```

```output
('去看', '看展') 连续 去看展 重置 去看看展 再折叠 去看展
('去看_', '看展') 连续 去看看展 重置 去看看展 再折叠 去看展
('看', '_', '看') 连续 看看 重置 看看 再折叠 看
3645 种切分中，重置后有 810 种改变结果
```

直接重置后有 810 种切分引入错误。可以独立验算。固定切口，两侧必须是相同的非空白标签，有两种选法。剩余四个位置各有三种，乘五个切口，得到 2 × 81 × 5 = 810。这是对等权路径集合的计数，不能当作真实语音系统的错误率。

再对各包解码结果去一遍重，第一行修好了，第二、三行都丢了一个字。如果输入本身是重复覆盖的滑动块，还要先按模型有效输出区域处理重合帧。原始路径里多插了一段旧帧，保留前一个符号也无法自动纠正。

## 每一帧都选得最稳，整句却可能输掉

换一个手算例子。每个时间步只有两种选择，空白概率 0.6，「看」概率 0.4。给定模型输出，按 CTC 的路径概率分解，每条两步路径的概率是两步对应概率的乘积。

{{fig:ctc-sum|双空白是概率最高的单条路径。其他三条路径分别落到同一个文字结果，把它们的概率相加后，「看」超过空文本。}}

贪心会连续选两次空白，得到空文本，概率 0.36。出现一个「看」的路径却有三条，`_看`、`看_` 和 `看看` 合计 0.24 + 0.24 + 0.16 = 0.64。最可能的路径，只能为它对应文本的总概率给出一个下界。

用 PyTorch 2.8.0 在 CPU 上核算。`CTCLoss` 的输入为对数概率，排列成时间、批量、类别三个维度。关掉批量归约，对每个目标分别计算负对数似然，再取负指数，与穷举出的一样长度文本的概率核对。这里只有一个可见字，所以长度唯一确定文本。

```bash
python - <<'PY'
from collections import defaultdict
from itertools import product
from math import exp, prod
import torch

def loss(time, target, zero=False):
    p = torch.tensor([[.6, .4]] * time, dtype=torch.float64)
    f = torch.nn.CTCLoss(blank=0, reduction="none", zero_infinity=zero)
    return f(p.log()[:, None, :], torch.tensor(target, dtype=torch.long),
             torch.tensor([time]), torch.tensor([len(target)])).item()

for t in (2, 3):
    mass = defaultdict(float)
    for path in product([0, 1], repeat=t):
        k = sum(v == 1 and (i == 0 or path[i-1] != 1) for i, v in enumerate(path))
        mass[k] += prod([.6, .4][v] for v in path)
    for n in range(3):
        score = loss(t, [1] * n)
        got = exp(-score)
        print(t, "步", n, "个看", round(mass[n], 3), round(got, 3))
        assert abs(mass[n] - got) < 1e-12
print("两步对齐重复字", loss(2, [1, 1]), loss(2, [1, 1], True))
PY
```

```output
2 步 0 个看 0.36 0.36
2 步 1 个看 0.64 0.64
2 步 2 个看 0.0 0.0
3 步 0 个看 0.216 0.216
3 步 1 个看 0.688 0.688
3 步 2 个看 0.096 0.096
两步对齐重复字 inf 0.0
```

三步产生两个「看」只有一种办法，`看_看`，概率为 0.4 × 0.6 × 0.4 = 0.096。两步则根本无法完成。若目标含有若干相邻相同的标签，最少时间步数等于目标长度加上相邻相同的对数。例如三个连续的「看」需要至少五步。这里按编码器下采样后的有效步数计算，不能拿原始音频采样点数代替。

最后一行尤其容易影响训练排障。不可对齐的目标产生无穷大损失，打开 `zero_infinity` 后得到零。PyTorch 文档说明相应梯度也会被置零。若只看平均损失，有些本应暴露的数据问题会消失。训练前单独统计无法对齐的样本数，并检查裁剪长度、下采样率和重复标签。

## 为什么前缀搜索要留下两份概率

如果希望逐步累积各个文本前缀的总概率，单个 `prev` 就不够了。到第二步，「看」对应的 0.64 中，有 0.24 以空白结尾，0.40 以「看」结尾。第三步再次预测「看」时，这两份历史将走向不同文本。

1. 接一个空白。所有路径保留当前前缀，转入以空白结尾的一栏。
2. 接一个与末字不同的标签。所有路径都可以扩展一个新字。
3. 接一个与末字相同的标签。只有此前以空白结尾的路径可以新增这个字，其余部分留在原前缀。

下面的递推针对单字符标签，状态中的两个数按「空白结尾、可见标签结尾」排列。初始为空前缀，全部质量放在空白一侧。每步检查所有状态的概率和是否仍然为 1。

```python
from collections import defaultdict

def extend(state, probs):
    nxt = defaultdict(lambda: [0., 0.])
    for prefix, (end_blank, end_label) in state.items():
        total = end_blank + end_label
        nxt[prefix][0] += total * probs["_"]
        for ch, p in probs.items():
            if ch == "_":
                continue
            if prefix.endswith(ch):
                nxt[prefix][1] += end_label * p
                nxt[prefix+ch][1] += end_blank * p
            else:
                nxt[prefix+ch][1] += total * p
    return {k: v for k, v in nxt.items() if sum(v) > 0}

state = {"": (1., 0.)}
for step in range(1, 4):
    state = extend(state, {"_": .6, "看": .4})
    assert abs(sum(sum(v) for v in state.values()) - 1) < 1e-12
    print(step, {k: tuple(round(p, 3) for p in v) for k, v in state.items()})
```

```output
1 {'': (0.6, 0.0), '看': (0.0, 0.4)}
2 {'': (0.36, 0.0), '看': (0.24, 0.4)}
3 {'': (0.216, 0.0), '看': (0.384, 0.304), '看看': (0.0, 0.096)}
```

第三步，「看」的两栏之和为 0.384 + 0.304 = 0.688，「看看」为 0.096，与前面的两条独立路径吻合。若在第二步把 0.64 全算作同一种结尾，新增第二个「看」的质量就会被估成 0 或 0.256，两种都错。

完整保留所有前缀很快会耗尽内存。实际搜索常会截断候选，并改用对数空间求和。此时保留下来的总质量可以降低，早期删掉的前缀也可能在未来成为赢家。改变束宽、引入语言模型或词典约束，都需要重新说明最终分数含义。若标签由多个字符组成，前缀和末标签要按词元编号保存，渲染字符串相同不保证解码状态相同。

## 把三类错误分开验收

先保存同一份固定帧分数，随机换切口，核验整段和逐包的贪心标签是否一致。然后用足够小的词表穷举所有对齐，复核每个前缀的累计质量。最后再开启真实编码器分块，比较特征、帧分数与[可见字幕的修改]({{base}}/project/llm-inference/stream-edit/)。

第一步失败检查接缝和空白，第二步失败检查重复标签的概率分流。只有第三步失败时，回到编码器的上下文、边界和帧批次。未来音频能改变已经计算过的历史分数时，需要保留可回退区间并从分歧点重新解码。本例证明的跨包等价性以历史帧保持不变为前提。
