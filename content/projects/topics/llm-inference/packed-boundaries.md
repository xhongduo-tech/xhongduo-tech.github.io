---
title: 两段文本拼成一行，隔离了注意力还差什么
summary: 离线初始化一个两层 Llama，对比省略掩码、传全一掩码和显式分段。用同一份模型核验第二段的每个输出分数，再检查跨段标签是否被错误计入损失。
points:
  - 实测位置重置与掩码推断的版本条件
  - 用替换前段的方式检查跨段影响
  - 逐对核验因果标签移位
src: "[Transformers 4.57.3 的掩码构造](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/masking_utils.py) · [Llama 模型前向](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama/modeling_llama.py) · [因果语言模型的标签移位](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/loss/loss_utils.py)"
verified: 2026-12-28
updated: 2026-12-28
math: false
ran: Python 3.12.16
see_also: [llm-inference/causal-corner, llm-inference/sequence-scoring, ai-servers/ddp-denominator]
tags: [序列打包, 注意力掩码, 词元评分, Llama, Transformers]
---

## 只改了第一段，第二段的分数跟着变

为了减少短文本的填充开销，把两个互不相关的样本装进同一行。第一个样本有三个词元 [7, 8, 9]，第二个有两个 [15, 16]。输入长度从需要补齐的两行三列变成一行五列。希望每段的得分都等于它独立运行时的结果。

先不要拿真实语言内容来判断。即使把数字换成随机初始化模型里的任意词元，下面两个条件仍然应该成立。固定第二段，任意替换长度相同的第一段，第二段的输出不能发生超出数值容差的变化。把两段的损失合在一起时，不能凭空多出一组「用 9 预测 15」的训练目标。

这两条分别约束信息从哪里流入和哪些输出参与评分。只改其中一个，就可能得到正确的注意力和错误的平均损失，也可能得到看似合理的标签对，却早已混入其他样本的信息。

## 在五个位置上逐格画出来

拼接后的位置编号人为设成 [0, 1, 2, 0, 1]，段编号为 [0, 0, 0, 1, 1]。本文只讨论每段都是独立因果序列的情况。对查询 i 和键 j，既要满足同一段，也要满足 j 不晚于 i。两个条件的交集得到块对角形状，每个块内部又是一个下三角。

{{fig:pack-mask|五个位置中的后两行只允许读取自己的段。左下角六个格子满足通常的因果顺序，但必须因段编号不同而被屏蔽。}}

位置编号重复从零开始，只是标出了新一段的坐标。模型实现是否会进一步据此构造隔离掩码，取决于具体的调用路径。如果一个入口只把编号交给位置编码，两个样本依然有可能相互读取。反过来，某些实现会从编号中主动推断打包边界，额外补上传统的全一掩码，反而会改变执行分支。

## 一个不用下载权重的真实模型实验

下面用 Python 3.12.16、PyTorch 2.8.0 和 Transformers 4.57.3 在 CPU 上实跑。脚本只创建一个随机初始化的两层 Llama，选择 eager 注意力，不使用已有缓存，不需要分词器或网络。模型的四十个词表项没有特定语义，用来测量前向计算的依赖关系。

把第二段独立运行得到参考分数。接着把它分别接在 [7, 8, 9] 和 [30, 31, 32] 后面，在相同段内位置下换三种掩码。显式分段时使用四维加性掩码，可见位置为零，不可见位置为负无穷，两个段分别包含三行和两行。

```bash
python - <<'PY'
import torch
from transformers import LlamaConfig, LlamaForCausalLM

torch.manual_seed(12)
cfg = LlamaConfig(vocab_size=40, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=2, num_attention_heads=4,
                  num_key_value_heads=2, attn_implementation="eager")
model = LlamaForCausalLM(cfg).double().eval()
s = torch.tensor([[7,8,9]])
t = torch.tensor([[15,16]])
other = torch.tensor([[30,31,32]])
pos = torch.tensor([[0,1,2,0,1]])
segment = torch.tensor([0,0,0,1,1])
allowed = (segment[:,None] == segment[None,:]).tril()
mask = torch.zeros(5,5,dtype=torch.float64).masked_fill(~allowed, -torch.inf)

@torch.no_grad()
def score(ids, positions=None, mode='独立'):
    m = {'独立': None, '省略': None, '全一': torch.ones_like(ids), '分段': mask[None,None]}[mode]
    return model(input_ids=ids, position_ids=positions, attention_mask=m,
                 use_cache=False).logits[:, -2:, :]

ref = score(t)
for blocked in ('省略', '全一', '分段'):
    x = score(torch.cat((s,t), dim=1), pos, blocked)
    y = score(torch.cat((other,t), dim=1), pos, blocked)
    print(blocked, "匹配独立", torch.allclose(x, ref, atol=1e-8, rtol=0),
          "前段改变无影响", torch.allclose(x, y, atol=1e-8, rtol=0))
    if blocked != '全一':
        torch.testing.assert_close(x, ref, atol=1e-8, rtol=0)

with torch.no_grad():
    ids = torch.cat((s,t), dim=1)
    reference = sum(model(x, labels=x, use_cache=False).loss*(x.numel()-1)
                    for x in (s,t)) / 3
    for boundary in [False, True]:
        labels = ids.clone()
        if boundary:
            labels[:,3] = -100
        loss = model(ids, labels=labels, position_ids=pos,
                     attention_mask=mask[None,None], use_cache=False).loss
        print("段首忽略", boundary, torch.isclose(loss, reference, rtol=0, atol=1e-6).item())
PY
```

```output
省略 匹配独立 True 前段改变无影响 True
全一 匹配独立 False 前段改变无影响 False
分段 匹配独立 True 前段改变无影响 True
段首忽略 False False
段首忽略 True True
```

前两列布尔结果分别检查第二段是否匹配独立计算、替换第一段后是否保持不变。本例里，省略和显式分段都通过。全一掩码两项都失败。这里比较的是两个位置上全部四十个候选的分数，哪怕最后得分最高的词元恰好相同，也能发现历史已经影响另一个样本。

为什么省略反而成功？查看 4.57.3 的 `_preprocess_mask_arguments`。当有 `position_ids`、没有显式 `attention_mask`、也没有已有缓存时，代码会调用 `find_packed_sequence_indices`，以相邻位置之差是否为 1 判断可能的新段。在本例的 PyTorch 2.8 路径上，掩码构造还会把相同段的约束合并进通常的因果条件。

一旦传入二维全一掩码，这段自动识别条件就不再成立。全一只说明这五个位置都有效，没有说明第 3 个位置属于另一个样本。换用别的模型、开启缓存、调整 PyTorch 版本或换成专用变长内核后，必须重新核对入口契约。仅靠某次默认路径通过，不能保证所有后端都会自动隔离。

## 同一份显式掩码下，损失为什么还会变

实验最后两行固定正确的分段注意力，只改变段首标签。独立样本的三词元段能产生两组相邻预测，二词元段只有一组。参考损失把各自的平均值分别乘 2 和 1 再求和，最后除以 3。两次简单平均会让第二段的每一对标签获得更高权重。

在这个版本的 `ForCausalLMLoss` 中，若没有单独提供已移位的目标，程序先给标签末尾补一个忽略值，再取从第二个标签开始的序列作为目标。因此拼接后的第 2 个位置会拿到下一位置的 15 作为监督。它自己的注意力仍然合法，损失定义却把两段串了起来。

{{fig:pack-labels|上方第二行箭头表示位置对应的下一项标签。把第二段的首个目标标为忽略，就会断开 9 到 15 的预测。把两段末尾标为忽略却会抹去两组合法预测。}}

下面用标准库直接列出被保留的标签对。`-100` 是这里采用的忽略值。通过把第 0、3 两个段首标为忽略，得到与分别计算完全一致的三组目标。整行第 0 个标签本来就不会被这次移位读取，将它一并标记便于统一处理每个样本。

```python
ids = [7,8,9,15,16]
segments = [0,0,0,1,1]
labels = [x if i and segments[i] == segments[i-1] else -100
          for i, x in enumerate(ids)]

def pairs(y):
    return [(a,b) for a,b in zip(ids,y[1:]) if b != -100]

print("不设边界", pairs(ids))
print("标出段首", pairs(labels))
print("只标段尾", pairs([7,8,-100,15,-100]))
assert pairs(labels) == [(7,8),(8,9),(15,16)]
```

```output
不设边界 [(7, 8), (8, 9), (9, 15), (15, 16)]
标出段首 [(7, 8), (8, 9), (15, 16)]
只标段尾 [(7, 8), (9, 15)]
```

如果每段显式添加起始符或结束符，要先重写独立样本的参考标签对。希望模型从段首符预测第一个正文词元时，就不能把第一个正文词元也一并删掉。若框架外已经完成移位，则需要检查预测行对应的目标值，不能在框架内再移一次。

## 在自己的打包器上做三项测试

第一项固定总长度，替换其中一段的全部词元，确认其他段的各层输出不变。第二项打乱样本顺序，按段标识恢复结果，逐段比较与独立前向的误差。第三项让其中一段只剩一个词元，按本例契约它没有内部相邻目标，不应贡献任何跨段损失。

将每段有效标签数交给[跨进程分母检查]({{base}}/project/ai-servers/ddp-denominator/)，确保打包分布变化也不会改变全局权重。若平台允许跨样本共享同一段历史，应单独写明共享范围，不直接使用这里的完全隔离条件。

最后，五乘五的矩阵用于把每个位置画清楚。长序列若实际构造完整二维矩阵，内存会随总长度平方增长。生产环境应根据后端支持选择显式分段长度、累积偏移或其他原生表示。保留这条小矩阵作为验证入口，让更快的实现始终有一个能逐格比对的参考。
