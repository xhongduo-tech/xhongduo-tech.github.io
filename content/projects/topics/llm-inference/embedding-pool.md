---
title: 同一句话换一批队友，检索向量为什么变了
summary: 在一个本地两层 BERT 上分开切换编码器注意力和句向量池化的掩码。再用两个二维候选复现检索排名反转，区分填充污染与索引度量不一致。
points:
  - 构造单条与混合批次的一致性检查
  - 分别定位编码阶段和池化阶段的填充影响
  - 按索引约定复核点积与余弦排名
src: "[Transformers 4.57.3 BERT 实现](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/bert/modeling_bert.py) · [MiniLM 句向量模型卡的掩码池化示例](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [Faiss 内积与余弦检索](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)"
verified: 2026-12-28
updated: 2026-12-28
math: true
ran: Python 3.12.16
see_also: [llm-inference/padding-mask, llm-inference/packed-boundaries, llm-inference/sequence-scoring]
tags: [句向量, 池化, 检索, 填充掩码, 向量归一化]
---

## 索引没更新，结果列表却在变化

同一条查询单独发给嵌入模型，第一名是文档 A。混入几条更长的问题一起编码，第一名却变成 B。冻结索引重新测试，结果仍然跟着批里的最长文本改变。先绕开近似检索，用相同的词元编号比较句向量，确认变化是不是在进入索引之前就出现了。

选择一个具体的编码契约。先用双向编码器得到每个位置的最后一层表示，再对有效位置做平均池化，最后按检索接口要求决定是否单位化。本文把起始符和结束符也当成有效位置，填充位一律排除。不同模型可能要求取第一个位置、最后一个有效位置、加权平均或独立投影头，应先读所部署模型自己的约定。

## 填充要在两个不同的位置处理

假设短句只有三个有效词元 [1, 10, 2]。与一条六词元句子一同运行，右侧增加三个填充位置 [0, 0, 0]。有效掩码为 [1, 1, 1, 0, 0, 0]。它在管线里要使用两次。

第一处是注意力。真实词元在聚合上下文时，不能把后面的填充当作允许读取的键值。第二处是输出聚合。即使真实词元完全没有受到填充影响，填充位置自己的输出向量也未必全为零。把六个位置一起取平均，仍然会把不应参与的结果送到索引。

{{fig:pool-double|前一个掩码约束有效查询能读取哪些键，后一个掩码在句向量聚合前选择哪些输出行。两次使用相同的位置集合，执行的却是不同操作。}}

对第 i 个位置的输出向量 hᵢ 和 0、1 掩码 mᵢ，均值池化是

$$
e = \frac{\sum_i m_i h_i}{\sum_i m_i}.
$$

这里分母要求大于零。所有位置都无效时，应按服务协议拒绝、单列空输入或采取有明确定义的回退。仅给分母设一个很小的下限虽然可以避免直接除零，但不会自动得到一个有可解释语义的有效向量。

## 把两个掩码各关一次

用 Python 3.12.16、PyTorch 2.8.0 和 Transformers 4.57.3 创建一个随机初始化的两层 BERT。程序不下载权重或词表，在 CPU 上用双精度执行，关闭训练态随机失活，选择 eager 注意力。测试目的只是定位管线依赖，不能用该模型的检索效果评价真实语义质量。

先对三词元短句独立运行，保存三个输出位置及其平均值。随后把右填充的短句与长句组成批次，分别切换编码器是否屏蔽填充、池化是否排除填充。比较短句的前三行和最后得到的向量，容差取绝对误差 1e−8。

```bash
python - <<'PY'
import torch
from transformers import BertConfig, BertModel

torch.manual_seed(25)
cfg = BertConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                 num_hidden_layers=2, num_attention_heads=4, pad_token_id=0,
                 attn_implementation="eager")
model = BertModel(cfg, add_pooling_layer=False).double().eval()
short = torch.tensor([[1,10,2]])
batch = torch.tensor([[1,10,2,0,0,0],[1,7,8,9,11,2]])

@torch.no_grad()
def embedding(ids, fix_attention, fix_pool):
    keep = ids.ne(0)
    mask = keep if fix_attention else torch.ones_like(keep)
    h = model(ids, attention_mask=mask).last_hidden_state
    w = (keep if fix_pool else torch.ones_like(keep)).unsqueeze(-1)
    pooled = (h*w).sum(dim=1)/w.sum(dim=1)
    return h[0,:3], pooled[0]

href, ref = embedding(short, True, True)
for attn, agg in [(True, True),(True, False),(False, True),(False, False)]:
    h, x = embedding(batch, attn, agg)
    print(attn, agg, "有效位置一致", torch.allclose(h,href,atol=1e-8,rtol=0),
          "句向量一致", torch.allclose(x,ref,atol=1e-8,rtol=0))
PY
```

```output
True True 有效位置一致 True 句向量一致 True
True False 有效位置一致 True 句向量一致 False
False True 有效位置一致 False 句向量一致 False
False False 有效位置一致 False 句向量一致 False
```

第一行两个阶段都处理正确，在本机测试中全部匹配。第二行短句的三个有效位置与参考一致，平均向量却变了，问题已经被缩小到聚合阶段。第三行给池化传入正确掩码，仍然无法恢复编码器之前就混入填充的表示。

为什么会出现第二行？填充词元的查表向量即使是零，位置编码、类型信息、残差和注意力计算仍然可能让它自己的输出非零。另一方面，若只在聚合时把填充行乘零，却仍按总长度六来除，短句的结果会变成正确向量的一半。这种纯倍率差异在最后的单位化后可能消失，因此原始范数也要纳入回归测试。

## 向量改变之后，为什么有时看不出排名变化

用一个独立的二维参考。查询 q 为 [1, 0]，文档 A 为 [1, 0]，B 为 [4, 3]。先比较内积。A 得 1，B 得 4。若按余弦相似度，B 的长度为 5，方向相似度只有 0.8，A 则与查询同向，得 1。

接着假设 A 的有效输出是 [1, 0]，又混入一个本来不该参与的填充输出 [0, 2]。两者等权平均后变成 [0.5, 1]。这个误差改变了方向，重新归一化也无法恢复原来的排序。

{{fig:pool-rank|以查询方向为横轴，原始 A 与查询同向，B 的横向投影更长。单位化后原始 A 领先。混入填充的 A 方向偏转，余弦分数降到约 0.447。}}

```python
from math import hypot

def dot(u,v):
    return sum(a*b for a,b in zip(u,v))

def unit(x):
    n = hypot(*x)
    if not n:
        raise ValueError("零向量")
    return [z/n for z in x]

q = [1,0]
base = {"A":[1,0], "B":[4,3]}
mixed = {"A":[.5,1.], "B":[4,3]}
for store in [base, mixed]:
    for scale in (False, True):
        scores = {k:round(dot(q,unit(v) if scale else v), 4) for k,v in store.items()}
        print(scale, scores, max(scores, key=scores.get))
```

```output
False {'A': 1, 'B': 4} B
True {'A': 1.0, 'B': 0.8} A
False {'A': 0.5, 'B': 4} B
True {'A': 0.4472, 'B': 0.8} B
```

四行依次表示原始数据按内积与单位化内积排序，以及被污染的数据按相同两种方式排序。看第一名不足以定位原因。第一、第三行都是 B 获胜，但 A 的原始分数已经下降。第二与第四行则直接出现排名反转。

Faiss 的度量说明指出，最大内积检索可以在库向量和查询向量都进行 L2 归一化后用来计算余弦相似度。只把查询乘以一个正比例因子，对同一查询的内积排名没有影响，库向量的不同长度却会影响排名。若系统还用固定相似度阈值做拒答，查询尺度的变化同样可能让候选越过门槛。

## 怎样跑一个有定位价值的回归

第一步冻结文档、查询编号、模型版本和预处理。把同一句话分别放入长度相近、长短混合和大量填充的批次中，交换它的批内行号。核对有效词元编号、位置编号和真实掩码。这里的实测只覆盖右填充。改成左填充后，绝对位置编码模型的真实词元位置也可能变化，必须把位置策略单列成一个变量。

第二步比较有效输出行、池化前后的向量范数与最终方向。若有效输出已变，优先检查模型模式、位置和注意力掩码。若有效输出未变而句向量变，查看池化策略、特殊词元和除数。若向量完全一致而检索不同，再检查索引的度量、版本、量化和搜索参数。

第三步先在小型固定库按完整浮点向量精确计算排名，记录第一名与下一名的分数间距。候选几乎同分时，极小数值差也可能交换名次。把这种临界交换与大间距反转分别计数。最后再接上实际近似索引，用同一份查询向量判断候选召回是否变化。这样才能把编码器里的一行掩码错误与索引允许的近似误差分开。
