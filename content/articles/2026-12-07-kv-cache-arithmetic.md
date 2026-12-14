---
title: KV cache 到底多大？从每个 token 算到整批请求
date: 2026-12-07
tags: [inference, attention, math]
summary: 同样是 128K 上下文，缓存为什么会从 40 GiB 降到 8.58 GiB？把头数、存储精度和并发分开算。
math: true
ran: Python 3.12
chapters: ["5.7", "5.10", "9.2", "9.10"]
papers:
  - title: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"
    authors: Ainslie et al.
    venue: EMNLP 2023
    url: https://arxiv.org/abs/2305.13245
  - title: "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model"
    authors: DeepSeek-AI
    venue: arXiv 2024
    url: https://arxiv.org/html/2405.04434v5
  - title: Efficient Memory Management for Large Language Model Serving with PagedAttention
    authors: Kwon et al.
    venue: SOSP 2023
    url: https://arxiv.org/abs/2309.06180
---
模型权重已经装进显存，为什么再接几条长请求就放不下了？生成下一个 token 时，模型会反复使用此前各位置的键（K）和值（V）。把它们留在内存里，便能省去重算的开销。这笔账随请求增长。

## 从一个位置开始

先看标准多头注意力（MHA）。假设有 80 层，每层 64 个查询头，每头 128 维，键和值维度相同。每个 BF16 元素占 2 字节。添加一个位置，就要给每层的每个头各存一条键向量和一条值向量。

$$
C = 2 \times L \times n_{kv} \times d_h \times b
$$

这里 $C$ 是整模型每个 token 的**缓存字节数**。$L$ 为层数，$n_{kv}$ 为键值头数，$d_h$ 为头维度，$b$ 为每个元素的字节数。开头的 2 表示 K 和 V 各一份。若两者维度不同，就把 $2d_h$ 换成 $d_k+d_v$。

分组查询注意力（GQA）让多个查询头共用一组 K、V。把 64 个查询头分成 8 组，每组 8 个查询头，就只需存 8 个键值头。代入公式，$2×80×8×128×2=327680$ 字节，即 320 KiB。单请求占满 128K 个位置时，缓存占 $320×131072/1024^2=40$ GiB。这里 1K 表示 1024 个位置。

## 改变存储对象

DeepSeek-V2 论文第 2.1 节给出另一种思路。多头潜在注意力（MLA）可以缓存压缩后的联合表示和一段携带位置信息的共享键。采用这种实现时，公式变成 $L(d_c+d_r)b$。

下面用 [DeepSeek-V3 配置](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json)中的 61 层、512 维压缩表示和 64 维位置键做一次估算。假设这两部分都按 BF16 存储，忽略额外预测模块。其余行均为教学配置。比较不同架构时还要看层数和维度，不能把整张表的差异全归给一种技术。

```python
T = 128 * 1024

def gqa(layers, kv_heads, size=2):
    return 2 * layers * kv_heads * 128 * size

def report(name, per_token, fixed=0):
    gib = (per_token * T + fixed) / 1024**3
    print(f"{name:12} {per_token / 1024:6.2f} KiB/token  {gib:6.2f} GiB")

report("MHA", gqa(80, 64))
report("GQA", gqa(80, 8))
report("GQA 8-bit", gqa(80, 8, 1))
report("MLA", 61 * (512 + 64) * 2)
report("Hybrid", gqa(20, 8), 60 * 2 * 1024**2)
```

```output
MHA          2560.00 KiB/token  320.00 GiB
GQA          320.00 KiB/token   40.00 GiB
GQA 8-bit    160.00 KiB/token   20.00 GiB
MLA           68.62 KiB/token    8.58 GiB
Hybrid        80.00 KiB/token   10.12 GiB
```

最后一行是假想的混合结构。20 层全局注意力随长度增长，另 60 层各留一份 2 MiB 的定长状态，总占用为 $80\,\mathrm{KiB}×T+120\,\mathrm{MiB}$。若换成滑窗层，那些层应按实际保留的 $\min(T,W)$ 个位置计算，$W$ 为窗口大小。

!!! warning "少读和少存是两个问题"
    若每步只挑 512 个历史位置来计算，但下一步仍可以选中任意历史位置，未选中的缓存还得保留。仅凭稀疏计算比例，推不出缓存容量。量化的估算也要加上缩放因子、对齐等额外空间。

## 从一条请求到一批

没有前缀共享、没有裁剪、各层配置相同时，逻辑总量为 $C\sum_i T_i$。每个 $T_i$ 都要包含已缓存的提示词和新生成的部分。两条请求分别驻留 1K 和 7K 个位置，用上面的 GQA 配置实际需要 2.5 GiB 的有效数据。若每条都预留 8K，分配量就是 5 GiB。

再看共享。假设有三个长度为 19 的请求，前 16 个 token 完全相同，推理条件一致。每块放 8 个位置，只共享填满的公共块。

```python
from math import ceil
length, prefix, block, requests = 19, 16, 8, 3
private = requests * ceil(length / block)
shared = prefix // block
physical = shared + requests * (ceil(length / block) - shared)
print("独立分配 / 共享后块数", private, physical)
print("实际分配槽位", physical * block)
print("未使用的尾部槽位", physical * block - (prefix + requests * (length - prefix)))
```

```output
独立分配 / 共享后块数 9 5
实际分配槽位 40
未使用的尾部槽位 15
```

三条请求在逻辑上共用到 57 个位置，去重后只剩 25 个不同位置。按块分配时仍要付出 40 个槽位的成本。给缓存做预算时，先确定自己测量的是哪一个数。

## 反推并发上限

假设扣掉权重、临时张量和运行余量后，留给 KV 的预算有 48 GiB。按 320 KiB/token，每条请求允许输入 6K、最多再生成 2K。每条预留 2.5 GiB，最多可同时保证 19 条请求的缓存空间。若只按输入长度算，会误以为能容纳 25 条。

这只是容量上界。要判断能否满足延迟目标，还要实测首个 token 的等待时间和后续 token 的生成间隔。想看缓存中的键怎样参与下一步计算，可以动手做[因果注意力实验]({{base}}/project/attention-lab/)。
