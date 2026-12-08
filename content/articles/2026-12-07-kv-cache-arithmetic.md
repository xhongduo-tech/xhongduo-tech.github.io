---
title: KV cache 到底多大：从 MHA 到 GQA、MLA，再到混合注意力的手算
date: 2026-12-07
tags: [inference, attention, math]
summary: 一个不到 40 行的 Python 脚本，把「上下文变长到底贵在哪」变成可以对账的数字：同样 128K 上下文，KV 可以从 40 GiB 一路降到个位数。
math: true
chapters: ["5.10", "9.10"]
papers:
  - title: "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints"
    authors: Ainslie et al.
    venue: EMNLP 2023
    url: https://arxiv.org/abs/2305.13245
  - title: "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model"
    authors: DeepSeek-AI
    venue: arXiv 2024
    url: https://arxiv.org/abs/2405.04434
---
长上下文推理的第一堵墙不是算力，是 **KV cache 占的显存**。2026 年的前沿开源模型几乎都在这一件事上做文章：稀疏、压缩、线性混合、滑窗……每一种路线省的是同一个量。本文把这个量算清楚。

## 1. 公式

对一个带 $L$ 层的 Transformer，每个 token 每层需要缓存的 K 与 V 的字节数（以 MHA / GQA 为例）：

$$
\text{bytes/token} = 2 \times L \times n_{kv} \times d_h \times b
$$

其中 $n_{kv}$ 是 KV 头数，$d_h$ 是每头维度，$b$ 是每个元素的字节数（BF16 为 2，FP8 为 1，FP4 约为 0.5 加上缩放因子开销）。系数 2 来自 K 和 V 两份。

- **MHA**：$n_{kv} = n_{heads}$，最贵。
- **GQA**：多个查询头共享一组 KV，$n_{kv} < n_{heads}$，常见 $n_{kv}=8$。
- **MLA**（DeepSeek 系）：不缓存 K、V 本身，而缓存一个低秩潜变量与一小段 RoPE 键，每层每 token 只需 $(d_c + d_r)\times b$。

总缓存 $= \text{bytes/token} \times T \times \text{并发数}$。注意它与上下文长度 $T$ **线性**增长，与并发数也线性增长——这就是为什么长上下文 + 高并发会把显存吃光。

## 2. 不到 40 行的脚本

```python
GiB = 1024 ** 3

def gqa(layers, n_kv, d_head, bytes_per=2):
    """MHA / GQA：每 token 的 KV 字节数"""
    return 2 * layers * n_kv * d_head * bytes_per

def mla(layers, d_latent, d_rope, bytes_per=2):
    """MLA：缓存低秩潜变量 + 解耦 RoPE 键"""
    return layers * (d_latent + d_rope) * bytes_per

def hybrid(full_layers, linear_layers, n_kv, d_head, state_bytes_per_layer, bytes_per=2):
    """线性/全注意力混合：全注意力层随长度增长；线性层只有固定大小的状态"""
    per_token = 2 * full_layers * n_kv * d_head * bytes_per
    fixed = linear_layers * state_bytes_per_layer
    return per_token, fixed

T = 128 * 1024
rows = [
    ("Llama-3-8B   (GQA, BF16)", gqa(32, 8, 128)),
    ("Llama-3-70B  (GQA, BF16)", gqa(80, 8, 128)),
    ("Llama-3-70B  (GQA, FP8)",  gqa(80, 8, 128, bytes_per=1)),
    ("DeepSeek-V3  (MLA, BF16)", mla(61, 512, 64)),
]
for name, per_tok in rows:
    print(f"{name:28s} {per_tok/1024:8.1f} KiB/token   128K -> {per_tok*T/GiB:6.2f} GiB")

# 假想的 3:1 混合模型（仅演示公式，非任何真实模型的配置）：
# 80 层中 20 层全注意力（8 KV 头 × 128），60 层线性层，每层状态 2 MiB
per_tok, fixed = hybrid(20, 60, 8, 128, 2 * 1024 ** 2)
print(f"{'假想 3:1 混合 (BF16)':26s} {per_tok/1024:8.1f} KiB/token   128K -> {(per_tok*T + fixed)/GiB:6.2f} GiB")
```

运行结果：

```text
Llama-3-8B   (GQA, BF16)          128.0 KiB/token   128K ->  16.00 GiB
Llama-3-70B  (GQA, BF16)          320.0 KiB/token   128K ->  40.00 GiB
Llama-3-70B  (GQA, FP8)           160.0 KiB/token   128K ->  20.00 GiB
DeepSeek-V3  (MLA, BF16)           68.6 KiB/token   128K ->   8.58 GiB
假想 3:1 混合 (BF16)               80.0 KiB/token   128K ->  10.12 GiB
```

## 3. 读懂这张表

| 手段 | 省的是哪个因子 | 代价 |
| --- | --- | --- |
| GQA | $n_{kv}$：8 组而非 64 个头 | 表达力略降，几乎免费 |
| KV 量化（FP8 / FP4） | $b$：字节数减半 / 再减半 | 精度风险，需要块缩放 |
| MLA | 把 $2 n_{kv} d_h$ 压成 $d_c + d_r$ | 需要专用内核；吸收矩阵技巧 |
| 线性混合 | 层数：大部分层的 KV 变成固定大小状态 | 召回能力下降，要保留少量全注意力层 |
| 稀疏 / 压缩注意力 | 参与计算的 token 数，或 KV 本身被压缩 | 需要 indexer；训练要做改造 |
| 滑动窗口 | 局部层的 $T$ 被窗口大小封顶 | 全局信息只能靠全局层 |

两点值得记住：

1. **这些手段是乘法关系，可以叠加。** 例如 MLA 之上再用 FP8 存储，缓存再减半；混合注意力里的全注意力层再用 GQA，因子继续相乘。
2. **混合模型的缓存不再是「每 token 多少字节」的纯线性函数**，而是 $\text{固定状态} + \text{每 token 字节} \times T$。这会改变推理引擎的前缀缓存设计——缓存的是"某个位置的状态快照"，而不是可以按块拼接的 KV。

## 4. 并发才是真正的乘数

单请求 40 GiB 听起来还行，但服务端要同时服务几十个请求：

$$
\text{KV 总量} = \text{bytes/token} \times T_{avg} \times N_{concurrent}
$$

若 70B 模型在 FP8 下做 128K 上下文、32 并发，仅 KV 就是 $20 \times 32 = 640$ GiB——这已经超过单台 8 卡节点的显存总和。所以才会有：PD 分离、KV 分层到主机内存、前缀复用，以及本文开头那一长串"省 KV"的架构工作。

## 5. 自己动手

- 打开任意开源模型的 `config.json`，找到 `num_hidden_layers`、`num_key_value_heads`、`head_dim`（或 `hidden_size / num_attention_heads`），代入 `gqa()`。
- 对于混合模型，先数清楚各层类型（`layer_types` 一类字段），再区分「随长度增长」与「固定大小」两部分。
- 把 $T$ 从 8K 画到 1M，看三条曲线的斜率，就知道每种路线在哪个区间开始占优。

> 脚本里的 Llama-3 与 DeepSeek-V3 配置（层数、KV 头数、潜变量维度）来自它们公开的模型配置；"假想混合"仅用于演示公式。
