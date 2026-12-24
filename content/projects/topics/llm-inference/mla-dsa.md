---
title: MLA 与稀疏注意力
summary: MLA 把每 token 每层的 KV 压成 512 维潜变量 + 64 维解耦 RoPE 键（576 个数，仅 GQA 8 组的 28%），推理时吸收成对 latent 的 MQA；DSA 再往上加一层闪电索引器，给每个 query 选 2048 个 key，让「读」变稀疏——但 cache 仍按 O(T) 增长。
points:
  - MLA 怎样把 KV 压成潜变量
  - 稀疏注意力在长上下文里的取舍
  - 两者与内核实现的关系
src: "[DeepSeek-V2 论文](https://arxiv.org/abs/2405.04434) · [DeepSeek-V3.2-Exp 仓库](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp) · [DeepSeek-V3.2-Exp 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp) · [vLLM MLA 后端目录](https://github.com/vllm-project/vllm/tree/main/vllm/v1/attention/backends/mla) · [量化 KV cache 文档](https://github.com/vllm-project/vllm/blob/main/docs/features/quantization/quantized_kvcache.md)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [llm-inference/attention-backends, llm-inference/attention-kernels, llm-inference/kv-advanced, llm-inference/memory-ledger, llm-inference/moe-inference, llm-inference/quantization, llm-inference/deepinfer-model]
tags: [MLA, DSA, 稀疏注意力, DeepSeek, KV cache, 潜变量]
---

## 一个具体场景：128K 上下文，KV 账本长什么样

还是 61 层、128 个查询头、头维 128 的 DeepSeek 式模型（61 层是 DeepSeek-V3 / V3.2 的口径，DeepSeek-V2 是 60 层），上下文拉到 128K。标准 MHA 每 token 每层的 KV 是 $2\times128\times128=32768$ 个数；GQA 8 组是 2048 个；而 MLA 只有 $512+64=576$ 个数。换成字节：128K token 的一条请求，GQA-8（bf16）要 30.5 GiB，MLA（bf16）只要 8.6 GiB（按 V2 的 60 层算是 8.4 GiB）——这是「能不能在单卡上开这条请求」的差别。这一页先拆 MLA 如何做到这个数，再看 DeepSeek-V3.2 的 DSA 怎样让注意力只读其中一部分，以及两者怎么落到 vLLM 的内核接口里。

## MLA：把 KV 压成潜变量 + 解耦 RoPE

MLA（Multi-head Latent Attention，DeepSeek-V2，arXiv 2405.04434）的核心是一个低秩分解：不缓存每头的 K 和 V，而是缓存一个共享的潜向量 $c_t^{KV}$，需要时再上投影回每头。写成公式：

$$
c_t^{KV}=W^{DKV}h_t,\qquad
k_t^C=W^{UK}c_t^{KV},\qquad
v_t^C=W^{UV}c_t^{KV}.
$$

如果只有低秩压缩，标准的位置编码会逼你把上投影后的 K 也缓存起来（因为 RoPE 作用在 K 上，要在旋转后拼位置）。MLA 的做法是**把 RoPE 解耦出去**：另外用一条小投影生成一个 64 维的旋转键 $k_t^R=\mathrm{RoPE}(W^{KR}h_t)$，它所有头共享、单独缓存；每头的 K 由「非旋转的 $k_t^C$ 128 维 + 共享的 $k_t^R$ 64 维」拼成。于是 cache 里存的只剩 $(c_t^{KV}, k_t^R)$，共 $d_c + d_h^R = 512 + 64 = 576$ 个数。

{{fig:mla-dsa-structure|MLA 结构：压缩路径产出 c_KV(512) 并写入 cache，上投影 W_UK / W_UV 只在计算时用；解耦 RoPE 路径产出共享的 k^R(64)。}}

DeepSeek-V2 论文表 1 给了四种注意力的每 token KV 元素数（与精度无关的计数）：MHA 是 $2n_h d_h l$，GQA 是 $2n_g d_h l$，MQA 是 $2d_h l$，MLA 是 $(d_c+d_h^R)\cdot l \approx \frac{9}{2}d_h l$。论文说明 V2 取 $d_c=4d_h$、$d_h^R=d_h/2$，所以 576 个数等价于「只有 2.25 个 GQA 组」的 KV，而论文声称其效果强于 MHA。注意摘要里的「KV cache 降 93.3%」是相对 DeepSeek 67B 的整模型口径，不是这个 2.25 组；本页不拿它复算，只用表 1 的结构公式。

查询侧也做了低秩压缩（$q_t^C$ 的 rank 在 V3.2 配置里是 1536），但查询不缓存，所以它只影响算力，不影响 KV 账本。

## 把字节账算清楚

{{fig:mla-dsa-bytes|每 token 每层 KV 字节：MHA 128 头 65,536 B，GQA-8 4096 B，MLA bf16 1152 B，fp8 576 B，NVFP4 352 B；128K 序列的合计按 61 层（V3 / V3.2 口径）算。}}

```python
layers, d_c, d_rope, d_h = 61, 512, 64, 128
heads = 128
mha = 2 * heads * d_h * layers
gqa8 = 2 * 8 * d_h * layers
mla = (d_c + d_rope) * layers
print("每 token（元素，bf16 乘 2 字节）：MHA", mha, "GQA-8", gqa8, "MLA", mla)
print("MLA / GQA-8 =", f"{mla / gqa8:.3f}", "= GQA 组数", (d_c + d_rope) / (2 * d_h))
seq = 131072
for name, elem in (("MHA", mha), ("GQA-8", gqa8), ("MLA bf16", mla)):
    print(f"{name}: 128K 序列 {elem * seq * 2 / 1024**3:.1f} GiB")
print("MLA fp8:", f"{mla * seq * 1 / 1024**3:.1f} GiB")
nvfp4 = 512 * 4 // 8 + (512 // 16) + 64 * 1
print("NVFP4 每 token 每层字节拆解:", 512 * 4 // 8, "+", 512 // 16, "+", 64, "=", nvfp4)
print("NVFP4 128K:", f"{nvfp4 * layers * seq / 1024**3:.1f} GiB")
```

```output
每 token（元素，bf16 乘 2 字节）：MHA 1998848 GQA-8 124928 MLA 35136
MLA / GQA-8 = 0.281 = GQA 组数 2.25
MHA: 128K 序列 488.0 GiB
GQA-8: 128K 序列 30.5 GiB
MLA bf16: 128K 序列 8.6 GiB
MLA fp8: 4.3 GiB
NVFP4 每 token 每层字节拆解: 256 + 32 + 64 = 352
NVFP4 128K: 2.6 GiB
```

几个可以带走的数：MLA 的 576 与 GQA-8 的 2048 相比是 28.1%（省 71.9%），与 128 头 MHA 的 32768 相比是 1.76%；再叠 fp8 就是 4.3 GiB/128K，NVFP4（512 维 4 bit + 每 16 值一个 scale + 64 维 fp8）是 352 B/token/层、2.6 GiB/128K，拆解已打印在代码块里，来源是 `docs/features/quantization/quantized_kvcache.md`。

## 从结构到内核：absorbed 形式与 vLLM 的 MLA 后端

MLA 的缓存很窄，但**怎么算**有两条路，必须分清：

- **朴素（up-project）形式**：每个 token 先算出每头 K、V，再做标准注意力。这等于把省下的 cache 又摊回了计算，解码时每步要把整段历史重新上投影，得不偿失。
- **吸收（absorbed）形式**：把 $W^{UK}$ 折进查询侧——查询先与 $W^{UK}$ 相乘，变成 512 维向量，直接与 $c^{KV}$ 做点积；把 $W^{UV}$ 折进输出投影。于是注意力变成「对 512 维 latent 的 MQA」，所有 128 个头共享同一份读取，再单独补上 64 维 RoPE 的分数。这正是 MLA 能在解码时省带宽的原因，也解释了为什么 DSA 的 top-k 选择必须是 head-uniform（所有头用同一组下标）。

vLLM main 的 `vllm/v1/attention/backends/mla/` 有 26 个文件，全是围绕这套 576 维布局写的：

{{fig:mla-dsa-kernels|MLA 后端分成稠密与稀疏两族：稠密后端各自声明块大小与 KV dtype；稀疏后端与索引器端到端配套，并对 index_topk 等参数有硬约束。}}

| 后端（文件） | 块大小 | KV dtype | 备注 |
| --- | --- | --- | --- |
| FlashMLA（`flashmla.py`） | 固定 64 | auto / fp16 / bf16 / fp8 | DeepSeek 的 paged MLA 解码内核 |
| FlashAttn MLA（`flashattn_mla.py`） | MultipleOf(16) | 仅 fp16 / bf16 | 通用回退路径 |
| FlashInfer MLA / Triton MLA / CUTLASS MLA | 各自声明 | 各自声明 | 按平台与形状选 |
| FlashMLA Sparse（`flashmla_sparse.py:181`） | 稀疏 | 按配置 | DSA 稀疏 MLA |
| FlashAttn MLA Sparse（`flashattn_mla_sparse.py:41`） | 稀疏 | 按配置 | FA4 路径要求 `index_topk % 128 == 0` |
| FlashInfer MLA Sparse（`flashinfer_mla_sparse.py`） | 稀疏 | 按配置 | SM120 路径要求 `index_topk=2048` |

这张表说明一件事：**MLA 的内核不是普通注意力换个头维**。缓存是 $(c^{KV}, k^R)$ 的拼接，内核要按 absorbed 形式读 latent、单独处理 RoPE 项；每种后端又自己声明块大小与量化 dtype（例如 `flashmla.py` 的 `supported_kv_cache_dtypes` 含 fp8，而 `flashattn_mla.py` 只有 fp16/bf16）。量化 KV 也贴在这套布局上：`kv_cache_dtype="nvfp4"` 只针对 dense MLA，存 512 维 NVFP4 + 64 维 fp8。

## DSA：稀疏注意力在长上下文里怎么取舍

DeepSeek-V3.2-Exp（2025-09）在 V3.1-Terminus 的 685B MoE 骨干上**保持 MLA 不变**，只加了一个可训练的稀疏注意力机制 DSA（DeepSeek Sparse Attention），让模型在长上下文里只读一小部分历史。它有两个部件：

1. **闪电索引器（lightning indexer）**：64 个头、每头 128 维；query 从 query 潜变量 $c_Q$（1536 维）投影得到，key 是从隐状态 $h_t$ 经一个线性层 + LayerNorm 得到的**单个共享键**（128 维），再各乘每头的权重 $w_{t,j}$。打分是

$$
I_{t,s}=\sum_{j=1}^{64} w_{t,j}\,\mathrm{ReLU}(q_{t,j}\cdot k_s),
$$

然后加因果 mask、取 top-k。注意没有 softmax——只有排名有用；ReLU 让每头的负打分归零，$w_{t,j}$ 是学出来的头权重。参考实现里 q、k 先做 Hadamard 旋转再转 FP8 打分（`DeepSeek-V3.2-Exp` 的 `inference/model.py` 与 `kernel.py`）；vLLM 的索引器元数据里也按同样的块量化组织（`vllm/v1/attention/backends/mla/indexer.py`）。
2. **细粒度 token 选择**：每个 query 对全部前文打分，保留 **top-2048** 个 key（`index_topk=2048`，来自发布配置 `config_671B_v3.2.json`）。所有 128 个主注意力头共用这一组下标——选择在头维度求和之后才做。

{{fig:mla-dsa-indexer|DSA 的数据流：c_Q 与 h_t 分别产出索引器的 q^I 与共享 k^I，经 Hadamard + FP8 打分与 top-k 选出 2048 个 key；MLA cache 仍存全量 576 维，核心注意力只读选中的 2048 个。}}

### 它到底省多少：把开销写成模型

论文与官方稿里常见「核心注意力从 O(T²) 变 O(T·2048)」的说法，但**索引器本身仍是 O(T)**。把它算进去，结论会精确很多：

```python
c_main = 128 * (128 + 64 + 128)   # 每个 (query,key) 对：128 头 × (QK 192 + PV 128) 次乘加
c_idx = 64 * 128                  # 索引器每对：64 头 × 128 维
def dense(T): return T * c_main
def dsa(T): return T * c_idx + min(T, 2048) * c_main
Tcross = 2048 * c_main / (c_main - c_idx)
print(f"c_main={c_main}, c_idx={c_idx}, 比值={c_main / c_idx:.1f}x, 交叉 T≈{Tcross:.0f}")
for T in (2048, 8192, 32768, 131072):
    print(f"T={T:6d}: 密集={dense(T)/1e9:7.3f} GMAC, DSA={dsa(T)/1e9:7.3f} GMAC, 省 {dense(T)/dsa(T):.2f}x")
T = 131072
rd = (T * 128 + 2048 * 576 * 2) / (T * 576 * 2)
print(f"128K KV 读流量比（DSA/密集，字节模型）: {rd:.3f} → 省 {1/rd:.1f}x")
idx_b = 128 * 1 + 4
print("索引器 cache 每 token 每层:", idx_b, "B；MLA bf16:", 576 * 2, "B；占比", f"{idx_b/(576*2):.1%}")
```

```output
c_main=40960, c_idx=8192, 比值=5.0x, 交叉 T≈2560
T=  2048: 密集=  0.084 GMAC, DSA=  0.101 GMAC, 省 0.83x
T=  8192: 密集=  0.336 GMAC, DSA=  0.151 GMAC, 省 2.22x
T= 32768: 密集=  1.342 GMAC, DSA=  0.352 GMAC, 省 3.81x
T=131072: 密集=  5.369 GMAC, DSA=  1.158 GMAC, 省 4.64x
128K KV 读流量比（DSA/密集，字节模型）: 0.127 → 省 7.9x
索引器 cache 每 token 每层: 132 B；MLA bf16: 1152 B；占比 11.5%
```

结果值得在脑子里过一遍：

- **交叉点约 2.6k token**。短于它时 top-k 覆盖全部前文，索引器是纯开销；8K 处总开销省 2.2×，32K 处 3.8×，128K 处 4.6×。
- **省 64× 的是核心注意力，不是总开销**。渐近上限就是 $c_{main}/c_{idx} = 5\times$，因为索引器的线性项主导；官方宣传里的「64×」是核心注意力那一段的口径。
- **访存更划算**：索引器只读 128 B/token（FP8），核心注意力读 2048×1152 B 的 MLA cache；128K 处 KV 读流量约为密集的 1/8（简化字节模型，未计 top-k 排序与页表开销，属量级估计）。
- **缓存没变**：索引器自己的 key cache 每 token 每层约 132 B（128 个 FP8 值 + 1 个 fp32 scale），是 MLA bf16 的 11.5%；MLA cache 仍按 576 维/token 增长。所以 DSA 是「读得稀疏」，不是「存得稀疏」。

{{fig:mla-dsa-breakeven|开销模型：每层每 query 的相对开销（对密集 128K 归一）。交叉点约 2.6k token；DSA 的渐近节省上限是 c_main/c_idx = 5×。}}

训练上，公开资料的口径是两阶段：先冻结主模型只训练索引器（KL 对齐主注意力的分布），再全参数稀疏训练，索引器输入从主图中 detach（第二阶段的 token 数等细节以技术报告为准，本页未逐项核实，标为「公开资料口径」）。

### 稀疏注意力的取舍：什么时候别用

- **短上下文**：8K 以下总开销省不到 2.2×，还多了索引器打分与 top-k 排序的延迟，不如直接用稠密注意力。
- **解决不了显存容量**：cache 仍是 O(T)；要压容量得靠 MLA 的 576 维或量化（见 [KV cache 进阶]({{base}}/project/llm-inference/kv-advanced/)）。
- **依赖模型训练**：DSA 不是推理期开关，是模型架构；不能在稠密模型上「开个开关」就省 4×。
- **内核约束硬**：模型配置里的 `index_topk`、`index_n_heads`、`index_head_dim` 直接变成后端的启动期约束——FlashInfer MLA Sparse 的 SM120 路径要求 `index_topk=2048`（`flashinfer_mla_sparse.py:271-274`），FA4 稀疏要求 `index_topk % 128 == 0`（`flashattn_mla_sparse.py:326`），不满足就启动失败。
- **质量风险**：官方口径是与 V3.1-Terminus「基准几乎持平」，不是全面提升；选择是 head-uniform 的，若某头需要的 token 被其他头挤出 top-2048，该头只能读被选中的集合——这是架构换效率的直接代价。

## 两者与内核实现的关系

MLA 与 DSA 都在模型侧定结构，在内核侧兑现：

1. **布局**：MLA 把 cache 变成 576 维拼接（512 latent + 64 RoPE），内核要按这个布局寻址；块大小不再能随便取（FlashMLA 固定 64，FlashAttn MLA 要 16 的倍数）。
2. **计算形式**：吸收形式让主注意力变成对 latent 的 MQA，每 token 只搬一份；上投影矩阵折进查询与输出，不增加 cache。
3. **稀疏**：DSA 把注意力拆成两个内核——索引器（打分 + top-k，`indexer.py:223` 的 `DeepseekV32IndexerBackend`，带 `fused_mqa_topk` 等路径）与稀疏 MLA（只读选中 key）。vLLM 的稀疏后端包括 `flashmla_sparse`、`flashattn_mla_sparse`、`flashinfer_mla_sparse` 等；V4.1 的索引器走 `sparse_indexer.py` 的 DeepGEMM 稀疏 MQA-logits 路径。
4. **量化接口**：MLA 的 KV 量化与布局强绑定——NVFP4 只支持 dense MLA 且要求 `FLASHINFER_MLA`，见 [量化]({{base}}/project/llm-inference/quantization/) 与 [Attention 后端全家桶]({{base}}/project/llm-inference/attention-backends/)。

## 常见误区

1. **把 MLA 当「更激进的 GQA」**。GQA 共享 KV 头；MLA 是把 KV 压成低秩潜变量再上投影，头数不再直接进入 cache 大小。
2. **用朴素 up-project 形式理解 MLA 的开销**。真正上线的是 absorbed 形式（对 512 维 latent 的 MQA），否则省下的 cache 会被计算吃回去。
3. **把 DSA 的「64×」当总开销节省**。核心注意力是 64×，但索引器仍是 O(T)，总开销在 128K 只省 4.6×（模型估算）。
4. **以为 DSA 让 KV cache 变小**。它让注意力读得少；cache 仍按每 token 576 维增长。
5. **在短上下文开稀疏或换 MLA 后端只为「看起来新」**。短上下文 DSA 是负收益；稠密 MLA 后端选错只会启动报错或变慢。

下一步：[注意力内核]({{base}}/project/llm-inference/attention-kernels/) 看这些布局怎么变成 tiling 与在线 softmax；[KV cache 进阶]({{base}}/project/llm-inference/kv-advanced/) 看量化、压缩与卸载如何接着压容量；MoE 侧的路由与专家并行见 [MoE 推理]({{base}}/project/llm-inference/moe-inference/)。
