---
title: V4.1-Flash 的模型结构与推理要点
summary: V4.1-Flash 是 40 层主干 + 3 层草稿的稀疏 MoE 模型：每层按 compress_ratios 分三种层型，KV 只在 4 个源层里以 FP4 存（每 token 288 B），滑窗留在 state slot（528 B/token），再加 8 个索引源层的 FP4 索引（68 B/token）——所以 128K 上下文单请求的块 KV 只有约 212 MiB。
points:
  - 模型结构里影响推理的部分
  - 稀疏激活与 KV 的形态
  - 上下文长度与显存代价
src: "[V4.1-Flash config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/config.json) · [模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) · [DeepInfer 配置解析](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/hugging_face/config.py) · [KV 缓存格式](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/model_executor/layers/tilelang_ops/cache_common.py) · [注意力运行时](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/model_executor/models/v4_modules/attn.py) · [部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)"
verified: 2026-12-23
updated: 2026-12-23
ran: Python 3.14
see_also: [llm-inference/deepinfer-runtime, llm-inference/memory-ledger, llm-inference/mla-dsa, llm-inference/moe-inference, llm-inference/deepinfer-recipe]
tags: [DeepSeek-V4.1, MLA, 稀疏注意力, MoE, KV cache, FP4]
---

## 先看一个反直觉的数字

V4.1-Flash 的配置里 `max_position_embeddings` 是 1,048,576（1M），`num_hidden_layers` 是 40，`n_routed_experts` 是 384。按我们对稠密 GQA 模型的直觉，这种规模的模型在 128K 上下文下单请求的 KV 就该是几十 GB；但官方 Q&A 说块 KV 可以放在 SSD 上、甚至「把 P 与 D 拆到不同数据中心在技术上可行」，理由是「V4.1-Flash 大幅压缩了 KV cache」。

这页就把这个「大幅」拆开算：**一个 token 的 KV 到底存了什么、存在哪几层、每个字节是怎么来的**。顺带把 40 层的层型、稀疏索引、MoE、mHC、Engram 与 3 层草稿模型讲清楚——它们每一个都直接影响推理的账。

## 配置里影响推理的字段

下表全部来自 [config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/config.json)（`deepseek-ai/DeepSeek-V4.1-Flash-1017`），右列是它在 DeepInfer 里对应的行为。`hugging_face/config.py` 会逐项校验这些值，不符就直接 `ValueError`。

| 字段 | 值 | 对推理的含义 |
| --- | --- | --- |
| `hidden_size` / `num_attention_heads` | 5120 / 64 | 每层的宽度与查询头数 |
| `num_key_value_heads` | 1 | KV 只有 1 个头；config.py 强制要求为 1 |
| `head_dim` / `qk_rope_head_dim` | 512 / 64 | 代码里 `kv_lora_rank = 512 − 64 = 448`（HF 的共享 KV 含 RoPE） |
| `q_lora_rank` / `o_lora_rank` / `o_groups` | 1280 / 1024 / 8 | MLA 的低秩投影：先降到 1280，输出再按 8 组降到 1024 |
| `n_routed_experts` / `n_shared_experts` / `num_experts_per_tok` | 384 / 1 / 6 | 每个 token 走 7 个专家（6 路由 + 1 共享） |
| `moe_intermediate_size` | 2304 | 专家中间维；决定 MoE 权重量级 |
| `scoring_func` / `topk_method` / `routed_scaling_factor` | sqrtsoftplus / noaux_tc / 1.5 | 路由打分与重加权（`v4_modules/moe.py` 里断言前两项） |
| `sliding_window` | 128 | 滑窗注意力的窗口；也是 SWA 状态的大小基准 |
| `max_position_embeddings` | 1048576 | 1M 位置；`rope_scaling` 用 yarn（factor 16，原始 65536） |
| `num_nextn_predict_layers` / `dspark_block_size` | 3 / 5 | 3 层草稿网络；每步最多验证 5 个草稿（`DEEPINFER_USE_NEXTN_DECODE` 上限） |
| `quantization_config` | fp8 + `expert_dtype: fp4` + `weight_block_size [32,32]` + ue8m0 | 主体 FP8（32×32 块），专家权重 MXFP4 |

## 40 层不是一种层：compress_ratios 的三类层型

`config.json` 里的 `compress_ratios` 有 43 项（40 个主干层 + 3 个草稿层）。`hugging_face/config.py` 的 `_build_attn_module_list` 按这个列表给每层生成不同的注意力规格：

- **ratio 0（层 0–1）**：`_win_spec`，`sparse_stage=0`，`sink_mode="swa"`——只有 128 token 的滑窗注意力，不压缩、不稀疏。
- **ratio 2（层 2–19）**：`_compress_spec`，KV 每 2 个 token 压成 1 个（C2），带稀疏索引（`index_topk=512`）。
- **ratio 1（层 20–39）**：同样稀疏，但 KV 压缩比是 1（C1，不降采样）。

代码里有两个「只支持」的硬约束（`model_metadata_utils.py`）：压缩比只允许 0/1/2，**C4 与 C128 已被移除**；`compress_overlap` 也已被移除。另外 `_n_prefill_layer()` 把**第一个 ratio==1 的层号**定义为 `n_prefill_layer`——对这个 checkpoint 就是 20。于是主干被切成两半：

- 层 0–19 做预填充（encoder），产出隐藏状态；
- 层 20–39 是 **YoCo consumer 层**，它们的块 KV 由最后一个 encoder 层的隐藏状态投影而来（Q&A：「在 CED 架构中解码器层的块 KV 是从最后一个编码器层的隐藏状态投影出来的」）。

{{fig:deepinfer-model-layers|43 层（40 主干 + 3 草稿）的层型色带，加上 KV 源层、索引源层、Engram 层与 DSpark 目标层。看这张图能直观看到「38 层共用 4 层的 KV」是怎么排的。}}

## KV 只存在 4 个源层里

如果每层都自己存 KV，40 层的 KV 会很可观。V4.1-Flash 的做法是**跨层共享**：`share_attn` 配置把层分组，每组只由「源层」持有 KV 与索引模块。

- 配置里 `kv_source_layer_ids = [2, 8, 14, 20]`：层 2 管 2–7，层 8 管 8–13，层 14 管 14–19，层 20 管 20–39。**整个主干只有 4 个层真正写主 KV。**
- `index_source_layer_ids = [2, 8, 14, 20, 24, 28, 32, 36]`：索引 K 的共享更细，8 个源层。
- `candidate_source_layer_id = 20`、`candidate_topk_blocks = 2048`、`candidate_block_size = 8`：候选块（candidate blocks）从层 20 起生效，用来把稀疏选择限制在一批候选块里（`v4_modules/candidate_blocks` 与 `cache_common` 有对应实现）。

`v4_modules/cross_layer.py` 里的 `SharedLayerTopology` 把规则写成了断言：每个 consumer 用它最近的、不晚于自己的源层；**连续段必须满足 index-topk ⊆ index-K ⊆ KV**；自映射（`layer_map[l] == l`）的层会打断共享段，所以不允许出现缺口。缓存侧（`worker/cache_engine.py`）的判断更直白：主 KV 是否复用**只看 kv map**，索引 K 是否复用**只看 index map**，两者解耦；非源层直接跳过分配。

!!! llm "共享 KV 省的不只是显存"
    40 层里只有 4 层持有主 KV，解码时每步要读的主 KV 量直接按 4 层算。同时这也意味着**同一个 token 的 K/V 被多层复用**，因此索引选择（top-k 块）是一处选、多处分发——这就是 `layer_info_shared_cfg` 里 `layer_index_module_map` / `layer_kv_map` / `layer_index_k_map` 三张映射表的用途。

## 一个 token 的 KV 记录：288 B 主 KV、528 B 滑窗、68 B 索引

KV 的字节格式不是散文，是 `tilelang_ops/cache_common.py` 里的三个 `KVCacheFormat` 常量，可以直接算——每个格式由「量化类型 + 元素个数 + 每多少元素共用一个 scale」决定：数据段是元素数乘每元素字节，scale 段是元素数除以 scale 粒度向上取整。`KVCacheFormat.bytes_per_token` 就是这个和。

- `V41_FP4_FORMAT`（主 KV，稀疏）：e2m1 512 个（256 B）+ 每 16 个一个 e4m3 scale（32 个 → 32 B）= **288 B**。Q&A 的对应描述是「Main KV：per-16、e4m3，像 NVFP4 但没有全局 scale」。
- `V41_FORMAT`（滑窗 KV，MXFP8）：e4m3 512 个（512 B）+ 每 32 个一个 ue8m0（16 个 → 16 B）= **528 B**。这就是 Q&A 里「528 B/token 是 MXFP8 SWA KV 格式」。
- `FP4_INDEX_KV_FORMAT`（索引 KV）：e2m1 128 个（64 B）+ 每 32 个一个 ue8m0（4 个 → 4 B）= **68 B**。

谁用哪种格式也写在代码里：`derive_main_kv_cache_num_per_channels(cfg, is_swa)` 返回「主 KV 非滑窗且开了 FP4 稀疏时每 16 个一 scale，否则每 32 个」（`model_metadata_utils.py`），而配置里 `use_fp4_sparse_kv` 默认为真。三种格式里的 512 也恰好等于 `kv_lora_rank + qk_rope_head_dim`（448 + 64），`cache_engine.py` 的 `_kv_bytes_per_token` 里有一句 `assert kv_lora_rank + rope_head_dim == layout.num_elements`——**配置、格式、布局三处互相锁死**，改一个就会在启动时炸。

{{fig:deepinfer-model-kv-record|三种 KV 记录的字节布局（数据段 + scale 段）与每 token 总字节数；最后一行把 4 个主 KV 源层与 8 个索引源层加起来。}}

所以一个 token 的**块 KV**是 4 × 288 + 8 × 68 = **1,696 B**。滑窗不进块，它按序列占一个 state slot：20 × 134 × 528 = **1,415,040 B**（Q&A 的 `state_size_to_disk`；存的是前 20 层）。这里的 134 = 128 窗口 + 6 个回溯位，与 README 里「默认 V4.1 设置用 `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140`」是两个不同阶段的参数：保留后缀的下界由 C++ 侧校验 `keep_tokens >= window_size + max_backtracking_tokens`（`prepare_tensor_input_v4.cpp:382`），而 env 里还有 `get_runtime_backtracking_tokens = max(配置值, 3·nextn+1)`（nextn=5 时是 16）用于解码期预留。**这三个数（134 / 140 / 16）分别对应命中上限、预填充保留、解码回滚，别混着用。**

## 注意力：MLA 低秩 + 压缩 KV + 两阶段稀疏

一层的注意力按 `v4_modules/attn.py` 的头注释分三种路径（`V4AttentionBase` 管投影 / norm / RoPE，`V4Attention` 加压缩 KV、稀疏索引、滑窗、YoCo 与跨层共享，`DFlashAttention` 走草稿 KV）。要点：

- **查询侧**：`ColumnParallelLora` 做「A → norm → B」的低秩投影（`mla_attn.py`），rank 1280，B 的输出是 64 头 × 512 维。输出侧按 `o_groups=8` 做二级投影，rank 1024。
- **KV 侧**：`Compressor`（`compress.py`）做带门控的低秩压缩、norm、再存 KV。KV 只有 1 个「packed head」——这就是 `n_packed_heads` 与 `has_packed_kv` 的判据。
- **稀疏索引**：`index_attn.py` 的 `MQA` 计算 `relu(q @ k) * weights` 的 logits 并选 top-k（`index_n_heads=32`、`index_head_dim=128`、`index_topk=512`）。top-k 用 DeepSelect 的 `topk` 接口；索引 K 有自己的缓存（`ica_cache`）和自己的 state。`sparse_stage=2` 说明是两阶段稀疏：先选块（候选块），再在块内选 token。
- **注意力核**：`layers/attention_backend.py` 只调 FlashMLA 的两个稀疏接口 `flash_mla_sparse_fwd`（预填充）与 `flash_mla_with_kvcache`（解码）。头数不是 64/128 时会补零到 64 再切回（`_pad_attention_heads`）——这是为迁就内核的头部形状约束。

{{fig:deepinfer-model-attn-flow|一层主干的数据流：mHC 残差 → q_lora → 稀疏索引选 top-512 → 稀疏 MLA → o_lora → MoE → mHC 写回；右侧是三种层型的差别。}}

## MoE 路由、mHC 残差、Engram 记忆表

**MoE。** `v4_modules/moe.py` 的头注释定义了三个专家计数口径，这也是 EPLB 的基础：`logical`（配置里的 384）、`extra`（冗余专家，由 `model_loader` 写入）、`physical = logical + extra`（必须能被 `ep_size` 整除）、`local = physical // ep_size`。`TopKGate` 用 sqrtsoftplus 打分、`noaux_tc` 选 top-k、带两个 FP32 bias（文本 / 图像各一个），并强制 `norm_topk_prob`；`ReplicatedSharedExpert` 把 `n_shared_experts` 沿隐藏维拼在一起、不拆子模块。权重按 Q&A 的说明是「per-32、ue8m0、MXFP4」。

**mHC。** 配置里 `hc_mult=4`、`hc_sinkhorn_iters=20`、`hc_eps=1e-6`、`hc_norm_group_size = hc_mult × hidden`。`v4_modules/hc.py` 的头注释说得很清楚：残差主干被展成 `hc_mult` 路（形状 `[n, hc_mult, hidden]`），每个子层（attn / ffn）前后各做一次混合（pre / post），系数由 Sinkhorn 迭代归一；`hc_shifted` 时 pre-mix 偏移半层（每个子层用上一个子层算出的 mix），最后的 mix 在模型末尾把主干合回一路。**对推理的影响是显存与带宽**：每层多出 4 路残差与若干小型混合矩阵，`mhc_ops.py` 里的 `expand_to_mhc` / `mhc_pre_apply_mix` / `mhc_post` / `sinkhorn_normalize` 全部走 `tile_kernels.mhc.*` 的融合核。mHC 的公开论文与命名出处本次**未核实**（模型卡与仓库都没给引用）。

**Engram。** 配置：`engram_layer_ids=[1, 14]`、`engram_max_ngram_size=4`、`engram_vocab_size=16,000,000`、`engram_n_heads=8`、`engram_head_dim=256`、`engram_compressed_vocab_size=99092`。`_build_engram` 把 n-gram 表数算成 `max_ngram_size − 1 = 3`（2-gram / 3-gram / 4-gram 各一张），每表 `n_embed = head_dim × n_heads = 2048` 维。所以光是这三张表就有 3 × 16,000,000 × 2048 = **98.3 G 参数**，按 FP8（`fp8_embed`）约 98 GB。它不在 HBM 里：Q&A 说 GPU 上词表存本机主机内存、每个 rank 只持 `1/ENP` 分片（ENP=8 → 12.3 GB/rank），用 RDMA 注册后由单向读搬进显存；「scales 很小，留在显存里走 NVLink」。昇腾侧暂不支持 Engram 的 CPU offload，全部留在 NPU 内存。还有一张 99,092 词的**压缩词表**（`CompressedTokenizer`），n-gram 哈希在压缩后的 id 上做，所以需要 checkpoint 里的 `tokenizer.json`。

## 3 层草稿：DSpark 的马尔可夫修正与置信度头

`num_nextn_predict_layers=3` 对应 `models/mtp/dflash.py` 与 `decoder_layer.py::DFlashDecoderLayer`。配置里的草稿细节：`dspark_block_size=5`（一步最多 5 个草稿）、`dspark_target_layer_ids=[37,38,39]`（取这三个主干层的隐藏状态做条件）、`dspark_markov_rank=256`、`dspark_noise_token_id=128799`、`dspark_n_routed_experts=128`、`dspark_num_experts_per_tok=3`（草稿网络自己是个小 MoE）。

代码里两个 head 值得记：

- `MarkovGPTHead`：在 lm head 之后加一阶马尔可夫修正（`markov_w1` 是 `[vocab, 256]` 的嵌入、`markov_w2` 是 `256 → vocab` 的线性），把「上一个 token」的影响直接注入 logits。
- `ConfidenceHead` / `AcceptRatePredictor`：预测每个草稿 token 的接受概率，用来做变长验证的排序（`DEEPINFER_ENABLE_MTP_VARLEN=1`）。运行时 `DEEPINFER_USE_NEXTN_DECODE` 不得超过 `dspark_block_size`（`ModelConfig` 里 `0 <= nextn <= max_nextn` 的校验，`get_max_nextn` 就直接返回 `dspark_block_size`）。

## 把账算一遍

下面的代码把上面几个数字算出来，并做两个对照：和稠密 GQA 模型的 KV 比、和显存的 MoE 权重比。

```python
HIDDEN, WIDTH, SHARED, LAYERS = 5120, 2304, 1, 40
EXPERTS, VOCAB, NGRAM_TABLES, NGRAM_DIM = 384, 129280, 3, 8 * 256

def kv_record(elems, bits_per, per_sf, sf_bytes=1):
    """data 字节 + scale 字节（scale 每 per_sf 个元素一个）。"""
    return elems * bits_per // 8 + -(-elems // per_sf) * sf_bytes

MAIN_FP4 = kv_record(512, 4, 16, 1)      # V41_FP4_FORMAT
SWA_MXFP8 = kv_record(512, 8, 32, 1)     # V41_FORMAT
INDEX_FP4 = kv_record(128, 4, 32, 1)     # FP4_INDEX_KV_FORMAT
print(f"每 token：主 KV {MAIN_FP4} B，滑窗 {SWA_MXFP8} B，索引 {INDEX_FP4} B")

KV_SRC, IDX_SRC = 4, 8                    # kv_source_layer_ids / index_source_layer_ids
per_tok = KV_SRC * MAIN_FP4 + IDX_SRC * INDEX_FP4
print(f"块 KV 每 token = {KV_SRC}×{MAIN_FP4} + {IDX_SRC}×{INDEX_FP4} = {per_tok} B")
print(f"128K 上下文单请求块 KV = {131072 * per_tok / 1024**2:.0f} MiB")
print(f"SWA state（20 层 × 134 × 528 B）= {20 * 134 * SWA_MXFP8:,} B（Q&A 的 state_size_to_disk）")

gqa_per_tok = 2 * LAYERS * 8 * 128 * 1   # 40 层、8 个 KV 头、头维 128、fp8
print(f"对照：同层数稠密 GQA(fp8) 每 token {gqa_per_tok} B → V4.1 是它的 1/{gqa_per_tok / per_tok:.0f}")

moe_params = (EXPERTS + SHARED) * 3 * WIDTH * HIDDEN * LAYERS
engram_params = NGRAM_TABLES * 16_000_000 * NGRAM_DIM
embed = 2 * VOCAB * HIDDEN
print(f"MoE 参数 {moe_params / 1e9:.1f} G → FP4(0.5 B) {moe_params * 0.5 / 1e9:.1f} GB")
print(f"Engram {engram_params / 1e9:.1f} G → FP8 {engram_params / 1e9:.1f} GB，ENP8 后 {engram_params / 8 / 1e9:.1f} GB/rank")
print(f"嵌入 + 输出头 bf16 {embed * 2 / 1e9:.1f} GB")
hbm = moe_params * 0.5 / 1e9 + embed * 2 / 1e9 + 4.4   # +4.4 GB 是 FP8 注意力的估算
print(f"HBM 权重合计 ≈ {hbm:.0f} GB → EP2 时 {round(hbm / 2)} GB/卡")
```

```output
每 token：主 KV 288 B，滑窗 528 B，索引 68 B
块 KV 每 token = 4×288 + 8×68 = 1696 B
128K 上下文单请求块 KV = 212 MiB
SWA state（20 层 × 134 × 528 B）= 1,415,040 B（Q&A 的 state_size_to_disk）
对照：同层数稠密 GQA(fp8) 每 token 81920 B → V4.1 是它的 1/48
MoE 参数 545.0 G → FP4(0.5 B) 272.5 GB
Engram 98.3 G → FP8 98.3 GB，ENP8 后 12.3 GB/rank
嵌入 + 输出头 bf16 2.6 GB
HBM 权重合计 ≈ 280 GB → EP2 时 140 GB/卡
```

几条读法：

- **KV 的账本被压到「每 token 1,696 B」**，其中 8 个索引源层占了 544 B（32%）。索引 K 是稀疏注意力的代价：为了选 512 个 token，要多存一份 128 维的 FP4 索引。
- **滑窗 KV 不随上下文增长**：它是一个按序列分配的固定 slot（134 token），所以 128K 上下文不会把滑窗 KV 撑爆。
- **HBM 的主角是 MoE 权重（约 272 GB）**，所以官方在预填充上取「HBM 允许的最小 EP/DP」（基准里 SM100 用 4 卡、昇腾 950 用 8 卡预填充就是这个道理），而在解码上取 Wide-EP 把每步的专家访存摊薄。
- 上面的 4.4 GB 注意力权重是**估算**：按 MLA 低秩投影的维度加出来，仓库没有给逐参数表，误差可能在 GB 量级，但不影响「MoE 占九成以上」的结论。

{{fig:deepinfer-model-ledger|V4.1-Flash 的显存账本：MoE 路由专家约 272 GB 是大头，Engram 三张表放主机内存（ENP 分片后 12.3 GB/rank），128K 上下文单请求块 KV 只要 212 MiB。}}

## 上下文长度与显存代价

- **模型侧**：`max_position_embeddings = 1,048,576`，`rope_scaling` 是 yarn（`factor 16`、`original_max_position_embeddings 65536`、`beta_fast 32`、`beta_slow 1`）；压缩层用 `compress_rope_theta = 160000`，滑窗层用 `rope_theta = 10000`（`_win_spec` 与 `_compress_spec` 分别取）。
- **运行时**：`ModelConfig` 在没给 `max_model_len` 时默认 4096；但真正的上界是 `runtime_max_model_len = max_model_len + nextn + (nextn+1 if ZOS) + nextn`（`config.py:_get_runtime_max_model_len`）——多出来的位置是给草稿 token 与异步调度在飞的那一步预留的。示例与测试用 32768。
- **块粒度**：`resolved_tokens_per_block` 固定 128（`model_metadata_utils.py`），KV 块还要按 128 字节对齐（`kvcache_align_to`，因为 MXFP8 与 FP4 缓存要求 128 B 块对齐）；块分配器可选 `freelist`（默认）或 `buddy`。
- **候选块容量的启动校验**：`validate_candidate_block_capacity` 会拿 `runtime_max_model_len // ratio` 算出可用块数，如果配置的 `candidate_topk_blocks=2048` 超过它就直接报错——换个小的 `max_model_len` 会在这里被挡下来。

## 常见误区

1. **「40 层每层都存 KV。」** 只有 4 个 KV 源层（2/8/14/20）持有主 KV，8 个索引源层持有索引 K；其余层靠 `share_attn` 复用。
2. **「KV 是 FP8 的 512 维。」** 主 KV 是 FP4（288 B），滑窗是 MXFP8（528 B），索引是 FP4 且只有 128 维（68 B）。三种格式的 scale 粒度分别是 16 / 32 / 32。
3. **「滑窗 KV 跟着上下文线性长。」** 它按序列占固定 slot（134 token × 20 层 × 528 B），所以长上下文不增加这部分。
4. **「Engram 的表在显存里。」** GPU 上在主机内存、每 rank 只持 1/ENP，靠 RDMA 单向读进显存；只有昇腾侧是全放 NPU 内存。
5. **「134 / 140 / 16 是一个数。」** 分别是命中长度上限的余量、预填充保留的 token 数、解码回滚预留，三处不同的约束。

## 下一步

- 这些 KV 字节与权重字节怎么落到两种芯片上：[两条硬件路径：SM100 与昇腾 950]({{base}}/project/llm-inference/deepinfer-hardware/)。
- 压缩 KV 与索引在别的引擎里长什么样：[MLA 与 DSA]({{base}}/project/llm-inference/mla-dsa/)、[显存账本]({{base}}/project/llm-inference/memory-ledger/)。
- 草稿模型如何被验证与调度：[DSpark]({{base}}/project/llm-inference/dspark/)、[内核、运行时与确定性模式]({{base}}/project/llm-inference/deepinfer-runtime/)。
