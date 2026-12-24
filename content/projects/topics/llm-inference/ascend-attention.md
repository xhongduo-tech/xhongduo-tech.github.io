---
title: 昇腾上的注意力与融合算子
summary: 昇腾没有 FlashAttention/FlashInfer，只有 CANN 的融合推理算子 FIA（npu_fused_infer_attention_score）与分页注意力 PA：一个 TND 变长张量 + block_table 就把变长批、分页 KV、因果/滑窗遮罩、量化 KV 都扛下来；代价是算子参数组合受限、块大小固定 128、MLA 与图模式都各有硬约束，所以后端选择被写成一张查表加回退链。
points:
  - 昇腾注意力实现与分页 KV 的对接
  - MLA 在昇腾上的做法
  - MoE 与常见融合算子
  - 算子不支持时的回退路径
src: "[vllm-ascend 源码](https://github.com/vllm-project/vllm-ascend) · [vLLM 注意力后端接口](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/backend.py) · [vllm-ascend 官方 FAQ](https://docs.vllm.ai/projects/ascend/en/latest/faqs.html) · [Flash Attention 3 on Ascend](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/flash_attention.html)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/ascend-graph, llm-inference/ascend-stack, llm-inference/attention-backends, llm-inference/paged-attention, llm-inference/ascend-quant]
tags: [昇腾, FIA, PagedAttention, MLA, 融合算子, MoE]
---

## 场景：同一批里既有预填充又有解码

一个 8B 的 GQA 模型，开着 chunked prefill：这一步里，新请求的 512 个 token 要做因果注意力，两个老请求各要算 1 个 token 并读它们长达 6000 token 的 KV。在 GPU 上这叫「一次变长批给 FlashAttention」，在昇腾上第一件事不是调算子，而是**先给这一批定性**：它有几种「形态」？每种形态该配什么 mask、能不能跳过 mask、要不要换算子？

昇腾的注意力实现就围绕这个判断长出来。它复用上游 vLLM 的块表与 slot mapping 语义，把「一次注意力的调用」换成了 CANN 的融合推理算子。

## 接口层：AttentionBackend 被替成了什么

`vllm_ascend/attention/attention_v1.py` 里的 `AscendAttentionBackend` 继承上游的 `AttentionBackend`，实现的是同一套接口，但每个返回值都带着昇腾的取舍：

- `get_name()` 返回 `"CUSTOM"`——不是 FlashAttention 也不是 FlashInfer，而是昇腾自有的融合算子路径。
- `get_kv_cache_shape()` 默认返回 `(2, num_blocks, block_size, kv_heads, head_size)`（即 LBNHC，K/V 是第 0 维的两条 lane），某些模型布局下切到 `(2, num_blocks, kv_heads, block_size, head_size)`（LBHNC/HND）。布局是**平台内决定**的：`get_runtime_shapes_and_dtypes()` 甚至要单独处理 QFA INT8 的 `(K, K_descale, V)` 打包形状。
- `get_supported_kernel_block_sizes()` 返回 `[128]`：**内核块大小固定 128 token**。这一条会顺着块池、块表一直影响到显存账本（下一节算它）。
- `supports_batch_invariance()` 为真、`supports_pcp()` 只对基类为真（子类要自己声明）——能力位是显式声明的，上游据此决定能不能开批次不变性、能不能做 prefill 上下文并行。

Metadata 这一层是昇腾自己写的：`AscendAttentionMetadataBuilder`（`reorder_batch_threshold = 1`）产出 `AscendMetadata`，字段里有 `block_tables`、`slot_mapping`、`seq_lens`、`query_start_loc`、`actual_seq_lengths_q`、`num_decodes`/`num_prefills`、`attn_state`，还有两个专门给图模式用的设备侧缓冲区 `query_start_loc_gpu` 与 `seq_lens_gpu`。源码注释解释了为什么要有后面这两个：**ACL graph 回放只重放设备侧动作，捕获期之后手改的 Python 列表再也不会被重算**，所以长度必须以设备张量的形式喂进图里。

## 五种状态：算子与 mask 的查表

{{fig:ascend-attention-state|AscendAttentionState 的五个取值，以及它们各自决定的算子与 mask 规则。DecodeOnly 是唯一能省掉 mask 的状态；ChunkedPrefill 是混合批。}}

`AscendAttentionState` 有五个取值：`PrefillNoCache`、`PrefillCacheHit`、`DecodeOnly`、`ChunkedPrefill`、`SpecDecoding`。它们不是「阶段」的别名，而是**同一批里请求的混合方式**：

- **PrefillNoCache**：整批都在预填充，且没有可复用的 cache；K/V 直接用本次投影结果，不读块池。
- **PrefillCacheHit**：预填充但命中了前缀缓存，K/V 要从块池读，再加新算的。
- **DecodeOnly**：每条请求只有一个 query token。这时每个 token 都要看全部历史 KV，因果掩码是隐含的，于是**跳过显式 mask，用 `sparse_mode=0`**（源码注释引了 issue #16889 与 #10302，说明这是省掉 mask 构造的优化；并特别声明「多 token 的 DecodeOnly 批必须保留 mask」，因为投机解码的验证批会带多个 token）。
- **ChunkedPrefill**：预填充与解码混在同一批。在 A5 上（有 `CHUNKED_PREFILL_PHASE_SPLIT` 能力位）或批次不变性模式下，会拆成 prefill / decode 两次 FIA 调用。
- **SpecDecoding**：多 token 验证，mask 不能省。

**为什么要显式编码状态**：CANN 的融合算子靠 `sparse_mode` 与长度列表来描述遮罩，不同形态的参数组合不同；把这些判断集中在一个枚举上，才能让图捕获与 eager 两条路径共用同一份选择逻辑。**代价**是 metadata 字段多、注释里自己都写了「`seq_lens`、`seq_lens_list`、`actual_seq_lengths_q` 有些冗余，等 schema 统一后再简化」。

## FIA 的输入长什么样

{{fig:ascend-attention-fia|FIA 的输入：一个 TND 变长张量、一份分页 K/V 与块表、一组长度与遮罩参数；K/V 的寻址在算子内部完成，不先 gather 成连续张量。}}

`forward_fused_infer_attention()` 最终调用 `torch_npu.npu_fused_infer_attention_score`（有 learnable sink 时走 `_v2`）。参数逐个对应到一件事：

| 参数 | 含义 | 解决的问题 |
| --- | --- | --- |
| `input_layout="TND"` | 张量按「总 token 数、头数、头维」排，无 batch 维 | 变长批拼成一个张量，省掉 padding 与 gather |
| `actual_seq_lengths_q` / `_kv` | 每条序列的 query / kv 长度 | 一个算子处理长度各不相同的多条序列 |
| `block_table` + `block_size` | 每条序列的物理块号与块大小 | 分页 KV 直接在算子内部寻址 |
| `sparse_mode` | 0 无 mask、3 右下因果、4 带 pre/next 的滑窗 | 因果与滑窗两种遮罩共用一条路径 |
| `pre_tokens` / `next_tokens` | 滑窗半径（`sliding_window` 或无穷大） | 滑动窗口注意力 |
| `learnable_sink` | attention sink（`_v2` 接口） | 带 sink 的模型（gpt-oss 系） |
| `key_antiquant_scale` 等 | C8 量化 KV 的反量化系数 | INT8 KV cache 边读边反量化 |

四件事对齐着看：**解决什么问题**——一个算子覆盖「变长 + 分页 + 因果/滑窗 + 量化 KV」，避免在 Python 里做三次重排；**怎么实现**——分页寻址交给算子，Python 侧只算 metadata（块表、长度、slot mapping）；**代价**——mask 与 sparse_mode 在捕获期定死，FIA 的图回放只能更新长度与块表（`FIAParamProvider` 只更新这两类），所以捕获期的 mask 必须对所有回放形状都有效（源码注释把这条写成「图捕获下来的 dummy 批永远是 DecodeOnly 单 token，但回放的可能是投机验证或分块预填充」）；**什么时候不该用**——形状落在中等并发区间时 FIA 未必最优，见下一节。

C8 量化 KV 还有一条子路径：`AscendC8AttentionBackendImpl` 在 eager 下把量化 KV 组织成 `(K, K_scale, V, V_scale)` 之类的打包形式，`_quantize_kv_to_int8` / `_dequant_paged_kv_to_dense` / `_forward_c8_decode` 分别处理写入、反量化与解码。

## PA：当默认融合算子不是最优

默认走 FIA，但 `forward_impl()` 里有一条分支：当 `attn_state == DecodeOnly`、没有滑窗、且 `using_paged_attention(num_tokens, ...)` 为真时，改调 `torch_npu._npu_paged_attention`（只吃 query、块池、块表、context_lens）。`using_paged_attention` 的判据很朴素：**运行时形状是否落在 `additional_config` 的 `pa_shape_list` 里**。

官方 FAQ 25 直接写了这条的原因：「FIA 是默认算子，但在某些批大小（尤其中等并发）下表现次优；PA 可以通过 `pa_shape_list` 启用……这是一个临时调优旋钮，等 FIA 的优化做完就会作废」。

这段值得当作一条方法论记下来：**融合算子不是「一对多」的绝对最优，形状决定选型**。在 GPU 上这件事表现为 FlashAttention 与 FlashInfer 在不同长度下的交叉点；在昇腾上它被简化成一个形状白名单，代价是要人工试（没有任何自动调优），好处是不改变图与 KV 布局就能切换。

## 算一笔：块大小 128 的账

{{fig:ascend-attention-kvlayout|块大小从 64 变成 128：每块字节翻倍、块表列数减半、尾部浪费翻倍——这三件事同时发生。}}

内核块大小是 128 这个事实，直接改写显存账本。用 32 层、8 个 KV 头、头维 128、FP16 KV 的 GQA 模型算：

```python
layers, kv_heads, head_dim, elem = 32, 8, 128, 2
def block_bytes(block):
    return 2 * layers * kv_heads * head_dim * block * elem

lengths = [517] * 16          # 16 个并发请求，各 517 输入 token
def waste_tokens(total, block):
    return (block - total % block) % block

for block in (64, 128):
    b = block_bytes(block)
    waste = sum(waste_tokens(n + 128, block) for n in lengths)   # 生成 128 token 后
    gib = waste * (b // block) / 1024 ** 3
    print(f"block={block:3d} 每块 {b / 1024 ** 2:4.0f} MiB，块表列数(8192 token) {8192 // block:3d}，"
          f"16 并发尾部浪费 {waste:4d} token = {gib:.2f} GiB")
```

```output
block= 64 每块    8 MiB，块表列数(8192 token) 128，16 并发尾部浪费  944 token = 0.12 GiB
block=128 每块   16 MiB，块表列数(8192 token)  64，16 并发尾部浪费 1968 token = 0.24 GiB
```

读法：块大小翻倍，**每块字节翻倍、块表列数减半、同样的请求长度下尾部浪费也翻倍**。块表短一点对调度与内存访问友好，碎片大一点对显存不友好——这是一个明确的取舍，不是免费的优化。另外源码里还有一条例外：`refresh_block_size()` 对 `deepseek_v4` 模型只允许 32/64/128，并提示「设成 32 性能更好」，说明 128 是缺省而非铁律，**块大小最终要由注意力后端与模型共同决定**。

## MLA：两条路径与两个缓存

{{fig:ascend-attention-mla|MLA 在昇腾上的两条路径：预填充走融合预处理（prolog_v3 / MLAPO），解码走 FlashMLA；下面一条是 MoE 层的融合通信。}}

MLA 的 KV 是潜变量（`kv_lora_rank`）+ 一段 RoPE，所以缓存不是一个 K/V 对而是一组：**nope 与 rope 两组**。`vllm_ascend/core/kv_cache_interface.py` 里的 `AscendMLAAttentionSpec` 因此多了 `mla_cache_layout`，取值 `component_major` 或 `token_interleaved`，并强制同一 KV cache group 内所有注意力层布局一致。

实现侧有三件事：

- **解码**：`FlashMLADecode` / `_forward_external_flashmla` 走 `flash_mla_ascend` 系算子；是否能用由 `_can_use_flashmla()` 判：支持的 q 头数（`MLA_FLASH_SUPPORTED_Q_HEADS`）、dtype、量化组合、是否 draft window。
- **预填充与预处理**：`prolog_v3` 把 q 侧的投影、norm、RoPE 与写 cache 融进一个算子序列，`supports_prolog_v3_*()` 一组能力检查决定走不走；`_mla_preprocess()` 与 MLAPO 的约束里明确写了 `MLAPO_MAX_SUPPORTED_TOKENS` 之类的上限。融合的目的和上一页说的一样：少下发、少搬 UB。
- **约束**：官方 FAQ 13 给了最硬的一条——**MLA 与图模式同时开时，`num_heads / num_kv_heads` 必须是 {32, 64, 128}**，否则 CANN 直接报 `EZ9999 … MLA only support {32, 64, 128}`；DeepSeek-V2-Lite 只有 16 个头，于是「图模式支持要等后续」。同时图模式对 MLA 的支持级别是 `UNIFORM_BATCH`（见[图模式]({{base}}/project/llm-inference/ascend-graph/)），也就是**非均匀批会退回分段或 eager**。

**代价**：MLA 的这两条路径差异大，调优时必须知道当前走的是哪条；拿别的模型的收益来类比会错。**什么时候不该用**：小批或短序列时，融合预处理的固定开销可能盖过收益，这时候退回非融合路径（`Supports_prolog_v3` 为假就自动走）反而省。

## MoE 与常见融合算子

MoE 在昇腾上不是「一组小矩阵乘」那么简单，仓库里 `ops/fused_moe/` 就是它的一整个子系统：

- **融合通信与计算**：`MC2`（把 all-to-all 与 grouped matmul 叠在一起）、`DeepGemmExperts`（`deepgemm_mega_moe`）、`mega_moe_context`。它们由 `HardwareCapability`（`CANN_MEGAMOE`、`CANN_MEGAMOE_MXFP`、`DEEPGEMM_MEGA_MOE`）门控，A3 走 INT8 W8A8 布局、A5 走 MXFP 布局。
- **专家负载均衡**：`NPUPlatform.check_and_update_eplb_config()` 把默认策略设成 `stair`（另有 `default`），通信器只允许 `hixl` 或 `torch_gloo`；EPLB 相关补丁见上一页。
- **AscendC 融合核**（`csrc/`）：`add_rms_norm`（残差 + RMSNorm）、`rms_norm_dynamic_quant`（norm 后直接动态 INT8 量化）、`dequant_swiglu_quant` / `swiglu_group_quant`（MoE 激活 + 反量化 + 再量化）、`grouped_matmul_situ_quant`（grouped matmul 带就地量化）、`split_qkv_rmsnorm_rope_vnorm`（QKV split + RMSNorm + RoPE + V norm 合一个核）、`hc_pre` / `hc_post`（超连接）。`csrc/attention/` 下还有一长串稀疏注意力（`sparse_flash_attention_vllm`、`kv_quant_sparse_flash_attention_vllm`、`indexer_*` 等）。
- **FX 层融合**：`GraphFusionPassManager` 注册的 pass 按能力位开关（`GRAPH_MULS_ADD_FUSION`、`GRAPH_NORM_QUANT_FUSION`、`GRAPH_MM_REDUCE_SCATTER_FUSION`、`GRAPH_QKV_NORM_ROPE_FUSION`）。也就是说，同一件事有两条路实现：编译期改写图（静态）或直接换算子（动态）；前者只在开启模型编译时生效。

**代价**：融合算子调试难——数值差一位没法一眼看出是哪个融合步骤的问题，所以排查时最有效的手段是切回 eager 再逐层比对。**什么时候不该用**：形状小、或者模型/量化组合没有对应的融合核时，能力位检查会放行到 PyTorch 组合算子；这时性能退化是「预期行为」，不是 bug。

## 算子不支持时的回退路径

后端选择被写成一张查表：`attention/backend_selector.py` 按 `(use_mla, use_sparse, use_compress)` 三轴决定后端类，再叠一组条件过滤。可用的后端与它们的边界：

| 后端 | 适用 | 边界 / 回退条件 |
| --- | --- | --- |
| `attention_v1`（FIA） | 默认的 GQA/MHA | 图模式支持级别 `ALWAYS` |
| `mla_v1`（+ FlashMLA） | MLA 模型 | 图模式 `UNIFORM_BATCH`；q 头数受 `MLA_FLASH_SUPPORTED_Q_HEADS` 限制 |
| `fa_v1`（CANN FlashAttn） | A5 上的少数目标/草稿模型 | 需要 head size、fp16/bf16 Q、未量化 KV；不满足则回 FIA |
| FA3（`flash_attn_npu_v3`） | 训练推理一致性（RL） | 无滑窗、RoPE 用 PyTorch 回退、无图捕获（需 `PIECEWISE`）、可能比 FIA 慢 |
| SFA / DSA / FlashMLA 系 | 稀疏、压缩、DeepSeek 系 | 各自模型与形状限制；布局与块大小单独约定 |

几条具体的回退例子，读代码时最容易遇到：

- **FA3 缺能力就降级**：官方文档的兼容表写着 NPU 版 FA3 不支持滑窗、RoPE、ALiBi、softcapping、FP8，且 `flash_attn_with_kvcache` 的 tiling 在 host 算、**不支持 ACL graph 捕获**（必须配 `cudagraph_mode="PIECEWISE"`）；文档还直说了「开启 FA3 可能比默认 FIA 慢，这是为了训练推理一致性的有意取舍」。
- **encoder attention**：`_forward_encoder_attention` 直接用 `torch_npu.npu_fusion_attention`，并把 `actual_seq_len` 补一个 0 来对齐 TND 布局。
- **算子级回退**：抽样里的 `npu_top_k_top_p` 由 `NPU_TOP_K_TOP_P` 能力位控制，能力不满足就走 PyTorch 实现；同理 `add_rms_norm_bias` 在缺 `aclnnAddRmsNormBias` 的平台上被判为不可用。
- **布局回退**：混合 Attention + Mamba 模型用的是「非连续 KV cache」——物理页有对齐 padding，逻辑块视图用 `as_strided` 描述，不拷贝整页（见 `docs/source/developer_guide/Design_Documents/non_contiguous_kv_cache.md`）。这类路径上，稀疏/压缩/offload 缓存各自有布局契约，不能想当然当连续张量用。

**回退的代价**：不同后端的结果**数值上不完全一致**（累加顺序、融合方式不同），所以「换后端后输出变了」通常是预期内的浮点差异，但必须用任务指标与贪心比对确认不是精度事故。

## 常见误区

1. **「昇腾上跑的是 FlashAttention」**——不是。默认是 CANN 的 FIA，PA 只在形状白名单里启用；FA3 是另一条可选路径，而且可能更慢。
2. **「一个融合算子就能覆盖所有批」**——五种状态走不同参数组合，混合批在多数平台上只有一次 FIA 调用，拆成两段是 A5 的能力。
3. **「块大小跟 GPU 一样是 64」**——昇腾内核块是 128，会让块数、块表长度、尾部浪费一起变。
4. **「MLA 只是换了投影」**——它有独立的缓存布局、融合预处理与图模式头数约束；拿 GQA 的经验套用会踩空。

下一步：这些算子在一个 decode 步骤里要被下发几百次，怎么把这些下发省掉、显存怎么在启动时分好，是[图模式与显存管理]({{base}}/project/llm-inference/ascend-graph/)要回答的问题。
