---
title: Attention 后端全家桶
summary: 同一个注意力算子，V1 把「能力声明、元数据翻译、内核本体」拆成三层；选后端发生在模型构建期，选错了不是慢而是启动期报错，或者被悄悄换成能力更弱的内核。
points:
  - FlashAttention、FlashInfer、Triton、xFormers 各自的定位
  - 变长批与分页 KV 的接口差异
  - MLA 与普通注意力的后端差别
  - 选错后端会慢多少，怎么选
src: "[后端抽象](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/backend.py) · [注册表](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/backends/registry.py) · [选择器](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/selector.py) · [FlashAttention 后端](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/backends/flash_attn.py) · [FlashInfer 后端](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/backends/flashinfer.py) · [后端能力文档](https://docs.vllm.ai/en/latest/design/attention_backends.html)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/mla-dsa, llm-inference/paged-attention, llm-inference/sampling, llm-inference/quantization, llm-inference/ascend-attention, llm-inference/attention-kernels]
tags: [注意力, FlashAttention, FlashInfer, Triton, MLA, KV cache]
---

## 同一层注意力，三份内核

打开 `vllm/v1/attention/backends/`，会看到三十多个文件：`flash_attn.py`、`flashinfer.py`、`triton_attn.py`、`mla/` 下一堆、还有 ROCm、XPU、CPU 各自的变体。每一个都叫「注意力」，因为它们要实现的是同一个接口：给一批变长、分页的查询，算出输出并写回 KV。

为什么不能只留一个？三个约束彼此拉扯：**KV 布局是分页的**（每步拿到的是一张块表，不是连续张量），**批是变长的**（预填充分块、解码 1 行、投机解码 k+1 行混在一批），**硬件和精度各不相同**（Hopper 的 FA3、Blackwell 的 FA4、SM90 上 FP8 KV、DeepSeek 的 MLA 潜向量、昇腾与 XPU 的核）。没有一份内核能全部覆盖并都跑得最快，于是 vLLM 把它们做成可替换后端。

本文按代码拆三层，再看各家边界、MLA 的差别、选后端的路径，最后算选错的账。

## 三层接口：能力声明、元数据翻译、内核本体

`vllm/v1/attention/backend.py` 定义了三个东西，职责分得很清楚：

1. **`AttentionBackend`**（第 57 行）：静态能力声明。`get_name()`、`get_supported_kernel_block_sizes()`、`supports_head_size()`、`supports_kv_cache_dtype()`、`supports_compute_capability()`、`validate_configuration()`，以及一堆 `supports_*` 开关（sink、滑窗、非因果、稀疏、批不变、KV 连接器）。这些在**模型构建期**就要回答，因为 KV cache 的 spec、布局与块大小约束由它决定。
2. **`AttentionMetadataBuilder`**（第 583 行）：每步一次，把与后端无关的 `CommonAttentionMetadata` 翻译成后端口径。`CommonAttentionMetadata`（第 410 行）里就是那几个东西：`query_start_loc`（每条请求在 query 里的起始）、`seq_lens`、`num_reqs`、`max_query_len`、`block_table_tensor`、`slot_mapping`、`causal`。后端的 metadata 往往多出很多：调度元数据、split 参数、持久缓冲。
3. **`AttentionImpl`**：真正的算子。`forward(layer, query, key, value, kv_cache, attn_metadata, output)`，其中 `query` 是 `[num_tokens, num_heads, head_size]`，`kv_cache` 是 `[num_blocks, num_kv_heads, block_size, 2 * head_size]`（形状注释就在 `flash_attn.py` 的 `forward` 文档串里）。

{{fig:attention-backend-interface|三层职责与 KV 形状：能力在启动期定，元数据每步构，内核只管吃 query 和块表。}}

## 变长批与分页 KV：接口上多出来的那几个参数

一份注意力内核要接住三个「不」：

- **不连续**：KV 按块存，块表把逻辑位置映到物理块。内核拿的是 `block_table_tensor` 而不是起始指针。写 KV 另走 `slot_mapping`：每个 token 一个扁平的槽位下标，所以写和读可以分成两个核（`forward_includes_kv_cache_update = False`，见 FA 与 Triton 后端）。
- **变长**：`query_start_loc` 给的是每条请求的起止，`max_query_len` 是批里最长的查询。解码批是一行一条请求，投机验证是 k+1 行，预填充分块是几十上百行——同一套参数描述。
- **两级块大小**：框架层 `block_size`（这个 main 上默认 64，`vllm/config/cache.py` 第 201 行）不必等于内核页大小，只须是内核要求的整数倍（`backend.py` 第 143–148 行的注释：hybrid blocks）。FlashAttention 要求 16 的倍数，FlashInfer 是 16/32/64，但要再大就得上 trtllm-gen 的路径。

{{fig:attention-kv-layout|块表把逻辑位置映到物理块；块内以 token 填满，最后一块可能闲着；地址由块号算出来。}}

## 后端还在改 KV 的摆放：布局与编译变体

注意力后端不只是「算一下出结果」，它还参与决定 KV 怎么摆、什么时候编译：

- **KV 布局**由后端声明（`supported_kv_cache_layouts()`，`backend.py` 第 392 行），引擎核在所有层的后端之间统一决议一套布局。所有后端必须能吃同一份物理布局，否则一层一个样，块表就没法共用。
- **KV 的规格可以被后端改**：`customize_spec()`（`backend.py` 第 154 行）允许后端在框架建好 spec 之后调整它。FlashInfer 就用它处理 NVFP4：把 K 和 V 存成每头独立的槽位，并把 `num_head_slots` 改成 `2 × KV 头数`（`flashinfer.py` 第 714–726 行）。
- **编译变体**：FlashAttention 4 在 V1 里是一个 JIT 编译核（`FA4DenseAttentionKernel`，`flash_attn.py` 第 105 行起），它的 `CompileKey` 里带着 query stage、dtype、`qhead_per_kvhead`、`head_dim`、`page_size`、是否左右滑窗、softcap、`num_splits`、以及掩码类型（causal / noncausal / dynamic，第 109–133 行）。启动时会为一批变体做预热编译。

这条链的影响很实在：**你把块大小从 64 改成 32，可能不只是分配粒度变了，还会让内核命中不了已编译的变体**——启动时间与显存预算跟着动。所以块大小这类参数，先看后端支持哪些值再动。

## 各家后端：定位与约束

| 后端 | 定位 | 源码里的硬约束 |
| --- | --- | --- |
| `FLASH_ATTN` | Hopper/Blackwell 上的首选，FA2/3/4 | SM ≥ 8.0；头维须是 8 的倍数且 ≤ 256（FA4 可到 512）；块 16 的倍数；FP8 KV 只支持 `fp8` / `fp8_e4m3` |
| `FLASHINFER` | decode 路径（XQA / trtllm-gen）、FP8 与 NVFP4 KV | 头维 64/128/256/512；块 16/32/64（大页需 trtllm）；SM 8.0–12.1 |
| `TRITON_ATTN` | 统一内核，无外部依赖，兜底与改起来容易 | prefill 与 decode 共用一个核；块 16 的倍数；支持滑窗、量化 KV 与批不变 |
| `TRITON_FLASH_ATTN` | 多模态前缀需要双向注意力时的组合后端 | Triton 处理双向图像注意力，其余交给 FA4，共享一份 KV |
| `MLA` 家族 | DeepSeek 类模型的潜向量注意力 | KV 是 576 维（512 + 64，见 `mla/amx_mla.py` 第 129–130 行），不再是每头 K/V；`FLASHMLA` 块固定 64、SM 9/10；`FLASHINFER_MLA` 块 32/64、SM 10 |

两个值得单独记的事实：

- **V1 没有 xformers 后端。** 本仓库 main 全仓搜不到 `xformers` 字样（V0 时代它曾作为可选后端存在）。想去掉一个依赖、把注意力全部收进 paged 路径，这是最直接的结果。
- **FlashAttention 版本不是写死的。** 文档的说法是：默认 Blackwell 用 FA4、Hopper 用 FA3、其余 FA2，可用 `--attention-config.flash_attn_version` 指定（`docs/design/attention_backends.md`）。注意最后一步：版本策略决定头维上限，同一张卡选 FA2 还是 FA4 会直接改变「支持哪些形状」。

{{fig:attention-backend-family|几条路线并列看：定位、块大小、头维与硬件门槛，选后端就是在这些限制里找交集。}}

## MLA：为什么它必须有自己的后端

普通注意力每层每 token 存的是「每头一份 K 和 V」，MLA 存的是一条压缩后的潜向量。KV 形状一改，内核的读写方式就全变了：不能用「按头取 K、按头取 V」的方式去读一个 576 维的向量。

于是 `vllm/v1/attention/backends/mla/` 下出现了一整支：`flashmla.py`、`flashinfer_mla.py`、`triton_mla.py`、`cutlass_mla.py`，以及对应的 sparse 版本。它们的共同特征是 **`get_supported_kernel_block_sizes()` 更紧**（FlashMLA 只要 64，FlashInfer MLA 要 32 或 64），CUDA Graph 能力也不同（FlashMLA 是 `UNIFORM_BATCH`，FlashInfer MLA 是 `ALWAYS`）。

代价要算清：MLA 省的是 KV 显存与带宽（这条在 [显存账本]({{base}}/project/llm-inference/memory-ledger/) 里算过），换来的是后端选择面变窄、块大小选择变少。MLA 的数学与稀疏变体在 [MLA 与稀疏注意力]({{base}}/project/llm-inference/mla-dsa/) 展开，这里只记接口层的差别：**MLA 后端不能当普通后端用，反之亦然。**

### 什么时候不该用某一家的核

- **不该用 FA**：要 fused output quantization（`forward` 直接 `NotImplementedError`）、KV 是 NVFP4、或者要批不变但用的不是支持的版本。
- **不该用 FlashInfer**：需要批不变（未声明 `supports_batch_invariance`）；或者 SM 数 ≤ 16 的卡——FlashInfer 的 top-k 采样路径在 ≤ 16 SM 上直接不可用，因为跨 CTA 的软件屏障无法保证前进（`topk_topp_sampler.py` 第 118–127 行，参见 [采样页]({{base}}/project/llm-inference/sampling/)）。
- **不该用 Triton**：追求极限速度时它不是首选；它的价值在「不依赖外部库、新硬件能先跑起来、形状不合常规时能拦活」。这一条的性能对比在本仓库里没有官方数字，属未核实，需实测。

## 选后端的路径：显式校验 vs 自动优先级

选择发生在 `get_attn_backend()`（`vllm/v1/attention/selector.py` 第 111 行）：它把调用方给的参数（头维、dtype、KV dtype、是否 MLA、是否有 sink、是否 sparse、是否滑窗、是否非因果、是否批不变、是否接了 KV 连接器、是否 PCP/DCP）装进 `AttentionSelectorConfig`，再交给平台方法 `get_attn_backend_cls`，结果有 `@cache`。

{{fig:attention-select-flow|两种选法：显式指定直接验证，不通过就报错；自动则按优先级找第一个兼容的。}}

两条路径的行为不同：

- **显式指定**（`--attention-backend FLASH_ATTN`）：调 `validate_configuration()`；不通过就抛 `ValueError`，并附具体原因（文档给的例子是「compute capability not supported」）。这是好事：不兼容不会拖到运行期。
- **自动**（默认）：按平台优先级表逐个 `validate`，取第一个兼容的。没人兼容才报错，且把每家的不兼容原因列出来。

还有一层覆盖：`--attention-config.backend_per_kind` 可以按 KV 组（完整注意力 / 滑窗 / MLA）分别指定后端，`selector.py` 第 202–210 行优先查这张表，未命中再回退全局设置。混合架构模型（滑窗 + 全注意力）就靠这个。

## 选错的后果，算一笔账

**后果一：直接跑不起来。** 上面说的 `validate_configuration` 就是在做这件事。典型触发：头维超过 256 但版本策略只落到 FA2/FA3（只有 FA4 支持到 512）、KV dtype 选 `fp8_e5m2` 但 FA 后端不支持、要求 sink 但 SM < 9.0（`flash_attn.py` 的 `supports_combination` 里写明了后两条）。

**后果二：被换成能力更弱的后端。** 自动模式下你可能不知道最后装的是谁；日志里有一行 `Using ...`，值得在大改配置后看一眼。选错不是崩，而是少掉某个能力。最具体的一条：**FlashAttention 的 `forward` 里写着不支持 fused output quantization**（收到 `output_scale` 直接 `NotImplementedError`），所以依赖输出量化的路径用不了它。

**后果三：块大小带来的分配粒度差。** 框架默认块 64；想压小就得看后端要哪些值（FA 要 16 的倍数），而块内浪费与块表开销会同时变化：

这正是上面那张寻址图的另一半：块越小，块内浪费越少，但块表越长（每请求多一项，块表就要多 gather 一次）。

**后果四：批不变性被悄悄关掉。** `supports_batch_invariance()` 在基类是 False，只有 `FLASH_ATTN`、`TRITON_ATTN`、`FLEX_ATTENTION` 等少数后端覆写成 True；**`FLASHINFER` 没有覆写**。所以你要 `VLLM_BATCH_INVARIANT=1` 时，自动选择不会给你 FlashInfer。这条在「结果要逐字可复现」的评测里很关键。

**后果五：CUDA Graph 能不能接。** 各后端的 builder 用 `AttentionCGSupport` 声明自己支持全图、仅批不变全图、还是分段。`FLASHINFER` 的 trtllm-gen decode 在 SM100 家族上从设备端读 query offset，而 XQA 与 wrapper decode 从 `qo_indptr_cpu` 规划——这直接决定它能不能进全图。选后端时若忽略这点，后面的图捕获会降级。

## 把数算一遍

```python
import math

block_sizes = [16, 32, 64, 128]
print("单请求 100 token 的块分配（块大小 → 块数 / 已分配槽 / 浪费比例）")
for b in block_sizes:
    n = math.ceil(100 / b)
    print(f"  块 {b:3d} → {n:3d} 块 / {n * b:4d} 槽 / 浪费 {1 - 100 / (n * b):5.1%}")

ctx, reqs = 32768, 256
print("块表体积（32k 上下文、256 并发、int32）")
for b in block_sizes:
    entries = math.ceil(ctx / b)
    mb = reqs * entries * 4 / 1024**2
    print(f"  块 {b:3d} → 每请求 {entries:5d} 项 / 全批 {mb:5.2f} MB")

for name, kv_per_token in [("GQA 8 KV 头 × 128 fp16", 2 * 8 * 128 * 2),
                           ("MLA 576 维 fp16", 576 * 2)]:
    print(f"{name}: 每层每 token {kv_per_token} B，32 层 {kv_per_token * 32 / 1024:.0f} KiB")

print("FA 池化的 decode 网格（Triton 统一核）：256 并发 × 16 段 =", 256 * 16, "个 query 块")
```

```output
单请求 100 token 的块分配（块大小 → 块数 / 已分配槽 / 浪费比例）
  块  16 →   7 块 /  112 槽 / 浪费 10.7%
  块  32 →   4 块 /  128 槽 / 浪费 21.9%
  块  64 →   2 块 /  128 槽 / 浪费 21.9%
  块 128 →   1 块 /  128 槽 / 浪费 21.9%
块表体积（32k 上下文、256 并发、int32）
  块  16 → 每请求  2048 项 / 全批  2.00 MB
  块  32 → 每请求  1024 项 / 全批  1.00 MB
  块  64 → 每请求   512 项 / 全批  0.50 MB
  块 128 → 每请求   256 项 / 全批  0.25 MB
GQA 8 KV 头 × 128 fp16: 每层每 token 4096 B，32 层 128 KiB
MLA 576 维 fp16: 每层每 token 1152 B，32 层 36 KiB
FA 池化的 decode 网格（Triton 统一核）：256 并发 × 16 段 = 4096 个 query 块
```

## 怎么选：一张可执行的顺序

1. **先看模型**：MLA 模型只能选 MLA 家族；滑窗 + 全注意力混合就走 `backend_per_kind`。
2. **再看精度**：KV 是 fp8 还是 nvfp4？fp8 优先 FA3/FA4；nvfp4 只有 FlashInfer。
3. **再看硬件与版本**：Blackwell 上 FA4 是默认；头维 > 256 必须 FA4。
4. **再看要不要全图**：要全图就挑 `AttentionCGSupport` 允许的后端。
5. **最后才看速度**：前四条过的候选之间，用同一组输入长度、同一并发实测。

什么时候不该折腾：模型形状刚好在默认路径上时，把 `--attention-backend` 固定住只在排查时有用；默认的自动优先级已经按硬件调过。


## 常见误区

1. **以为换后端只看速度。** 先看它能不能装下你的模型形状、KV 精度和所需的图捕获模式。
2. **以为块大小可以随便压小。** 它受后端 `get_supported_kernel_block_sizes` 约束，不是纯调度参数。
3. **以为 MLA 后端可以退化成普通 FA。** KV 是 576 维潜向量，读写方式不同；要换只能换 MLA 家族里的家。
4. **开了批不变还指望走 FlashInfer。** 它没声明 `supports_batch_invariance`，自动选择会避开它。
5. **看到 `NotImplementedError: fused output quantization` 以为是 bug。** FA 后端本来就不支持出参量化。

下一步：[分布式并行]({{base}}/project/llm-inference/parallelism/) 看另一层「选错就白干」：TP 切矩阵的位置与通信代价。
