---
title: LoRA、多模态与结构化输出
summary: 三个「额外维度」——适配器、图像、语法——都在往同一条 token 流水线里塞东西。LoRA 靠槽位和每个 token 的槽位映射复用一张基座；多模态靠占位 token 与两套预算把视觉塔插进调度；结构化输出靠每步位掩码把非法 token 的 logit 置为负无穷。
points:
  - 多 LoRA 服务：权重怎么组织、怎么切换
  - 多模态输入怎样进同一条流水线
  - 结构化输出：语法约束与解码开销
src: "[LoRA 源码](https://github.com/vllm-project/vllm/tree/main/vllm/lora) · [多模态源码](https://github.com/vllm-project/vllm/tree/main/vllm/multimodal) · [结构化输出源码](https://github.com/vllm-project/vllm/tree/main/vllm/v1/structured_output) · [Punica 论文](https://arxiv.org/abs/2310.18547) · [LoRA 论文](https://arxiv.org/abs/2106.09685)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [llm-inference/sampling, llm-inference/scheduler, llm-inference/quantization, llm-inference/vllm-codewalk, llm-inference/vllm-perf]
tags: [LoRA, Punica, 多模态, 结构化输出, 约束解码, 位置掩码]
---

## 一条请求里的三个「额外维度」

前面几页讲的是「怎么让一个模型跑得快」。现实里一条请求还会多带三样东西：一套属于某个客户的 LoRA 适配器、一张图片、一份必须严格遵守的 JSON schema。这三样东西进的是同一条 token 流水线，但每一件都会在每步多出一点工作：

- LoRA：每层多两次小矩阵乘，每步多一次 token→槽位映射；
- 多模态：多一次视觉编码，占一块从 KV 池抢来的编码缓存；
- 结构化输出：每步多一份位掩码，在 CPU 上算、拷到 GPU、再把不允许的 logit 置成 $-\infty$。

这三件不是「有就顺便用」：它们都有每步的固定开销。值不值得，要分别算。

## 多 LoRA：一张基座，若干小块 A/B

### 它解决的问题与代价

给 20 个客户各做一次全参数微调，就要存 20 份基座权重；把 20 份 8B 模型塞进显存不可能。LoRA 的答案是只训一对低秩矩阵：$W' = W + \frac{\alpha}{r} B A$，其中 $A$ 是 $r \times d$、$B$ 是 $d' \times r$，$r$ 通常 8 到 64。基座 $W$ 不动，每个适配器只是一个几十分之一大的小块。

对推理引擎来说，这种做法带来一个新问题：一个 batch 里不同请求可能用不同适配器，**权重变成了「按 token 选」而不只是「按层选」**。Punica 那个设计（`vllm/lora/punica_wrapper/punica_gpu.py` 的注释直接引了 Punica 论文）把它变成了一次带索引的 GEMM：预先把每个 token 属于哪个适配器编码成一维映射，内核在同一次调用里为每个 token 选到对应的 $A/B$ 行。

{{fig:lora-multimodal-lora-layout|多 LoRA 的权重组织：基座不动，每个适配器就是一组 A/B；同一层里按片（qkv 三片、gate_up 两片）各自占一个槽位，堆成同一个张量。}}

### 权重怎么组织

源码里的形状很直白（`vllm/lora/layers/base_linear.py:139` 与 `vllm/lora/layers/column_parallel_linear.py:210`）：

- `lora_a_stacked`：`(max_loras, 1, rank, input_size)` 的元组，元组长度 = 这片权重被合并了几片（qkv_proj 是 3，gate_up_proj 是 2）；
- `lora_b_stacked`：`(max_loras, 1, out_size, rank)`；
- 槽位号 0..max_loras-1 由 `lora_index_to_id` 记录，`-1` 表示空槽；`activate_adapter()` 找第一个空槽把 A/B 拷进去，`_deactivate_adapter()` 只把槽位清空，不删权。

于是显存和「可能同时生效的适配器数」挂钩，而不是和「总共有多少适配器」挂钩；总加载量由 `max_cpu_loras`（默认等于 `max_loras`）这个 CPU 侧 LRU 控制。默认值都很保守：`max_lora_rank = 16`、`max_loras = 1`——默认只支持单适配器，多租户服务需要显式开 `--enable-lora` 并调 `--max-loras`、`--max-lora-rank`。

### 一次请求怎么切到自己的 LoRA

{{fig:lora-multimodal-lora-switch|请求只带一个 lora_int_id，真正的切换发生在 worker：按需从 CPU 换入、拷进空槽、准备本步的 token→槽位映射，然后在每层的 shrink/expand 里被读出来。}}

流程是六步：

1. 请求带着 `LoRARequest(lora_name, lora_int_id, lora_path)` 进入（`vllm/lora/request.py`，`lora_int_id` 要求全局唯一，`lora_path` 不能为空）。
2. 调度器组批时知道这一批用到了哪些适配器，把它们作为一个集合交给 worker（`vllm/v1/worker/lora_model_runner_mixin.py:42` 的 `_set_active_loras`）。
3. worker 侧的 `LRUCacheWorkerLoRAManager.set_active_adapters()` 先补齐还没激活的适配器（`activate_adapter` 拷到空槽），再把多余的换出。
4. 构造 `LoRAMapping(token_lora_mapping, prompt_lora_mapping, is_prefill=..., type=...)`，其中 `token_lora_mapping` 的长度等于本步的 token 数——**每个 token 一个槽位号**。
5. `punica_wrapper.update_metadata()` 把这个映射准备成内核能直接吃的张量（`token_mapping_meta`、`prompt_mapping_meta`）。
6. 每层的 `add_lora_linear` 走一次 shrink（`x @ A`）再走一次 expand（`@ B`），按 `output_slices` 切回各片，加到基座输出上。

这里有个细节值得注意：`_set_active_loras` 里写了 `is_prefill=True`，注释说这是为了让非 CUDA 平台总是用 SGMV 内核，CUDA 上预填充和解码用同一套内核、这个旗标通常被忽略。也就是说 LoRA 的 kernel 路径是**故意统一**的，代价是预填充时也要按「每个 token 一组 LoRA」的形状算，而不是把同一适配器的 token 折叠成一个大 GEMM。

<details class="deep" markdown="1">
<summary>线上起一套多 LoRA 服务，启动时要把哪几个数定下来？</summary>

- `--enable-lora`、`--max-loras`、`--max-lora-rank`、`--max-cpu-loras`、`--lora-modules name=path`（`vllm/engine/arg_utils.py:1671` 起）；运行期还可以 `POST /v1/load_lora_adapter` 往池子里加、`/v1/unload_lora_adapter` 卸载（`vllm/entrypoints/serve/lora/api_router.py:63`）。
- `max_lora_rank` 是给「最大的那个适配器」用的，直接决定每个槽位的大小（A 是 $r \times \text{in}$，B 是 $\text{out} \times r$）。设成 64 而实际适配器都是 8，就是 8 倍常驻显存；设小了，rank 更大的适配器会被拒。
- `max_loras` 是单批里同时「活跃」的适配器数上限。调度器里有个 `waiting_lora_blocked` 判断（`scheduler.py:1169`），活跃适配器满了会把等待请求往后放——所以 `max_loras` 太小时表现出来的是**排队变长**，而不是一条显眼的报错。
- `max_cpu_loras` 是 CPU 内存里能放几个（默认等于 `max_loras`），它决定被换出后要不要重新读盘。
- 启动时还会造一个 dummy LoRA 预热（`maybe_setup_dummy_loras`，rank 取 $\min(\text{max\_lora\_rank}, 8)$），把 LoRA 内核路径和 CUDA graph 也覆盖到。

</details>

### 代价算一遍

```python
LAYERS, HIDDEN, INTER, KV = 32, 4096, 14336, 1024   # 以 Llama-3-8B 形状为例


def adapter_params(layers, hidden, inter, kv, rank):
    """一个适配器的参数量：每层 A/B 按 qkv(3) + o(1) + gate_up(2) + down(1) 累加。"""
    a = (3 * rank * hidden            # qkv
         + rank * hidden              # o_proj
         + 2 * rank * hidden          # gate_up
         + rank * inter)              # down
    b = ((hidden + 2 * kv) * rank     # qkv 的 q/k/v 三片
         + hidden * rank              # o_proj
         + 2 * inter * rank           # gate_up
         + hidden * rank)             # down
    return layers * (a + b)


for rank in (16, 64):
    n = adapter_params(LAYERS, HIDDEN, INTER, KV, rank)
    print(f"rank {rank:2d}：每适配器 {n / 1e6:5.1f}M 参数，bf16 {n * 2 / 1024**2:6.1f} MiB")

one = adapter_params(LAYERS, HIDDEN, INTER, KV, 16) * 2
print(f"rank 16、max_loras=8：{one * 8 / 1024**2:.0f} MiB 常驻显存（不含临时缓冲）")
```

```output
rank 16：每适配器  41.9M 参数，bf16   80.0 MiB
rank 64：每适配器 167.8M 参数，bf16  320.0 MiB
rank 16、max_loras=8：640 MiB 常驻显存（不含临时缓冲）
```

除了显存，还有三笔账：

- **每层两次小 GEMM**：shrink 是 `tokens × r`、expand 是 `r × out`，prologue 与 epilogue 都不便宜，小批量时占比更明显。
- **每步的元数据准备**：`vllm/lora/punica_wrapper/punica_gpu.py:70` 的注释自己就点出了这里要做 `gpu<->cpu sync`（并把它记为待消除项）——把 `token_lora_mapping` 变成内核元数据这一步有同步，是每步的固定成本。
- **CUDA graph**：活跃适配器数量不同，内核的网格也不同。`specialize_active_lora=True` 会为「2 的幂个活跃 LoRA」各捕获一套图，代价是启动更慢、更吃显存。

还有两个容易被忽略的限制：

- **量化基座上挂 LoRA**，LoRA 分支要吃未量化的激活（`base_linear.py:74` 的 `requires_unquantized_input = True`）——所以「基座 fp8 + 适配器」这条路的常见用法是在 LoRA 分支里保持 bf16 的 x，而不是两句都省。
- **`fully_sharded_loras`**（S-LoRA 式按 TP 全切）在序列长、rank 大、TP 大时更划算；默认只切一半，因为 full shard 在中间结果上要多一次通信。

**什么时候不该用 LoRA 服务**：单租户只有一个适配器时，把 LoRA 合并回基座是一劳永逸的（零每步开销）；显存宽裕时宁可多开几个副本；适配器非常多小时要算 `max_loras` 带来的常驻显存，别只看单个适配器的大小。

## 多模态：占位 token 与两套预算

### 它解决的问题

语言模型的主干只吃 token id 和 embedding，图片/音频/视频进来必须变成「一段能占据位置的向量」。最自然的做法是：视觉塔把图编码成 $N$ 个 embedding，在 prompt 里用 $N$ 个占位 token 标出位置，语言模型前向时把这些位置的 embedding 换掉。这个思路在 vLLM 里被拆成三步，分布在三个进程。

{{fig:lora-multimodal-mm-pipeline|多模态输入的三段：API 进程做预处理与内容哈希，引擎核心做预算与缓存，worker 跑视觉塔并把 embedding 填进占位位置。}}

### 怎么实现

- **API 进程**：`vllm/multimodal/registry.py` 的 `MultiModalRegistry` 按模型注册 processor；processor 做解析、缩放/切块/抽帧，算出每个输入项的内容哈希 `mm_hash`（用于缓存），并输出 `MultiModalFeatureSpec`（`vllm/multimodal/inputs.py:344`）：模态、`identifier`、`mm_position`（占位区间，形如 `PlaceholderRange(offset, length)`）。如果多项里命中缓存，`data` 可以是 `None`，省掉跨进程拷贝。
- **引擎核心**：`Scheduler` 的 `_try_schedule_encoder_inputs()`（`vllm/v1/core/sched/scheduler.py:2395`）在 encoder 预算内决定本步编哪几个输入项，结果写进 `SchedulerOutput.scheduled_encoder_inputs`；`EncoderCacheManager`（`vllm/v1/core/encoder_cache_manager.py`）按 `mm_hash` 判命中、算占用、做淘汰。
- **Worker**：只对未命中的项跑视觉塔；embedding 写进 encoder cache；语言模型前向在占位位置取用这些 embedding。

### 两套预算要分开看

{{fig:lora-multimodal-mm-budget|两个容易混淆的预算：每步能算多少 encoder token（compute budget）与能常驻多少（cache 容量）。前者决定一步能做多少事，后者决定跨请求能不能复用。}}

源码把这两件事写得很清楚（`vllm/config/scheduler.py` 的字段注释，以及 `encoder_cache_manager.py:485` 的 `compute_mm_encoder_budget`）：

| 预算 | 默认怎么定 | 限制的是什么 |
| --- | --- | --- |
| `max_num_encoder_input_tokens` | 等于 `max_num_batched_tokens`，但会被抬到能装下最大单图 | 一步里做多少视觉编码（算力） |
| `encoder_cache_size` | 取 `encoder_cache_size`，未设时取 `max_num_batched_tokens`，同样被抬高 | 常驻多少 embedding（显存，从 KV 池抢） |

配这两件事时有两个具体规则：

- 如果最大单图的 token 数超过 `max_num_batched_tokens` 又开了 `disable_chunked_mm_input`，启动时直接报错（`encoder_cache_manager.py:530` 起的检查）；
- 缓存容量会被抬到最大单图大小，并打印一条「Raising encoder_cache_size from X to Y tokens so one item fits」的 warning——看到它就知道你的缓存配置装不下一张图。

### 什么时候不值得

- 同一张图只出现一次：缓存不会命中，视觉编码是纯多出来的 TTFT；
- 视频：帧数直接进 token 预算，一条 30 秒 30 fps 的视频就是 900 帧，帧数应该用 `media_io_kwargs` 在进入前压下来，而不是靠调大量预算；
- 纯文本服务不要开多模态路径；反过来多模态服务如果 `encoder_cache_size` 配得太小，图会被反复换出重编。

## 结构化输出：语法与每步位掩码

### 它解决的问题

「必须输出合法 JSON」靠提示词只能提高概率，不能保证。约束解码的做法是把语法编译成一台状态机：每读一个 token，就知道下一位置哪些 token 是合法的。vLLM 在 V1 里把它拆成「编译」和「每步掩码」两件事，前者在 CPU 上异步做，后者每步做一次。

{{fig:lora-multimodal-grammar|结构化输出的生命周期：请求带 schema → 选后端并编译 → 每步填位掩码、在采样前把不允许的 logit 置为 -inf → 采样后接受并推进状态机。}}

### 怎么实现

- **后端选择**在 `SamplingParams` 校验时定下来（`vllm/sampling_params.py:1398` 起）：`auto` 时先试 xgrammar，校验不通过就退到 guidance，还是不行退到 outlines；Mistral Tekken 分词器是特例，直接强制 guidance（因为 xgrammar 在那种分词器下会把 `[TOOL_CALLS]` 这类特殊 token 当普通文本匹配）。
- **编译**在引擎核心的输入处理线程里发起：`StructuredOutputManager.grammar_init()`（`vllm/v1/structured_output/__init__.py:164`）把 `backend.compile_grammar()` 提交给线程池，返回一个 `Future`。请求创建时状态先设成 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`（`vllm/v1/request.py`），`get_grammar_bitmask` 里只在 grammar 就绪后才进批。
- **每步掩码**：`Scheduler.get_grammar_bitmask()`（`scheduler.py:2645`）挑出本步用结构化输出、且不在预填充块中的请求，交给 `StructuredOutputManager.grammar_bitmask()` 填位掩码。位掩码是 CPU 上的 `int32` 张量，形状 `(batch, ceil(vocab/32))`，默认全 1（允许所有 token）。
- **应用**：worker 的 `StructuredOutputsWorker.apply_grammar_bitmask()`（`vllm/v1/worker/gpu/structured_outputs.py`）把位掩码拷进 UVA 缓冲，然后一个 Triton 内核按位读、把不允许的 logit 置为 $-\infty$。采样完成后 `accept_tokens()` 推进状态机；如果下一 token 不合法，`rollback()` 回退（和投机解码的多位置掩码 `mask_stride` 一起处理）。

### 开销到底在哪里

```python
VOCAB = 128256
for batch in (1, 16, 128):
    words = -(-VOCAB // 32)          # ceil(vocab / 32) 个 int32 字
    row_bytes = words * 4
    print(f"batch {batch:3d}：每行 {words} 个 int32 = {row_bytes / 1024:5.1f} KiB，整批 {batch * row_bytes / 1024**2:5.2f} MiB")
print(f"\n128K 词表下，位掩码只描述“能不能”，不描述“概率”；每步都要在 CPU 生成一遍、拷一遍、在 GPU 上读一遍。")
```

```output
batch   1：每行 4008 个 int32 =  15.7 KiB，整批  0.02 MiB
batch  16：每行 4008 个 int32 =  15.7 KiB，整批  0.24 MiB
batch 128：每行 4008 个 int32 =  15.7 KiB，整批  1.96 MiB

128K 词表下，位掩码只描述“能不能”，不描述“概率”；每步都要在 CPU 生成一遍、拷一遍、在 GPU 上读一遍。
```

三个成本来源，按大小排：

1. **语法编译**：一次性、CPU 密集，复杂嵌套 schema 上可以到几十毫秒到几百毫秒（量级估计，取决于后端与 schema）。它发生在请求进批之前，所以落在首 token 延迟上，而不是每步延迟上；V1 用 `Future` 把它挪出调度线程，并给 `max_num_seqs > 128` 的部署准备了填掩码的线程池（`fill_bitmask_parallel_threshold = 128`）。
2. **每步的 `fill_bitmask`**：CPU 上按请求逐行填，是 $O(\text{batch} \times \text{vocab}/32)$ 的操作；词表 128K、batch 128 时是上面那份 2 MiB 的位掩码。
3. **拷到 GPU 与应用**：位掩码走 UVA 缓冲；内核读一遍位掩码、写一遍 logits。相比一次前向（读几 GB 权重），这部分很小；但在小模型 + 高并发下，它和采样器本身的固定开销是一个量级。

什么时候不该用：不需要约束的请求不要开（每步白付 2 MiB 的掩码搬运）；schema 太复杂时先考虑把大 schema 拆成小问题，让编译时间可控；投机解码开启时要确认后端的 `mask_stride` 与验证长度对齐（否则一次验证多个位置会用错掩码）。

<details class="deep" markdown="1">
<summary>为什么把语法编译放进 Future，而不是在请求到达时同步编完？</summary>

同步编译更直观：一来就编，编完就能进批。但它把编译时间直接串在请求处理路径上，而且同时到达的一批请求会互相阻塞。V1 的做法是提交到线程池、返回 `Future`，请求先以 `WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR` 状态进队，调度器每步检查 `is_grammar_ready` 再放行，于是编译能和别的前向重叠。

代价是多了一个状态机状态，以及一处必须保证 TP 各 rank 行为一致的地方：`StructuredOutputManager._use_async_grammar_compilation`（`vllm/v1/structured_output/__init__.py:66`）在 `distributed_executor_backend == "external_launcher"` 时把异步编译关掉，注释写的理由是异步编译会让「语法就绪→进批」这个状态跳转在不同 TP rank 上发生在不同步，破坏外部启动器依赖的确定性假设。

</details>

## 三件事的共同判据

| 额外维度 | 每步多出什么 | 一次性/显存成本 | 什么时候不值得 |
| --- | --- | --- | --- |
| LoRA | 每层两次小 GEMM + token→槽位映射 | 每适配器 80 MiB 量级（含空闲槽位由 max_loras 决定） | 只有一个适配器；显存宽裕 |
| 多模态 | 视觉塔算力（仅未命中时）+ embedding 占位 | encoder cache 从 KV 池抢显存 | 每张图只出现一次；视频帧数未压 |
| 结构化输出 | 每步位掩码（CPU 算 + H2D + 内核） | 语法编译时间落在首 token | 不需要约束；schema 嵌套很深 |

三者都遵循同一个形状：**「一次性的准备工作」+「每步的小额开销」**。性能调优时把它们分开看，才能判断该优化编译、缓存还是干脆关掉。采样器里位掩码具体怎么接进 top-k / top-p 与随机数处理，见 [采样与 logits 处理]({{base}}/project/llm-inference/sampling/)；这些步骤在时间上怎么排，见 [源码走读]({{base}}/project/llm-inference/vllm-codewalk/)。
