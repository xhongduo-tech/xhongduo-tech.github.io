---
title: DeepInfer 与 vLLM：关系、取舍与迁移
summary: DeepInfer 官网自述「最初主要基于 vLLM」：21 个 Python 文件头保留 Derived from vLLM 标记，但调度器换成了 C++、前缀缓存去掉了、服务层没移植。vLLM main@2bf3418 也已经内置 V4.1、DSpark、EPLB 与批不变，所以两者是同一代模型的两条实现路线，而不是新旧之差。迁移的坑在默认值、抢占语义与缺失的服务层。
points:
  - 能力对照表
  - 什么时候直接用 vLLM
  - 迁移时要注意什么
src: "[DeepInfer README](https://github.com/deepseek-ai/DeepInfer/blob/main/README.md) · [部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md) · [vLLM 源码](https://github.com/vllm-project/vllm) · [vLLM 的 V4.1 实现目录](https://github.com/vllm-project/vllm/tree/main/vllm/models/deepseek_v41) · [DeepInfer scheduler.hpp](https://github.com/deepseek-ai/DeepInfer/blob/main/csrc/engine/scheduler.hpp)"
verified: 2026-12-23
updated: 2026-12-23
ran: Python 3.14
see_also: [llm-inference/decision-tree, llm-inference/deepinfer-overview, llm-inference/deepinfer-runtime, llm-inference/vllm-arch, llm-inference/vllm-v1, llm-inference/deepinfer-recipe]
tags: [DeepInfer, vLLM, 迁移, DSpark, EPLB, 能力对照]
---

## 先说清关系：派生、改写、没移植

DeepInfer README 的致谢写得很直白：「originally built primarily on vLLM, with additional inspiration from SGLang and TensorRT-LLM」。这不是客套——代码里有物证：`deepinfer/` 目录下有 **21 个 Python 文件**的文件头写着 `# Derived from vLLM; modified by DeepSeek.`，合计 **5922 行**；整个 `deepinfer/` 的 Python 共 **51707 行**。也就是说，约十分之一是 vLLM 出身，其余是 DeepSeek 自己写的（TileLang 算子、EPLB、DSpark、C++ 引擎绑定等）。

被沿用下来的文件清单很有信息量：`config.py`、`engine/arg_utils.py`、`engine/llm_engine.py`、`entrypoints/llm.py`、`sequence.py`、`sampling_params.py`、`worker/{base,cache_engine,model_runner,worker}.py`、`layers/{layernorm,rotary_embedding,sampler,vocab_parallel_embedding}.py`、`distributed/shm_broadcast.py`、`model_executor/{utils,model_loader}.py`、`parallel_utils/communication_op.py`、`logger.py`、`utils.py`。**外部接口（LLM、EngineArgs、SamplingParams）的壳是 vLLM 的，里面的调度器与 KV 管理是重写的。**

对照 vLLM main（`2bf3418`，2026-12-23）：它的 V1 调度器 `v1/core/sched/scheduler.py` 有 **4537 行 Python**，KV 侧 `kv_cache_manager.py` 1222 行、`block_pool.py` 984 行，引擎进程 `engine/core.py` 3374 行，worker 侧 `worker/gpu/model_runner.py` 2841 行，`sampling_params.py` 1560 行；entrypoints 除了 OpenAI 还有 anthropic、cohere、gRPC 等。

**这里要破除一个常见误解**：这次核对发现 vLLM 主线已经内置了 V4.1——`vllm/models/deepseek_v41/` 目录下有 `attention.py`（72 KB）、`sparse_mla.py`、`compressor.py`、`quant_config.py`，以及 `nvidia/dspark.py`（含 `confidence_head`）、`v1/worker/gpu/spec_decode/dspark/`、`adaptive_verification.py`、`acceptance_estimator.py`，还有 `distributed/eplb/`。所以「DeepInfer 独有 DSpark / EPLB / V4.1 支持」这类说法在 2026-12 已经不成立。两条线是**同一代模型的两条实现路线**：一条来自线上服务、开源时只给离线部分；一条来自社区框架、把同一批想法接进了自己的架构。

## 模块级对照

{{fig:deepinfer-vs-vllm-map|模块级对照：vLLM V1 的 Python 调度器、KV 管理器、引擎进程在 DeepInfer 里变成 C++ 调度器、无哈希块管理器、单进程引擎，以及没移植的服务层。}}

逐行读的重点：

- **调度器从 Python 变 C++**：DeepInfer 的 `csrc/engine/scheduler.hpp` 里，投票、LCFS、抢占、块分配都是 C++，Python 侧通过 pybind 调。这解释了它为什么能开 `ZOS`（零开销调度）而不被 GIL 拖住，也解释了它为什么没有 `engine/core.py` 那种独立引擎进程——`llm_engine.py` 是单进程的（`_init_workers` 只给 `cp_size − 1` 个 worker 起子进程）。
- **前缀缓存被整条去掉**：vLLM 的 `kv_cache_manager` + `block_pool` 里有按哈希索引的块，DeepInfer 只剩 `block_manager.hpp` 的引用计数与空闲链表。
- **服务层没移植**：DeepInfer 的 `entrypoints/` 只有 `llm.py`，加上一个用于 profiling 的 `profile_server.py`（FastAPI）。多协议、流式这些在 `deepseek-recipe` 里，不在引擎仓。
- **注意力只留一条路、量化收窄**：vLLM 是多后端注册表 + 多量化方案；DeepInfer 只有 `attention_backend.py` 里那三个 FlashMLA 调用与模型内嵌的 FP8 + MXFP4。
- **采样与投机重写**：TileLang 的 `fused_sample`、整数质量采样；`models/mtp/dflash.py` 的 `ConfidenceHead` 配 `_mtp_varlen` 调度（vLLM 那边对应 `adaptive_verification`，思路相同）。
- **结构化输出沿用思路**：两边都用 xgrammar，DeepInfer 钉死 `0.2.9`。

## 能力对照

{{fig:deepinfer-vs-vllm-capability|能力对照（按 2026-12 两个 main 的源码）：vLLM 主线已内置 V4.1、DSpark、EPLB 与批不变；DeepInfer 的差异在同仓双栈与离线定位。}}

把这张表翻译成人话，三条结论：

**DeepInfer 强的地方**集中在「一整条被官方验证过的路径」：同一套代码同时支持 SM100 与昇腾 950（vLLM 的昇腾支持在 `vLLM-Ascend` 另一个仓），给定一份权重只有 V4.1-Flash 一种选择也就意味着所有优化都对着这一个模型调，加上确定性与固定点采样这种「做服务必须一致」的能力是默认内置的。

**vLLM 强的地方**是「能当服务用」与「覆盖面广」：自动前缀缓存、OpenAI/Anthropic 兼容 API 与流式、多后端注意力、多量化、LoRA、多模型热换、以及 CUDA 之外还有 AMD/CPU/XPU 的实现（`vllm/models/deepseek_v41/` 下有 `amd/` 与 `cpu/` 相关目录）。

**两边都有但实现不同**的项才是迁移最容易踩的：DSpark（DeepInfer 的 varlen 需显式开 `DEEPINFER_ENABLE_MTP_VARLEN=1`）、EPLB（DeepInfer 用 `policy.py` 两次静态重排；vLLM 是 `distributed/eplb` 的异步重排）、批不变（DeepInfer 是 `DEEPINFER_BATCH_INVARIANT=1`；vLLM 是 `VLLM_BATCH_INVARIANT=1` 加 `model_executor/determinism/batch_invariant_configs`）。

## 默认值对照：名字一样，行为不一样

{{fig:deepinfer-vs-vllm-defaults|启动参数对照：并行维度、gpu_memory_utilization、max_num_seqs、块大小、抢占语义等默认值都不一样。}}

几个会直接影响结果的项单拎出来：

| 参数 | DeepInfer | vLLM V1（2bf3418） |
| --- | --- | --- |
| 并行 | `expert_parallel_size` / `context_parallel_size` / `data_parallel_size`（缺省由 `ep // cp` 推）/ `engram_parallel_size`（ENP），**没有 TP/PP** | TP/PP/DP/EP/PCP |
| `gpu_memory_utilization` | `0.90`（examples 用 `0.85`） | `0.92`（`CacheConfig` 类常量） |
| `max_num_seqs` | `256` | `128`（`DEFAULT_MAX_NUM_SEQS`） |
| 块大小 | `tokens_per_block` 必须等于解析出的 `128` | 默认 `64`，可按注意力后端调整 |
| `chunked_prefill` | `EngineArgs` 默认 `False`，examples 的 `create_llm` 传 `True` | V1 默认 `True` |
| 抢占 | `stop_preempted_request` 被 `assert` 钉成 `True`：抢占即终止 | 请求标 `PREEMPTED` 放回等待队列重算 |
| `lookahead_tokens` | 独立参数，默认 `0`，examples 传 `min(1, nextn)` | 无此参数 |
| `logprobs` / `top_logprobs` | `logprobs` 被忽略，`top_logprobs` 上限 `1024`（向上取整到 8 的倍数） | 都生效 |

「抢占即终止」是语义级差异：vLLM 里请求被抢占只是慢一点（重算），DeepInfer 里它直接 `FINISHED_PREEMPTED`。**把 vLLM 的服务端逻辑照搬到 DeepInfer 上，客户端必须会处理「请求被抢占而结束」这种结果**——这不是配置项，是设计。另外「`logprobs` 被忽略」会让依赖它做评估的管线静默失效（`SamplingParams` 里 `max_tokens` 为 0 时按 1 处理也是同类小坑）。

## 没有前缀缓存，代价有多大

用 Q&A 里长测的配置（16389 token 输入、4096 token 输出）算一笔账：

```python
# 没有块哈希前缀缓存要重算多少：用 Q&A 里长测的配置（16389 入 / 4096 出）算
prompt, out, conc, shared = 16389, 4096, 64, 16000   # shared = 64 个并发共享的前缀长度

with_cache = shared + conc * (prompt - shared)       # 前缀只算一次
no_cache = conc * prompt                             # 每个请求都整段重算
print(f'有前缀缓存 prefill token : {with_cache:>9,}')
print(f'无前缀缓存 prefill token : {no_cache:>9,}')
print(f'倍数                    : {no_cache / with_cache:>8.1f}x')
decode = conc * out
print(f'decode token（64 x 4096）: {decode:>9,}')
print(f'无缓存时 prefill/decode : {no_cache / decode:>8.2f}x')
for p in (0.25, 0.5, 0.9):
    s = int(prompt * p)
    w = s + conc * (prompt - s)
    print(f'共享比例 {p:.0%} 时 倍数 {no_cache / w:6.1f}x（省 {1 - w / no_cache:.0%}）')
```

```output
有前缀缓存 prefill token :    40,896
无前缀缓存 prefill token : 1,048,896
倍数                    :     25.6x
decode token（64 x 4096）:   262,144
无缓存时 prefill/decode :     4.00x
共享比例 25% 时 倍数    1.3x（省 25%）
共享比例 50% 时 倍数    2.0x（省 49%）
共享比例 90% 时 倍数    8.8x（省 89%）
```

64 个并发请求共享 16000 token 前缀时：有块哈希的话 prefill 只要 **40,896** 个 token，没有就是 **1,048,896** 个，**25.6 倍**——而且无缓存时 prefill 的 token 量是 decode（64 × 4096 = 262,144）的 **4 倍**，也就是说「重算提示词」比「生成答案」还费。共享比例越高越夸张：90% 共享时差 8.8 倍。

这也解释了为什么官方线上一定要有那一层：Q&A 说 KV 缓存存在 3FS（约 100 PiB SSD，TTL agent 3 天 / chatbot 7 天），缓存身份按 `(deployment configuration, model weights, user group)` 三元组区分，线上「经常重读（hit 长尾）」的正是共享前缀。**开源版把这层砍掉之后，前缀密集的场景（多轮对话、长系统提示、few-shot）会明显变慢**——这时直接用 vLLM 反而更合适。

## 什么时候直接用 vLLM

{{fig:deepinfer-vs-vllm-decision|三个问题决定用谁：要跑 V4.1-Flash、有 SM100 或昇腾 950、只要离线批处理；任何一项为否就用 vLLM。}}

四个问题走完就能决定：

1. **要跑 V4.1-Flash？** 不是 → 用 vLLM。DeepInfer 只认一个模型，其它模型直接拒载。
2. **有 SM100 或昇腾 950？** 都不是 → 用 vLLM。DeepInfer 的 `get_bf16_tflops_limit` 对其它卡直接 `RuntimeError`。
3. **只要离线批处理？** 需要对外提供服务（OpenAI 兼容、流式、多模型）→ 用 vLLM，或者自己把 recipe + 引擎 + 服务层拼起来。
4. **前缀复用密集？** 需要块哈希级自动前缀缓存 → 当前的 DeepInfer 给不了。

反过来，下面这些情况值得上 DeepInfer：离线批量推理（评测、合成数据、蒸馏）、在官方同款硬件上复现 V4.1-Flash 的精度、研究 MLA / 稀疏注意力 / EPLB / DSpark 的实现、要 Wide-EP 解码吞吐、要批不变与确定性采样。

## 迁移时要注意什么

**从 vLLM 迁到 DeepInfer（离线）**：

1. 参数改一遍：去掉 `tensor_parallel_size` / `pipeline_parallel_size`，改成 `expert_parallel_size` + `context_parallel_size`（`data_parallel_size` 缺省 `max(1, ep // cp)`，并断言 `(model_parallel_size * data_parallel_size) % expert_parallel_size == 0`）；`DEEPINFER_USE_NEXTN_DECODE` 默认 5（`0` 才关投机）。
2. 服务端/客户端语义改一遍：抢占返回 `FINISHED_PREEMPTED` 而非重算；`logprobs` 被忽略；`max_tokens = 0` 变 `1`。
3. 显存与块：`tokens_per_block` 固定 128，`gpu_memory_utilization` 默认 0.90，state slot 数是 `int(max_num_seqs × 1.2) + 1`——按这个重算能起多少并发。
4. 若依赖前缀复用：接受重算，或者用内部的 `fork_seq` / `branch_id` 机制自己做（这是内部接口，不在「支持的特性」清单里）。
5. 对齐验证照抄 `examples/README.md` 那张表：批不变开、MTP varlen 关、ZOS 开，5+10 个样本 + 长 PPL，比 `tests/models/offline_decode_ppl.json` 的 per-rank 值。

**从 DeepInfer 迁到 vLLM**：

1. 模型与硬件放宽了，但 `DEEPINFER_BATCH_INVARIANT` 对应的 `VLLM_BATCH_INVARIANT` 只覆盖注意力等模块，行为是否逐位一致**未核实**，要重新对基准。
2. `so_args` 换成 vLLM 的 guided decoding 参数；`seq_seed` / `first_n_token_no_eos` 这些没有对应物，需要改采样逻辑。
3. 用上了 EPLB 或 ZOS 的地方，换成 vLLM 的 EPLB 与异步调度实现后要重新压测——两者不是代码级等价。

## 本页未核实的部分

- **vLLM 的 `adaptive_verification` 与 DeepInfer 的 `_mtp_varlen` 是否逐行为等价**：只核到两边都存在，没有逐行比对。
- **vLLM 的 V4.1 实现（含 `amd`/`cpu` 部分）的完整度与性能**：本页只核对了目录与关键类存在，未跑过。
- **DeepInfer 是否计划开源 KV 缓存系统、PD 分离与负载均衡**：README 只说「not included in this release」，没给时间表；Q&A 说 PD 分离「most required engine functionality is already implemented」，但代码里对应的是 `llm_engine.py` 上那 7 个空虚函数。
- **`deepseek-recipe` 与 vLLM 服务层的对应关系**：vLLM 自带协议转换，recipe 是独立仓库，两者是否可拼、接口是什么，未核实。
- **README 提到受 SGLang 与 TensorRT-LLM 启发**：未核实具体体现在哪些模块。
- **vLLM 是否已有 DeepInfer 那种固定点（整数质量）采样实现**：在 `vllm/` 里没找到对应代码，但 vLLM 采样实现位于 `models` 之外的多个模块，可能未搜全。
