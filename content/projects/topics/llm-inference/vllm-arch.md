---
title: 架构总览：进程、引擎、Worker 与 ModelRunner
summary: vLLM V1 把「收请求、分词、流式」和「调度、算块、跑前向」拆进不同进程：API 进程管文本，EngineCore 管迭代级调度与块账本，Worker 里的 ModelRunner 只按块表和 slot mapping 执行一次前向。
points:
  - 进程模型：API 进程与引擎核心进程为什么要分开
  - 引擎、调度器、KV cache 管理器、Worker、ModelRunner 的职责
  - 一次请求在各个部件之间怎样流转
  - 配置项从哪里读、哪些是启动期决定的
src: "vLLM 源码 [vllm/v1/engine/core.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/core.py) · [vllm/v1/core/sched/scheduler.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py) · [vllm/config/cache.py](https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py) · [PagedAttention 论文](https://arxiv.org/abs/2309.06180)"
verified: 2026-12-23
updated: 2026-12-23
math: false
ran: Python 3.14
see_also: [llm-inference/lifecycle, llm-inference/paged-attention, llm-inference/scheduler, llm-inference/vllm-v1, llm-inference/llama-server, llm-inference/vllm-ascend-arch, llm-inference/llama-vs-vllm, llm-inference/parallelism]
tags: [vLLM, 架构, EngineCore, Worker, ModelRunner, V1]
---

## 先把一个场景放到面前

一台 8 卡机，每张卡一个 worker 进程，跑一个稠密大模型。线上每秒进来 40 个请求，其中一条是 8000 token 的合同文本，其余是十几个 token 的闲聊。

如果有人问你：这 40 个请求，最后改的是哪几个进程里的哪几个变量？而答案是「都在一个进程里」，那么一次卡住的分词、一条断开的 HTTP 连接、一次大的模板渲染，都会让 8 张卡一起空转。vLLM V1 的架构就是围绕这个问题长出来的：**把节奏差别很大的工作放进不同进程，只让它们通过少量整数和 id 交换信息。**

## 为什么要把 API 和引擎拆成两个进程

一次前向周围其实有三种节奏不同的工作：

| 工作 | 跑在哪 | 时间尺度 | 特点 |
| --- | --- | --- | --- |
| 分词、模板、去分词、HTTP/SSE | CPU，Python | 微秒到毫秒，抖动大 | 受 GIL 与网络 IO 影响 |
| 调度、算预算、查前缀、分块 | CPU，Python | 几十到几百微秒 | 要看到所有请求的全局状态 |
| 前向、采样 | GPU | 每步 10–50 毫秒（量级） | 一旦发起就希望 CPU 别等它 |

放在一个进程里，第一类会抢 GIL、第二类会被第三类的「等 GPU」阻塞。V1 的拆法是把它们分成三个进程：

{{fig:vllm-arch-processes|三个进程各自管什么。注意箭头上只有两类东西：请求（add）与输出（out）；文本不进 worker，调度元数据也不进 API 进程。}}

- **API 进程**：`AsyncLLM`（`vllm/v1/engine/async_llm.py`）持有 `InputProcessor` 与 `OutputProcessor`，负责分词、套模板、去分词、停止串判定和流式返回。它知道 token 的文本，但不知道 GPU 上发生了什么。
- **EngineCore 进程**：`EngineCoreProc`（`vllm/v1/engine/core.py`）里跑 `EngineCore`，只做调度循环。它起两个后台线程处理 ZMQ socket 的收发，主循环 `run_busy_loop()` 只跟进程内的两个 `queue.Queue` 打交道。源码注释写得很直接：这两个线程的存在，就是为了把 socket IO 和序列化重叠进 GPU 前向里。
- **Worker 进程**：`GPUWorker` 持有 `GPUModelRunner`，只按收到的元数据执行一次前向、采样。

谁来选客户端？`EngineCoreClient.make_client()`（`vllm/v1/engine/core_client.py`）按两个开关分三种：

- `multiprocess_mode=False` → `InprocClient`，engine core 就在当前进程（注释写的是给 V0 风格的 `LLMEngine` 用）；
- `multiprocess_mode=True, asyncio_mode=False` → `SyncMPClient`，给同步的 `LLM`；
- 两个都为 True → `AsyncMPClient`（DP 时再分 `DPAsyncMPClient` / `DPLBAsyncMPClient`）。

`VLLM_ENABLE_V1_MULTIPROCESSING` 的默认值是 1（`vllm/envs.py`），所以默认就是多进程。

**代价是什么**：每个请求多一次序列化与一次进程跳；每个 worker 一份 Python 解释器与 CUDA context；调试变成跨进程看日志。**什么时候不该分**：纯离线、单请求、只想做一次生成的脚本，inproc 路径更省内存、断点更好打。但只要存在并发，进程隔离换来的是「前端再慢，GPU 也不停」。

## 五个部件：谁决定什么

{{fig:vllm-arch-components|一张职责表。左边四个框是控制面：谁收请求、谁组批、谁决定这一步算什么；右边四个框是资源面：块账本和真正的前向。}}

- **EngineCore**（`vllm/v1/engine/core.py`）：一次迭代的驱动者。`step()` 的顺序是 `scheduler.schedule()` → `model_executor.execute_model(scheduler_output, non_block=True)` → 等 future → `scheduler.update_from_output(...)`。它不解释 token 的含义，只搬运计数。
- **Scheduler**（`vllm/v1/core/sched/scheduler.py`）：迭代级调度的实现。它维护 `waiting` / `running` 两个队列和两个预算（`token_budget`、`input_budget`），产出 `SchedulerOutput`：每个请求本步要算几个 token、新分配了哪些物理块 id、哪些请求被抢占。细节在[调度器]({{base}}/project/llm-inference/scheduler/)一页。
- **KVCacheManager / KVCacheCoordinator / BlockPool**（`vllm/v1/core/`）：把逻辑块翻译成物理块。`allocate_slots()` 回答「这个请求本步要算 N 个 token，块够不够」；`BlockPool` 维护块池、空闲块队列和前缀缓存的哈希表。见 [PagedAttention]({{base}}/project/llm-inference/paged-attention/) 与[前缀缓存]({{base}}/project/llm-inference/prefix-caching/)。
- **Executor → Worker**：`Executor` 决定怎么把同一份 `SchedulerOutput` 发给 TP/PP 组内的各个 worker，worker 负责执行。
- **GPUModelRunner**（`vllm/v1/worker/gpu/model_runner.py`）：把 `SchedulerOutput` 摊平成 batch 维度。`BlockTables` 维护每个请求的块表张量（`[max_num_reqs, max_num_blocks]`，int32），`slot_mappings` 告诉写 KV 的内核「每个新 token 写到哪一块的哪个槽」，然后调用注意力后端。
- **采样**：`sample_tokens()` 产出下一个 token id，连同 logprobs 回传。

有一个结构性事实值得记住：**这些部件之间只传整数和 id**。没有文本，没有 token 字符串，没有「请求的全文」。Worker 看到的只是「请求 3 这一步要算 128 个 token，块表是 [4, 1, 7]」。

## 一次请求怎样从 API 走到 GPU 再回来

{{fig:vllm-arch-step-loop|一步的五个动作。第 ② 步之后的「等待」不是空等：等 GPU 的这段时间里，引擎继续收请求、处理 abort。}}

1. 请求进 API 进程：分词、套模板、构造 `SamplingParams`，打包成 `EngineCoreRequest`（`vllm/v1/engine/__init__.py`）发进 ZMQ。
2. `EngineCore.preprocess_add_request()` 把它变成 `Request`：此时就按 64 token 一块算好 `block_hashes`（给前缀缓存用），再 `scheduler.add_request()` 放进 `waiting`。
3. 调度：`Scheduler.schedule()` 产出 `SchedulerOutput`，里面是「谁算多少 token」「新块的 id」「新请求的前缀命中」。
4. 执行：`execute_model()` 返回一个 future；worker 用 `append_block_ids()` 追加块表、算 slot mapping，前向，采样。
5. 写回：`update_from_output()` 更新 `num_computed_tokens`，判停，释放完成请求的块，产出 `EngineCoreOutputs`。
6. 回去：ZMQ 推给 API 进程的 `OutputProcessor`，去分词、查停止串、经 SSE 推给客户端。

第 ③ 步里有个容易被忽略的设计：**调度器里没有「预填充阶段」和「解码阶段」两个相位**。`scheduler.py` 开头的注释说得很清楚：每个请求只有 `num_computed_tokens` 和 `num_tokens_with_spec` 两个数，调度器每一步做的只是「想办法让前者追上后者」。同一个循环因此能覆盖分块预填充、前缀缓存和投机解码——这是 V1 调度接口一次有意识的抽象选择。

## 传的是什么：三类消息的字段

跨进程只传三种结构，字段都能对上源码：

| 消息 | 方向 | 关键字段 | 谁消费 |
| --- | --- | --- | --- |
| `EngineCoreRequest` | API → EngineCore | `request_id`、`prompt_token_ids`、`sampling_params`、`mm_features`、`cache_salt` | `preprocess_add_request` |
| `SchedulerOutput` | Scheduler → Worker | `num_scheduled_tokens`、`new_block_ids`、`scheduled_spec_decode_tokens` | `GPUModelRunner` |
| `EngineCoreOutputs` | EngineCore → API | 新 token id、logprobs、`stop_reason`、`scheduler_stats` | `OutputProcessor` |

三个细节能看出这套接口的取舍：长提示词的 `prompt_token_ids` 走「带外帧」（消息体之外单独一帧），不把几万个整数塞进主消息；`SchedulerOutput` 里完全没有文本，只有计数和 id；`EngineCoreOutputs` 里没有「KV 存在哪」，块的管理全在 engine core 进程内闭环。也正因为跨进程传的是 token id 而不是文本，去分词只能放在 API 进程做——这就是[一次请求的完整生命周期]({{base}}/project/llm-inference/lifecycle/)里增量去分词与停止串缓冲存在的原因。

## 8 卡时进程实际长什么样

单机 8 卡、默认配置下，进程图是：1 个 API 进程、1 个 engine core 进程、8 个 worker 进程（TP=8 时由 `Executor` 拉起）；DP 大于 1 时还会多一个协调者，各 engine core 之间通过 `_perform_handshakes` 交换地址后互发状态。

有两个容易被忽略的共享通道：

- **多模态张量**：图片、embedding 这类大对象不走 ZMQ 序列化，而是通过 `tensor_queue` 交给 `TensorIpcReceiver`（`vllm/v1/engine/tensor_ipc.py`）；`EngineCoreProc` 的构造参数里就有 `tensor_queue`。
- **采样与 logprobs**：worker 侧 `sample_tokens()` 把 logits 变成 token 与 logprobs（`vllm/v1/engine/logprobs.py`），API 进程只负责格式化与流式返回。

「一个调度者 + N 个执行者」的形状还带来一个特性：**调度决策只在一个进程里做**。TP/PP 组内的 worker 不各自调度，块表与前缀缓存状态只有一份权威副本——多进程下的一致性因此好守得多。

这套形状的代价也要算清：进程数 ≈ 1 + 1 + 卡数，每个 worker 进程各有一份 Python 运行时与一份 CUDA context（后者是数百 MiB 显存的量级开销，具体取决于驱动与 CUDA 版本），所以「卡多、模型小」的部署里进程本身的开销占比会升高；另外启动时间被拆成「加载权重 + 每 worker profile_run + 抓 CUDA graph」三段，段数随 worker 数增长。判断是否值得的标准很简单：**如果服务要并发、要在线流式，多进程的收益（GPU 不空转、崩溃隔离、调度与 IO 解耦）远大于那点固定开销；如果是一次性离线跑一批，关掉它（inproc）更省事。**

## 哪些配置是启动期就定死的

整个启动过程里，KV cache 的容量不是配出来的，是**量出来的**。`EngineCore._initialize_kv_caches()`（`vllm/v1/engine/core.py`）的顺序是：

1. 向 worker 要每层 KV 配置（`get_kv_cache_layer_configs()`），决定 KV cache 的分组与形状；
2. `determine_available_memory()`：每个 worker 跑一次 `profile_run()`（假输入前向）测峰值显存，算出「给 KV 留多少字节」；
3. `plan_kv_cache(...)` 把字节换算成块数 `num_gpu_blocks`，写回 `cache_config.num_gpu_blocks`；
4. 把每个 worker 的 KV 配置广播下去，按块数分配 KV 池；
5. `compile_or_warm_up_model()`：编译、抓 CUDA graph——它依赖块数与 `max_num_batched_tokens`，因为这两者是 batch 维度的上界。

所以下面这些值启动后就改不了，只能重启：`block_size`、`num_gpu_blocks`（以及间接的 `gpu_memory_utilization`、`kv_cache_memory_bytes`）、`max_num_seqs`、`max_num_batched_tokens`、`enable_chunked_prefill`、`enable_prefix_caching`。它们不只是「配置」：块大小会进内核的编译期常量，预算会进静态缓冲的形状。

2026-12-23 的 main 上几个默认值（`vllm/config/scheduler.py`、`vllm/config/cache.py`）：

| 配置 | 默认值 | 影响 |
| --- | --- | --- |
| `block_size` | 64 token | 块表长度、块内碎片、内核 tile |
| `max_num_batched_tokens` | 2048 | 一步 token 预算的上界 |
| `max_num_seqs` | 128 | 批内请求数上限（也是 runner 槽位数） |
| `enable_chunked_prefill` | True | 长提示词可以分块 |
| `enable_prefix_caching` | True | 自动前缀缓存 |

表里的 `max_num_batched_tokens = 2048` 与 `max_num_seqs = 128` 只是 `vllm/config/scheduler.py` 里的**兜底值**（`DEFAULT_MAX_NUM_BATCHED_TOKENS` / `DEFAULT_MAX_NUM_SEQS`，主要给测试用）。真正生效的默认值由 `EngineArgs.get_batch_defaults()`（`vllm/engine/arg_utils.py`）按显存与卡型分档给出：≥160 GiB → 16384 / 1024；≥70 GiB 且非 A100 → 离线 16384、在线 8192，序列 1024；其余 → 离线 8192、在线 2048，序列 256。完整分档表与原因见 [性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/) 与 [部署清单与调参速查]({{base}}/project/llm-inference/deploy-checklist/)。

## 自己算一遍：从显存到块数

启动时那次「字节数 → 块数」的换算并不神秘，就是一个除法。下面用 80 GiB 卡、8B 模型（32 层、8 个 KV 头、头维 128、fp16 KV）复算：

```python
GIB = 1024 ** 3
# 假设：80GiB 卡；8B 模型 fp16 权重约 14.9GiB；profile_run 实测非 KV 峰值 18GiB；
# gpu_memory_utilization 默认 None，非可扩展 KV cache 时按 0.92（vllm/config/cache.py）
total, util, used = 80 * GIB, 0.92, 18 * GIB
kv_bytes = total * util - used
layers, kv_heads, head_dim, block_size, elem = 32, 8, 128, 64, 2
bytes_per_block = 2 * layers * kv_heads * head_dim * block_size * elem
num_blocks = int(kv_bytes // bytes_per_block)
print(f"给 KV 的显存: {kv_bytes / GIB:.1f} GiB")
print(f"每块 {bytes_per_block / 1024:.0f} KiB（block_size={block_size}）")
print(f"num_gpu_blocks = {num_blocks}")
print(f"块能装下的 token 数: {num_blocks * block_size}")
print(f"折合 4096 token 的并发: {num_blocks * block_size / 4096:.0f}")
```

```output
给 KV 的显存: 55.6 GiB
每块 8192 KiB（block_size=64）
num_gpu_blocks = 7116
块能装下的 token 数: 455424
折合 4096 token 的并发: 111
```

注意每一步都依赖前一步：块大小决定了每块多少字节，每块字节数决定块数，块数又决定能开多少并发、CUDA graph 要按多大的 batch 抓。

## 迭代改进点：V1 相对 V0 改了什么

- **进程**：V0 的 `LLMEngine` 在一个进程里 `add_request` + `step`，前端和调度抢同一个 GIL；V1 拆出 engine core 进程，并把 ZMQ 收发放进独立线程，让总线 IO 与前向重叠。
- **接口**：V1 的 `step()` 返回 `dict[client_index, EngineCoreOutputs]`，一次处理一批输出；`SchedulerOutput` 是纯元数据，`EngineCoreOutputs` 是纯结果。V0 的调度器直接和 model runner 共享内存对象，导致「异步调度」和「多进程确定性」都很难做。
- **KV 管理**：V0 的 `BlockSpaceManager` 是「每序列一张逻辑→物理块表 + 显式 swap 到 CPU」；V1 换成全局 `BlockPool` + 哈希表 + 空闲块队列的惰性淘汰，前缀缓存成为默认打开的一等公民。
- **抢占**：V1 调度器只做重算，不再有 swap in/out。这一改搭的是前缀缓存的便车：被抢占请求释放的满块仍留在空闲队列里带着哈希，重算往往还能命中。

## 常见误区

1. **「AsyncLLM 是 GPU 上的那个东西」**——它在 API 进程里，不碰调度循环，也不直接执行前向。
2. **「改个 max_num_seqs 不用重启」**——KV 块数、CUDA graph 和静态缓冲都在启动期定死；调参是「改配置 → 重启 → 量」的循环，不是热更新。
3. **「Worker 需要知道请求文本」**——不需要，也拿不到。只传 id 的边界正是 V1 能把调度与执行拆成两个进程的前提。
4. **「num_scheduled_tokens 是实际算完的量」**——它是本步的计划量；投机解码里被拒绝的草稿会在 `update_from_output` 里回退。

下一步：这些部件里最核心的一本账是显存里的块——[PagedAttention]({{base}}/project/llm-inference/paged-attention/) 解释为什么要按块分配，以及块表怎样变成内核里的寻址。
