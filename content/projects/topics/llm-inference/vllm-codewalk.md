---
title: 源码走读：一次 generate 的调用链
summary: 一条 POST /v1/chat/completions 在默认配置下横跨三个进程：API 进程做分词与渲染，EngineCore 进程做调度，Worker 进程做前向与采样。主线只有一条——EngineCore.step() 的六步；断点打在这条线的六个位置上，就足够看清一次 generate。
points:
  - 从 OpenAI 兼容接口进来到引擎核心
  - 调度、组批、前向、采样、回收的函数级路径
  - 关键数据结构：请求、块表、批信息
  - 断点打在哪里最省事
src: "[引擎核心](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/core.py) · [调度器](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py) · [GPUModelRunner](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/model_runner.py) · [请求对象](https://github.com/vllm-project/vllm/blob/main/vllm/v1/request.py) · [采样器](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/sample/sampler.py)"
verified: 2026-12-23
updated: 2026-12-23
math: false
ran: Python 3.14
see_also: [llm-inference/paged-attention, llm-inference/sampling, llm-inference/scheduler, llm-inference/vllm-arch, llm-inference/vllm-v1, llm-inference/lora-multimodal]
tags: [源码走读, 调用链, EngineCore, Scheduler, ModelRunner, 断点]
---

## 走读的方式：一条主线，三个进程

与其从上往下读 100 个文件，不如跟着一条请求走一遍。我们选一个最常见的场景：起服务、流式调一次 chat completion。假设默认配置（V1 引擎、EngineCore 在独立进程、chunked prefill 与前缀缓存按模型支持默认开），要看的就是下面这条链。

{{fig:vllm-codewalk-callchain|三个进程里各有一条主线。左边 API 进程负责把文字变成 token id 再把结果流回去；中间 EngineCore 每一步组一次批；右边 Worker 跑一次前向并采样。}}

**记住这张表之外的两件事**：第一，默认情况下 `EngineCore` 是**独立进程**，API 与它之间走 ZMQ（`vllm/v1/engine/core_client.py:708` 起，输入 `ROUTER`、输出 `PULL`），所以你在 API 进程里打的断点永远等不到调度器的那行；第二，**采样真的发生时**在 worker 里，EngineCore 收到的只是 token id 与统计信息。

## 第一段：API 进程，从路由到发请求

1. **路由到 handler**。`vllm/entrypoints/openai/chat_completion/serving.py:238` 的 `OpenAIServingChat.create_chat_completion()` 做校验、选模型（含 `lora` 名字）、把 messages 交给渲染管线。
2. **渲染与分词**。Renderer 把 chat 模板、工具定义、多模态项合成一个请求：文本变 token id，图片变 `mm_features`（带占位区间），并把 `SamplingParams` 过一遍校验（结构化输出后端就在这一步被选定，见 `vllm/sampling_params.py:1398`）。注意：**这些都在 API 进程完成**，引擎里从头到尾只认 id。
3. **`AsyncLLM.generate()`**（`vllm/v1/engine/async_llm.py:776`）是入口：调 `add_request()`（同文件 445 行）→ 再循环从队列里取 `RequestOutput` yield 出去。它同时把请求挂到自身的请求表上，并把输出收集器（`RequestOutputCollector`）返回给调用方。
4. **`InputProcessor.process_inputs()`**（`vllm/v1/engine/input_processor.py:401`）把渲染好的输入、采样参数、LoRA 请求、优先级封装成 **`EngineCoreRequest`**（`vllm/v1/engine/__init__.py` 里那个 `msgspec.Struct`，`array_like=True`，序列化开销小）。
5. **跨进程**。`EngineCoreClient.add_request()`（`core_client.py:202`）把 `EngineCoreRequest` 写进输入 socket；另一个后台协程 `AsyncLLM._run_output_handler()`（`async_llm.py:906`）持续从输出 socket 读 `EngineCoreOutputs`，交给 `OutputProcessor`（`vllm/v1/engine/output_processor.py:766` 的 `process_outputs`）去分词、判停，最后塞回第 3 步的队列。

所以 API 进程是一个「两头忙、中间闲」的角色：一头是分词/模板，一头是去分词与流式，中间的时间全部在等引擎。

## 第二段：EngineCore 的主循环

EngineCore 进程的主循环只有两行（`vllm/v1/engine/core.py:1890` 的 `EngineCoreProc.run_busy_loop`）：

- `_process_input_queue()`（1916）：非阻塞地把 socket 里收到的请求都处理掉——如果是新增请求，就落到 `_handle_client_request()`（2081）→ `preprocess_add_request()`（1291）→ `Scheduler.add_request()`（`scheduler.py:3513`）。
- `_process_engine_step()`（1975）：调 `step_fn()`，也就是 `EngineCore.step()`（700），把输出写进输出队列。

`preprocess_add_request()` 里有一句值得单独读的注释：它**可以（并且确实）在输入处理线程里与模型前向并行跑**。同一处还发起了结构化输出的语法编译 `grammar_init(req)`（`core.py:1353`）——这里体现了 V1 的一个基本取向：把 CPU 上的准备工作都推到「和 GPU 前向并行」的位置。

### step() 的六步

{{fig:vllm-codewalk-step|EngineCore.step 的六步与 CPU/GPU 的时间重叠。关键是第 ② 步拿到的只是 future，后面的语法位掩码计算发生在等 GPU 期间，第 ④ 步才真正等结果。}}

```text
    # vllm/v1/engine/core.py:700（结构等价于源码，删去了日志与异常包裹）
    if not self.scheduler.has_requests():
        return {}, False
    scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
    future = self.model_executor.execute_model(scheduler_output, non_block=True)
    grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
    model_output = self._wait_for_output(future)
    if model_output is None:
        model_output = self.model_executor.sample_tokens(grammar_output)
    self._process_aborts_queue()
    return self.scheduler.update_from_output(scheduler_output, model_output)
```

为什么是这个顺序？四点：

- `execute_model(..., non_block=True)` 只负责**下发**前向，拿回一个 future（单进程 executor 返回已完成的结果，多进程 executor 返回真正的 future，见 `vllm/v1/executor/uniproc_executor.py:105` 与 `multiproc_executor.py:429`）。于是 GPU 开始算的同时 CPU 继续往下走。
- `get_grammar_bitmask()`（`scheduler.py:2645`）只在有结构化输出请求时才干活，而且要在采样之前算完——因为采样发生在 `sample_tokens()` 里，而位掩码要交给 worker 去掩 logits。把这一步放在 future 之后、等待之前，就把 CPU 时间藏进了 GPU 的时间里。
- `_wait_for_output(future)`（741）在等的时候还能处理新请求（`_handle_inputs_while_waiting`）；如果 `execute_model` 已经把结果拿回来（单进程或已就绪），`model_output` 非空，就不必再调 `sample_tokens`。这就是单进程与多进程两种路径在同一个 `step()` 里的合流点。
- `_process_aborts_queue()` 在提交结果之前先把已经到达的中断处理掉，避免为一个已取消的请求算完又写回。

<details class="deep" markdown="1">
<summary>为什么 `_wait_for_output` 里还要「顺手处理新请求」？</summary>

单进程 executor 的 `execute_model` 是同步算完的，一个 `step()` 从头到尾占着 EngineCore；而多进程 executor 的下发是异步的，等结果的那段时间 CPU 是空的。源码在 `_wait_for_output`（`core.py:741`）里调了 `_handle_inputs_while_waiting`：等待期间从输入队列里继续收请求并预处理（`preprocess_add_request`，包括多模态缓存查找和语法编译的发起）。这样下一个 `step()` 的 `schedule()` 才能立刻把这些新请求排进去，不会白等一轮。

顺带一提，这条路径也解释了「为什么 `execute_model` 要拆成 `execute_model` + `sample_tokens` 两次 RPC」：下发与采样之间留了一个窗口，语法位掩码（CPU 算）和一整批新请求的预处理都能塞进来。
</details>

## 第三段：调度器怎么组这一批

{{fig:vllm-codewalk-scheduler|schedule() 只有两段循环：先给 RUNNING 的请求分预算与 KV 块，再在剩余预算里接纳 WAITING 的新请求；两者之间共享同一个 token 预算。}}

`Scheduler.schedule()`（`vllm/v1/core/sched/scheduler.py:799`）开头的注释把设计说得很直白：**没有「解码阶段」也没有「预填充阶段」**，每个请求只有 `num_computed_tokens` 与 `num_tokens_with_spec`（提示 + 输出 + 草稿），调度器每步只做一件事——给它们分配 token，让前者追上后者。这一个模型同时覆盖了分块预填充、前缀缓存、投机解码。

一次调用的关键步骤：

1. **定预算**：`token_budget = max_num_scheduled_tokens`（通常等于 `max_num_batched_tokens`），另有 `input_budget` 限制输入侧 token，避免多模态与草稿把预算吃穿。
2. **先 RUNNING**（开头那个 `while req_index < len(self.running)` 循环）：跳过已达上限、暂时不可调度（PP/async 节奏）、或预填充块被延后的请求；给其余的调 `allocate_slots`（KV cache manager）分配或复用块，结果记在 `req_to_new_blocks`。
3. **再 WAITING**：在剩余预算里从等待队列取新请求；要过几道闸门——LoRA 活跃适配器是否满了（`waiting_lora_blocked`，1169 行）、编码器输入预算、结构化输出语法是否就绪、KV 块够不够。
4. **不够就给运行中请求抢占**：`_preempt_request()`（2081）把某个请求的块释放、状态退回等待（重算）；`new_block_ids_to_zero` 让 worker 先把新分配的块清零，`kv_cache_block_copies` 承载写时复制的拷贝。
5. **增量下发**：只有新进批的请求才带 `NewRequestData` 全量，已经在跑的发 `CachedRequestData`，只带 diff。`SchedulerOutput`（`vllm/v1/core/sched/output.py:278`）的字段注释写着这样做是为了「把通信量减到最小」。
6. **收尾**：`_update_after_schedule()`（2129）把本步状态写回各个请求（`num_computed_tokens` 等），再返回 `SchedulerOutput`。

然后就是等前向结果回来，`update_from_output()`（2669）把每个请求的 `num_computed_tokens` 推进、把 `sampled_token_ids` 写进 `Request`、判停（长度、EOS、停止串）、释放完成的请求的块（`_free_request`，3643 行），最后把 `EngineCoreOutputs` 交回输出队列。

<details class="deep" markdown="1">
<summary>`update_from_output()` 为什么是链路里最「杂」的函数？</summary>

它把一次前向的结果落回状态，可能要同时做六类事：

1. 逐请求取本步的 `sampled_token_ids`，经 `_update_request_with_output()`（`scheduler.py:3344`）写进输出 id，并推进 `num_computed_tokens`；
2. 判停：长度上限、EOS、停止 token、外部中止，命中就 `finish_requests()`（3573）置结束原因；
3. 回收显存：`_free_request()`（3643）释放块、`_free_request_blocks()`（3700）把块还给池；
4. 回收多模态与编码器项：`_free_encoder_inputs()`（3416）、以及随 `free_encoder_mm_hashes` 下发的清单；
5. 处理 KV connector 的输出（`kv_connector_output`）与可能的调度状态更新；
6. 按 `client_index` 组装 `EngineCoreOutputs` 交回前端。

异步调度（`async_scheduling`）打开时它还要面对「结果可能晚一拍回来」的问题：`Request` 里有 `num_output_placeholders`、`num_stale_output_tokens`、`drop_stale_output` 这些字段，就是为了一致地处理「抢占后旧结果才到」这类情况。
</details>

## 第四段：Worker 里的一次前向与一次采样

调度结果到了 worker，入口是 `GPUModelRunner.execute_model()`（`vllm/v1/worker/gpu/model_runner.py:1963`）。它先做四件簿记工作：`finish_requests()`（1372）、`free_states()`（1388）、`add_requests()`（1401）与 `update_requests()`（1462）——注意，**请求的增删改是增量同步的**，只在 `scheduled_new_reqs` / `finished_req_ids` 里带过来的才动；随后 `block_tables.apply_staged_writes()` 把块表的变更写进 GPU 侧的索引结构。

接着是取批描述：`gather_batch_req_state()`（1498）汇总本步的请求状态，`dispatch_cg_and_sync_dp()` 决定这一批走 CUDA graph 还是 eager（同时和 DP 的其他 rank 对齐），然后：

- `prepare_inputs()`（1580）：构造 `InputBatch`（`vllm/v1/worker/gpu/input_batch.py:43`）——`input_ids`、`positions`、`seq_lens`、`query_start_loc`、`logits_indices`、`cu_num_logits` 等；
- `prepare_attn()`（1789）：交给注意力后端准备分页 KV 的索引（块表、slot mapping）；
- 模型前向（编译图或 graph replay）；
- `sample()`（1829）：算 logits →（有语法时）`apply_grammar_bitmask()` → 采样；
- `postprocess_sampled()`（1953）：整理成 `ModelRunnerOutput`（`vllm/v1/outputs.py:311`），带上 `sampled_token_ids`、`logprobs`、`cudagraph_stats`。

这里有一个设计细节值得指出：`execute_model()` 只跑到「算出 hidden states 与 logits 并准备好 pending 状态」为止，采样是在**另一次 RPC** `sample_tokens()`（2416）里做的。因为 `sample_tokens` 会把 `grammar_output` 带进来，所以「语法位掩码」这个 CPU 上算出来的东西能在两次 RPC 之间到达 worker；`execute_model_state` 把中间状态从前者交给后者。

采样器本身在 `vllm/v1/worker/gpu/sample/sampler.py:133` 的 `Sampler.__call__`：先统计 `num_nans`（刻意放在惩罚与温度之前），再 `sample()`（281）：`apply_sampling_params` 里处理温度、惩罚、logit bias、min-p，然后取 top-k/top-p，最后在可用时选融合采样器（FlashInfer / XPU），否则 `apply_top_k_top_p` + `gumbel_sample`。若请求要 logprobs，就在采样后按 `logprobs_mode` 从 processed logits 或 raw logits 里取值。

## 关键数据结构

{{fig:vllm-codewalk-datastructs|跨进程传递的六个结构：去程 EngineCoreRequest → Request → SchedulerOutput → InputBatch，回程 ModelRunnerOutput → EngineCoreOutputs。每个都只带下一跳真正需要的字段。}}

| 结构 | 位置 | 最该记住的字段 |
| --- | --- | --- |
| `EngineCoreRequest` | `vllm/v1/engine/__init__.py` | `request_id`、`prompt_token_ids`（前端给 int32 ndarray）、`sampling_params`、`lora_request`、`mm_features` |
| `Request` | `vllm/v1/request.py:63` | `status`、`num_computed_tokens`、输出 id、`block_hashes`、`structured_output_request` |
| `SchedulerOutput` | `vllm/v1/core/sched/output.py:278` | `num_scheduled_tokens`（req_id → token 数）、`scheduled_new_reqs`、`finished_req_ids`、`new_block_ids_to_zero` |
| `InputBatch` | `vllm/v1/worker/gpu/input_batch.py:43` | `idx_mapping`、`positions`、`seq_lens`、`query_start_loc`、`logits_indices` |
| `ModelRunnerOutput` | `vllm/v1/outputs.py:311` | `req_ids`、`sampled_token_ids`、`logprobs`、`cudagraph_stats` |
| `EngineCoreOutputs` | `vllm/v1/engine/__init__.py` | `outputs[]`（新 token、结束原因）、`scheduler_stats` |

两点容易看漏：

- **块表不在调度器里，也不在 `Request` 里**：引擎侧的 `KVCacheManager` 管「分配哪些块」，worker 侧有自己的一份 `block_tables`（`vllm/v1/worker/gpu/block_table.py`），调度器只把变更（新块、CoW 拷贝、要清零的块）下发。
- **`Request` 里的 `prompt_token_ids` 是 `TokenBuffer`**，注释说的是把前端传来的 int32 ndarray 拷一次，之后按 token 读。这是 V1 为了多进程做的内存布局选择。

## 一次 generate 要经过多少步

```python
BUDGET, BLOCK = 8192, 64          # max_num_batched_tokens（H100 API server 默认）、块大小（默认 64）


def journey(prompt, output, cached_blocks=0):
    """返回 (总前向步数, 预填充步数, 缓存的 token 数)。无抢占、无投机解码。"""
    cached = min(cached_blocks * BLOCK, prompt - 1)
    prefill = -(-(prompt - cached) // BUDGET)       # ceil
    total = prefill + max(output - 1, 0)            # 最后一块预填充已经在同一步产出首 token
    return total, prefill, cached


for prompt, output, cb in [(1024, 128, 0), (32768, 256, 0), (32768, 256, 256), (512, 1, 0), (20000, 64, 0)]:
    total, prefill, cached = journey(prompt, output, cb)
    print(f"prompt {prompt:5d} / output {output:3d} / 命中 {cached:5d} token："
          f"预填充 {prefill} 步 + 解码 {max(output - 1, 0):3d} 步 = {total} 步")
print("\n每一步都对应：1 个 SchedulerOutput、1 次 execute_model RPC、1 次 sample_tokens、1 次 update_from_output。")
```

```output
prompt  1024 / output 128 / 命中     0 token：预填充 1 步 + 解码 127 步 = 128 步
prompt 32768 / output 256 / 命中     0 token：预填充 4 步 + 解码 255 步 = 259 步
prompt 32768 / output 256 / 命中 16384 token：预填充 2 步 + 解码 255 步 = 257 步
prompt   512 / output   1 / 命中     0 token：预填充 1 步 + 解码   0 步 = 1 步
prompt 20000 / output  64 / 命中     0 token：预填充 3 步 + 解码  63 步 = 66 步

每一步都对应：1 个 SchedulerOutput、1 次 execute_model RPC、1 次 sample_tokens、1 次 update_from_output。
```

这个乘法关系值得记住：**一个 1024 输入、128 输出的请求就有 128 步**，每步调度器都要重新组一次批、发一次 `SchedulerOutput`。所以前缀缓存命中 16384 token 把 32K 的预填充从 4 步压到 2 步，看起来只省两步，但在「预填充阻塞解码」的场景里，省下的那两步的 TTFT 可能就是秒级。

## 断点打在哪里最省事

{{fig:vllm-codewalk-breakpoints|六个断点按「先看调度、再看批、最后看采样」排。它们分布在三条主线上，不需要同时打断。}}

打之前先做三件事：

1. **确认进程**：默认 EngineCore 在独立子进程。想在同一进程里 pdb，设 `VLLM_ENABLE_V1_MULTIPROCESSING=0`（`vllm/engine/arg_utils.py:2108` 附近有对这个环境变量的警告说明）。
2. **把栈变直**：`--enforce-eager` 关掉 CUDA graph，前向的 Python 栈完整可见（代价是性能变差，只在调试用）。
3. **只看一步**：在 `EngineCore.step()` 里打条件断点，比如 `len(scheduler_output.num_scheduled_tokens) == 3`，或只在 `request_id` 匹配时停下。

几个观察对象的取法：

- 想看「为什么这个请求没进批」：断 `Scheduler.schedule()`，看 `token_budget` 的消耗与 `waiting` 被跳过的分支（LoRA 满、语法未就绪、块不够）。
- 想看「每步到底发了什么」：断 `EngineCore.step()` 的返回处，打印 `scheduler_output.num_scheduled_tokens` 与 `total_num_scheduled_tokens`。
- 想看「图有没有命中」：看 `ModelRunnerOutput.cudagraph_stats`（每步都带）。
- 想看「尾延迟那个尖峰」：断 `Scheduler._preempt_request()`（`scheduler.py:2081`），它的出现基本等价于「显存不够，被迫重算」。
- 想让日志把每步细节打出来：开 `--enable-logging-iteration-details`（默认关），不必改源码。

## V1 的几处结构与它们的来历

这一页按 V1 讲。V0 与 V1 的差异在 [V1 架构重构]({{base}}/project/llm-inference/vllm-v1/) 里单独讲；这里只列几处从 V1 代码注释本身就能读出来的设计取向：

- **「没有阶段」的调度模型**：把预填充 / 解码 / 分块预填充 / 前缀缓存统一成「`num_computed_tokens` 追 token 总数」（`schedule()` 开头那段注释），所以源码里没有 `if phase == "prefill"` 这种分支——要看一个请求处在什么状态，看 `RequestStatus`（`vllm/v1/request.py:446`）与 `num_computed_tokens`。
- **增量同步代替全量下发**：新请求发 `NewRequestData`，老请求发 `CachedRequestData`，注释原话是「we only send the diff to minimize the communication cost」。
- **执行与采样拆成两次 RPC**：`execute_model` 与 `sample_tokens` 分开，语法位掩码才能在这两者之间到达 worker；再配上 `async_scheduling`（`SchedulerConfig.async_scheduling` 默认 `None`，即默认不开）还能把下一批的调度提前到当前前向未完成时进行。
- **块表的写是「暂存」的**：`block_tables.apply_staged_writes()` 在 `execute_model` 开头统一提交，调度器只下发变更（`new_block_ids_to_zero`、`kv_cache_block_copies`）。
- **数据结构为多进程服务**：`EngineCoreRequest` 用 `msgspec.Struct(array_like=True)`；`Request.prompt_token_ids` 用 `TokenBuffer` 存（注释说前端给的 int32 ndarray 只拷一次）；`ModelRunnerOutput` 只回传 `sampled_token_ids`，不回传整份 logits。

## 走读之后

到这里，一次 generate 的每一步都能对上一行源码：调度在 `Scheduler.schedule()`、KV 分配在 KV cache manager、批描述在 `InputBatch`、采样在 `Sampler.__call__`。想往深里看的两条线：分页 KV 的块表与注意力内核见 [PagedAttention]({{base}}/project/llm-inference/paged-attention/)，采样参数的完整语义见 [采样与 logits 处理]({{base}}/project/llm-inference/sampling/)；要靠日志和 profiler 定位性能问题，回到 [性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/)。
