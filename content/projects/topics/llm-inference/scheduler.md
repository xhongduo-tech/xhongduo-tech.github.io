---
title: 调度器：连续批处理、分块预填充与抢占
summary: vLLM V1 的调度器每一步重新组批：先让 running 队列吃掉预算（每个请求算到它的 num_computed_tokens 追上已到的 token 数），再把余量给 waiting 的长提示词按块切走；块不够就抢占用 running 末尾的请求，丢掉进度、下步重算。
points:
  - 迭代级调度：每一步重新组批
  - 分块预填充：把长提示词切开，混进解码批
  - 预算怎么算：token 预算与显存预算
  - 抢占：重算还是换出
  - 调度策略对 TTFT 与 TPOT 的取舍
src: "源码 [vllm/v1/core/sched/scheduler.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py) · [vllm/config/scheduler.py](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py) · [Orca (OSDI'22)](https://www.usenix.org/conference/osdi22/presentation/yu) · [Sarathi-Serve](https://arxiv.org/abs/2403.02310)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/metrics, llm-inference/paged-attention, llm-inference/prefix-caching, llm-inference/roofline, llm-inference/vllm-perf, llm-inference/vllm-arch, llm-inference/pd-why, inference-deployment/nvidia-tuning]
tags: [调度器, 连续批处理, 分块预填充, 抢占, TTFT, TPOT]
---

## 调度器要回答的只有一个问题

给定「现在有一批请求在跑、一批在等、显存里还有 N 个空块」，**这一步让谁算几个 token**？

朴素答案是静态批处理：凑满一批就一起跑到全部结束。它的毛病所有人都知道——批里最短的那个请求结束后，它占的槽位空着；批里最长的那个请求拖着，整批不能换人。GPU 的时间长了，吞吐上不去。

Orca（OSDI'22）给出的答案是「迭代级调度」（iteration-level scheduling）：批的成员在**每一步**都可以变，一步算完就重新组批、重新塞人。vLLM V1 的 `Scheduler.schedule()` 就是这个思想的工程版，只是把「槽位」换成了「token 预算」和「物理块」。

一个值得先记住的抽象：调度器里**没有预填充阶段和解码阶段两个相位**。`scheduler.py` 开头的注释写道，每个请求只有 `num_computed_tokens` 与 `num_tokens_with_spec`（提示词 + 已生成 + 草稿）两个数，调度器每一步做的只是「让前者追上后者」。于是分块预填充、前缀缓存、投机解码都变成同一个循环里的不同情况。

## 一步的预算：两个数同时递减

`schedule()` 开局定义：

- `token_budget = max_num_scheduled_tokens`（未单独设置时等于 `max_num_batched_tokens`；配置层的兜底值是 2048，实际默认值按显存与卡型分档，见 [性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/)）；
- `input_budget = max_num_batched_tokens`；
- 请求数上限 `max_num_active_reqs`（默认等于 `max_num_seqs`，兜底值 128，实际同样按卡分档为 1024 或 256）。
- 开了投机解码时还要扣掉草稿槽位 `draft_slots`。

{{fig:scheduler-iteration-budget|一步的 2048 token 预算怎么花：最左边是解码请求各 1 token，中间和右边是新请求的预填充 chunk。预填充永远只拿「扣掉解码之后剩下」的部分。}}

两个预算的定义略有差别（一个给调度、一个给模型输入），实际效果是每排一个请求就同时递减：`token_budget -= num_new_tokens`，`input_budget -= num_new_tokens + draft_slots`。循环条件是 `token_budget > 0`，一旦某请求的 `num_new_tokens` 算出来是 0 或预算不够，就 `break` 或 `continue`。

## 第一步：先排 running

对每个 running 请求，本步要算的量是：

$$n_{\text{new}} = \text{num\_tokens\_with\_spec} + \text{num\_output\_placeholders} - \text{num\_computed\_tokens}$$

然后依次被四个上限截断：

1. `long_prefill_token_threshold`（默认 0 = 不限制；只在有别的请求时生效：`_effective_long_prefill_threshold()` 在可调度请求数 ≤ 1 时返回 0，因为「只有一个请求时没人可饿」）；
2. `token_budget` 与 `input_budget - draft_slots`；
3. `max_model_len - num_computed_tokens - num_sampled_tokens_per_step`（不能越过模型最长上下文）；
4. `_clip_prefill_chunk_end()`：不把分块边界落在预填充末尾的 `num_prefill_lookahead` 之内，也不落在对齐边界之外（`prefill_chunk_alignment`）；注释解释了原因——多模块 MTP 草稿器会把边界后一个 token 当草稿输入，切得太近会让它退化成采样草稿、污染尾部 KV。

接着 `allocate_slots(request, num_new_tokens, num_lookahead_tokens=...)` 要块。要不到块，就进入抢占（下一节）。排上了，就写进 `num_scheduled_tokens`、扣预算、`req_index += 1`。

## 分块预填充：长提示词只拿它该拿的那一份

对 waiting 里的请求，`num_new_tokens = request.num_tokens - num_computed_tokens`（还没算的 token 数），再被 `request_token_budget = min(token_budget, input_budget - draft_slots)` 截断：**一个长提示词最多用掉当前的剩余预算，剩下的 chunk 留给下一步**。若分块预填充关闭（`enable_chunked_prefill=False`），代码里 `break`——长提示词这一步排不上，等下一轮。

为什么值得切开？Sarathi-Serve（arXiv 2403.02310）把这件事讲得最清楚：它把预填充切成「接近等大的 chunk」，并构造 stall-free 的调度——**把新请求塞进批里时不暂停正在解码的请求**。论文摘要给出的数字是：Mistral-7B 单张 A100 上服务容量相对 vLLM 提升 2.6 倍，Yi-34B 两张 A100 上最高 3.7 倍，配合流水线并行在 Falcon-180B 上最高 5.6 倍（口径是「尾延迟约束下的容量」，不是单点延迟）。

{{fig:scheduler-chunked-prefill|上面是不分块：长提示词独占一步，解码请求连续两步拿不到 token，ITL 被拉长；下面是分块：每步先给解码留 24 token，剩下的都归预填充 chunk，代价是长提示词自己的 TTFT 多一步。}}

代价要写清楚：

- **算术强度下降**：chunk 越小，单次前向的计算量越小，权重读取的相对开销越大（见 [Roofline]({{base}}/project/llm-inference/roofline/)）。
- **前向次数变多**：激活、注意力元数据、内核启动开销都随步数重复。
- **需要内核支持混批**：一个 batch 里同时有解码 token（每请求 1 个）和预填充 token（每请求几百个），`vllm/v1/attention/ops/chunked_prefill_paged_decode.py` 这类内核就是为这个准备的；没有它，解码和预填充只能分开跑。
- **TTFT 换 ITL**：长提示词从「一步算完」变成「几步算完」，它的首字延迟变长；换来的是已经在解码的请求的每 token 延迟不被拖长。这是一个明确的取舍，不是免费午餐。

## 第二步：因为抢占过，waiting 这一步不排

`schedule()` 里有这么一行：`stopped_on_kv = bool(preempted_reqs)`，随后 `if not preempted_reqs and ...` 才进入 waiting 的调度循环。也就是说，**这一步一旦发生了抢占，本步不再接纳新请求**。理由很直接：块已经不够了，再塞新请求只会把刚才的抢占再演一遍。

## 抢占：V1 只重算

running 里某个请求 `allocate_slots()` 返回 `None` 时，调度器从自己的队列里挑牺牲者：`policy == PRIORITY` 时取 `key=(priority, arrival_time)` 最大者，否则取 `running[-1]`（FCFS 下的后来者）。然后调用 `_preempt_request()`：

{{fig:scheduler-preempt-recompute|抢占的四步：挑牺牲者（running 末尾）、释放块、把 num_computed_tokens 归零、放回 waiting 队头；被抢占的请求下一步重新预填充，如果释放的满块还在空闲队列里没被淘汰，重算还能命中前缀缓存。}}

`_preempt_request()` 做的三件事（`vllm/v1/core/sched/scheduler.py`）：

1. `_free_request_blocks(request)`：把块还给块池；块池按「尾块先淘汰」的顺序释放，尽量保住前缀。
2. `request.num_computed_tokens = 0`，丢掉草稿 token，清掉输出占位符，`num_preemptions += 1`。
3. `self.waiting.prepend_request(request)`：放回 waiting 的**队头**，下轮优先重新入场。

**只有重算，没有换出到 CPU。** V1 的调度器里没有 swap 代码（`swap_space` 一类的参数和逻辑属于 V0，已不在 main 中）；想让 KV 离开显存只有可选卸载路径（`vllm/v1/kv_offload`、`vllm/v1/simple_kv_offload`），那是给前缀复用服务的，不是抢占的默认动作。

重算 vs 换出的账上一页算过：8192 token 的请求，换出一次约几十毫秒、重算几百毫秒；V1 仍然选重算，因为它不占主机内存、不占 PCIe 带宽、且重算大概率能命中前缀缓存。**代价落在被抢占请求的 ITL 上**：一次抢占会在它的时间线上制造一个「整段重算」的空窗，尾延迟就是这么来的（见[指标与 SLA]({{base}}/project/llm-inference/metrics/)）。

## 显存预算：按块分配，而不是按最长序列预留

一个容易误解的点：调度器**不会**在接纳请求时给它预留整个序列的块。`allocate_slots()` 每次只给「本步要算的 token」（外加投机解码的 lookahead 槽位）分配块——这也是分块预填充能省显存的原因：一个 32K 的提示词不是一次占满 512 块，而是随着 chunk 推进一块块拿。

那怎么防止「接纳了一堆长请求，跑到一半发现装不下」？两个机制：

- **准入闸门**：`allocate_slots(..., full_sequence_must_fit=scheduler_reserve_full_isl or load_kv_async)`——打开 `scheduler_reserve_full_isl` 时，要求「整条序列 + 第一个解码步」的块都装得下才接纳；异步 KV 加载的请求必须过这一关，因为它不能被抢占。
- **水线**：`watermark`（默认 0）在接纳 waiting/preempted 请求时要求额外留出 `watermark × num_blocks` 个空块，防止刚进来就被抢占。

还有个相关参数 `max_num_queued_reqs`（默认 `None`）：API 进程侧的排队上限，超了直接拒绝而不是无限排队——文档里说这个「预测」在分块预填充下会高估积压（因为 prefill 进度不回传），方向上是「宁可早点拒」，这是安全的。

## 自己算一遍：分块到底改了哪两个延迟

模型：预算 2048，8 个已经在解码的请求（每步各 1 token），一条 5000 token 的新请求；每步前向按 30 毫秒的量级估。

```python
BUDGET, N_DEC, PROMPT, STEP_MS = 2048, 8, 5000, 30

# A. 不分块：预填充独占一步（一步把 5000 token 算完），这期间解码请求拿不到 token
a_ttft, a_decode_advance = 1, 0

# B. 分块：每步先给 N_DEC 个解码请求各留 1 token，余下预算给提示词
left, b_ttft, b_chunks = PROMPT, 0, []
while left > 0:
    chunk = min(left, BUDGET - N_DEC)
    b_chunks.append(chunk)
    left -= chunk
    b_ttft += 1
b_decode_advance = b_ttft - 1          # 最后一个 chunk 之后才转入解码
print(f"不分块：TTFT = {a_ttft} 步，预填充期间每个解码请求推进 {a_decode_advance} token")
print(f"分块：chunks = {b_chunks}")
print(f"分块：TTFT = {b_ttft} 步，预填充期间每个解码请求推进 {b_decode_advance} token")
print(f"按 {STEP_MS} ms/步：不分块的 ITL 尖峰 ≈ {(a_ttft + 1) * STEP_MS} ms；"
      f"分块后解码每步都有 token，ITL ≈ {STEP_MS} ms")
print(f"分块后 TTFT 增加的步数 = {b_ttft - a_ttft} 步 ≈ {(b_ttft - a_ttft) * STEP_MS} ms")
```

```output
不分块：TTFT = 1 步，预填充期间每个解码请求推进 0 token
分块：chunks = [2040, 2040, 920]
分块：TTFT = 3 步，预填充期间每个解码请求推进 2 token
按 30 ms/步：不分块的 ITL 尖峰 ≈ 60 ms；分块后解码每步都有 token，ITL ≈ 30 ms
分块后 TTFT 增加的步数 = 2 步 ≈ 60 ms
```

输出的形状就是这类取舍的本质：**用长请求的一点 TTFT，换所有在解码请求的 ITL**。用 TTFT、TPOT、ITL 三个指标把这笔账记下来，才能判断这个换取不换得值。

## 调度策略：FCFS、priority、以及两类排队的差别

`vllm/config/scheduler.py` 里 `policy` 只有两个取值（默认 `fcfs`）：

| 策略 | 入队 | 谁先被抢占 | 适用 |
| --- | --- | --- | --- |
| `fcfs` | 追加到队尾 | `running[-1]` | 公平、无优先级要求的在线服务 |
| `priority` | 按 (priority, arrival_time) 堆 | `(priority, arrival_time)` 最大者 | 有 SLO 等级、需要保高优先级请求 |

除策略之外还有几处「排队的位次」值得知道：**`kv_holding_waiting` 队列里的请求（已持有 KV 块的，比如异步加载完成的）永远优先于普通 `waiting` 被处理**——源码注释解释了原因：持有块的请求若排在别人后面，前一个请求分配失败就可能提前 `break`，让后面已持有块的请求一直排不上。`cache_aware_admission_window`（FCFS 下才有意义）会在预约前按前缀缓存命中重排 waiting，把「能命中缓存、本来就便宜」的请求先放进来（源码里 `_reorder_waiting_by_cached_prefix`）。

## 迭代改进点：从「批」到「账」

- **静态批 → 迭代级调度**：Orca 把「批」从请求的集合变成每一步的 token 集合，是连续批处理的起点（吞吐不再被最长请求拖死）。
- **固定 batch size → token 预算**：V1 用 `token_budget`（2048）而不是「最多几个请求」来量预算，让「一条长提示词」和「128 条单 token 解码」可比——吞吐与延迟的取舍变成一个可调的数。
- **抢占从 swap 到重算**：V0 在显存不够时把块拷到 CPU，V1 删掉 swap，改用重算 + 前缀缓存；参数更少、状态更少，代价是尾延迟的尖峰形状变了。
- **分块预填充默认打开**（`enable_chunked_prefill=True`）：它以前是需要手动打开的选项，现在是默认路径，因为「长提示词不拖慢解码」对线上服务是基本要求（Sarathi-Serve 之后的共识）。
- **异步调度**：`async_scheduling` 与 `max_concurrent_batches` 让「调度第 N+1 步」与「算第 N 步」重叠，`num_output_placeholders` 就是为了让调度器在 token 还没回来时先按「它一定会回来」记账（`_needs_no_more_steps` 处理「已经不可能再多一步」的情况）。

## 常见误区

1. **「调度器会按 max_model_len 预留显存」**——V1 按块、按本步需要分配；预留只在 `scheduler_reserve_full_isl` 或异步 KV 加载时作为闸门出现。
2. **「分块预填充只是慢一点」**——它分成多次前向，算术强度下降、元数据重复，需要专门的内核支持混批。
3. **「抢占只是把请求往后放一位」**——`num_computed_tokens` 归零意味着整段重算（除非前缀缓存命中），代价是重算的 token 数。
4. **「max_num_seqs 是并发上限」**——它是模型 runner 的槽位数，也是 `max_num_active_reqs` 的默认值；真正的并发还受 KV 块数（显存）约束，通常先撞到的是后者。
5. **「token_budget 大一点总没错」**——预算大 → 单步时间长 → 每 token 延迟（TPOT）变长，也更容易在启动时 OOM；预算小 → 步数多 → 内核启动与权重读取开销占比上升。

下一步：调度器决定「算多少」，谁来定「每次组批的请求数该多大、不同 SLO 下预算怎么配」？[指标与 SLA]({{base}}/project/llm-inference/metrics/) 把 TTFT、TPOT、ITL 放在同一条时间线上；内核侧的实现见[Attention 后端]({{base}}/project/llm-inference/attention-backends/)。
