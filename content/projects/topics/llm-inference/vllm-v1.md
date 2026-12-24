---
title: V1 架构重构：引擎核心、KV 管理与调度
summary: V1 不是换内核，而是把「状态放哪里、接口在哪里」重划一遍：调度统一成 token 预算一个循环，KV 块表只追加不回调，抢占只重算不换出，输出处理搬到 API 进程，EngineCore 只通过 ZMQ 交 token。
points:
  - V1 相对 V0 改了什么，为什么重写
  - 引擎核心进程与前端进程怎样通信
  - 新的 KV cache 管理器与前缀缓存
  - 调度器的新接口与多进程下的确定性
  - 迁移时要注意的差异
src: "[EngineCore](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/core.py) · [KV cache 管理器](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py) · [块池](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/block_pool.py) · [前缀缓存设计](https://docs.vllm.ai/en/latest/design/prefix_caching.html) · [架构总览](https://docs.vllm.ai/en/latest/design/arch_overview.html) · [多进程文档](https://docs.vllm.ai/en/latest/design/multiprocessing.html)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/prefix-caching, llm-inference/sampling, llm-inference/scheduler, llm-inference/vllm-arch, llm-inference/vllm-ascend-arch, llm-inference/deepinfer-vs-vllm, llm-inference/vllm-codewalk]
tags: [V1, EngineCore, KV cache, 抢占, 迁移]
---

## 重写不是因为慢，是因为改不动

V0 能跑，但三个东西拧在一起，每加一个特性就要在三个地方打补丁：

1. **调度有两个阶段**。预填充与解码分开，分块预填充是另一条路径；再叠上前缀缓存、投机解码，分支就爆炸了。
2. **KV 状态要回改**。块表可变，重复块会被换成已有块（释放新的、指向旧的）；抢占时还有「换出到 CPU 再换回来」这条数据通路。每一步都得处理一整套边界。
3. **引擎与前端一体**。分词、调度、输出处理、去分词全在一个对象里，多进程优化无处下手。

V1 把这三件事逐个拆开。本文按「进程 → 引擎核心 → KV → 调度接口 → 确定性 → 迁移」的顺序看。差异的原始证据在仓库里都能查到：`docs/design/prefix_caching.md`（V0 换块 vs V1 只追加）、`docs/design/arch_overview.md`（新的进程拓扑与统一调度）、`vllm/config/cache.py`（块大小与抢占策略）。

## 进程拓扑：三个进程，一条 ZMQ

V1 把一条请求拆到三个进程里：**API 进程**做分词、模板渲染、去分词与流式；**EngineCore** 做调度与 KV 管理；**Worker** 跑前向与采样。官方文档（`docs/design/arch_overview.md`）把每个进程的职责与数量都写明了：

- API 进程默认 1 个，有 DP 时默认等于 DP（`--api-server-count` 可改），每个 API 进程都连**所有** EngineCore，多对多；
- EngineCore **每个 DP rank 1 个**；
- Worker **每张卡 1 个**，一个 EngineCore 管 `PP × PCP × TP` 个 worker；
- DP > 1 时再多一个 DP 协调器进程。

{{fig:vllm-v1-processes|三个进程的分工与多对多 ZMQ；进程数 = A + DP + N（DP>1 时再多一个协调器）。}}

一个容易被忽略的配置变化：`VLLM_ENABLE_V1_MULTIPROCESSING` 现在是 `True`（`vllm/envs.py` 第 184 行），而 `docs/design/multiprocessing.md` 记着它早年的状态是「默认关」。把 vLLM 当库用、且代码里先初始化了 CUDA，就会在进程启动时碰到 fork/spawn 的坑（文档建议加 `__main__` 守卫或关掉多进程）。原来的 `VLLM_USE_V1` 开关在这个 main 里已经不存在（全仓只在测试里出现这个名字）。

## 引擎核心：一个 step，四步

`EngineCore.step()`（`vllm/v1/engine/core.py` 第 700 行）把每步说得很清楚：

1. `scheduler.schedule(...)`：组批、算预算，返回一个 `SchedulerOutput`；
2. `model_executor.execute_model(scheduler_output, non_block=True)`：下发前向，**立刻拿到 future，不阻塞**；
3. `scheduler.get_grammar_bitmask(scheduler_output)`：语法掩码由调度器先算好；`_wait_for_output(future)` 等待期间还能处理新请求（`_handle_inputs_while_waiting`）；
4. `scheduler.update_from_output(...)`：写回新 token、判停、回收。

关键设计是「**核心只交 token**」：这一步的返回值只有新 token id、logprobs 和统计量；去分词、停止串匹配、拼成 OpenAI 格式全在 API 进程的 `OutputProcessor`（`vllm/v1/engine/async_llm.py` 第 199 行）。这让 EngineCore 循环里没有字符串处理，也让「同一套核心服务多种前端」变得可能。

### 批队列与异步调度

当 `max_concurrent_batches > 1`（PP 或异步调度时）就走 `step_with_batch_queue()`（第 762 行）：

- 队列没满就优先调一个新的批，宁可先不拿输出；
- 队列满了才等最老的那个批；
- 等待期间发现新请求，还能把它塞进空位（`_wait_for_new_request`）。

{{fig:vllm-v1-step-queue|批队列让 CPU 领先 GPU 一步：调步 N+1 时步 N 的 token 还没出来，只能用占位 token。}}

代价是 `async_scheduler.py` 要维护「已知 token / 占位 token」两套账，抢占、停止、投机验证的边界多了；好处是 host 往返不再卡住 GPU。

## 统一调度：调度器里已经没有 prefill / decode 阶段

这是 V1 最本质的一处简化，`vllm/v1/core/sched/scheduler.py` 第 801–810 行作者自己写了说明：调度器里没有「解码阶段」也没有「预填充阶段」，每条请求只有两个数——已经算过的 token 数 `num_computed_tokens`、和应该有的 token 数 `num_tokens_with_spec`（提示词 + 已输出 + 投机 draft）。每一步调度器只做一件事：**把 token 预算分给各请求，让前者追上后者**。作者还特意写了一句：「这足够覆盖分块预填充、前缀缓存、投机解码，以及未来的 jump decoding」。

具体到预算（第 825–833 行）：

- `token_budget = max_num_scheduled_tokens`，每步开始时重置，调度中递减；
- 输入侧还有 `input_budget = max_num_batched_tokens`，预填充要同时占两边；
- 暂停状态下把 `token_budget` 置 0；
- PP 下有微批上限（`pp_microbatch_cap`）再对预算打一刀。

于是「分块预填充」不再是单独流程，只是「这一步只分给这条请求 512 个 token，剩下的下步再算」；「前缀缓存命中」只是「`num_computed_tokens` 的起点提高」；「投机解码」只是「追上的目标多几个」。三项功能共用一个循环，这也是 V1 能把它们叠起来的根本原因。

## 新的 KV 管理器与前缀缓存

KV 侧的类分得很清楚：`KVCacheManager`（`vllm/v1/core/kv_cache_manager.py` 第 164 行）对外提供 `get_computed_blocks()`（第 412 行）、`allocate_slots()`（第 532 行）、`free()`（第 831 行）；`BlockPool`（`vllm/v1/core/block_pool.py` 第 109 行）管分配、回收与缓存索引；`SingleTypeKVCacheManager` 与 `KVCacheCoordinator` 处理多组 KV（滑窗组、全注意力组、Mamba 组）共用一个池的情况。

### 只追加的块表：用一点重复换回不改

V0 发现「新块与旧块哈希相同」时，会释放新块、把块表改成指向旧块。这意味着块表可以在请求生命周期内被回改：调度器改了、块表要同步、引用计数要重算。V1 选择不这么干：**块表只追加**。

{{fig:vllm-v1-append-table|同样的重复块：V0 改指向、省一块；V1 两份都留，直到请求结束才回收。}}

机制上的收益：块表对 worker 来说是单调增长的，不需要重新发送；回收变成一次性动作。代价写在 `docs/design/prefix_caching.md` 里：重复块要占着显存到请求结束。按内存账（GQA、8 KV 头、头维 128、fp16，32 层）一块 64 token 的 KV 是 8 MiB，一百个重复块就是 800 MiB。

### 块大小、哈希粒度与淘汰

- 块大小默认是这个 main 上的 64（`vllm/config/cache.py` 第 201 行），不同版本不同；
- 前缀缓存默认**开**（第 291 行），哈希算法默认 `sha256`（第 293 行）；
- 哈希粒度不必等于物理块大小：`prefix_match_unit`（即 `hash_block_size`，第 221–234 行的说明）可以细于块大小，例如 32 对 1024 的混合模型块，只要每个组的 `block_size` 能被它整除——这保证命中可以落在物理块内部的边界上；
- 回收时把块**逆序**放回空闲队列尾部：靠后的块哈希覆盖更多 token、最不可能被复用，所以先被淘汰（同一个文档里的顺序规则）；
- 淘汰用的是 free queue 的 LRU：从头取出来的缓存块在分配时就被「逐出」。

### 抢占：只剩重算这条路

V1 的抢占只有重算（`docs/design/arch_overview.md` 的 Preemption 一节）：释放块 → 进度归零 → 回等待队列，重新授予时重算，能靠前缀缓存或 KV 连接器恢复一部分。本文这个 main 里**搜不到 `swap_space` 参数**（V0 的 CPU 换出开关），`num_lookahead_slots` 同样已消失。

代价很具体：一个 8k 提示 + 2k 输出的请求被抢占，重算要把 10k token 再预填充一遍。量级上，预填充 8000 token/s 的卡上这是 1.3 秒——对尾延迟是个尖峰。想避免就得：降并发（留 KV 余量）、开前缀缓存、或上 KV 连接器把状态放到外部。

## 调度器的新接口与多进程下的确定性

### SchedulerOutput 是一份契约

`SchedulerOutput`（`vllm/v1/core/sched/output.py` 第 278 行）就是调度器与 worker 的接口：`scheduled_new_reqs`（新上车的请求）、`scheduled_cached_reqs`（已经上过车的，只发 diff）、`num_scheduled_tokens`、`scheduled_spec_decode_tokens`、`finished_req_ids`……注释把设计意图说得明白：请求的数据缓存在每个 worker 里，不必每步重发。

这层解耦带来一个好处：**调度器可替换**。`--scheduler-cls`、`async_scheduler.py`（与 GPU 执行重叠）、`prefix_lm_scheduler.py` 都在同一个接口后面。

### 多进程下的确定性

把输出处理搬到 API 进程，顺带把一个不确定源去掉了：核心进程只交「token + 元数据」，不再在每个步里混入解码与停止串匹配。要真正逐字可复现，还要同时满足四条：

1. **温度 0 或显式 seed**；显式 seed 会让整批退出 fused 采样核（见 [采样与 logits 处理]({{base}}/project/llm-inference/sampling/)）；
2. **n > 1 时子请求 seed = 父 seed + index**（`vllm/v1/engine/parallel_sampling.py`）；
3. **批不变模式**：`VLLM_BATCH_INVARIANT=1`，要求 SM ≥ 9.0（`vllm/envs.py` 第 666–668 行）；否则批里多一条请求就可能改 logits 的归约顺序；
4. **关掉异步调度**：开了之后调度器要用占位 token，抢占/结束会让迟到的输出被丢弃（文档提到这点），排查时先关掉再看。

对上层还有一个观察：异步调度与 PP 下，一个请求可能在「已经被抢占」之后又收到一批输出；代码的做法是「能交就交，交了就无效才丢」。如果客户端把每次推送当终态，就会看到回退。

## 哪些东西成了扩展点

拆完三件套，可替换的地方也明了了：

- **调度器**：`--scheduler-cls` 可换（`async_scheduler.py`、`prefix_lm_scheduler.py` 同接口）；
- **KV**：`KVCacheManager`、`BlockPool`、`SingleTypeKVCacheManager` 各管一层，外部存储走 KV 连接器（见本专题的 PD 分离与 KV 高级页）；
- **注意力**：`AttentionBackend` 一族（见 [Attention 后端全家桶]({{base}}/project/llm-inference/attention-backends/)）；
- **采样**：logits 处理器接可插拔（`vllm/v1/worker/gpu/sample/logits_processor/`）。

所以「V1 重写」的实质是把原来嵌在 LLMEngine 里的决策拆成四份接口。

## 这套拆分付出的代价

这些拆分都有对应的成本，别只记收益：

1. **多进程的往返**：每个请求要过 ZMQ 两次（进去、token 出来），输出处理在 API 进程。小 batch、长上下文时单步 GPU 时间很短，host 侧的往返可能比 GPU 还长——这就是异步调度与批队列存在的原因（用「领先一步」把往返藏在 GPU 时间里）。
2. **CPU 要吃资源**：官方文档专门提醒要按进程数给 CPU 核数做 sizing（`docs/design/arch_overview.md` 指向配置文档）。一台 8 卡机默认就有 8 个 worker + 1 个核心 + 1 个 API 进程，如果每个进程都要渲染模板、拷贝张量，CPU 先饱和是常有的事。
3. **块表只追加 + 抢占只重算**：显存换回了状态机的简单，代价是重复块占显存、长请求被抢占时重算秒级尖峰。

## 迁移时要注意的差异

{{fig:vllm-v1-v0-diff|六个维度对照：调度、块表、抢占、输出处理、进程拆分、扩展方式。}}

| 旧习惯 | 这个 main 上的事实 | 做法 |
| --- | --- | --- |
| 用 `VLLM_USE_V1` 切版本 | 开关已不存在，只剩 V1 | 直接跑 |
| 用 `swap_space` 换出 KV | 无该参数，抢占只重算 | 留 KV 余量 / 前缀缓存 / KV 连接器 |
| 块大小与后端内核页不匹配 | 默认 64（`cache.py` 第 201 行），内核只要求是它的倍数 | 与后端块约束对齐；前缀匹配粒度看 `prefix_match_unit` |
| 前缀缓存要手动开 | 默认开（`cache.py` 第 291 行） | 关用 `--no-enable-prefix-caching` |
| logprobs 等于采样分布 | 默认 `raw_logprobs` | 显式切 processed 模式 |
| 单进程引擎 | 默认多进程（`VLLM_ENABLE_V1_MULTIPROCESSING=True`） | 库内嵌时加 `__main__` 守卫 |
| 调大 `gpu_memory_utilization` 保底 | 默认 `None`（0.92，可扩展 KV 时 1.0） | 显式设值 |

## 把账算一遍

```python
import math

# 1) 进程数（arch_overview 的公式）
def procs(tp, dp, pp=1):
    n_gpu = dp * pp * tp
    return {"API": dp, "EngineCore": dp, "Worker": n_gpu, "Coordinator": 1 if dp > 1 else 0, "total": dp + dp + n_gpu + (1 if dp > 1 else 0)}
print("vllm serve -tp=4       →", procs(4, 1))
print("vllm serve -tp=2 -dp=4 →", procs(2, 4))

# 2) 抢占重算：8k 提示 + 2k 输出，被抢占后重新预填充
prompt, generated, prefill_rate = 8192, 2048, 8000
print(f"重算代价：{(prompt + generated) / prefill_rate:.2f} s（假设预填充 {prefill_rate} token/s）")

# 3) 重复块（append-only）的显存代价
kv_per_token = 2 * 32 * 8 * 128 * 2          # 32 层、8 KV 头、头维 128、fp16
block = 64
kv_per_block = kv_per_token * block
print(f"每 token KV {kv_per_token / 1024:.0f} KiB；一块 {block} token = {kv_per_block / 1024**2:.0f} MiB")
for dups in (50, 100, 200):
    print(f"  {dups:3d} 个重复块 → {dups * kv_per_block / 1024**2:.0f} MiB")

# 4) 块表本身（32k 上下文、256 并发）
ctx, reqs = 32768, 256
entries = math.ceil(ctx / block)
print(f"块表：每请求 {entries} 项，全批 {reqs * entries * 4 / 1024**2:.2f} MiB")
```

```output
vllm serve -tp=4       → {'API': 1, 'EngineCore': 1, 'Worker': 4, 'Coordinator': 0, 'total': 6}
vllm serve -tp=2 -dp=4 → {'API': 4, 'EngineCore': 4, 'Worker': 8, 'Coordinator': 1, 'total': 17}
重算代价：1.28 s（假设预填充 8000 token/s）
每 token KV 128 KiB；一块 64 token = 8 MiB
   50 个重复块 → 400 MiB
  100 个重复块 → 800 MiB
  200 个重复块 → 1600 MiB
块表：每请求 512 项，全批 0.50 MiB
```

## 常见误区

1. **把 V1 当成「开了个新开关」。** 这个 main 上只剩 V1，旧开关与旧参数（`swap_space`）都已移除。
2. **以为抢占是无害的。** 只剩重算，长上下文请求被抢占就是秒级的延迟尖峰。
3. **以为 append-only 只赚不赔。** 重复块会占着显存到请求结束；同一前缀反复进出时是热钱。
4. **以为多进程与单进程行为一致。** 多进程把输出处理搬到了 API 进程，异步调度还会用占位 token；要逐字复现得关掉它们并开批不变。
5. **以为前缀缓存默认关。** 这个 main 上默认开，哈希 `sha256`；压测前先想好是否真需要。

下一步：[量化]({{base}}/project/llm-inference/quantization/) 回到另一本账——卖方（硬件）的位宽，看权重、激活、KV 三种量化各自改什么。
