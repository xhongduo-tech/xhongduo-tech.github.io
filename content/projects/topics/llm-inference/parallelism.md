---
title: 分布式并行：TP、PP、DP、EP
summary: 四种并行切的是不同的东西：TP 切矩阵、每层两次 all-reduce；PP 切层、拿流水线气泡换显存；DP 复制整模型、只加吞吐；EP 切专家、用 all-to-all 换容量。加卡前先看你卡在哪本账上。
points:
  - 张量并行怎么切矩阵，通信在哪里
  - 流水线并行的气泡与微批
  - 数据并行与多副本，EP 在 MoE 里的角色
  - 自定义 all-reduce 与通信重叠
  - 什么时候该加卡，什么时候加副本
src: "[并行状态与通信组](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/parallel_state.py) · [并行配置](https://github.com/vllm-project/vllm/blob/main/vllm/config/parallel.py) · [并行线性层](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/linear.py) · [自定义 all-reduce](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/custom_all_reduce.py) · [DBO 设计文档](https://docs.vllm.ai/en/latest/design/dbo.html) · [架构总览](https://docs.vllm.ai/en/latest/design/arch_overview.html)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/moe-inference, llm-inference/parallel-comm, llm-inference/vllm-arch, ai-servers/failure-domain, inference-deployment/nvidia-multi]
tags: [张量并行, 流水线并行, 数据并行, 专家并行, all-reduce, DBO]
---

## 四种并行，切的是四样东西

模型装不进一张卡，或者一张卡跑不满，就要并行。但「并行」在 vLLM 里有四种完全不同的切法，代价也完全不同：

- **TP（张量并行）**：把每一层的矩阵切开，每张卡算一部分，**每层两次 all-reduce**。省显存，但把每层变成一次同步。
- **PP（流水线并行）**：按层分段，段间传中间激活。省显存，代价是**流水线气泡**与更长的首字延迟。
- **DP（数据并行）**：每张卡/每组卡一份完整模型，各自接请求。**不省显存，只加吞吐**。
- **EP（专家并行）**：MoE 的专家切到多张卡，每个 token 只去被路由到的专家，靠 **all-to-all** 交换。

这四种可以叠在一起（比如 DP=2 × TP=4），但每叠一层就多一分复杂度。下面按代码逐个拆。

## TP：切矩阵，通信在行并行的末尾

矩阵乘法 $Y = XW$ 有两种切法（`vllm/model_executor/layers/linear.py`）：

- **列并行**（`ColumnParallelLinear`、`QKVParallelLinear`、`MergedColumnParallelLinear`）：按输出维切 $W$，每卡得到 $Y$ 的一部分列。$X$ 不用通信，输出也就不用归约——但下游拿不到完整输出。
- **行并行**（`RowParallelLinear`）：按输入维切 $W$，每卡算出一个部分和，**必须在末尾 all-reduce**。代码就在 `RowParallelLinear.forward`：`if self.reduce_results and self.tp_size > 1: output = tensor_model_parallel_all_reduce(output_parallel)`（第 1887–1888 行）。

 Transformer 的一层恰好是「列切 → 局部运算（激活/注意力）→ 行切 → 归约」，所以每层两次 all-reduce：一次给注意力的输出投影，一次给 MLP 的下投影。

{{fig:parallelism-tp-two-gemms|注意力和 MLP 两块里的切法：列切不改输入，行切在末尾归约；每层正好两次 all-reduce。}}

### 头数怎么切：一个容易被忽略的复制坑

`QKVParallelLinear` 里（第 1149–1155 行）：

- query 头数直接除以 TP：`num_heads = divide(total_num_heads, tp_size)`，除不尽就报错。
- KV 头数不同：当 `tp_size >= total_num_kv_heads` 时，`num_kv_heads = 1`，并把 `num_kv_head_replicas = tp_size / total_num_kv_heads`。

这条的第二半很重要：GQA 模型只有 8 个 KV 头，你开 TP=16，每张卡依旧得拿 1 个 KV 头，于是**同一份 KV 在两个 TP rank 上各存一份**。显存并没有因为 TP 变大而继续下降——这正是「TP 不要超过 KV 头数」的原因。

### 词表与输出也要过通信

- `VocabParallelEmbedding` 把词表按 TP 切开，前向末尾做一次 all-reduce（`vocab_parallel_embedding.py` 第 583–585 行），把各卡负责的那部分词向量加起来。
- 输出侧 `LogitsProcessor` 在 `use_all_gather` 为真时用 `tensor_model_parallel_all_gather` 把分词投影后的 logits 收集齐全（`logits_processor.py` 第 131–137 行）。否则只有最后一级/最后一个 rank 有完整 logits，采样就得交给它。

### 通信量算一笔

hidden=4096、fp16 时，一份行并行输出是每 token $2 \times 4096 \times 2 = 16$ KB。一个 token 过 32 层就是 512 KB 的归约量。批 256 时一层的消息是 4 MB，32 层就是 128 MB——每一层都得等。放到 512 KB 的 L2 里当然放不下，这就是 TP 必须待在 NVLink 域里的原因。

代价总结：**TP 省显存、提算力，但每层两个同步点，消息越小越吃亏**（小批解码时 all-reduce 的延迟占比很高）。

### 除了每层两次 all-reduce，还有两处小通信

- **词表与 logits**：嵌入层 all-reduce（上面提过），输出侧 `LogitsProcessor` 按需 `all_gather` 收集 logits。
- **采样也能按请求分**：`enable_batch_sharded_sampling`（`vllm/config/parallel.py` 第 332 行）打开后，TP 组内的请求按 owner 排好，各 rank 只算自己那几条的 logits，再跑一次 all-to-all 把完整词表拼给对方（`vllm/v1/worker/gpu/sample/batch_shard.py`）。这份计划「完全由 replicated 的 `idx_mapping` 算出，不靠通信」，前提是每个 rank 上的请求槽位分配一致——所以在模型 runner 里「结束请求」的顺序必须各 rank 相同。这条是对上页「多进程确定性」的一个呼应：分布式下的可复现不仅是随机数，还包括槽位的重放。

### TP 的适用边界

TP 的收益来自「每卡算的少了、每卡存的少了」，代价是每层两次同步。所以它适合**单机 NVLink 域内的 2/4/8 卡**；超过这个范围（跨机），每层两个跨机 all-reduce 的延迟会把算力的收益吃回去。另外注意第 4 节提到的「TP > KV 头数后 KV 复制」：GQA 模型开到 TP=16 时，KV 不再继续下降。

## PP：按层切，用气泡换显存

切层发生在模型加载时：`get_pp_indices(num_hidden_layers, pp_rank, pp_size)`（`vllm/distributed/utils.py` 第 252 行）把层分给各级，也支持 `VLLM_PP_LAYER_PARTITION` 手工指定。默认分配有两个细节写在了 docstring 里：

1. 除不尽时**最后一级少拿**（它常常还挂着额外的 norm 层）；
2. 当 `pp_size > 2` 且余数不超过 `pp_size − 2` 时，余数**分给中间的级**，因为第一级与最后一级已经背着输入/输出 embedding，要减少最重的那个级。

实现上就是 `get_default_pp_partition`（第 243–249 行）：先均分，再从倒数第二级往前加余数。

### 气泡从哪来

流水线里，级 $s$ 要等前一级算完才能开工。用 $m$ 个微批、$p$ 级时，理想的空闲占比是

$$\text{bubble}=\frac{p-1}{m+p-1}$$

{{fig:parallelism-pp-bubble|左边是气泡率随在飞微批数的变化，右边是 GPipe 式 4 级 4 微批的占位图；灰色是空闲。}}

### vLLM 的填法：不切微批，而是多个连续批同时在飞

GPipe/1F1B 会把**一个批**切成 m 个微批来填流水线。vLLM V1 走的是另一条路：保留连续批处理，把多个不同的步同时在飞。关键在于 `max_concurrent_batches`：

- `vllm/config/vllm.py` 第 698–705 行：PP 的默认值是 `pp_size`（要 `pp_size` 个并发批才能填满流水线）；开了异步调度再加 `async_scheduling_depth − 1`（默认深度 2）。
- `vllm/v1/engine/core.py` 第 234–243 行据此建立 `batch_queue`（`maxlen = max_concurrent_batches`），调度与执行解耦。
- 最后一个 stage 算出 token 后要回传给前面的 stage，所以中间激活之外还有一路广播（`vllm/v1/worker/gpu/pp_utils.py` 的 sampled-token broadcast；中间激活走 `IntermediateTensors`）。

收益：**气泡只在启动与排空阶段出现**，不需要为一个批切微批。代价：同时在飞的批变多，意味着要多留一份 KV 预留与调度状态；另外首字延迟会变长——第一个 token 要等最前面那个微批走完全部级。

什么时候不该用 PP：延迟目标很敏感的首字场景；层数本来就少（模型很小，除以 `pp_size` 后每级只剩几层，层间不均）。

## DP：多副本，以及它带来的同步

DP 是最简单的一种：每个副本一份完整权重，各自排队、各自调度。在 V1 里它表现为 **每个 DP rank 一个 EngineCore 进程**，外加一个协调器（`vllm/v1/engine/coordinator.py` 的 `DPCoordinator`）。官方架构文档给的进程公式是：

$$\text{进程数} = \underbrace{A}_{\text{API}} + \underbrace{DP}_{\text{EngineCore}} + \underbrace{N}_{\text{GPU worker}} + [DP>1]\cdot 1$$

其中 $N = DP \times PP \times PCP \times TP$。所以 `-tp=4` 是 6 个进程，`-tp=2 -dp=4` 是 17 个。

### DP 什么时候必须同步

稠密模型里各副本互不干扰。但 MoE 开了 EP 就不一样：所有 rank 必须每步一起做专家 all-to-all。代码里的应对在 `vllm/v1/worker/gpu/dp_utils.py` 的 `sync_cudagraph_and_dp_padding`（第 49 行）：

- 各 rank 的 token 数补齐到**最大**那个（注释写得很直接：「Every rank needs the same token padding for EP」）；
- 没干活的 rank 也要跑一个 dummy batch，否则集合通信等不到它；
- 门槛由所有 rank 共同判定（某一步是否切微批也走这个机制）。

代价就是 padding 浪费：三个 rank 分别是 200 / 160 / 120 token 时，总有效 480，总占 600，**20% 算的是零**。所以 DP 也不是「加就完事」。

## EP：切专家，用 all-to-all 换容量

`--enable-expert-parallel`（`vllm/config/parallel.py` 第 330 行）打开后，专家权重按 EP 组切。EP 组的成员可以从 `parallel_state.py` 第 2452–2460 行的 `group_ranks` 构造读出来：它是 **DP × PCP × TP 的全体**，不跨 PP 级。所以「4 卡 DP=2×TP=2」的 EP 组就是 4 张卡，而 PP 是另一个维度上的切分。

{{fig:parallelism-dp-ep|4 张卡上的 DP、TP、EP 三种分组：TP 在机内每层归约，DP 各自排队，EP 跨全部卡做专家路由。}}

几个必须知道的点：

- **all-to-all 是 EP 的固定成本。** 每个 token 的隐藏向量要发给被路由到的专家所在卡，算完再收回来。后端可选 `deepep_low_latency`（解码优先）与 `deepep_high_throughput`（预填充优先），默认 `auto` 由配置推断（`parallel.py` 第 361、757 行）。
- **负载不均是 EP 的固疾。** 路由不均导致某些专家过载；EPLB 的做法是放冗余专家（`num_redundant_experts`）、按统计迁移（`rebalance`，窗口 `window_size=1000`、间隔 `step_interval=3000`，均在 `EPLBConfig`）。实现就在 `vllm/distributed/eplb/`。
- **EP 与 TP 可以叠。** TP 切注意力与共享层，EP 切专家；两个组共享物理卡。

## 自定义 all-reduce：只对小消息有效

TP 每层的 all-reduce 用 NCCL 很浪费：小消息、每层一次。`CustomAllreduce`（`vllm/distributed/device_communicators/custom_all_reduce.py`）用 NVLink 的 P2P 直写 + 自带的归约核，省掉 NCCL 的启动开销。但它的适用范围很窄，条件全在 `should_custom_ar()`（第 516–531 行）：

1. `world_size ≤ 8`，且 `world_size == 2` 或**全卡在 NVLink 上全连接**（`fully_connected`）；
2. dtype 是 fp32 / fp16 / bf16；
3. 消息字节数是 16 的倍数，且内存是「weak contiguous」；
4. 消息小于该平台的 `max_size`。

第 4 条最容易被忽略。`CUSTOM_ALL_REDUCE_MAX_SIZES`（`all_reduce_utils.py` 第 31–43 行）是按「计算能力 × world size」给的：

| 计算能力 | TP=2 | TP=4 | TP=8 |
| --- | --- | --- | --- |
| 9.0（Hopper） | 64 MiB | 32 MiB | 256 KiB |
| 10.0（Blackwell） | 2 MiB | 2 MiB | 1 MiB |

回头对一下上一节的账：hidden=4096、批 256 时一层消息是 4 MB，**在 Hopper 上 TP=8 的 256 KiB 门槛之上**——这条路径会退回 NCCL。这就是「小批解码用 custom all-reduce 才有效」的量化版本。没命中条件就回退到 NCCL，代码里 `custom_all_reduce()` 直接返回 `None`（第 566–570 行）。另外 CUDA Graph 捕获期间走的是预注册缓冲的路径（`registered=True`），否则每次要先拷贝进预注册缓冲，源码注释估计这部分「≤ 1% 的总延迟」。

## 通信重叠：DBO 的两个微批

TP 与 EP 的通信都在关键路径上。V1 的重叠手段是 **DBO（dual batch overlap）**：把一步的批切成两个微批，各开一个线程，在通信点交出控制权（`dbo_yield`），一个算另一个等通信。

{{fig:parallelism-dbo-overlap|两个微批的子线程在通信点 ping-pong：重叠区间就是省下来的时间。}}

- 开关：`--enable-dbo`（默认 `False`）；门槛 `--dbo-decode-token-threshold` 默认 32、`--dbo-prefill-token-threshold` 默认 512（`parallel.py` 第 439–452 行），批太小就不切。
- 两种调度：`dispatch-combine-overlap`（切点在 MoE 的 expert all-to-all），`all-reduce-overlap`（切点在每个 TP all-reduce）。未指定时，单 DP rank + TP、无 EP 是 `all-reduce-overlap`，其余是 `dispatch-combine-overlap`（`parallel.py` 第 1512–1523 行；`docs/design/dbo.md` 的说明一致）。
- 限制（文档明写）：不能与 LoRA、流水线并行、PCP、多模态、encoder-decoder、混合架构模型混用；CUDA Graph 必须 Full 或关闭。all-to-all 重叠目前只支持 DeepEP。

什么时候不该用：延迟极其敏感的小批量（门槛过不去，白拿复杂度）；以及用了 LoRA / PP / 多模态的部署。

## 什么时候加卡，什么时候加副本

{{fig:parallelism-decision|按症状选手段：每种手段都有固定代价，不做无效的加卡。}}

把这张表展开成一句话：**装不下 → TP（不跨机）/ PP / EP；单批太慢 → TP，但要先量通信占比；吞吐不够 → DP 副本；首字慢 → 调调度（分块预填充 / PD 分离），TP 修不了排队；MoE → EP + EPLB；解码受带宽限 → 加批 / KV 量化 / 投机解码。**

## 把数算一遍

下面把本页的四个数字都算出来：

```python
import math

hidden, layers, dtype_bytes = 4096, 32, 2
per_layer = 2 * hidden * dtype_bytes          # 每 token 每层 all-reduce 的字节数
print(f"每 token 每层 {per_layer} B = {per_layer / 1024:.0f} KB；{layers} 层 = {per_layer * layers / 1024:.0f} KB/token")

limits = {"SM90 TP2": 64, "SM90 TP4": 32, "SM90 TP8": 0.25, "SM100 TP8": 1.0}  # MiB，CUSTOM_ALL_REDUCE_MAX_SIZES
for batch in (8, 64, 256):
    msg_mb = per_layer * batch / 1024**2
    hit = [k for k, v in limits.items() if msg_mb < v]
    print(f"批 {batch:3d}: 一层消息 {msg_mb:.2f} MB；仍走自定义 all-reduce 的配置：{hit or '无'}")

def ring_time_ms(msg_bytes, n, bw_gbs):
    """环形 all-reduce 的传输时间：2(N-1)/N × 字节 / 带宽（带宽按单向标称值）。"""
    return 2 * (n - 1) / n * msg_bytes / (bw_gbs * 1e9) * 1000

for n in (2, 4, 8):
    t = ring_time_ms(per_layer * 256, n, 450.0) * layers
    print(f"TP={n}: 批 256 下 {layers} 层 all-reduce 传输下限 ~{t:.2f} ms/步（450 GB/s 单向假设）")

for p in (2, 4, 8):
    row = [f"m={m}: {(p - 1) / (m + p - 1):.0%}" for m in (1, 4, 8)]
    print(f"PP p={p} 气泡率 " + "  ".join(row))

counts = [200, 160, 120]
pad = max(counts)
waste = 1 - sum(counts) / (pad * len(counts))
print(f"DP padding 浪费：{counts} → 对齐到 {pad}，浪费 {waste:.0%}")
print("单张卡 KV 重复拷数（TP=16、KV 头=8）:", 16 // 8)
```

```output
每 token 每层 16384 B = 16 KB；32 层 = 512 KB/token
批   8: 一层消息 0.12 MB；仍走自定义 all-reduce 的配置：['SM90 TP2', 'SM90 TP4', 'SM90 TP8', 'SM100 TP8']
批  64: 一层消息 1.00 MB；仍走自定义 all-reduce 的配置：['SM90 TP2', 'SM90 TP4']
批 256: 一层消息 4.00 MB；仍走自定义 all-reduce 的配置：['SM90 TP2', 'SM90 TP4']
TP=2: 批 256 下 32 层 all-reduce 传输下限 ~0.30 ms/步（450 GB/s 单向假设）
TP=4: 批 256 下 32 层 all-reduce 传输下限 ~0.45 ms/步（450 GB/s 单向假设）
TP=8: 批 256 下 32 层 all-reduce 传输下限 ~0.52 ms/步（450 GB/s 单向假设）
PP p=2 气泡率 m=1: 50%  m=4: 20%  m=8: 11%
PP p=4 气泡率 m=1: 75%  m=4: 43%  m=8: 27%
PP p=8 气泡率 m=1: 88%  m=4: 64%  m=8: 47%
DP padding 浪费：[200, 160, 120] → 对齐到 200，浪费 20%
单张卡 KV 重复拷数（TP=16、KV 头=8）: 2
```

## 常见误区

1. **TP 越大越好。** 每层两次 all-reduce，且 TP 超过 KV 头数后每卡仍要存 KV（复制）；跨机后 all-reduce 变慢。
2. **把 DP 当省显存的手段。** 每个副本一份完整权重，DP 只加吞吐。
3. **以为 PP 会降低首字延迟。** 第一个 token 要走完所有级，PP 把首字延迟拉长了。
4. **以为 custom all-reduce 总是比 NCCL 快。** 它只看小消息；超过平台阈值（Hopper TP=8 只有 256 KiB）就退回 NCCL。
5. **开 EP 不分负载。** 专家路由不均时，冗余专家与迁移（EPLB）才是解；没有 EPLB 的 EP 可能比不开更慢。
6. **DBO 开了就变快。** 门槛不到不切微批；与 LoRA、PP、多模态不兼容。

下一步：[V1 架构重构]({{base}}/project/llm-inference/vllm-v1/) 把这些并行放到新的进程拓扑与调度接口上看。
