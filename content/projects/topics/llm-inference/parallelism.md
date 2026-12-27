---
title: 分布式并行：TP、PP、DP、EP
summary: 从一次矩阵归约算到整层通信。用 31 和 32 个词元检验自定义归约的边界，再看增加 TP 后 KV 副本、流水线气泡和专家路由会怎样改变每张卡的负担。
points:
  - 张量并行怎么切矩阵，通信在哪里
  - 流水线并行的气泡与微批
  - 数据并行与多副本，EP 在 MoE 里的角色
  - 自定义 all-reduce 与通信重叠
  - 什么时候该加卡，什么时候加副本
src: "[并行状态与通信组](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/parallel_state.py) · [并行配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/parallel.py) · [并行线性层](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/linear.py) · [自定义 all-reduce](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/device_communicators/custom_all_reduce.py) · [DBO 设计文档](https://docs.vllm.ai/en/v0.35.0/design/dbo/) · [架构总览](https://docs.vllm.ai/en/v0.35.0/design/arch_overview/) · [集合分派](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/device_communicators/cuda_communicator.py) · [尺寸表](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/device_communicators/all_reduce_utils.py) · [采样分片](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/sample/batch_shard.py)"
verified: 2026-12-27
updated: 2026-12-27
math: true
ran: Python 3.12.16
see_also: [llm-inference/moe-inference, llm-inference/parallel-comm, llm-inference/vllm-arch, ai-servers/failure-domain, inference-deployment/nvidia-multi]
tags: [张量并行, 流水线并行, 数据并行, 专家并行, all-reduce, DBO]
---

## 四种并行，切的是四样东西

先在配置表上标明每个进程参加哪些通信组。以下用 vLLM v0.35.0 的常规稠密模型路径说明，再单独讨论 MoE。有些模型把归约融合到下一步，有些采用序列并行，不能直接套用下面的调用次数。

- **TP（张量并行）** 把同一层的矩阵切给多张卡。典型的注意力和前馈模块各有一次归约，省下单卡权重，代价是反复同步。
- **PP（流水线并行）**：按层分段，段间传中间激活。省显存，代价是**流水线气泡**与更长的首字延迟。
- **DP（数据并行）**：每张卡/每组卡一份完整模型，各自接请求。**不省显存，只加吞吐**。
- **EP（专家并行）**：MoE 的专家切到多张卡，每个 token 只去被路由到的专家，靠 **all-to-all** 交换。

这四种可以叠在一起（比如 DP=2 × TP=4），但每叠一层就多一分复杂度。下面按代码逐个拆。

## TP：切矩阵，通信在行并行的末尾

矩阵乘法 $Y = XW$ 有两种切法（`vllm/model_executor/layers/linear.py`）：

- **列并行**（`ColumnParallelLinear`、`QKVParallelLinear`、`MergedColumnParallelLinear`）：按输出维切 $W$，每卡得到 $Y$ 的一部分列。$X$ 不用通信，输出也就不用归约——但下游拿不到完整输出。
- **行并行**（`RowParallelLinear`）按输入维切分，单卡得到部分和。`forward` 在 `reduce_results` 开启且 TP 大于 1 时对它做 all-reduce。若归约推迟到下游，仍要查清哪个算子合并这些部分和。

这里假设 Transformer 的注意力和前馈模块各做一次「列切 → 局部运算（激活/注意力）→ 行切 → 归约」，所以每层两次 all-reduce：一次给注意力的输出投影，一次给 MLP 的下投影。

{{fig:parallelism-tp-two-gemms|注意力和 MLP 两块里的切法：列切不改输入，行切在末尾归约；每层正好两次 all-reduce。}}

### 头数怎么切：一个容易被忽略的复制坑

按 `QKVParallelLinear` 的常规分支，先检查两组整除条件。

- query 头数直接除以 TP：`num_heads = divide(total_num_heads, tp_size)`，除不尽就报错。
- KV 头数不少于 TP 时，KV 头数必须是 TP 的整数倍。反过来，TP 大于 KV 头数时，TP 必须是 KV 头数的整数倍，每组 rank 复制同一个 KV 头。

假设 32 个查询头、8 个 KV 头、头宽 128，K 和 V 均为 2 字节，32 层，保留 8192 个位置。TP 从 8 增至 16，查询头从每卡 4 个减到 2 个。KV 仍是每卡 1 个头，每卡 128 MiB，**全组从 1 GiB 增至 2 GiB**。这只计算张量本体，未计入分配粒度与元数据。权重仍可能继续分摊，不能据此断定总显存不再下降。把查询头改成 40，TP=16 时首先就过不了整除检查。

### 词表与输出也要过通信

- `VocabParallelEmbedding` 按词表切分，常规路径要将各卡查得的局部结果加起来。
- 输出侧的 `LogitsProcessor._gather_logits` 可选择 all-gather，让各卡都有完整 logits。若改用 `tensor_model_parallel_gather`，默认目标是 TP 组内 rank 0。最后一个 PP 级与 TP 组内的最后一个 rank 是不同概念。

### 通信量算一笔

以隐藏维 4096、fp16、32 层为例，先把每层两个有依赖的调用分开。令 $b$ 为本步一起经过该矩阵的词元数。每次归约的逻辑输入是 $S=b\times4096\times2$ 字节。第二次依赖第一次的结果，通常不能把两份字节合并成一次大消息来估计启动开销。

| 每步词元数 | 单次逻辑输入 | 两次合计 | 32 层合计 | TP8 环形算法每卡每层发送 |
| --- | --- | --- | --- | --- |
| 1 | 8 KiB | 16 KiB | 512 KiB | 28 KiB |
| 32 | 256 KiB | 512 KiB | 16 MiB | 896 KiB |
| 256 | 2 MiB | 4 MiB | 128 MiB | 7 MiB |

最后一列按 $2\times(2\times7/8)\times S$ 计算，接收方向另有同样大小。它只描述未融合的标准环，不适用于所有通信算法。估时方法见[集合通信]({{base}}/project/llm-inference/parallel-comm/)。

代价总结：**TP 省显存、提算力，但每层两个同步点，消息越小越吃亏**（小批解码时 all-reduce 的延迟占比很高）。

### 除了每层两次 all-reduce，还有两处小通信

- **词表与 logits**：嵌入层 all-reduce（上面提过），输出侧 `LogitsProcessor` 按需 `all_gather` 收集 logits。
- **采样按请求分片**。在启用 `enable_batch_sharded_sampling` 的相应路径上，先按负责采样的 rank 排列请求。没有草稿 logits 缓存时可按批内位置轮转分派。每张卡仍计算自己持有的词表分片，再通过 all-to-all 把同一请求的各片交到负责它的 rank。采样结果还要聚合并还原顺序。验证时保留每个请求的 ID，主动构造某个 rank 没有分到请求的批。

### TP 的适用边界

可先在同一高速互联域内试 TP=2、4、8。跨域是否值得，取决于每个调用的消息大小、实际通信延迟和省下的计算。对同一批输入，同时比较单卡权重、单卡 KV 和端到端时间。

## PP：按层切，用气泡换显存

加载模型时，`vllm/distributed/utils.py` 中的 `get_pp_indices` 为不同 PP 级分配层区间。可用 `VLLM_PP_LAYER_PARTITION` 手工指定，多级时分段数要等于 PP 级数，层数之和要匹配模型。默认分配有两个细节。

1. 除不尽时最后一级不分余数，因为它通常还有额外的归一化层。
2. 当 `pp_size > 2` 且余数不超过 `pp_size − 2` 时，余数**分给中间的级**，因为第一级与最后一级已经背着输入/输出 embedding，要减少最重的那个级。

以 34 层、4 级为例，均分后每级 8 层，余下两层从倒数第二级向前各加一层，分配为 8、9、9、8。层数平衡仍可能耗时失衡，尤其首尾级有词表投影或输入编码时。

### 气泡从哪来

流水线里，级 $s$ 要等前一级算完才能开工。设 $m$ 个独立的前向微批、$p$ 级，各级耗时相等，忽略传输与空转之外的开销。总共要 $m+p-1$ 个时隙，每级忙 $m$ 个时隙，空闲占比为

$$\text{bubble}=\frac{p-1}{m+p-1}$$

{{fig:parallelism-pp-bubble|左边是气泡率随在飞微批数的变化，右边是 GPipe 式 4 级 4 微批的占位图；灰色是空闲。}}

### vLLM 的填法：不切微批，而是多个连续批同时在飞

GPipe/1F1B 会把**一个批**切成 m 个微批来填流水线。vLLM V1 走的是另一条路：保留连续批处理，把多个不同的步同时在飞。关键在于 `max_concurrent_batches`：

- `vllm/config/vllm.py` 给出的并发批上限为 `pp_size`，开启异步调度后再加 `async_scheduling_depth − 1`，默认深度 2。
- `vllm/v1/engine/core.py` 据此建立 `batch_queue`，把调度和执行解耦。
- 最后一个 stage 算出 token 后要回传给前面的 stage，所以中间激活之外还有一路广播（`vllm/v1/worker/gpu/pp_utils.py` 的 sampled-token broadcast；中间激活走 `IntermediateTensors`）。

当独立工作足够多、各级均衡时，启动与排空的成本可以摊薄。若只有一个自回归请求，生成下一词元通常还得等上一步的采样结果。即使队列容量足够，流水线中间也会有空洞。

什么时候不该用 PP：延迟目标很敏感的首字场景；层数本来就少（模型很小，除以 `pp_size` 后每级只剩几层，层间不均）。

## DP：多副本，以及它带来的同步

不带专家分片的常规 DP 每个副本都持有一份完整权重，各自排队和调度。先看官方架构文档所举的多进程配置，其中每个 DP rank 一个 EngineCore，DP 大于 1 时另有协调器。

$$\text{进程数} = \underbrace{A}_{\text{API}} + \underbrace{DP}_{\text{EngineCore}} + \underbrace{N}_{\text{GPU worker}} + [DP>1]\cdot 1$$

文档示例中 $N=DP\times PP\times TP$，未另开上下文并行。TP=4 时 1 个 API、1 个引擎和 4 个工作进程共 6 个。TP=2、DP=4 且 API 进程数为 4 时，$4+4+8+1=17$。把 API 数量改为 1 时，同样的 GPU 配置得到 14 个进程。

### DP 什么时候必须同步

稠密副本可以独立服务。若专家跨 DP rank 分布，集合操作需要组内各方按约定参与。[DP 批形状协调](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/worker/gpu/dp_utils.py) 的专家双微批路径会用最小 token 数检查切分门槛，通过后统一补齐，空微批也可能要跑占位批。若匹配 CUDA Graph，图形状还可能把目标再抬高。

假定三个 rank 各有 200、160、120 个词元，统一补到 200 时，600 个槽位只装下 480 个有效词元，空槽占 20%。若统一补到 256，空槽升至 37.5%。这是槽位比例，不能直接推断有同样比例的执行时间被浪费。

## EP：切专家，用 all-to-all 换容量

`--enable-expert-parallel`打开后，专家权重按 EP 组切。EP 组的成员可以从 `parallel_state.py` 中的 `group_ranks` 构造读出来：它是 **DP × PCP × TP 的全体**，不跨 PP 级。所以「4 卡 DP=2×TP=2」的 EP 组就是 4 张卡，而 PP 是另一个维度上的切分。

{{fig:parallelism-dp-ep|4 张卡上的 DP、TP、EP 三种分组：TP 在机内每层归约，DP 各自排队，EP 跨全部卡做专家路由。}}

几个必须知道的点：

- **先统计所需的跨卡路由。** 发往本卡的专家无需上网。其余激活要送到持有专家的 rank，再收回结果。实现可选专用调度或通用集合组合，`all2all_backend` 的 `auto` 选择要看运行配置。
- **负载不均是 EP 的固疾。** 路由不均导致某些专家过载；EPLB 的做法是放冗余专家（`num_redundant_experts`）、按统计迁移（`rebalance`，窗口 `window_size=1000`、间隔 `step_interval=3000`，均在 `EPLBConfig`）。实现就在 `vllm/distributed/eplb/`。
- **EP 与 TP 可以叠。** TP 切注意力与共享层，EP 切专家；两个组共享物理卡。

## 自定义 all-reduce：只对小消息有效

给定 32 个词元，为什么有的部署走专用核，另一些部署却没有？先把通信器初始化、单次调用的尺寸检查、最终后端选择分开。

1. `CustomAllreduce` 的初始化列表包含 16，但 `should_custom_ar` 会拒绝大于 8 的组，也拒绝已禁用或仅用于多节点 NVLink 特定操作的实例。常规同机路径还要检查 P2P 与拓扑，2 卡或全互连才可能获准。
2. 输入须是 fp32、fp16 或 bf16，字节数是 16 的倍数，且通过 `is_weak_contiguous` 检查。接着才比较**单次调用**的输入字节数。
3. 一般条件是严格小于 `max_size`。在启用了对称显存的相应 CUDA 分支上，构造器取传入上限与架构表项的较小值。若构造参数沿用默认 8 MiB，即使表里写着 64 MiB，实际也只剩 8 MiB。其他配置须检查调用方。`batch_invariant` 分支可放宽尺寸判断，再分块处理，不能直接套下表。

下表是 `CUSTOM_ALL_REDUCE_MAX_SIZES` 的部分**原始表项**，单位按二进制换算。

| 计算能力 | TP=2 | TP=4 | TP=8 |
| --- | --- | --- | --- |
| 9.0 | 64 MiB | 32 MiB | 256 KiB |
| 10.0 | 2 MiB | 2 MiB | 1 MiB |
| 10.3 | 4 MiB | 4 MiB | 4 MiB |

取 9.0、TP=8、有效上限 256 KiB，关闭批不变性。每个词元占 8 KiB，因此 **31 个词元是 248 KiB，可以通过尺寸检查。32 个正好 256 KiB，要被拒绝**。若按整层的两次调用总和检查，16 个词元就会被错判。

尺寸合格也不能证明路径命中。`CudaCommunicator.all_reduce` 还可能优先选择其他实现。保留初始化日志并查设备轨迹，按调用分组比较 31、32、33 个词元。若图填充把三者都改成同一形状，这个对照就失效了。

## 通信重叠：DBO 的两个微批

TP 与 EP 的通信都在关键路径上。V1 的重叠手段是 **DBO（dual batch overlap）**：把一步的批切成两个微批，各开一个线程，在通信点交出控制权（`dbo_yield`），一个算另一个等通信。

{{fig:parallelism-dbo-overlap|两个微批的子线程在通信点 ping-pong：重叠区间就是省下来的时间。}}

- 开关：`--enable-dbo`（默认 `False`）；门槛 `--dbo-decode-token-threshold` 默认 32、`--dbo-prefill-token-threshold` 默认 512，批太小就不切。
- 两种调度：`dispatch-combine-overlap`（切点在 MoE 的 expert all-to-all），`all-reduce-overlap`（切点在每个 TP all-reduce）。未指定时，单 DP rank + TP、无 EP 是 `all-reduce-overlap`，其余是 `dispatch-combine-overlap`。
- 限制要分调度读。`dispatch-combine-overlap` 用于专家通信，文档要求 DeepEP。`all-reduce-overlap` 不需要 all-to-all 后端，切分的步以 eager 方式执行，视觉编码器放在切分之外，因此这一调度**支持多模态**。两者均须检查与 LoRA、PP、PCP、混合架构等组合的限制，CUDA Graph 配置用 Full 或关闭。

变更前先记录实际分批比例。若绝大多数步都低于门槛，开启开关也未必改变时间线。

## 什么时候加卡，什么时候加副本

{{fig:parallelism-decision|按症状选手段：每种手段都有固定代价，不做无效的加卡。}}

比较两种加卡方案时，固定总卡数、输入与输出长度分布、到达过程和延迟目标。两张卡各装得下模型时，分别测 TP=2 和 DP=2。前者看每步节约的计算能否覆盖通信，后者看每个副本的批量与排队。最后比较相同延迟目标下的达标吞吐。

## 把数算一遍

以下是 CPU 上的形状与阈值复算。它只验证一般尺寸门槛与模型推导，不会调用 CUDA 内核。修改 `query_heads` 或 `kv_heads` 可检验不整除时的行为。

```python
hidden, layers, item = 4096, 32, 2
one = hidden * item
for tokens in (1, 32, 256):
    s = one * tokens
    sent = 2 * (2 * 7 * s // 8)
    print(tokens, "词元：单次、整层、全模型、环每卡每层发出 KiB",
          s//1024, 2*s//1024, 2*s*layers//1024, sent//1024)

limit = min(8*1024**2, 256*1024)
for tokens in (16, 31, 32, 33):
    size = tokens * one
    print(tokens, "词元：单次 KiB", size//1024, "通过尺寸检查", size < limit)
assert 31*one < limit == 32*one

def kv_heads_per_rank(tp, query_heads=32, kv_heads=8):
    if query_heads % tp or max(tp, kv_heads) % min(tp, kv_heads):
        raise ValueError("头数无法均分")
    return max(1, kv_heads // tp)

for tp in (4, 8, 16):
    per_gpu = kv_heads_per_rank(tp) * 128 * 2 * item * layers * 8192
    print("TP", tp, "每卡 MiB", per_gpu//2**20, "总 MiB", per_gpu*tp//2**20)
try:
    kv_heads_per_rank(16, query_heads=40)
except ValueError as err:
    print(err)

for m in (1, 4, 8):
    print("四级流水线，微批", m, "理想空闲率", f"{3/(m+3):.1%}")
counts = [200, 160, 120]
for pad in (200, 256):
    print("补到", pad, "空槽占比", f"{1-sum(counts)/(pad*len(counts)):.1%}")
```

```output
1 词元：单次、整层、全模型、环每卡每层发出 KiB 8 16 512 28
32 词元：单次、整层、全模型、环每卡每层发出 KiB 256 512 16384 896
256 词元：单次、整层、全模型、环每卡每层发出 KiB 2048 4096 131072 7168
16 词元：单次 KiB 128 通过尺寸检查 True
31 词元：单次 KiB 248 通过尺寸检查 True
32 词元：单次 KiB 256 通过尺寸检查 False
33 词元：单次 KiB 264 通过尺寸检查 False
TP 4 每卡 MiB 256 总 MiB 1024
TP 8 每卡 MiB 128 总 MiB 1024
TP 16 每卡 MiB 128 总 MiB 2048
头数无法均分
四级流水线，微批 1 理想空闲率 75.0%
四级流水线，微批 4 理想空闲率 42.9%
四级流水线，微批 8 理想空闲率 27.3%
补到 200 空槽占比 20.0%
补到 256 空槽占比 37.5%
```

## 常见误区

1. **TP 越大越好。** 每层两次 all-reduce，且 TP 超过 KV 头数后每卡仍要存 KV（复制）；跨机后 all-reduce 变慢。
2. **把 DP 当省显存的手段。** 每个副本一份完整权重，DP 只加吞吐。
3. **以为 PP 一定降低首字延迟。** 第一条请求仍要走完所有级，先查各级计算和传输。
4. **从一张尺寸表猜内核。** 还要查实际输入形状、批不变性、对称显存配置与后端分派。
5. **开 EP 不看负载。** 先按专家统计热点。冗余副本也占显存，迁移成本要摊到后续的请求中。
6. **DBO 开了就变快。** 低于门槛可能不切微批，具体支持范围还取决于调度类型。

下一步：[V1 架构重构]({{base}}/project/llm-inference/vllm-v1/) 把这些并行放到新的进程拓扑与调度接口上看。
