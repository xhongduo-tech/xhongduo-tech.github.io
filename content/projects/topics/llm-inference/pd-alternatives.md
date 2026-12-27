---
title: 替代方案：分块预填充、混合部署与缓存感知路由
summary: 分离之前，先用两个反例量清干扰。每步词元预算不等于分块长度，P 侧命中也不保证少传字节。再用相同负载和等成本窗口比较分块、条件路由、双向复用与完全分离。
points:
  - 不分离也能缓解的几种做法
  - 缓存感知路由的价值
  - 什么时候分离反而更慢
src: "[vLLM 分离式预填充文档](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/docs/features/disagg_prefill.md) · [调度配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/scheduler.py) · [KVConnectorBase_V1](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/vllm/distributed/kv_transfer/kv_connector/v1/base.py) · [KV 缓存事件](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/vllm/distributed/kv_events.py) · [NIXL Connector 指南](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/docs/features/nixl_connector_usage.md) · [Sarathi-Serve](https://arxiv.org/abs/2403.02310) · [Mooncake Conductor 文档](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/conductor/index.md) · [v0.35.0 拉取判断](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py) · [启动配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/engine/arg_utils.py)"
verified: 2026-12-27
updated: 2026-12-27
math: true
ran: Python 3.12.16
see_also: [llm-inference/pd-capacity, llm-inference/pd-vllm, llm-inference/pd-why, llm-inference/prefix-caching, llm-inference/roofline, llm-inference/scheduler, llm-inference/kv-advanced]
tags: [PD 分离, 分块预填充, 前缀缓存, 缓存感知路由, 条件路由, 双向 KV]
---

## 先说结论：分离是控制尾巴的最后手段

在混部服务上，已开始解码的请求会被新来的长输入拖慢吗？先比较长输入到达前后的词元间隔（ITL），同时观察调度步时长和每步预填充量。长间隔若主要出现在代理缓冲、客户端消费或网络拥塞阶段，单拆预填充池不会消除它。

vLLM 的分离式预填充文档指出，分块大小合适也能控制尾部 ITL，分离的价值在于能独立调节两个阶段。优先建立同池基线。只有真的要跨实例复用或分工时，才加上跨实例交接成本。下文连接器按开发快照 `15ed2a49` 说明。调度配置与拉取分支另列 v0.35.0 源码。示例均为 CPU 推演。

{{fig:pd-alternatives-spectrum|从现有服务的干扰出发。分块和本地前缀复用可先独立验证，跨实例方案需要补测交接成本。}}

## 做法一：分块预填充与预算

机制本身在 [调度器页]({{base}}/project/llm-inference/scheduler/) 已经拆开：只看两个计数 `num_computed_tokens` 与 `num_tokens_with_spec`，调度器每步让前者追上后者；waiting 里的长提示词最多用掉本步的**剩余预算**，剩下的 chunk 留给下一步。这里只列与「替代 PD」直接相关的参数与算例。

### 旋钮与默认值（`vllm/config/scheduler.py`）

v0.35.0 的 `SchedulerConfig` 中，`enable_chunked_prefill` 初始为 `True`，`long_prefill_token_threshold` 为 0，`long_prefill_token_threshold_adaptive` 为 `False`。能否分块还要看模型、平台与最终配置。

- `max_num_batched_tokens` 限制整步预算。若调度器另行预留前瞻位置，当步能分给普通请求的额度还可能更低。
- `max_num_seqs` 限制单步可处理的序列数。不要把配置类里方便测试的 2048 和 128 当成所有服务的实际默认值，见[部署清单]({{base}}/project/llm-inference/deploy-checklist/)。
- `long_prefill_token_threshold` 为正时还可能限制单个长输入的分块。关闭分块时，若余量容不下整个尚待处理的提示词，它就要继续等。

### chunk 怎么选：一个可复算的账

模拟一个 4096 词元的新请求和 64 个持续解码的请求。假设没有推测采样，解码每条每步用一个词元，且有足够序列名额。每步基础开销 10 ms，新增预填充按每秒 10000 词元线性计费。新请求在最后一步结束时返回首段，忽略代理、等待与流式缓冲。

{{fig:pd-alternatives-chunked|假设已解码请求每步都被调度。分成两块时，每步分给预填充 2048 个词元，另有 64 个解码位置。}}

```python
def simulate(budget, running=64):
    available = budget - running
    if available <= 0:
        return "无预填充余量"
    left, costs = 4096, []
    while left:
        size = min(left, available)
        costs.append(10 + size * 1000 / 10000)
        left -= size
    return (f"分块上限 {available}，{len(costs)} 步，"
            f"最长间隔 {max(costs):.1f}，首段 {sum(costs):.1f} ms")

for budget in (4160, 2112, 2048, 576, 464, 320, 64):
    print(budget, simulate(budget))
```

```output
4160 分块上限 4096，1 步，最长间隔 419.6，首段 419.6 ms
2112 分块上限 2048，2 步，最长间隔 214.8，首段 429.6 ms
2048 分块上限 1984，3 步，最长间隔 208.4，首段 439.6 ms
576 分块上限 512，8 步，最长间隔 61.2，首段 489.6 ms
464 分块上限 400，11 步，最长间隔 50.0，首段 519.6 ms
320 分块上限 256，16 步，最长间隔 35.6，首段 569.6 ms
64 无预填充余量
```

总预算 2112 时，预填充刚好两步完成。调成 2048，余量只有 1984，第三步要处理余下的 128 个词元。若把末步也算成 1984，首段时间会被严重高估。64 一档只表示当前假设中没有余量，实际调度还可能等待其他请求完成或改变准入。

给定 50 ms 间隔预算，线性模型中可用于预填充的时间为 40 ms，最多 400 个词元。加上 64 个解码位置，候选整步预算为 464。实验里的首段需要 519.6 ms。如果首段目标又是 500 ms，则此假设下两项无法兼得。应重新测量不同批量的实际步时与新请求等待，或试验隔离资源。小块可能降低算术强度，见 [Roofline]({{base}}/project/llm-inference/roofline/)。

## 做法二：混合部署、条件路由与双向 KV

{{fig:pd-alternatives-hybrid|短请求直达具备本地预填充能力的 D，长请求走 P 到 D。多轮场景还可以从上一轮的 D 拉回前缀。}}

- **纯混部。** 同一实例承担两个阶段，首先建立没有跨池搬运的参照组。
- **条件路由。** 仅在 D 具备本地计算和调度余量时，让短或可复用的请求跳过 P。省去一次搬运后，仍要计算 D 未命中的输入，并检查同批解码有没有被拖慢。
- **双向 KV。** NIXL 指南要求 P 与 D 都启用 `bidirectional_kv_xfer`，两侧 `PP=1`，使用指南支持的 CUDA 设备缓冲路径。代理按会话追踪上一轮返回的 `kv_transfer_params`。下一轮 P 才有机会从 D 拉回对应前缀。D 的 `decoder_kv_blocks_ttl` 默认 480 秒，不按 P 的心跳机制续期。用文档中的多轮代理及配套压测脚本时，须显式加 `--send-conversation-id`。先查第二轮有没有真实的 D 到 P 传输。
- **同机 1P1D。** 这仍是分离方案。查看实际 GPU 配对与 UCX 选路，同机不保证有 NVLink。
- **MultiConnector 分段加载。** 开发快照的 `load_policy="range_aware"` 要求后缀来源支持范围加载，区间对齐且加载模式兼容。否则由最长匹配的来源处理。多来源异步加载还要等待所选来源全部完成。

!!! warning "同一会话不等于词元前缀相同"
    假设上一轮缓存的是序列 11、12、13、14，新一轮把中间的 12 删除，得到 11、13、14、15。两边长度相同，但第二个位置就已不同。若每块两个词元，连首块也不能按原样复用。NIXL 指南特别提醒，删掉推理轨迹后再提交历史就可能触发这类错位。应先校验渲染后的实际词元前缀和缓存身份，不一致时放弃不匹配的块。

## 做法三：缓存感知路由

{{fig:pd-alternatives-routing|路由器查询可复用前缀，还要比较排队代价。P 的命中决定预填充工作，D 的命中另算。}}

前缀缓存本身的机制在 [前缀缓存]({{base}}/project/llm-inference/prefix-caching/) 页；这里检查路由能节约多少工作，以及在哪个阶段节约。

### 命中率的一笔账

设输入 8192 个词元，每词元 KV 为 128 KiB。记 P 当地已匹配且可复用的长度为 $H_p$，D 为 $H_d$。假设两端匹配长度都按完整块计，单向传输，P 不反向拉 D 的块，D 只拉自己缺少的部分。

$$T_{\text{prefill}} \approx \frac{L-H_p}{r_p},\qquad X_{P \to D}\approx (L-H_d)k$$

```python
for hp, hd, queue_ms in [(0, 0, 0), (4096, 0, 0),
                         (4096, 4096, 0), (4096, 4096, 500)]:
    compute = (8192 - hp) / 10000 * 1000
    payload = (8192 - hd) * 128 * 1024
    end = queue_ms + compute + payload / 50e9 * 1000
    print(hp, hd, queue_ms, f"计算 {compute:.1f} ms，"
          f"搬运 {payload//2**20} MiB，串行交接 {end:.1f} ms")
```

```output
0 0 0 计算 819.2 ms，搬运 1024 MiB，串行交接 840.7 ms
4096 0 0 计算 409.6 ms，搬运 1024 MiB，串行交接 431.1 ms
4096 4096 0 计算 409.6 ms，搬运 512 MiB，串行交接 420.3 ms
4096 4096 500 计算 409.6 ms，搬运 512 MiB，串行交接 920.3 ms
```

第二行只有 P 命中一半，计算时间减半，传输仍为 1024 MiB。第三行 D 也命中一半，传输才降到 512 MiB。第四行多排 500 ms，反而比第一行冷实例更晚交接。按相同假设，第三行最多可容忍约 420.3 ms 的额外排队。若路由索引滞后、缓存被驱逐或存在传输重叠，应按实际请求时间线重新估计。

这里的 50 GB/s 和固定词元吞吐均为示例。长后缀仍需读取已有前缀，注意力计算成本不一定与缺失长度成正比。比较的是交接时刻，不能直接填入端到端 TTFT 报表。

### 路由要什么数据

- **KV 事件流**：vLLM 用 `BlockStored` / `BlockRemoved` 事件描述块的产生与淘汰（`vllm/distributed/kv_events.py:45-130`）；连接器侧通过 `take_events` 与 `get_kv_connector_kv_cache_events` 把它们交给发布器（`base.py:585, 867`）。事件里有块哈希、父哈希、token 数等字段，路由才能重建「哪些实例持有哪些前缀」。
- **前缀索引服务**：Mooncake Conductor 就是这个角色——它订阅 vLLM、SGLang 与 Mooncake Store master 的 KV 事件流，归一化各家引擎的哈希，维护跨设备/主机/盘等多层的全局前缀表，并通过 HTTP 与 RPC 暴露查询（`docs/source/design/conductor/index.md` 与 `architecture.md`「Conductor: cache-aware routing」）。路由器问它「这个请求在哪个实例上能命中多长的前缀」，再决定把请求发给谁。
- **同一套块哈希语义**：vLLM 的前缀哈希是链式的（父块哈希 + 本块 token），路由与引擎必须对块大小和哈希规则一致，否则「以为命中了」而实际没有。这也是 Conductor 要做哈希归一化的原因。
- **token id 复用**：`docs/features/disagg_prefill.md` 的「Reusing prefill token ids on decode」允许 P 把 `prompt_token_ids` 经 `kv_transfer_params` 交给 D，省掉 D 的模板渲染与分词。它不是路由功能，但常和缓存感知路由一起出现（路由层通常只分词一次）；注意没有连接器的聚合实例默认忽略转发 ids，需要 `--enable-prompt-token-ids`，网关应剥掉不可信客户端自带的 `kv_transfer_params`。
- **少量词元的重算阈值。** v0.35.0 的 NIXL 拉取调度器中，`kv_recompute_threshold=64` 只限制双向复用时 P 从 D 拉取已有块的分支。若还缺 63 个可拉词元就跳过，64 个不会因这道判断被跳过。常规 D 拉 P 的正数匹配先于此判断返回。

## 什么时候分离反而更慢

{{fig:pd-alternatives-slower|六种常见情形：固定开销、低 QPS、高命中、多轮、慢网与高并发、双份 KV 容量税。}}

1. **短输入与短输出。** 分开测代理转发、首次握手、描述符提交和重复分词。已经计入传输时长的提交时间不能再加一遍。
2. **请求稀疏。** 原服务若很少发生预填充和解码争抢，分离可节约的时间也少。平均 QPS 低仍可能有突发，需保留原始到达间隔。
3. **固定系统提示。** P 大量命中但 D 冷时，预填充缩短，整段传输仍在，传输占比反而上升。
4. **多轮对话。** 如果每轮新增固定长度、每次都从头重算，单轮工作量随轮次近似线性增长，前 $n$ 轮的累计词元量按 $n(n+1)/2$ 增长。需要保留会话顺序，记录每轮实际重算量与双向流量。
5. **网络慢或并发高。** 在无复用、固定带宽 $B$、有效算力 $F$、每词元约 $2P$ 次运算的简化模型下，传输时间除以计算时间约为 $kF/(2PB)$。取每词元 128 KiB、80 亿参数、400 TFLOP/s、50 GB/s，得到约 6.6%。只有在上述近似下长度才可约掉。关注长上下文时还要重估注意力代价、前缀、分片和竞争。
6. **交接期间的额外显存。** 50 个请求各有 4096 个输入词元，若 P 同时保留 50 份独立输入 KV，额外占用 50 × 512 MiB = 25 GiB。D 为后续输出另预留的容量不能倒算到 P。实际峰值取决于有多少份副本同时存活，不能固定按并发减半规划。

对照测试还要固定模型修订与缓存精度。连接器是否允许不同块长、布局和分片比例，请按 [vLLM 兼容性说明]({{base}}/project/llm-inference/pd-vllm/)逐项核对。

## 完整判据：分离的净收益

把时间、资源与运维代价换成同一单位。一个可复核的指标是同等服务目标下，每个达标请求消耗多少设备秒。

$$c=\frac{\text{设备数}\times\text{测试秒数}}{\text{成功并同时满足各项服务目标的请求数}}$$

两组各回放 5000 个请求，各 8 张相同的卡，计费窗口 600 秒，包含排空或超时。若混部达标 4000 次，分离达标 4400 次，则每次从 1.20 卡秒降至约 1.09 卡秒。若分离需要 10 张卡才能达标 4400 次，成本反升至约 1.36 卡秒。若达标数为零，直接报告无可用结果。另设最低成功率与尾延迟门槛，避免挑选快请求美化指标。异构硬件和额外网络、代理成本应统一为同一计费单位后比较。

## 决策表

| 做法 | 改什么 | 收益来源 | 代价 | 什么时候用 |
| --- | --- | --- | --- | --- |
| 分块预填充 / 预算 | 调度参数，同池 | ITL 峰值可压到 step 级 | 长提示词 TTFT 变长、小 chunk 降算效 | 先试；ITL 尾巴偶发、长度分布可控 |
| 条件路由 / 同池分工 | 代理或路由决定走不走 P | 短/续写请求零搬运 | 路由要懂请求类型 | 请求类型分化明显、部分可跳过预填充 |
| 双向 KV 多轮 | 连接器开关 + 状态化代理 | 可减少历史重算 | 代理有状态、TTL 与布局约定 | 多轮对话占比高 |
| 缓存感知路由 | 前缀索引 + 事件流 | 减少重算或搬运 | 要维护索引、哈希归一化 | 系统提示/文档复用多、多副本 |
| 完全 PD 分离 | 拆池 + 搬运 + 路由 | TTFT 与 ITL 解耦、尾巴可控 | 传输、双份 KV、路由与故障恢复 | 长提示词多、QPS 高、网络够快、ITL 硬约束 |

## 常见误区

1. **只有总体平均。** 另看冷启动、短请求、长请求与后续轮次。相同均值下尾部可能完全不同。
2. **两组测试命中率不一致。** 明确比较的是同一份缓存状态下的调度差异，还是包含真实路由效果的系统差异。
3. **只有成功请求的延迟。** 记录拒绝、超时、失败和排空，达标请求按同一批输入逐个判定。
4. **只列设备型号。** 同步记录设备总数、互联、实际服务参数与代理时序，再决定是否保留分离。

## 收尾与交叉引用

- 为什么分离、何时值得：回到 [为什么要分离]({{base}}/project/llm-inference/pd-why/) 与 [其他变形]({{base}}/project/llm-inference/pd-variants/)；
- 连接器怎么写、怎么配、失败怎么退：[vLLM 的 PD 实现]({{base}}/project/llm-inference/pd-vllm/)；
- 块多大、搬多久、怎么重叠：[KV 传输]({{base}}/project/llm-inference/pd-transport/)；
- 配比、排队与故障：[容量规划、调度与故障恢复]({{base}}/project/llm-inference/pd-capacity/)；
- 分块预填充与调度的完整机制：[调度器：连续批处理、分块预填充与抢占]({{base}}/project/llm-inference/scheduler/)；
- 前缀缓存的块哈希与淘汰：[前缀缓存]({{base}}/project/llm-inference/prefix-caching/)。
