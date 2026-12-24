---
title: 替代方案：分块预填充、混合部署与缓存感知路由
summary: 官方文档第一句就提醒：分离式预填充本身不提升吞吐，分块预填充也能控制尾部 ITL，只是 chunk size 难调。拆池前有三档更便宜的替代——调调度预算、条件路由与双向 KV、缓存感知路由；分离只在这些都压不住尾巴、且长提示词占比高、QPS 高、网络够快时才划算。
points:
  - 不分离也能缓解的几种做法
  - 缓存感知路由的价值
  - 什么时候分离反而更慢
src: "[vLLM 分离式预填充文档](https://github.com/vllm-project/vllm/blob/main/docs/features/disagg_prefill.md) · [调度配置](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py) · [KVConnectorBase_V1](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/kv_connector/v1/base.py) · [KV 缓存事件](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_events.py) · [NIXL Connector 指南](https://github.com/vllm-project/vllm/blob/main/docs/features/nixl_connector_usage.md) · [Sarathi-Serve](https://arxiv.org/abs/2403.02310) · [Mooncake Conductor 文档](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/conductor/index.md)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/pd-capacity, llm-inference/pd-vllm, llm-inference/pd-why, llm-inference/prefix-caching, llm-inference/roofline, llm-inference/scheduler, llm-inference/kv-advanced]
tags: [PD 分离, 分块预填充, 前缀缓存, 缓存感知路由, 条件路由, 双向 KV]
---

## 先说结论：分离是控制尾巴的最后手段

vLLM 官方 `docs/features/disagg_prefill.md` 开头给了两句很实在的话：

> Chunked prefill with a proper chunk size also can achieve the same goal, but in practice it's hard to figure out the correct chunk size value. So disaggregated prefilling is a much more reliable way to control tail ITL.
>
> Disaggregated prefill DOES NOT improve throughput.

翻译成人话：**分块预填充也能把尾部 ITL 压住，只是 chunk size 不好调；分离是更可靠的控制方式，但它本身不提高吞吐。** 所以在动手拆池之前，有三档更便宜的做法值得按顺序试：调调度预算（分块预填充）、条件路由与双向 KV、缓存感知路由。它们都不增加「跨池搬运」这一层；如果已经拆了池，它们也照样能用，还能互相叠加。

{{fig:pd-alternatives-spectrum|四档做法的光谱：从左到右收益越确定、改动与代价越大；下面的四步判断顺序决定你该停在哪一档。}}

## 做法一：分块预填充与预算

机制本身在 [调度器页]({{base}}/project/llm-inference/scheduler/) 已经拆开：每个请求只有 `num_computed_tokens` 与 `num_tokens_with_spec` 两个数，调度器每步让前者追上后者；waiting 里的长提示词最多用掉本步的**剩余预算**，剩下的 chunk 留给下一步。这里只列与「替代 PD」直接相关的参数与算例。

### 旋钮与默认值（`vllm/config/scheduler.py`）

- `enable_chunked_prefill` 默认 `True`（:172）。
- `max_num_batched_tokens` 默认 2048（`DEFAULT_MAX_NUM_BATCHED_TOKENS`，:41）；这是每步的总 token 预算，解码请求各占 1 个 token，剩下的给预填充 chunk。
- `max_num_seqs` 默认 128（:43，实际按卡分档），限制并发请求数。
- `long_prefill_token_threshold` 默认 0（:105，不限）；设成正数会进一步截断单个长提示词每步的 chunk。
- `long_prefill_token_threshold_adaptive` 默认 `False`（:118）。
- 分块预填充被关掉时（`enable_chunked_prefill=False`），长提示词这一步排不上就 `break`，等下一轮——也就回到了「整段预填充独占一步」的老路。

### chunk 怎么选：一个可复算的账

一分块，长提示词的预填充会被切进多个 step，每个 step 里同时有「解码 token + 一段预填充 chunk」：

{{fig:pd-alternatives-chunked|三条路线的时间线：不分块时解码请求的 ITL 被 0.4 s 的预填充拖长；分块后每步只算一个 chunk，ITL 稳定但 TTFT 变长；PD 分离把两件事放到两个池。}}

```python
L = 4096
base_step = 0.010          # 只跑解码 token 的 step 时间（量级假设）
p_rate = 10000             # 纯预填充有效 token/s（量级假设）
for chunk in (4096, 2048, 512, 256):
    steps = -(-L // chunk)                       # 向上取整
    step_s = base_step + chunk / p_rate
    print(f"chunk={chunk:>4d}: 步数 {steps:>2d}，含预填充的 step {step_s*1e3:6.1f} ms → "
          f"ITL 峰值 {step_s*1e3:6.1f} ms，TTFT {steps*step_s*1e3:6.1f} ms")
```

```output
chunk=4096: 步数  1，含预填充的 step  419.6 ms → ITL 峰值  419.6 ms，TTFT  419.6 ms
chunk=2048: 步数  2，含预填充的 step  214.8 ms → ITL 峰值  214.8 ms，TTFT  429.6 ms
chunk= 512: 步数  8，含预填充的 step   61.2 ms → ITL 峰值   61.2 ms，TTFT  489.6 ms
chunk= 256: 步数 16，含预填充的 step   35.6 ms → ITL 峰值   35.6 ms，TTFT  569.6 ms
```

读表：chunk 从 4096 降到 256，**ITL 峰值从约 420 ms 降到约 36 ms（约 12 倍），但长提示词自己的 TTFT 从约 420 ms 涨到约 570 ms（约 36%）**。这是一个直接的互换，不是免费午餐。真实模型上小 chunk 还会让有效预填充吞吐下降（权重每步都要重读，算术强度变低，见 [Roofline]({{base}}/project/llm-inference/roofline/)），所以 256 档的实际 TTFT 会比这里更差——这正是官方说「chunk size 难调」的原因：它依赖你的模型、卡、批大小与长度分布，没有通用最优值。

选择规则可以写成一句话：**让「含预填充的 step 时间」不超过 ITL 预算**，即 $\text{chunk} \le (\text{ITL}_{\text{budget}} - \text{base\_step}) \times R_p$；同时 chunk 不要小到让预填充吞吐塌掉。若算出来 chunk 必须小于几百 token，且长提示词占比很高，分块预填充就会把 TTFT 拖得比 PD 还难看——这才是该考虑拆池的信号。

## 做法二：混合部署、条件路由与双向 KV

第二档不改网络，只改「谁处理什么请求」。

{{fig:pd-alternatives-hybrid|条件路由让短请求与续写直接到 D；双向 KV 让多轮对话的下一轮由 P 从 D 拉回前缀，而不是每轮重算整个历史。}}

- **纯混部**：不分池，单个实例靠连续批处理 + 分块预填充同时干两件事。代价是无法分别调 TTFT 与 ITL；收益是零搬运、一份 KV、没有代理与路由复杂度。大多数中小规模部署其实停在这一档。
- **条件路由（conditional P/D）**：同一批实例按请求类型分工——新长提示词走 P→D，续写、短请求、或上一轮已在该实例上的对话直接到 D 处理。短请求不过 P，就省掉了一次搬运与一次 P 槽位占用；P 只接真正需要长预填充的请求，调度更干净。在 vLLM 里这表现为代理按内容决定发不发 `do_remote_decode=True` 的 P 段，以及路由到哪个实例。
- **双向 KV（多轮）**：标准分离里每轮对话都从 P 重新算历史，轮次越多越浪费——第一轮的 8K 历史在第二轮就是重复的 8K 预填充。NIXL 的 `bidirectional_kv_xfer`（默认 `False`，`nixl/base_scheduler.py:184`）让 P 在下一轮开始前从 D 拉回已有块，只算新增 token；D 侧块受 `decoder_kv_blocks_ttl`（默认 480 秒，`:203-205`）保护，像缓存一样留着等下轮。它需要**状态化代理**：按 `conversation_id` 记住上一轮返回的 `kv_transfer_params`，并在下一轮附给 P（详细时序见 `docs/features/nixl_connector_usage.md` 的「How it works」）。代价是代理变成有状态组件，TTL 与 KV 布局要两侧约定；对非注意力状态（Mamba），`mamba_checkpoint_backoff`（Mooncake 侧同名开关）可以让 P 停在最后一个前缀缓存检查点，使 D 缓存该状态，后续轮次直连 D 时不用整段重算。
- **同机 1P1D**：把 P 与 D 放在同一台机的不同卡上（官方 NIXL 指南的同机示例就是 `CUDA_VISIBLE_DEVICES=0` 做 P、`1` 做 D），传输走 NVLink/`cuda_ipc`，没有跨机网卡与 RoCE 配置成本。它不算「替代分离」，而是把分离的传输代价压到最低的部署形态；昇腾侧同样建议小规模先同机（见 [昇腾上的 PD 分离]({{base}}/project/llm-inference/ascend-pd/)）。
- **MultiConnector 的分段加载**：`load_policy: "range_aware"` 让有序子连接器各加载前缀的不同区间（前一段来自本地缓存，后一段来自远端），`supports_load_range` 的子连接器可以拼出最长命中（`docs/features/disagg_prefill.md`）。它是「条件复用」的基建：不必在「本地缓存」与「远端 KV」之间二选一。

## 做法三：缓存感知路由

{{fig:pd-alternatives-routing|缓存感知路由：实例把 KV 事件汇到前缀索引，路由器按最长可复用前缀选实例；命中率 h 越高，预填充计算与要搬的字节都同比缩小。}}

前缀缓存本身的机制在 [前缀缓存]({{base}}/project/llm-inference/prefix-caching/) 页；这里只讲路由为什么能把命中率变成钱。

### 命中率的一笔账

若一个 8192 token 的提示词去到一个**没有**这块前缀的实例，它要重新算整段预填充；去到一个持有前缀的实例，只需算未命中后缀。设有效预填充吞吐 $p_{\text{tok}} = 10000$ tok/s：

$$T_{\text{prefill}} = \frac{(1-h) \cdot L}{p_{\text{tok}}}$$

- $h=0$：0.82 s；$h=0.5$：0.41 s；$h=0.8$：0.16 s。

对聚合实例，这就是 TTFT 从 0.82 秒降到 0.16 秒；对 PD 分离，它还有第二层收益——**要搬的字节也同比缩小**。P 只算并搬未命中的后缀；若目标 D 本身持有前缀块（比如同一对话上一轮就在这台 D 上解码，而且 D 在加载完远端 KV 后会把块记进自己的前缀缓存，见 `scheduler.py:4135-4178` 的 `_update_waiting_for_remote_kv`），P 甚至可以反向从 D 拉回前缀再续算。反过来，把一个本该命中的请求轮询到别的实例，等于把命中率打回 0。

### 路由要什么数据

- **KV 事件流**：vLLM 用 `BlockStored` / `BlockRemoved` 事件描述块的产生与淘汰（`vllm/distributed/kv_events.py:45-130`）；连接器侧通过 `take_events` 与 `get_kv_connector_kv_cache_events` 把它们交给发布器（`base.py:585, 867`）。事件里有块哈希、父哈希、token 数等字段，路由才能重建「哪些实例持有哪些前缀」。
- **前缀索引服务**：Mooncake Conductor 就是这个角色——它订阅 vLLM、SGLang 与 Mooncake Store master 的 KV 事件流，归一化各家引擎的哈希，维护跨设备/主机/盘等多层的全局前缀表，并通过 HTTP 与 RPC 暴露查询（`docs/source/design/conductor/index.md` 与 `architecture.md`「Conductor: cache-aware routing」）。路由器问它「这个请求在哪个实例上能命中多长的前缀」，再决定把请求发给谁。
- **同一套块哈希语义**：vLLM 的前缀哈希是链式的（父块哈希 + 本块 token），路由与引擎必须对块大小和哈希规则一致，否则「以为命中了」而实际没有。这也是 Conductor 要做哈希归一化的原因。
- **token id 复用**：`docs/features/disagg_prefill.md` 的「Reusing prefill token ids on decode」允许 P 把 `prompt_token_ids` 经 `kv_transfer_params` 交给 D，省掉 D 的模板渲染与分词。它不是路由功能，但常和缓存感知路由一起出现（路由层通常只分词一次）；注意没有连接器的聚合实例默认忽略转发 ids，需要 `--enable-prompt-token-ids`，网关应剥掉不可信客户端自带的 `kv_transfer_params`。
- **少量 token 的重算阈值**：`kv_recompute_threshold=64`（NIXL，默认 64）——远端能供的 token 少于此数时，D 宁可本地重算也不发起握手与搬运（`nixl/pull_scheduler.py:85-105`）。这是「搬运固定开销 > 重算」的显式承认。

## 什么时候分离反而更慢

{{fig:pd-alternatives-slower|六种常见情形：固定开销、低 QPS、高命中、多轮、慢网与高并发、双份 KV 容量税。}}

把前面所有账放在一起，分离可能「更慢」而不是更快的情形可以归成六类：

1. **小提示词 + 短输出**：代理两跳、侧信道握手、描述符提交（NIXL 示例日志 `Avg post time=0.672 ms`）、D 侧再分词，这些固定开销是毫秒级；几百 token 的预填充本身可能不到 1 ms（量级估计）。多出来的开销比省下的还多。
2. **低 QPS / 请求稀疏**：聚合实例本来就没有预填充与解码争抢，尾部 ITL 不高；分离只增加搬运与排队。官方文档：分离不提升吞吐。
3. **高前缀命中 / 固定系统提示**：聚合实例在本机命中、一步出首 token；分离后仍要跨机搬一次，或者让 P 重算命中部分。路由没感知缓存时更糟——轮询把命中率打回 0。
4. **多轮对话**：每轮新增长度 → P 重算整段历史，成本随轮次线性涨；除非开双向 KV 或把后续轮路由回持有块的 D。这是很多「PD 实测变慢」案例的真凶：基准用单轮测，上线是多轮。
5. **网络慢或并发高**：$T_{\text{xfer}}$ 随并发线性上升并抢占 NIC；若与 EP 的 all-to-all、TP 的跨机归约共用网卡，互相挤占更明显。前面算过：8B 形状、50 GB/s 下，单请求预填充计算约 164 ms，整段搬运 10.7 ms，看似只占 6.6%；但 16 个并发一起传就变成 171 ms，超过预填充计算，layerwise 也藏不住。更一般地，把 128 KiB/token 换成每 token 字节数 $k$，传输/计算比是

$$\frac{T_{\text{xfer}}}{T_{\text{prefill}}} = \frac{L \cdot k / B}{L \cdot 2 P / F} = \frac{k \cdot F}{2 P \cdot B}$$

**与 $L$ 无关**——因为两者都随 $L$ 线性增长。在 $k=128$ KiB、$P=8$e9 参数、有效算力 $F=400$ TFLOPS、$B=50$ GB/s 下是 6.6%；也就是说「传输相对预填充太贵」不是长上下文的理由，**固定开销、双份 KV 与排队**才是。

6. **双份 KV 的容量税**：在搬运窗口内，P 的块（租约保护）与 D 的块（已预分配或已加载）同时存在；P 的块要保留到 D 读完。若 D 侧排队 50 个请求，每个 576 MiB，P 就要额外钉住约 28 GiB 的 KV 等它们来读——这会把一张卡原本能放 90 个并发的 KV 预算砍掉三分之一以上。同等显存下，分离能容纳的并发低于聚合部署，只有在「不分离就会违反 ITL」时这笔税才值得交。

此外还有两个隐性成本：P 与 D 必须同 vLLM 版本、同 KV dtype、同 block size、同注意力配置（Mooncake 的 `canonical_kv` 只是声明，不会替你校验）；多一个池就多一份监控、路由、失败恢复与升级协调。

## 完整判据：分离的净收益

用公式写出来：

$$\text{净收益} = \underbrace{\Delta \text{ITL 违例损失}}_{\text{分离压住的尾巴}} - \underbrace{\left(T_{\text{xfer}} + T_{\text{fixed}} + \Delta\text{KV 机会成本}_{\text{双份}} + C_{\text{运维}}\right)}_{\text{新增成本}}$$

把六种情形代进去会对号入座：ITL 尾巴不严重（低 QPS、短提示词）时左边小，净收益为负；高命中时 $T_{\text{xfer}}$ 没省多少而聚合本来就近于免费；多轮时 $T_{\text{xfer}}$ 与 P 的重算成本一起放大。只有当 ITL 尾巴确实违反 SLO、长提示词占比高、QPS 足够高、网络至少 400G 且能多网卡聚合、并且你愿意维护路由与故障恢复时，左边才稳定地大于右边。

## 决策表

| 做法 | 改什么 | 收益来源 | 代价 | 什么时候用 |
| --- | --- | --- | --- | --- |
| 分块预填充 / 预算 | 调度参数，同池 | ITL 峰值可压到 step 级 | 长提示词 TTFT 变长、小 chunk 降算效 | 先试；ITL 尾巴偶发、长度分布可控 |
| 条件路由 / 同池分工 | 代理或路由决定走不走 P | 短/续写请求零搬运 | 路由要懂请求类型 | 请求类型分化明显、部分可跳过预填充 |
| 双向 KV 多轮 | 连接器开关 + 状态化代理 | 历史前缀只算一次 | 代理有状态、TTL 与布局约定 | 多轮对话占比高 |
| 缓存感知路由 | 前缀索引 + 事件流 | 命中率变 TTFT 与更少搬运 | 要维护索引、哈希归一化 | 系统提示/文档复用多、多副本 |
| 完全 PD 分离 | 拆池 + 搬运 + 路由 | TTFT 与 ITL 解耦、尾巴可控 | 传输、双份 KV、路由与故障恢复 | 长提示词多、QPS 高、网络够快、ITL 硬约束 |

## 常见误区

1. **「分离能提高吞吐」**：官方文档明说不提高；把它当吞吐优化的方案会在单轮基准上好看、在多轮/高命中线上翻车。
2. **忽略默认开销**：不设 `prompt_token_ids` 复用就每次在 D 再分词；不设路由缓存就每次重新预填充；不限制在飞请求就双份 KV 翻倍。
3. **拿单轮基准测多轮负载**：多轮是 PD 最慢的典型场景之一；开双向 KV 或路由到同一 D 之后结论才成立。
4. **只算带宽不算排队**：单请求的 6.6% 传输比乘以谷值并发很容易越过计算时间；要么多网卡聚合，要么限并发。
5. **把分块预填充当万能**：chunk 小于几百 token 时预填充算效下降、TTFT 变差；它和 PD 是互换关系不是替代关系，也不是免费的。

## 收尾与交叉引用

- 为什么分离、何时值得：回到 [为什么要分离]({{base}}/project/llm-inference/pd-why/) 与 [其他变形]({{base}}/project/llm-inference/pd-variants/)；
- 连接器怎么写、怎么配、失败怎么退：[vLLM 的 PD 实现]({{base}}/project/llm-inference/pd-vllm/)；
- 块多大、搬多久、怎么重叠：[KV 传输]({{base}}/project/llm-inference/pd-transport/)；
- 配比、排队与故障：[容量规划、调度与故障恢复]({{base}}/project/llm-inference/pd-capacity/)；
- 分块预填充与调度的完整机制：[调度器：连续批处理、分块预填充与抢占]({{base}}/project/llm-inference/scheduler/)；
- 前缀缓存的块哈希与淘汰：[前缀缓存]({{base}}/project/llm-inference/prefix-caching/)。
