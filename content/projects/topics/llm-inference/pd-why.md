---
title: 为什么要分离：预填充与解码的资源画像
summary: 预填充读一遍权重做 L 份运算（算力受限），解码每 token 读一遍权重（带宽受限）。混跑时预填充块会把每个解码 token 的间隔撑大，分块预填充只能把停顿切碎；分离换来独立资源池与稳定的 ITL，代价是 KV 要跨机搬、调度要配对、故障会互相牵连。有 RDMA 网络、提示词够长、P 与 D 都能成池时才值得拆。
points:
  - 两阶段的算力、带宽、延迟目标完全不同
  - 混在一起时互相干扰：分块预填充只是缓解
  - 分离后多出来的问题：KV 传输、调度、故障
  - 什么规模才值得分离
src: "[Splitwise](https://arxiv.org/abs/2311.18677) · [DistServe](https://arxiv.org/abs/2401.09670) · [Mooncake](https://arxiv.org/abs/2407.00079) · [Sarathi-Serve](https://arxiv.org/abs/2403.02310) · [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/) · [NVIDIA A100](https://www.nvidia.com/en-us/data-center/a100/) · [vLLM 调度配置源码](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [llm-inference/memory-ledger, llm-inference/pd-capacity, llm-inference/pd-vllm, llm-inference/roofline, llm-inference/scheduler, llm-inference/deepinfer-overview, llm-inference/ascend-pd, llm-inference/distserve]
tags: [PD 分离, 预填充, 解码, roofline, TTFT, TPOT]
---

## 先看一个具体场景：新请求把老请求卡住了

一台 8×H100 的机器用 TP=8 跑一个 70B、bf16 的模型，解码批里挂着 32 条请求，每条上下文 4096 token。不算预填充时，一步解码读一遍每卡 17.5 GB 的权重加上这批请求的 KV，按 3.35 TB/s 的 HBM 带宽算下限是 6.8 ms——这就是这一批里每个用户感受到的 token 间隔（TPOT）。

这时进来一条 8K token 的提示词。vLLM V1 默认开着分块预填充（`vllm/config/scheduler.py` 第 172 行 `enable_chunked_prefill: bool = True`），于是这条提示词不会被一口气算完，而是切成块，每步塞一块进当前批。问题在于：**这一步的耗时由块的大小决定，而不是由解码决定**。塞 256 个 token，这一步从 6.8 ms 变成 40.8 ms；塞 2048 个，变成 294 ms。批里那 32 条正在解码的请求，每个 token 都被拖住同样长的时间。

这不是 vLLM 的 bug，而是「两件事共用同一批、同一步」的必然结果。分块预填充把一次几百毫秒的停顿切成很多次几十毫秒的停顿（Sarathi-Serve 称之为 chunked-prefills 与 stall-free scheduling），对用户更友好，但没有、也不可能把停顿消掉。要彻底消掉，只剩一条路：让预填充和解码不在一张卡、一个批里——这就是 PD 分离（Prefill-Decode disaggregation）。

## 两阶段的资源画像

把一次请求拆成两段：预填充一次处理 $L$ 个提示词 token，产出首 token 和整段 KV；解码每步为每条请求处理 1 个 token，直到结束。它们的账单长得很不一样：

| 维度 | 预填充 | 解码 |
| --- | --- | --- |
| 一次喂多少个 token | $L$（整段提示词） | 每条请求 1 个 |
| 瓶颈 | 算力（$L$ 够长时） | HBM 带宽（批不够大时） |
| 关键指标 | TTFT（首字延迟） | TPOT / ITL（每个 token 的间隔） |
| 显存里的 KV | 算完就可以走 | 全程驻留，直到请求结束 |
| 并行偏好 | 长上下文要序列并行 / 大 TP | 大 TP + 大 batch 摊薄权重读取 |

### 用 roofline 把两件事量出来

roofline 的拐点 = 峰值算力 ÷ 峰值带宽。按 NVIDIA 公开规格：H100 SXM 的 bf16 稠密算力 989 TFLOPS、HBM3 带宽 3.35 TB/s，拐点约 295 FLOP/byte；A100 80GB SXM 是 312 TFLOPS / 2.04 TB/s，拐点约 153（Splitwise 表 I 记 HBM 带宽 3352 / 2039 GBps，与厂商规格一致）。

一个 70B 级模型（80 层、8 个 KV 头、128 维、bf16）每 token 的 KV 是 $2 \times 80 \times 8 \times 128 \times 2 = 327680$ 字节，正好 320 KiB。把它代进两阶段的算术强度：

- **预填充**：读一遍权重（140 GB），做 $L$ 份运算，算术强度 $\approx \frac{2PL}{2P + 320\,\text{KiB} \cdot L}$。$L=4096$ 时约 4057，远在拐点右侧；$L=128$ 时只有 128，掉到 A100 拐点以下——**短提示词的预填充并不算力受限**，这是一个常见误读。
- **解码**：每步 $B$ 条请求各 1 个 token，读一遍权重加 $B$ 份 KV，算术强度 $\approx \frac{2PB}{2P + B \cdot 320\,\text{KiB} \cdot S}$。$S=4096$ 时，$B=1$ 只有 1.0，$B=32$ 约 24.5，$B=64$ 约 39.7——**批越大越往拐点靠，但要把批开到几百条才追得上拐点**。

{{fig:pd-why-roofline-two-phase|同一条请求的两个阶段在 A100 / H100 的 roofline 上各站一边：解码远在带宽受限区，长提示词预填充远在算力受限区，短提示词在两者之间。}}

算一遍更清楚：

```python
# 70B 级模型：80 层、8 个 KV 头、128 维、bf16；H100 SXM 与 A100 80GB SXM 的公开规格
P, L, Hkv, d, b = 70e9, 80, 8, 128, 2
kv_tok = 2 * L * Hkv * d * b                      # 每 token 的 KV 字节数（K 和 V 各一份）
ridge = {"A100": 312e12 / 2.04e12, "H100": 989e12 / 3.35e12}   # bf16 稠密算力 ÷ HBM 带宽

def ai_prefill(length):          # 一次处理 L 个 token：读一遍权重，做 L 份运算
    return 2 * P * length / (2 * P + kv_tok * length)

def ai_decode(batch, seq):       # 每步 B 个 token：读权重，再读 B 份 KV
    return 2 * P * batch / (2 * P + kv_tok * batch * seq)

print("每 token KV: %.0f KiB" % (kv_tok / 1024))
print("拐点 FLOP/byte:", {k: round(v) for k, v in ridge.items()})
print("预填充 L=128 / 4096 的算术强度: %.0f / %.0f" % (ai_prefill(128), ai_prefill(4096)))
print("解码 S=4096，B=1 / 32 / 64 的算术强度: %.1f / %.1f / %.1f"
      % (ai_decode(1, 4096), ai_decode(32, 4096), ai_decode(64, 4096)))
```

```output
每 token KV: 320 KiB
拐点 FLOP/byte: {'A100': 153, 'H100': 295}
预填充 L=128 / 4096 的算术强度: 128 / 4057
解码 S=4096，B=1 / 32 / 64 的算术强度: 1.0 / 24.5 / 39.7
```

!!! hint "为什么解码的算术强度这么低"
    解码一步对每条请求只做 1 个 token 的矩阵乘：算力是 $O(B)$，要读的权重却是固定的 140 GB（按 TP 分到各卡），KV 读量又随上下文 $S$ 线性长。批 $B$ 小的时候几乎全部时间花在读权重上；批大了算力才顶上来，但读 KV 的量也在长。所以「解码快不快」主要由显存带宽和批大小决定，不是由算力决定。

### 延迟目标也不同

预填充要的是 **TTFT**（首字延迟），一次长提示词的预填充可能几百毫秒甚至几秒，用户能忍；解码要的是 **TPOT / ITL**（token 间隔），几十毫秒量级，用户每时每刻都在感受。混在一个批里，调度器只有两种选择：优先预填充，解码的 ITL 破线；优先解码，预填充排队，TTFT 破线。DistServe 的论文把这个叫 prefill-decoding interference，并顺便指出它还**把两阶段的并行方案绑在一起**：解码要的是摊薄权重带宽的并行度，长上下文预填充要的是能切序列的并行度，一套 TP 配置不可能同时最优。

## 混跑时互相干扰到什么程度

把上面那几个数字放进一个步长模型里：一步的耗时 = max(算力项, 带宽项)。算力项按 $2 \cdot (P/8) \cdot (C + B) / F_{\text{GPU}}$，带宽项按 $(W + (B\,S + C)\,k_{\text{GPU}}) / BW_{\text{GPU}}$，其中 $C$ 是这一步混进来的预填充块大小。

{{fig:pd-why-interference|8×H100 上 70B 模型的混跑步长：塞进来 256 个预填充 token 就有 40.8 ms，2048 个是 294 ms；要让 TPOT 守住 50 ms，每块只能切到约 300 token。}}

```python
# 8×H100（TP=8）、70B、bf16：每卡权重 17.5 GB、KV 每 token 40 KiB、算力 123.6 TFLOPS、带宽 3.35 TB/s
P, kv, F, BW = 70e9, 327680, 989e12 / 8, 3.35e12
W = 2 * P / 8
kv_g = kv / 8
B, S = 32, 4096

def step_ms(chunk):
    compute = 2 * (P / 8) * (chunk + B) / F              # 预填充块 + 解码 token 的算力项
    memory = (W + (B * S + chunk) * kv_g) / BW            # 读权重 + 读/写 KV 的带宽项
    return max(compute, memory) * 1e3

print("纯解码一步: %.1f ms" % step_ms(0))
for c in (64, 128, 256, 304, 512, 2048, 8192):
    print("块=%5d → %.1f ms" % (c, step_ms(c)))
steps_64k = -(-64 * 1024 // 256)
print("64k 提示词按 256/块: %d 步 × %.1f ms ≈ %.1f s（TTFT 的量级）" % (steps_64k, step_ms(256), steps_64k * step_ms(256) / 1000))
```

```output
纯解码一步: 6.8 ms
块=   64 → 13.6 ms
块=  128 → 22.6 ms
块=  256 → 40.8 ms
块=  304 → 47.6 ms
块=  512 → 77.0 ms
块= 2048 → 294.4 ms
块= 8192 → 1164.2 ms
64k 提示词按 256/块: 256 步 × 40.8 ms ≈ 10.4 s（TTFT 的量级）
```

几个能直接读出来的结论：

1. **每个预填充 token 的算力时间约 0.142 ms**（2 × 8.75e9 ÷ 123.6e12），1000 个就是约 142 ms。纯解码那一步的算力项是 4.5 ms、带宽项是 6.8 ms，而每混进一个预填充 token 算力项就加 0.142 ms、带宽项几乎不动——所以块只要超过约 16 个 token，这一步就从带宽受限翻转成算力受限。
2. **分块预填充是换，不是省。** 把块压到 256 个 token，ITL 上限约 41 ms；代价是 64K 提示词要 256 步、TTFT 的量级变成 10 s。块压到 64 个 token，ITL 只有 13.6 ms，但同样 64K 提示词要 1024 步。
3. **突发流量时更糟。** 多来几条长提示词时，调度器为了不让它们饿死，会在一批里同时塞预填充块，这时解码的 ITL 会连续多步被撑大，而不是偶尔一次。
4. vLLM 里还有 `max_num_batched_tokens` 与 `long_prefill_token_threshold`（默认 0，即不限制）这些旋钮，但它们的本质都是在「每步能塞多少预填充」与「解码 ITL」之间调交易——不可能两边都要。

!!! warning "陷阱：以为「分块预填充就够了」"
    分块预填充让**长提示词不会把一次解码停顿到几秒**，这在单机、中等负载下确实够用。但只要业务承诺了 TPOT 的 P99，而流量里又有长提示词，块大小就必须压得很小，TTFT 会明显变长；反过来把块放大换 TTFT，TPOT 就守不住。这个矛盾在单池里无解，只能靠分离去解。

## 分离之后多出来的问题

把两阶段放到不同机器上，换来的是两个独立的池子：P 池只算提示词、看 TTFT；D 池只做解码、看 TPOT。代价马上出来三笔：

**第一笔：KV 必须跨机搬。** 预填充产出的 KV 体积是 $L \times 320$ KiB（70B、bf16）。8192 token 的提示词就是 2.5 GiB。它必须在解码开始前到达 D 卡——要么整块传完再开解，要么预填充边算边传、按层/按块就绪就传。

{{fig:pd-why-when|KV 传输时间（绿）与预填充算力时间（黄）的量级对比：50 GB/s 的单卡 IB 把 1.25 GiB 传完要 27 ms，相对 580 ms 的预填充只是零头；换成 25 GbE 就是 430 ms，比不算还慢。}}

```python
# KV 传输时间 vs 预填充算力时间（70B、bf16、8×H100）
for length in (512, 1024, 4096, 8192):
    kv_bytes = length * 327680
    prefill_ms = 2 * 70e9 * length / 989e12 * 1e3      # 100% MFU 的理想值
    t50 = kv_bytes / 50e9 * 1e3                        # 单卡 400 Gb/s ≈ 50 GB/s
    t25 = kv_bytes / 25e9 * 1e3                        # 单卡 200 Gb/s ≈ 25 GB/s
    t_eth = kv_bytes / 3.1e9 * 1e3                     # 25 GbE ≈ 3.1 GB/s
    print(f"L={length:4d}  KV={kv_bytes/1024**3:.2f} GiB  预填充={prefill_ms:6.0f} ms  "
          f"传输@50={t50:5.1f} ms  @25={t25:5.1f} ms  25GbE={t_eth:6.0f} ms")
```

```output
L= 512  KV=0.16 GiB  预填充=    72 ms  传输@50=  3.4 ms  @25=  6.7 ms  25GbE=    54 ms
L=1024  KV=0.31 GiB  预填充=   145 ms  传输@50=  6.7 ms  @25= 13.4 ms  25GbE=   108 ms
L=4096  KV=1.25 GiB  预填充=   580 ms  传输@50= 26.8 ms  @25= 53.7 ms  25GbE=   433 ms
L=8192  KV=2.50 GiB  预填充=  1160 ms  传输@50= 53.7 ms  @25=107.4 ms  25GbE=   866 ms
```

这张账上还有两个容易被忽略的项：

- **尾巴落在关键路径上。** Splitwise 的实测是：把 KV 传输和预填充计算重叠之后，非重叠的尾巴在 A100 集群约 8 ms、H100 集群约 5 ms。它只影响**第二个 token** 的到达时间，但正好落在 TPOT 的第一次测量里。
- **带宽是一个硬门槛。** 传输量随 $L$ 线性长，而预填充时间也随 $L$ 线性长（算力受限区），所以二者的比值大致是常数：单卡 50 GB/s 时约 5%，25 GB/s 时约 10%，25 GbE 时约 75%。没有 RDMA 网络，搬 KV 的收益会被传输吃掉。更详细的传输介质对比在 [KV 传输]({{base}}/project/llm-inference/pd-transport/) 一页。

**第二笔：调度要重新设计。** 混跑时只有一个队列；分离后要回答一串新问题：新请求配给哪台 P、哪台 D？配对要不要同时定（Splitwise 说是，这样才能把传输和预填充重叠）？P 池排队长还是 D 池排队长，新请求该等还是拒（Mooncake 的做法是预计 TTFT 超了就返回 429）？P 与 D 的机器比例按什么定——Splitwise 的模拟里，coding 负载 70 RPS 的最优点竟然是 27 台 P 配 3 台 D？池子比例的定量方法放在 [容量规划]({{base}}/project/llm-inference/pd-capacity/)；本组的 [Splitwise]({{base}}/project/llm-inference/splitwise/)、[DistServe]({{base}}/project/llm-inference/distserve/)、[Mooncake]({{base}}/project/llm-inference/mooncake/) 三页分别展开三种调度思路。

**第三笔：故障不再局部。** 混跑时一台机器挂了只影响它自己的批；分离后预填充完成、KV 在 P 机显存里、D 机还没取走时 P 机挂了，或者 D 机挂了，前面那份预填充就白算了。DistServe 在论文里明确说它**没有实现抢占与容错**，并指出两池依赖会带来故障传播：一个解码实例故障可能牵连映射到它的多个预填充实例。Mooncake 的应对是把 KV 放进跨机的 KVCache 池（CPU DRAM / SSD）并做副本，代价是引入一套带元数据与淘汰策略的分布式缓存。

{{fig:pd-why-split-architecture|左边混跑是一份连续的批，右边分离成两套资源池加一条 KV 通路；拆开之后多出来的三件事——调度、传输、故障——是后面每一页要面对的工程债。}}

## 什么规模才值得分离

分离不是「更先进所以更好」，它是一笔交换：**用网络搬运与调度复杂度，换两池各自的最优配置**。下面几条是判断门槛（后三条是经验规则，不是论文结论，标为量级估计）：

1. **有 RDMA 级网络。** IB 或 RoCE 能给到单卡 25–50 GB/s；只有 25 GbE 时传输占预填充时间的比例到 75% 量级，分离基本不划算。
2. **提示词够长、P 的算力受限区存在。** 如果平均提示词只有几十上百 token，预填充本来就不是算力受限，拆出去只多了搬运和配对；这类负载更应该做缓存复用与路由（[缓存感知路由]({{base}}/project/llm-inference/pd-alternatives/)）。
3. **TPOT 的承诺很紧、或者有长提示词与长输出混在一个流量里。** 这正是 DistServe 和 Mooncake 的共同动机：SLO 紧、长上下文请求多。
4. **集群足够大，P 与 D 都能成池（量级估计）。** Splitwise 的模拟里 P:D 可以到 9:1，DistServe 的实测用了 32 张 A100。经验上，单机 8 卡直接拆会因比例失衡与碎片化吃亏，通常要到两台以上的同构节点、几十卡的规模，才有调比例与冗余的余地。
5. **有可复用的前缀。** Mooncake 的 KVCache 池与 L-Eval 上 +40% 的吞吐都说明：长系统提示词、RAG 文档块、多轮对话前缀这些能被缓存复用的负载，分离 + 缓存池的收益最大。
6. **团队能接住三笔新债。** 会算比例、会监控 KV 传输、会处理 P/D 故障隔离。如果只有一两个人维护，单池 + 分块预填充 + 前缀缓存往往是更稳的选择。

!!! example "算例：什么时候不要拆"
    8 卡 H100、TP=8、70B、bf16，平均提示词 1K token、平均输出 200 token、峰值解码并发 48。混跑时纯解码步长约 8 ms（B=48、S 约 2K–10K 不等，按带宽估算），每块预填充 256 token 带来约 40 ms 的步长；如果 TPOT SLO 是 100 ms（P99），分块预填充已经够用。拆成 4P+4D 的话，P 池在低峰期大部分时间闲置，D 池还得为长尾请求预留 KV，显存利用率反而下降。这一例里不拆更好；等并发上到几百条、或提示词普遍到 8K 以上，再拆。

## 本组的路线

- [Splitwise]({{base}}/project/llm-inference/splitwise/)：机器池 + 两级调度 + 单边 put 的 KV 传输，回答了「怎么把两阶段拆到不同机器、怎么配机器」。
- [DistServe]({{base}}/project/llm-inference/distserve/)：把「并行度」也解耦，按 SLO 达成率定义每卡 goodput，回答了「怎么给每个阶段挑并行方案、怎么放」。
- [Mooncake]({{base}}/project/llm-inference/mooncake/)：把 KVCache 中心化成跨机资源池，调度器按前缀命中预测 TTFT，过载时提前拒绝，回答了「集群级、Kimi 真实流量下怎么做」。
- [其他变形]({{base}}/project/llm-inference/pd-variants/)：Tetris（长上下文序列并行）、NVIDIA Dynamo，以及部分分离、弹性分离、跨集群分离。
- 实现与传输、容量、替代方案放在下半组：[vLLM 的连接器家族]({{base}}/project/llm-inference/pd-vllm/)、[KV 传输]({{base}}/project/llm-inference/pd-transport/)、[容量规划]({{base}}/project/llm-inference/pd-capacity/)、[替代方案]({{base}}/project/llm-inference/pd-alternatives/)。

如果要先补一件事，建议是 [Roofline]({{base}}/project/llm-inference/roofline/) 与 [显存账本]({{base}}/project/llm-inference/memory-ledger/)：本页所有的「谁受限」都从这两个账本出发。
