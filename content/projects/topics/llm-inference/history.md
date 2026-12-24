---
title: 推理引擎的演进：从逐 token 循环到连续批处理
summary: 六代引擎各自补一块短板：等待、显存、两阶段冲突、带宽。理解这条线，才能判断一个新优化到底在解决什么问题。
points:
  - 朴素实现：一次请求一个循环，GPU 大半时间在等
  - 静态批处理：把请求拼成批，为什么还是浪费
  - Orca 与连续批处理：迭代级调度
  - PagedAttention 与 vLLM：把显存管起来
  - 之后的主线：分块预填充、前缀缓存、分离部署、投机解码
src: "[Orca（OSDI'22）](https://www.usenix.org/conference/osdi22/presentation/yu) · [PagedAttention（SOSP'23）](https://dl.acm.org/doi/10.1145/3600006.3613165) · [Sarathi-Serve（OSDI'24）](https://www.usenix.org/conference/osdi24/presentation/agrawal) · [Splitwise](https://arxiv.org/abs/2311.18677) · [DistServe](https://arxiv.org/abs/2401.09670) · [Mooncake（FAST'25）](https://arxiv.org/abs/2407.00079)"
verified: 2026-12-23
updated: 2026-12-24
math: false
ran: Python 3.14
see_also: [llm-inference/paged-attention, llm-inference/pd-why, llm-inference/scheduler, llm-inference/spec-basics, llm-inference/lab]
tags: [演进, 连续批处理, PagedAttention, 分块预填充, PD 分离, 投机解码]
---

## 每一步都在补前一版的短板

推理引擎这五年只做了一件事：**不断换掉浪费得最厉害的那一环**。看懂这条线，之后遇到任何新优化，都能问出同一个问题——它补的是哪块短板？

{{fig:history-timeline|六个里程碑的时间线：逐 token 循环、静态批处理、连续批处理、PagedAttention、分块预填充与前缀缓存、PD 分离与投机解码。}}

{{fig:history-wastes|五代引擎各自补的短板：等待、短板效应、显存碎片、两阶段冲突、带宽。}}

## 第一代：逐 token 循环

最朴素的实现：一个请求进来，跑一个循环，每步前向一次、采样一个 token，直到结束。

问题一眼可见：解码每步要把 16 GB 权重读一遍，却只算一个 token（见 [Roofline]({{base}}/project/llm-inference/roofline/)）。GPU 的算力几乎全闲着，带宽也没吃满——因为一次只服务一个请求。

## 第二代：静态批处理

既然一次读权重可以同时算多个 token，那就把请求拼成批。批大小 4，权重还是读一遍，算 4 个 token，吞吐立刻接近 4 倍。

但它有两个硬伤：

1. **长度不齐**：一个请求输出 30 个 token，另一个输出 500 个。短的早就结束了，槽位却要等长的那个跑完。
2. **形状固定**：批在开工时就定死了，中途不能加人。

{{fig:history-static-vs-continuous|同样 8 个请求、4 个槽位：静态批要 350 步、槽位利用率 52.5%；连续批只要 250 步、利用率 73.5%。}}

用代码把两种调度跑一遍，数字和图完全一致：

```python
REQS = [120, 40, 200, 30, 90, 60, 150, 45]
SLOTS = 4


def static_batching(reqs, slots):
    """静态批：拼满 slots 个才开工，整批一起结束。"""
    total, done = 0, 0
    for i in range(0, len(reqs), slots):
        batch = reqs[i:i + slots]
        total += max(batch)              # 整批要等最长的那个
        done += sum(batch)
    return total, done / (slots * total)


def continuous_batching(reqs, slots):
    """连续批：每一步重新组批，槽位空出来就补下一个请求。"""
    free = [0] * slots
    for length in reqs:
        k = min(range(slots), key=lambda i: free[i])
        free[k] += length
    return max(free), sum(reqs) / (slots * max(free))


t_s, u_s = static_batching(REQS, SLOTS)
t_c, u_c = continuous_batching(REQS, SLOTS)
print(f"静态批：{t_s} 步，槽位利用率 {u_s:.1%}")
print(f"连续批：{t_c} 步，槽位利用率 {u_c:.1%}")
print(f"同样 8 个请求，连续批少走 {t_s - t_c} 步（{(t_s - t_c) / t_s:.0%}）")

# 对照组：长度全一样时，两种调度没有差别
same = [100] * 8
t_s2, u_s2 = static_batching(same, SLOTS)
t_c2, u_c2 = continuous_batching(same, SLOTS)
print(f"长度全为 100：静态批 {t_s2} 步 / {u_s2:.0%}，连续批 {t_c2} 步 / {u_c2:.0%}")
print("连续批处理的收益来自「长度不齐」，不是来自「批」本身。")
```

```output
静态批：350 步，槽位利用率 52.5%
连续批：250 步，槽位利用率 73.5%
同样 8 个请求，连续批少走 100 步（29%）
长度全为 100：静态批 200 步 / 100%，连续批 200 步 / 100%
连续批处理的收益来自「长度不齐」，不是来自「批」本身。
```

## 第三代：连续批处理（Orca）

Orca（OSDI'22）把调度粒度从「一个请求」改成「一次迭代」：每一步前向之前重新组批，结束的请求立刻退出，waiting 队列里的请求立刻补进来。这一步把上面的 350 步压到 250 步。

它同时改了内核：变长批让注意力算子的形状每步都不同，Orca 用**选择性批处理**处理这个问题——把不能直接批的变长算子（如注意力）单独处理，其余算子照常组批。

代价：调度器每步都要重新算批，内核要支持变长形状，实现复杂度上了一个台阶。

### 为什么迭代级调度必须改内核

静态批里同批请求的形状大多整齐（解码阶段每个请求都只多 1 个 token）。到了迭代级调度，一个批里什么都有：只出 1 个 token 的解码请求、几百 token 的预填充段、刚上车的请求——**同一批里每个请求的 token 数与 KV 长度都不同**。

以三个请求 A（1 token）、B（3 token）、C（2 token）为例，一个批里共 6 个 token，两类算子的处境完全不同：

{{fig:history-orca-select|迭代级组批后的变长批：线性层 / MLP 能把 6 个 token 拼成一次 GEMM，注意力必须按每个请求各自的 KV 长度与 causal mask 分开调用。}}

- **线性层、MLP、逐元素算子**：每个 token 独立算，没有跨 token 依赖，把 6 个 token 摞成一个矩阵就行，形状只由总 token 数决定；
- **注意力**：每个请求的 KV 长度不同、causal mask 边界也不同，拼不成一个方阵，只能按请求分别调用，或者用支持变长索引的专用内核。

Orca 把这叫**选择性批处理**（selective batching）：能拼的算子照常拼批，不能拼的变长算子单独处理。这个拆分后来成了所有推理引擎的默认结构——vLLM 注意力后端里「按请求展开的 query 区间 + block table」就是它的工程版。代价同样直接：**批越大，注意力单独调用的次数越多**，小批时省下的是调度收益，大批时要用内核启动开销去换。

## 第四代：PagedAttention 与 vLLM

连续批处理解决了「等」，但没解决「显存」。当时的做法是给每个请求预留一块连续显存，大小按最大可能长度算——实际只用了很小一部分，碎片加预留把显存吃掉了大半，并发上不去。

vLLM（SOSP'23）用 PagedAttention 解决：把 KV cache 切成固定大小的块，用块表把逻辑顺序映射到物理块，注意力内核按块表寻址。效果是显存利用率大幅提升，论文报告在相同延迟下吞吐比当时的 SOTA 高 2–4 倍（口径：对比 FasterTransformer 与 Orca，论文摘要数据）。

这一步的意义不只是「省显存」：显存够用了，批才能开大；批开大了，前面三代攒下的吞吐优势才真正兑现。细节在 [PagedAttention]({{base}}/project/llm-inference/paged-attention/) 一页。

## 第五代：分块预填充与前缀缓存

到这里，「等」和「显存」都缓解了，新短板浮出水面：**预填充和解码挤在同一批里互相打架**。一个 32K 的提示词进来，它的一次前向会把这一批所有解码请求都卡住，ITL 出现尖峰。

Sarathi-Serve（OSDI'24）给出分块预填充：把长提示词切成小块，和解码请求混在同一批里逐步处理，让每一步的耗时可控。它缓解了冲突，但没有消除——两个阶段的资源画像终究不同。

同期另一条线是前缀缓存：多轮对话和系统提示词的 KV 可以直接复用，省下整段预填充。它把「算过的东西再算一遍」这笔浪费也砍掉了。

### 为什么分块预填充是「混批」，而不是「分离」的前奏

分块预填充常被当成 PD 分离的过渡方案，但它走的方向和分离相反：

- **混批**：预填充 chunk 与解码 token 留在**同一个批、同一次前向、同一张卡**上，只是把预填充切碎、按 token 预算排队。Sarathi-Serve（OSDI'24，arXiv 2403.02310）把它做成「无停顿调度」（stall-free batching）：新请求切成接近等大的 chunk 混进正在解码的批里，**不暂停任何已经在解码的请求**。论文口径是尾延迟约束下的服务容量：Mistral-7B 单张 A100 相对 vLLM 2.6×、Yi-34B 两张 A100 3.7×、Falcon-180B 配合流水线并行 5.6×。
- **分离**：把预填充与解码放到**不同资源池**，中间用网络搬 KV。它改的是空间布局，不是时间上的排布。

{{fig:history-mixed-vs-split|混批与分离对比：混批把两种 token 塞进同一步（时间上摊平），分离把两阶段拆成两个池（空间上拆开）；底部是这条线上的位置：Orca、PagedAttention、Sarathi、V1 重写、PD 与投机解码。}}

为什么说混批是前奏而不是终点？两者收益不完全重叠，但混批先落地、代价更小：

1. **先解决最疼的**：线上最先出问题的是长提示词把 ITL 拉出尖峰。混批只需要一个支持混批的注意力内核（vLLM 里是 `vllm/v1/attention/ops/chunked_prefill_paged_decode.py` 这类内核）加一条「解码优先吃预算」的调度规则，不新增进程或网络链路。
2. **规模到某个点才不划算**：混批里两阶段共享同一个步长。预填充想要大 token 预算与算力，解码想要小步长与带宽，两者对 `max_num_batched_tokens` 的最优值不同；池子越混这个矛盾越显眼。分离的独有收益是两个池可以各配并行度与副本数，代价是跨节点 KV 传输、容量配比与故障域，小规模摊不薄，见[为什么要分离]({{base}}/project/llm-inference/pd-why/)。
3. **两者可以叠**：分离之后，预填充池内部照样做分块预填充——混批不是被替代，而是被缩进单个池里。

这也解释了「先试分块预填充，再考虑分离」为什么是默认顺序：前者是一个内核加一条调度规则，后者是一整套系统。

### V0 的堆叠与 V1 的重写

这条演进线在引擎代码里留下了另一个教训：**能力可以叠，抽象会还债**。vLLM 的 V0 搭在「连续批处理 + PagedAttention」之上，之后分块预填充、前缀缓存、投机解码继续往上加，三处地方越补越别扭：

- 调度分预填充与解码两相，分块预填充走另一条路径，再叠前缀缓存与投机解码，分支爆炸；
- KV 块表会在请求生命周期里被回改（重复块改成指向旧块），抢占还有「换出到 CPU 再换回」这条数据通路；
- 分词、调度、输出处理、去分词全在一个对象里，多进程优化无处下手。

V1 的重写不是再次补短板，而是把 V0 的补丁收进一个抽象：调度器里不再有预填充/解码两相，每条请求只有 `num_computed_tokens` 与 `num_tokens_with_spec` 两个数，每步只让前者追上后者（分块预填充、前缀缓存、投机解码都成了同一个循环里的不同情况）；块表**只追加**、抢占**只重算**；输出处理搬到 API 进程，EngineCore 只交 token。代价写到别处：只追加意味着重复块要占显存到请求结束，只重算意味着被抢占的长请求会带来秒级尖峰。细节与源码位置见 [V1 架构重构]({{base}}/project/llm-inference/vllm-v1/)。

放回时间线：2022 年 Orca 把粒度从「请求」改成「迭代」，2023 年 PagedAttention 把显存管起来，2024 年 Sarathi-Serve 把两阶段混进同一个批，2025 年 V1 重写把前几代的特性收进统一调度，2025–26 年 PD 分离与投机解码在搭好的接口上继续加。**每一代补的短板是新的，抽象的债是旧的。**

## 第六代：PD 分离与投机解码

规模上去之后，剩下两块短板：

- **两阶段资源画像不同**：预填充吃算力、解码吃带宽，混在一台机器上必然有一方在等。Splitwise、DistServe、Mooncake 各自给出「预填充池 + 解码池 + KV 传输」的解法，在 [PD 分离]({{base}}/project/llm-inference/pd-why/) 一组展开。
- **解码每步只出一个 token**：带宽受限意味着读一遍权重只算一个 token 太亏。Medusa、EAGLE、MTP、DFlash、DSpark 走的是另一条路——**一次前向多出几个 token**，在 [投机解码]({{base}}/project/llm-inference/spec-basics/) 一组展开。

## 代价：引擎越来越复杂

每一代都在补短板，代价也都留下来了：

| 代际 | 解决的问题 | 留下的代价 |
| --- | --- | --- |
| 静态批 | 单请求浪费算力 | 短板效应、形状固定 |
| 连续批 | 短板效应 | 每步重新组批、变长内核 |
| PagedAttention | 显存碎片 | 块表、非连续寻址、换入换出 |
| 分块预填充 | 两阶段冲突 | 调度策略复杂、只是缓解 |
| PD 分离 | 两阶段干扰 | 跨节点 KV 传输、容量规划、故障面 |
| 投机解码 | 解码带宽受限 | 草稿模型、验证内核、接受率不稳定 |

所以选引擎时不要只看「支持什么」，还要看「为支持它付出了什么」——这也是本专题最后选型页的出发点。

## 常见误区

1. **以为连续批处理就是「动态批大小」。** 关键是每一步重新组批，而不是批大小可变。
2. **以为 PagedAttention 是「加速注意力」。** 它主要是显存管理，内核改动是为显存管理服务的。
3. **以为分块预填充能彻底解决两阶段冲突。** 它只是把冲突摊平，规模化之后仍要靠 PD 分离。
4. **以为新的一定全面更好。** PD 分离与投机解码都有明显的适用边界，小规模部署常常得不偿失。

下一步：进入 [vLLM 架构总览]({{base}}/project/llm-inference/vllm-arch/)，把这一页的每一步对回源码。
