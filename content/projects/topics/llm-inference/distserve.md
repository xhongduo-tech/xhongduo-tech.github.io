---
title: DistServe：解耦部署与 SLO 感知调度
summary: DistServe（OSDI'24）把预填充与解码放到不同 GPU 上，顺带把两阶段的并行度、实例数与放置一起解耦：以 TTFT/TPOT 的 SLO 达成率为约束，搜索每个阶段的并行方案并复制到目标到达率。运行时用 FCFS + token 预算批 + 解码端拉 KV；论文在 32×A100 上报告相对 vLLM 2.0×–4.6× 请求率、最多 7.4× 请求率或 12.6× 更紧 SLO，代价是需要画像与重规划，且未做抢占与容错。
points:
  - 两阶段各自的并行度可以不同
  - 以 SLO 为目标的自动扩缩
  - 与 Splitwise 的差别
src: "[DistServe (arXiv 2401.09670)](https://arxiv.org/abs/2401.09670) · [vLLM](https://github.com/vllm-project/vllm) · [NVIDIA A100](https://www.nvidia.com/en-us/data-center/a100/) · [Splitwise](https://arxiv.org/abs/2311.18677)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [llm-inference/mooncake, llm-inference/pd-capacity, llm-inference/pd-why, llm-inference/splitwise, llm-inference/pd-variants]
tags: [DistServe, PD 分离, goodput, SLO, 放置算法, 并行度]
---

## 问题：混跑不只是互相干扰，还把并行方案绑死了

[为什么分离]({{base}}/project/llm-inference/pd-why/) 那一页说了混跑的第一个问题：预填充块会把解码的 ITL 撑大。DistServe（arXiv 2401.09670，OSDI'24，作者来自北大、StepFun、UCSD）指出第二层问题：**混跑没有单独的「阶段」，所以并行方案也只有一套。**

他们在两个 A100 上跑 66B 的模型，分别用 intra-op（张量并行）与 inter-op（流水线）两种策略，测同一批到达率下的平均 TTFT：低到达率时 intra-op 更好，到达率一高，inter-op 反超。为什么？预填充是算力受限的，跨卡切层后变成 M/D/1 式排队，批种变多，GPU 利用率能更高。同一篇论文里，解码阶段的偏好完全不同：它吃显存带宽，要的是「用大 TP 摊薄每卡权重读取」与「大 batch」。一套并行配置不可能同时满足两种偏好——DistServe 的第一刀就砍在这里。

他们的目标函数也不是「最大吞吐」，而是**每卡 goodput**：在 TTFT 与 TPOT 两个 SLO 都满足（论文设 90% 达成率）的前提下，每张 GPU 每秒能服务多少请求。这个指标直接对应每请求成本。论文给的动机例子（Figure 1，OPT-13B、单 A100、90% 达成率）：混跑时每卡 goodput 约 1.6 rps；拆开后单卡只做预填充是 5.6 rps、只做解码是 10 rps；按 2 卡 P + 1 卡 D 配，整组能到 10 rps，摊到每卡 3.3 rps，是混跑的 2.1 倍。

{{fig:distserve-goodput|论文 Figure 1 的算例：混跑 1.6 rps/卡，拆开后单卡 5.6（P）与 10（D）；2P+1D 摊到每卡 3.3 rps，是混跑的 2.1 倍。}}

## 把什么拆开：实例、并行度、放置

DistServe 拆的是**实例**：一类实例只跑预填充（prefill instance），一类只跑 decoding（decoding instance）。同一类里可以有多个副本，不同类之间完全不共享 GPU。由此得到三个可以分开优化的东西：

1. **每个阶段自己的并行方案。** 阶段内部可以选 TP（intra-op）、PP（inter-op）或组合，切多少卡由搜出来的最优决定，而不是全局一套。
2. **每个阶段的实例数。** $n = \lceil R / \text{goodput}_p \rceil$、$m = \lceil R / \text{goodput}_d \rceil$。
3. **两阶段的放置位置。** 实例放在哪些节点上，要考虑集群的节点亲和度（节点内带宽 vs 跨节点带宽）。

**放置算法按集群带宽分两种**（论文 §4.1 / §4.2）：

- **高节点亲和集群（有 IB）**：跨节点传 KV 的开销可以忽略（论文的说法是 negligible），那么两阶段各自找好自己的最优并行配置后，用复制去凑目标速率即可。求解时枚举并行配置，用模拟算 SLO 达成率，再二分找最大 goodput，复杂度 $O(N M^2)$（$N$ 是每实例节点数上限、$M$ 是每节点 GPU 数）。
- **低 node 亲和集群（如论文实测的 25 Gb/s 跨节点）**：跨节点搬 KV 不能忽略，放置要尽量把 prefill 与 decoding 实例塞进同一节点或尽量少的跨节点边，同时不破坏 SLO。

{{fig:distserve-placement|放置三要素：先给 prefill 与 decoding 各找并行配置与实例数，再根据节点亲和度决定把实例放在哪些节点；负载画像变了就重规划。}}

为什么低亲和集群要如此小心？因为 OPT 系列是标准 MHA，KV 很大。算一下就明白了：

```python
import math
# （1）论文 Figure 1 的条件：OPT-13B、单 A100、90% SLO 达成
g_coloc, g_p, g_d, R = 1.6, 5.6, 10.0, 10.0
n_p, n_d = math.ceil(R / g_p), math.ceil(R / g_d)
overall = R / (n_p + n_d)
print(f"达到 {R:.0f} rps 需要：P 实例 {n_p} 个、D 实例 {n_d} 个 → 摊到每卡 {overall:.2f} rps")
print(f"相对混跑单卡 {g_coloc} rps 的倍数：{overall / g_coloc:.2f}×")
print(f"拆开后的「调和」上限 {1 / (1 / g_p + 1 / g_d):.2f} rps（混跑是 {g_coloc} rps）")

# （2）为什么低节点亲和集群要少跨节点：OPT 是 MHA，KV 很大（fp16，头维 128）
for name, layers, heads in [("OPT-13B", 40, 40), ("OPT-66B", 64, 72), ("OPT-175B", 96, 96)]:
    kv = 2 * layers * heads * 128 * 2
    vol = 512 * kv
    print(f"{name}: 每 token KV {kv / 1024:.0f} KiB；512 token 的 KV {vol / 1024**3:.2f} GiB"
          f" → 25 Gb/s（约 3.1 GB/s）要 {vol / 3.125e9 * 1e3:.0f} ms")
```

```output
达到 10 rps 需要：P 实例 2 个、D 实例 1 个 → 摊到每卡 3.33 rps
相对混跑单卡 1.6 rps 的倍数：2.08×
拆开后的「调和」上限 3.59 rps（混跑是 1.6 rps）
OPT-13B: 每 token KV 800 KiB；512 token 的 KV 0.39 GiB → 25 Gb/s（约 3.1 GB/s）要 134 ms
OPT-66B: 每 token KV 2304 KiB；512 token 的 KV 1.12 GiB → 25 Gb/s（约 3.1 GB/s）要 387 ms
OPT-175B: 每 token KV 4608 KiB；512 token 的 KV 2.25 GiB → 25 Gb/s（约 3.1 GB/s）要 773 ms
```

这就是为什么论文说「新模型用 GQA / MQA 后 KV 变小，DistServe 表现会更好」：它把传输开销放在明面上承认了，并且把跨节点带宽当成放置算法的输入。

## KV 怎么传：prefill 存着，decoding 来拉

DistServe 的 KV 传输方案和 Splitwise 很不一样，它是**拉式（pull）**：

- prefill 实例算完 prompt 后，KV 留在自己的显存里不动，把请求的元信息交给中央控制器即可；然后它马上可以去算下一个 prompt。
- decoding 实例在要启动某个请求时，主动从对应的 prefill 实例拉 KV（论文用 CUDA IPC / 跨机传输，取决于放置），拉完立刻进入连续批。
- 这样做的目的是**给突发流量做缓冲**：push 模式下，一批请求同时完成预填充会把大量 KV 同时推进 decoding 实例的显存，很容易把它打满；pull 模式下，prefill 实例的显存天然就是队列缓冲。

代价也要说清楚：prefill 实例在「算完」与「被拉走」之间要占着显存，于是它的 KV 并发量成了新的容量约束；如果 decoding 池满，KV 会在 prefill 实例里堆。这个账在 [容量规划]({{base}}/project/llm-inference/pd-capacity/) 里展开。

论文还给了通信开销的结论：在现代 GPU 集群里，只要放置得当，分离带来的中间态传输开销**不可观**（insubstantial）；他们实测的集群跨节点只有 25 Gb/s，所以主力实验用了低节点亲和的放置算法，而高亲和（IB）的情景靠模拟评估。

## 调度怎么做：FCFS + token 预算批 + 周期性重规划

DistServe 的运行时与调度写得很朴实（论文 §4.3），没有花哨的优先级，但有几个为分离专门加的细节：

1. **中央控制器，FCFS 下发。** 所有请求先到一个集中控制器：预填充派给「队列最短」的 prefill 实例，解码派给「负载最低」的 decoding 实例。
2. **按 token 数凑批，减少流水线气泡。** 预填充与解码实例里，批的执行时间由批内新增 token 数决定。对每个模型/GPU 预先画像出 $L_m$（单条序列就能打满 GPU 的长度；OPT-13B / A100 上约 512 token）：预填充批的总序列长度凑到接近 $L_m$（短请求打包，长请求单独调度）；解码实例则把 $L_m$ 设为最大批大小。
3. **解码端拉 KV**（上一节）：把突发做成 prefill 端的排队缓冲，两池各跑各的节奏。
4. **周期性重规划。** 负载画像器盯平均输入/输出长度、平均到达率等参数；发现明显偏移就重跑放置算法（论文说秒级），再重载权重（分钟级）。这个节拍比真实负载变化（小时级）快得多。

{{fig:distserve-sched|DistServe 运行时：一个中央控制器 FCFS 派发；prefill 批按 token 数凑到 L_m；KV 留在 prefill 端，由 decoding 实例按需拉；画像变了就重规划。}}

!!! warning "它没做什么"
    论文明确列出两件没做的事：**抢占**与**容错**。FCFS 会在预填充阶段出现「护航效应」（长请求堵住短请求）；两池互相依赖带来故障传播——一个解码实例挂了，可能牵连映射到它的多个预填充实例。论文把两者列为未来工作。

## 收益来自哪里

**第一，消掉干扰，换到独立的 SLO 空间。** 拆开后，解码实例里永远没有预填充块，ITL 只由批大小与显存带宽决定；预填充实例也不再看解码的脸色。于是「TTFT 紧、TPOT 也紧」的应用第一次可以同时满足两端，而不必靠超配。

**第二，并行度也解开。** 预填充实例可以选它自己的 TP/PP 与卡数，解码实例选另一套；这是「每卡 goodput」能涨的主要来源之一——论文的消融分析里，两阶段分别选并行方案带来的收益单独成立。

**第三，规模收益来自「以 SLO 达成率为目标」而不是「以吞吐为目标」。** 混跑时只有更紧的那个 SLO 起作用，另一个的余量被浪费；拆开后每个池各自贴着 SLO 跑。上页算例里 1.6 → 3.3 rps/卡 就是这个道理。

论文的结果（口径如下）：

- 摘要：在多种流行 LLM、应用与延迟约束下，**最多 7.4× 请求率，或 12.6× 更紧的 SLO**，同时 90% 以上请求满足延迟约束；相对 vLLM 的对比是 4.3× 请求率与 12.6× 更紧 SLO。
- 端到端实验：32 张 A100-80GB（4 节点 × 8 卡，节点内 NVLink，跨节点 25 Gb/s）、OPT-13B / 66B / 175B、FP16、MHA；在 ShareGPT 的聊天场景里，相对 vLLM 可持续 **2.0×–4.6×** 的请求率。
- 论文的基线包括当时最好的连续批处理系统，以及「拆开但用另一套并行」的对照。

## 代价与失败模式

1. **依赖画像与重规划。** 并行方案与实例数来自对模型、GPU、输入输出分布的画像；分布变了要重规划、要重载权重。突发尖峰期间重规划来不急，只能靠余量。
2. **FCFS 的护航效应。** 长提示词会堵住在它后面的短提示词；论文自己承认需要抢占类策略，但没实现。
3. **跨节点带宽限制放置。** 25 Gb/s 下 MHA 模型的 KV 传输要几百毫秒量级（上面的复算），所以低亲和集群里两阶段被迫挤在同一节点，等于「拆了个没完全拆」，收益打折；只有 IB 集群才能自由放置。
4. **故障传播。** 拆开后两池有依赖：decoding 实例在等 prefill 的 KV，或者 prefill 的 KV 等不到 decoding 来拉，出错会牵连。论文的观察是：复制的混跑系统里一个副本挂掉不影响其他副本，而分离系统里不行。
5. **每一端都可能成为瓶颈。** 若 P 池把解码端当「汇」，解码端满时 KV 只能在 P 端堆；若 D 池按当前负载派发，突发请求仍然会排队。比例定错了，一池排队、一池空闲。

## 与 Splitwise 的差别

{{fig:distserve-vs-splitwise|两篇论文的六项对照：拆分单位、优化目标、并行度、调度、KV 传输、评价方式。}}

| 维度 | Splitwise（2023-11） | DistServe（2024-01） |
| --- | --- | --- |
| 拆分单位 | 机器池（配整机） | 实例组（可跨节点，按 GPU 数配） |
| 优化目标 | 吞吐 / 成本 / 功耗 | SLO 达成率约束下的每卡 goodput |
| 并行度 | 同构池内同一套 | 两阶段分别选 intra-op / inter-op 与并行度 |
| 调度 | CLS 配对 + MLS 批处理 + 混合池 | 中央控制器 FCFS + token 预算批 + 重规划 |
| KV 传输 | IB 单边 put，与 prompt 计算重叠（推） | prefill 端保留，decoding 端按需拉（拉） |
| 评价方式 | 事件驱动模拟器 + 生产 trace | 32×A100 实测 + 模拟（高/低节点亲和） |

一句话概括两者的位置：Splitwise 先证明了「机器可以分池、比值可以搜」；DistServe 接着把「并行度也能解耦」与「按 SLO 算每卡成本」补齐，并给了真实集群数据。两者的 KV 传输一个偏「推」一个偏「拉」，没有绝对优劣：推的开销藏在预填充里，拉把突发压力留在 prefill 显存里。今天 vLLM 的连接器两种都支持，见 [vLLM 的 PD 实现]({{base}}/project/llm-inference/pd-vllm/)。

## 下一步

- 把 KV 变成跨机可调度资源、在过载场景下做预测式拒绝的是 [Mooncake]({{base}}/project/llm-inference/mooncake/)。
- 固定比例之后的碎片、扩缩容与路由，放到 [容量规划]({{base}}/project/llm-inference/pd-capacity/)；不拆也能缓解的办法放到 [替代方案]({{base}}/project/llm-inference/pd-alternatives/)。
