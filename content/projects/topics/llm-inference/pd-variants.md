---
title: 其他变形：TetriInfer、Tetris、Dynamo 与混合形态
summary: 把「分离」当坐标轴，右边还有几种变形：TetriInfer 最早把批内干扰量化出来，并给出「分块 + 分离 + 角色可翻转 + 预测式调度」这具骨架；长上下文系统 Tetris 把一条提示词按块分给不同大小的 SP 组；NVIDIA Dynamo 不是引擎，是把角色化 worker、KV 感知路由、NIXL 与 SLA 规划器编排在现有引擎外面的那一层；混合形态则包括部分分离（EPD）、弹性分离（混合池 / 动态比例 / 自动扩缩）与跨集群分离，最后给一张 8 种形态的对照表。
points:
  - TetriInfer 与 Tetris 的做法与目标
  - NVIDIA Dynamo 的定位
  - 部分分离、弹性分离、跨集群分离
  - 各变形的对照表
src: "[TetriInfer (arXiv 2401.11181)](https://arxiv.org/abs/2401.11181) · [Tetris (arXiv 2511.06247)](https://arxiv.org/abs/2511.06247) · [NVIDIA Dynamo 文档](https://docs.nvidia.com/dynamo/latest/) · [Dynamo 分离式服务](https://docs.nvidia.com/dynamo/latest/knowledge-base/modular-components/router/disaggregated-serving) · [Dynamo Planner](https://docs.nvidia.com/dynamo/latest/knowledge-base/modular-components/planner/overview) · [vLLM-Ascend EPD 文档](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/feature_guide/epd_disaggregation.md) · [LMCache](https://github.com/LMCache/LMCache)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [llm-inference/pd-why, llm-inference/splitwise, llm-inference/distserve, llm-inference/mooncake, llm-inference/pd-vllm, llm-inference/pd-capacity, llm-inference/ascend-pd]
tags: [TetriInfer, Tetris, Dynamo, EPD, 弹性分离, 跨集群, 混合形态]
---

## 先把坐标轴说清楚

前四页讲了三种「论文里的变形」：[Splitwise]({{base}}/project/llm-inference/splitwise/) 拆机器池、[DistServe]({{base}}/project/llm-inference/distserve/) 拆实例与并行度、[Mooncake]({{base}}/project/llm-inference/mooncake/) 把 KVCache 做成跨机资源池。它们回答的是「预填充与解码怎么拆」。这一页换一个视角：**把「拆到什么程度、拆完之后还动什么」当坐标轴**，你会看到几种被单独起过名字的变形。

{{fig:pd-variants-spectrum|分离程度谱：从左到右共享的硬件越来越少、多出来的工程越来越多；不同名字的变形都能落在这条谱上的某个位置。}}

这篇先讲三个被点名的系统（TetriInfer、Tetris 与 Dynamo），再讲「部分分离 / 弹性分离 / 跨集群分离」三族常见做法，最后给对照表。

## 最早的分离式系统之一：TetriInfer

TetriInfer（arXiv 2401.11181）常被当成「分块预填充的论文」，但它真正的贡献是先把**干扰**量化出来，再据此决定拆什么。论文 Related Work 里写明它与 Splitwise 是同期工作（concurrent to Splitwise）。

### 先把干扰量出来

论文第 2.2 节在真实测试床上混跑不同长度的请求，给出的数字比「预填充卡算力、解码卡带宽」这句口诀具体得多（以下均为论文实测，测试床为作者的 GPU 节点）：

- **预填充混预填充**：同批有 7 / 63 个并发轻预填充时，轻预填充自己的延迟分别涨约 2× / 8×；与重预填充混跑时超过 10×；重预填充被轻预填充拖慢约 3×。
- **预填充混解码**：同批里只要有一个重预填充请求，轻解码的每步延迟就涨约 5×；反过来解码请求超过 7 个时，预填充延迟最多涨到约 2.5×。
- **解码混解码**：长度差异带来约 16% 的吞吐损失。

这组数字是「为什么要分离」最直接的证据：干扰不是玄学，而是批内算力饱和与带宽争用叠加的结果。

### 把什么拆开

三根支柱（论文第 3 节）：

1. **提示词切成固定大小的块**，让加速器始终贴近算力饱和点——注意 TetriInfer 只跑预填充块，**不把解码塞进同一个块**，因为它测出混跑的干扰不可忽略。
2. **预填充与解码实例分离，且实例是「虚拟概念」**：每个都能独立扩缩，并且**在负载变化时翻转角色**（预填充实例可以转去当解码实例）。这比固定两池更进一步。
3. **两级调度 + 长度预测**：用一个 LLM 预测解码请求会生成多少 token，据此把请求分给解码实例，避免热点。

### KV 怎么传、代价是什么

实现基于 vLLM，网络栈用 C++ 直连底层 API；作者拿不到高端硬件，**用模拟机制仿真 200 Gbps–300 GBps 的网络带宽**——引用它的传输结论时必须记住这一点：那些传输开销不是真实 RDMA 上的数字。

论文报告的收益（对比 vanilla vLLM，公开数据集）：资源少用 38%，平均 TTFT 降 97%、平均 JCT 降 47%；常见混合负载下平均 TTFT / JCT 分别降 85% / 50%；轻预填充 + 重解码负载下 perf/$ 提升 2.4×。**它也承认失败场景**：重预填充 + 重解码负载下改进空间很小，引入的开销抵消不掉。

### 放在谱上的位置

TetriInfer 的「分块 + 分离 + 角色可翻转 + 预测式调度」几乎把后面几页的要素都点了一遍：分块预填充在 [调度器]({{base}}/project/llm-inference/scheduler/) 与 [替代方案]({{base}}/project/llm-inference/pd-alternatives/) 里成了标配，角色翻转在 Splitwise 的混合池与 Dynamo 的 Planner 里继续演化，长度预测则在 Mooncake 的预测式调度里被系统化。理解它，等于拿到这一族变形的公共骨架。

## 长上下文变形：Tetris（CDSP）

!!! warning "名字与编号先校正"
    大纲里把这个变形写成「Tetrix（2504.02758）」。核对 arXiv：2504.02758 是一篇天文学论文（ALMA 观测 NGC1068），全站也检索不到名为 Tetrix 的推理系统论文。按名字与主题判断，大纲想指的应是 **TetriInfer**（*Inference without Interference: Disaggregate LLM Inference for Mixed Downstream Workloads*，arXiv 2401.11181）——它才是「分块预填充 + PD 分离 + 两级调度」这一族变形。另一个名字相近、主题是长上下文序列并行的是 **Tetris**（*Optimizing Long-context LLM Serving via Fine-grained Sequence Parallelism*，arXiv 2511.06247，第一作者 Cong Li）。本页两个都讲：TetriInfer 是分离式服务的最早一批工作之一，Tetris 是长上下文方向的细分变形。补充一句：Tetris 的 v2（2025-11-19）已被作者撤回，v1 仍可读，引用时以 v1 为准。

### 把什么拆开

普通 PD 分离只拆「预填充 vs 解码」。Tetris 多拆两刀：

1. 仍然把预填充与解码放到不同实例（显存与并行度需求不一样）。
2. **把一条长提示词切成多个块，每块分给不同数量的实例（SP 度不同）。** 这就是论文的名字：Chunkwise Dynamic Sequence Parallelism（CDSP）。
3. 两池的并行度解耦：论文的实验里 LLaMA3-8B 的预填充实例 TP=1、解码实例 TP=8——预填充靠「小 TP + 大 SP」拉长上下文，解码靠「大 TP」摊薄权重读取。

动机是 LoongServe 那类 Elastic SP 的三个局限（论文第 1 节）：统一 TP 让预填充与解码共享同一个并行度；贪心地把当前请求分到最大 SP 会挤死后续请求；请求级粗粒度让整条请求绑一个 SP，要么同步空泡、要么妥协小 SP。

### KV 怎么传

- **块与块之间**是序列并行的 KV 交换：每个块内是 Ring Attention 的 P2P KV 传递，论文把注意力负载均衡策略扩展到「不同块、不同 SP 组」并行。
- **P 到 D** 仍走分离式集群的 KV 传输；论文在 §4.2 专门做了 CDSP 的 cache transfer management，让不同 SP 度的块产出的 KV 能正确汇聚到解码端、按块就绪即传。

### 调度怎么做

- 按**实时负载**决定 SP 扩张幅度，而不是给每个请求贪心放最大的 SP（避免挤压后面的请求）。
- 自适应探索「块计划」：用资源碎片拼出满足单请求延迟要求的方案（大 SP 的空泡 vs 小 SP 的慢，用分块级 SP 去摊平）。
- 论文 §5 分别给了 CDSP 预填充调度与解码调度；目标是全局视角的延迟分布，而不只是单请求最优。

{{fig:pd-variants-tetris|Tetris 的想法：一条长提示词切成 4 块，SP 度逐块变大（1→2→4→8）；前块用少量实例先抢跑，后块用空出来的实例，解码池则固定大 TP、靠 KV 传输接活。}}

### 收益来自哪里

论文给的是真实线上长上下文服务 trace 的结果：

- 在对比方法的最大可持续负载下，TTFT 最多降 **4.35×**；
- TBT（时间间隔）中位数最多降 **40.1%**；
- 最大请求容量最多 **+45%**；相对「固定 SP=8」这一最强基线，最大负载仍能提 20%–45%。

论文给的 P99 TTFT 降幅是 1.52–3.13× / 2.27–4.35×（两个区间），说明它打的是长尾而不只是中位。口径是**真实线上 trace 回放**，不是模拟；但模型与硬件配置以论文第 6 节为准。

### 代价与失败模式

- **只对长上下文、且实例能弹性组合的集群划算。** 短提示词的预填充需求小，分块的调度开销多于收益（见 [为什么分离]({{base}}/project/llm-inference/pd-why/) 里「短提示词并不算力受限」）。
- **同步与空泡。** Ring Attention 要求组内实例同步启动通信；SP 度越碎，调度与同步的复杂度越高。
- **实现与部署复杂。** 跨节点、动态 SP 组、按块传递 KV，对网络与编排的要求都高于固定 TP/SP。
- **它默认你已经有了 PD 分离集群**（论文在分离式集群上做）；对还没拆的系统，先做完前四页那一步。

## 编排层的变形：NVIDIA Dynamo

### 把什么拆开（不，是它把什么「接」起来）

按 NVIDIA 官方文档：Dynamo 是**开源推理框架**（「An open source inference framework for serving generative AI」），提供分离式服务、KV 感知路由、缓存管理与自动扩缩，并且**不绑定引擎**：可以配 vLLM、SGLang、TensorRT-LLM，支持在 Kubernetes、Slurm 或本地跑。所以它不是一个重新实现推理的引擎，而是包在引擎外面的编排层。

它拆的是**角色**：推理实例按 `WorkerType.Prefill` / `WorkerType.Decode` 注册成两类 worker（decode worker 通过 `needs=[[WorkerType.Prefill]]` 声明依赖），前端发现成对角色后会自动启用 prefill router，把每个请求派给合适的 P 与 D。

{{fig:pd-variants-dynamo|Dynamo 的分层：前端路由与 prefill router、按角色拆开的 P/D worker、NIXL 传输库、Planner 扩缩器；下面一行是「部署形态」的常见做法。}}

### KV 怎么传

- 传输交给 **NIXL**（NVIDIA Inference Xfer Library）：在 worker 之间搬 KV、embedding 等张量，支持 GPU 显存、主机内存与存储，按两端可达的最快路径（NVLink / RDMA / TCP）走。
- NIXL 文档里还有一条 **KVCR** 的语义：只有当「从对端取前缀」比「重新算」更快时，worker 才会复用前缀——把「搬 vs 算」的取舍交给传输层的判断。
- **拓扑感知 KV 传输**：若 prefill 与 decode worker 跨 zone 或机柜，可用它把 decode 路由约束在（或偏向）prefill 的传输域内，避免 KV 跨高延迟链路。

### 调度怎么做

- **KV 感知路由**：请求派给「KV 命中好、负载合适」的 worker；前端统一接入。
- **Planner（扩缩器）**：文档的定位是「用引擎性能模型与流量预测调整 prefill 与 decode 副本数，以满足 TTFT 与 ITL 的 SLA」；因为预填充是算力受限（随输入长度）、解码是显存受限（随并发序列数与 KV 占用），单一副本数描述不了两边，需要分别扩缩。
- 文档给的部署入口是 `dynamo serve --backend vllm`（SGLang、TensorRT-LLM 同理）：先起前端，再发现 worker。

### 收益来自哪里

与 Mooncake 的 Conductor 类似，收益来自「KV 定位 + 负载」两层的感知，加上把扩缩从「按 CPU/请求率」改成「按引擎性能模型与 SLA」。官方文档没有给出可复算的统一加速比（不同硬件、模型、后端差异大）；不要把第三方文章里的 GB200 NVL72 / MoE 吞吐倍数与本页的分离机制混为一谈——那些数字是整套平台（含硬件与内核）的结果，且本页未核实。

### 代价与失败模式

- **架构层级多。** 前端、路由、worker、Planner、KV 管理、NIXL 都有自己要维护的状态；小集群未必值得。
- **依赖已支持的后端与角色。** 角色化 worker 需要后端走它的注册与协议（`register_model`、`serve_endpoint`），旧部署脚本要改。
- **路由与扩缩的反馈回路。** 与 Mooncake 一样，路由按「当前负载」、扩缩按「预测」，两者若有滞后也会振荡；文档把这些作为可调参数，需要实际压测。
- **仍是快速演进中的项目。** 本页依据的文档版本（latest）与本地的镜像版本可能不一致，先用自己环境的版本验证。

## 混合形态之一：部分分离（EPD 与只拆长请求）

**把什么拆开。** 只拆一段，不全拆。最常见的两个例子：

- **EPD（Encoder-Prefill-Decode）**：多模态请求的视觉编码独立成池（E），语言模型侧仍然是 Prefill + Decode。vLLM-Ascend 的文档里 `ECMooncakeConnector` 就是把 Encoder 实例的输出传到一个跑 P+D 的语言模型实例（「separate these stages lets you scale vision encoding independently of the language model」），Encoder 的 embedding 还能经 Mooncake Store 共享缓存复用。
- **只分流长请求**：短提示词留在混跑池，长提示词（或命中长前缀的请求）路由到专用 P 池；Mooncake 的「TP 组 + SP 组」也是类似的分层。

**KV 怎么传。** 只拆 encoder 时传的是 encoder 的输出（embedding / 视觉特征），量比 KV cache 小得多；语言模型侧如果仍混跑，就没有 P→D 的 KV 搬运。只拆长请求时，才需要 P→D 的 KV 通道。

**调度怎么做。** 需要一个能识别请求「类型」的路由器：多模态的视觉请求去 E，纯文本直接去 PD；或者按提示词长度/前缀命中选择专用 P 池。

**收益。** 把只对某一类请求生效的重活隔离出去，不为此让整个集群都按最坏情况付费。

**代价。** 路由器多一层；部分分离下语言模型侧的混跑干扰仍在（EPD 里 P 与 D 还在一起）。

## 混合形态之二：弹性分离

**把什么拆开。** 拆还是那两池，但**池的比例与身份是可变的**：Splitwise 的混合池（空闲机器临时换身份）、Dynamo 的 Planner（按 SLA 自动扩缩两类副本）、Mooncake 的预设比例 + 「未来做更灵活的部署与角色转换」、Tetris 的按块动态 SP。

**KV 怎么传。** 与普通分离相同，但多了一个新问题：实例扩缩时 KV 归谁、换身份时正在跑的解码要不要迁。Mooncake 的 KVCache 池与 Dynamo 的 KV 路由是这一层的答案。

**调度怎么做。** 三件事循环：预估两类负载 → 改副本数（或换机器身份）→ 把请求路由到新布局。难点在预估与滞后，Mooncake 的反相振荡就是一个具体教训（前页）。

**收益。** 消除固定比例造成的碎片：一边排队一边空闲是分离部署最常见的浪费；弹性把这份浪费变成弹性收益。

**代价。** 扩缩要时间（载入权重、重新分组通信域）；KV 的归属与回收会变复杂；流量预测不准时反而摇摆。

## 混合形态之三：跨集群分离

**把什么拆开。** 预填充与解码跨机柜、跨 zone，甚至跨园区。动机通常是资源分布在各地，或希望把最贵的算力集中在一处。

**KV 怎么传。** 问题就出在这里。KV 的体积随提示词线性长，而广域/跨域链路的带宽比机内 IB 低一到两个数量级：

```python
# 70B 级 GQA 模型：每 token KV 320 KiB（80 层、8 KV 头、128 维、fp16）
KV_TOK = 2 * 80 * 8 * 128 * 2
for tokens in (4096, 16384, 131072):
    v = tokens * KV_TOK
    print(f"{tokens:6d} token: KV {v / 1024**3:5.2f} GiB | "
          f"机内 IB（50 GB/s）{v / 50e9 * 1e3:7.1f} ms | "
          f"跨机柜 100 Gb/s（12.5 GB/s）{v / 12.5e9 * 1e3:7.1f} ms | "
          f"跨域 10 Gb/s（1.25 GB/s）{v / 1.25e9 * 1e3 / 1000:6.1f} s")
```

```output
  4096 token: KV  1.25 GiB | 机内 IB（50 GB/s）   26.8 ms | 跨机柜 100 Gb/s（12.5 GB/s）  107.4 ms | 跨域 10 Gb/s（1.25 GB/s）   1.1 s
 16384 token: KV  5.00 GiB | 机内 IB（50 GB/s）  107.4 ms | 跨机柜 100 Gb/s（12.5 GB/s）  429.5 ms | 跨域 10 Gb/s（1.25 GB/s）   4.3 s
131072 token: KV 40.00 GiB | 机内 IB（50 GB/s）  859.0 ms | 跨机柜 100 Gb/s（12.5 GB/s） 3436.0 ms | 跨域 10 Gb/s（1.25 GB/s）  34.4 s
```

读这张表：16K 提示词的 KV 在机内 IB 上是 107 ms 量级，预填充时间几千毫秒，可以重叠；换成跨域 10 Gb/s 就是 4.3 s，比重新算一边还慢。所以「跨集群」的可行形态通常是：

- **同园区、高带宽（100 Gb/s 以上）的跨机柜**，并把 decode 约束在 prefill 的传输域里——这正是 Dynamo 文档里的拓扑感知 KV 传输要解决的问题；
- **把搬的内容变小**：GQA / MLA 让每 token KV 小 4–16 倍；或者用带前缀复用的大块差量（Mooncake / CacheBlend 的思路，见 [CacheBlend]({{base}}/project/llm-inference/kv-advanced/)）。

**调度怎么做。** 必须有拓扑信息：Dynamo 的做法是在路由时对 decode worker 做「传输域」约束或偏置；如果没有这一层，负载均衡器会把请求派到「负载低但离 KV 远」的机器，传输时间把收益吃光。

**代价。** 跨域链路的延迟与丢包会直接体现在 TTFT/TPOT；把「分离」当默认选项用在跨域上，通常是失败的（本段为常见做法与量级判断，标为经验结论）。

## 混合形态之四：混合 KV 的存放层

还有一个容易被忽略的「混合」：**不是拆计算，而是把 KV 分层存**。P/D 仍然分离（或甚至不拆），KV 同时存在于 GPU 显存、本机 CPU DRAM、本地/分布式 NVMe 与跨节点 KVCache 池里，靠前缀命中与淘汰策略决定热块去哪。Mooncake 的 KVCache 池、LMCache 这类缓存层、Dynamo 的 cache management 都在这一层；它们与 PD 分离正交，可以叠加，也可以单独用来做前缀复用（不拆也能省预填充）。

{{fig:pd-variants-kv-tier|KV 放在哪一层：GPU HBM → 本机 CPU DRAM → NVMe SSD → 跨节点池；容量变大的同时延迟与带宽变差，延迟/带宽是量级估计。}}

## 对照表

| 形态 | 拆什么 | KV 路径 | 代表 | 主要代价 |
| --- | --- | --- | --- | --- |
| 不分离 | 不拆，靠分块预填充与缓存路由 | 不出机 | [替代方案]({{base}}/project/llm-inference/pd-alternatives/) | ITL 被块拖；短提示词浪费 |
| 部分分离（EPD） | 只拆 encoder（或只拆长请求） | 传 encoder 输出；语言侧仍混跑 | vLLM-Ascend EPD、Mooncake 的 TP/SP 组 | 语言侧干扰仍在 |
| 完全分离（机器/实例） | P 池 + D 池，并行度解耦 | P→D 逐层/拉取，与计算重叠 | Splitwise、DistServe | 传输尾巴、池碎片、故障牵连 |
| 分块 + 角色可翻转的分离 | P 池 + D 池，实例是虚拟概念、可翻转身份 | P→D 搬 KV（带宽为仿真） | TetriInfer | 重预填充 + 重解码负载下收益有限 |
| KVCache 中心化 | 计算池 + 跨机 KVCache 池 | 先搬前缀再算，边算边传 | Mooncake | 元数据/一致性；预测假设 |
| 长上下文 SP 分离 | 提示词按块分给不同 SP 组 | 块间 Ring P2P；P→D 按块传 | Tetris（CDSP） | 同步空泡、调度复杂、只适合长上下文 |
| 弹性分离 | 比例与身份可变 | 同分离 + KV 归属/迁移 | Splitwise 混合池、Dynamo Planner | 扩缩时间、预测漂移 |
| 跨集群分离 | 跨机柜/跨 zone | 受传输域约束的 KV 搬运 | Dynamo 拓扑感知路由 | 带宽与延迟；跨域常不划算 |

## 选型时的三个问题

1. **先确认网络与规模。** 没有 RDMA、集群小、提示词短——留在「不分离」一列，把分块预填充与前缀缓存做扎实（[替代方案]({{base}}/project/llm-inference/pd-alternatives/)）。
2. **长上下文是不是主战场？** 是，则看 Tetris 类细分 SP；否则用标准 PD 分离即可。
3. **团队要不要自己碰调度？** 已用 vLLM/SGLang，就先用连接器把 PD 串起来（[vLLM 的 PD 实现]({{base}}/project/llm-inference/pd-vllm/)）；需要 KV 感知路由与 SLA 扩缩，再考虑 Dynamo 这类编排层；需要跨机 KV 池与预测式拒绝，再看 Mooncake Store / Conductor 这条线。

说明：本页的 TetriInfer、Tetris 与 Dynamo 部分基于论文与官方文档；开源实现仍在快速演进，具体的参数、版本与行为请在自己环境里验证；昇腾侧的 PD/EPD 实践见 [ascend-pd]({{base}}/project/llm-inference/ascend-pd/)。
