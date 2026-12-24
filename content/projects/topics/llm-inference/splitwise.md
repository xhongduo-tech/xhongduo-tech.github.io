---
title: Splitwise：把两阶段拆到不同机器
summary: Splitwise（ISCA'24）把 prompt 计算与 token 生成放到不同机器池：CLS 为新请求配对一台 prompt 机与一台 token 机，KV 用 MSCCL++ 在 IB 上单边 put、逐层与计算重叠，池比例按负载形态搜索并可在混合池里借调。论文报告在模拟器 + 生产 trace 上吞吐 +40% 且成本 −20%，或同成本同功耗下吞吐 2.35×；代价是传输尾巴、池碎片化与「失败就从头重算」。
points:
  - 论文的做法与机器划分
  - KV 怎样跨机器搬
  - 收益来自哪里，代价是什么
src: "[Splitwise (arXiv 2311.18677)](https://arxiv.org/abs/2311.18677) · [MSCCL++](https://github.com/microsoft/mscclpp) · [NVIDIA A100](https://www.nvidia.com/en-us/data-center/a100/) · [NVIDIA H100](https://www.nvidia.com/en-us/data-center/h100/)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [llm-inference/pd-why, llm-inference/distserve, llm-inference/mooncake, llm-inference/pd-variants]
tags: [Splitwise, PD 分离, 机器池, KV 传输, MSCCL++, IB]
---

## 问题：token 阶段把最新 GPU 的算力浪费了

Splitwise 是 2023 年 11 月挂出来的工作（arXiv 2311.18677，随后发表于 ISCA'24），作者来自微软与佐治亚理工。它先做了一轮刻画（characterization），用的是两类生产 trace：coding（提示词长、输出短）与 conversation（输出长）。

两个结论直接催生了拆分：

1. **两类负载的「阶段时长占比」完全不同。** 论文 Table IV 给的 P50 请求指标里，A100 上 coding 的 TTFT 是 185 ms、E2E 是 856 ms（预填充占 22%）；conversation 的 TTFT 是 155 ms、E2E 是 4957 ms（预填充只占 3%）。同一套机器配比不可能同时适配这两种形态。
2. **token 阶段算力用不满。** 连续批处理虽然摊薄了权重读取，但生成阶段的批里活跃 token 很少：论文指出 coding 服务里输出 token 本来就少，有超过 20% 的时间 token 阶段只跑着 1 个 token。

{{fig:splitwise-workload-ratio|两类负载里 TTFT 占 E2E 的比例：coding 约 22%，conversation 只有 3%（A100，P50，Llama-70B / BLOOM-176B 用 vLLM 在 8 卡机上）。预填充与解码各自要多少机器，跟着这个比例走。}}

换个说法：prompt 阶段吃的是最新 GPU 的算力，token 阶段吃的是显存带宽和「便宜算力」。把它们绑在同一台机器上，等于让 token 阶段也按算力峰值付费——这就是 Splitwise 要拆的原因。

## 把什么拆开：三个机器池

Splitwise 拆的单位是**机器**（8 卡 DGX 级的整机），不是单卡，也不是层：

- **Prompt 池**：只做 prompt 计算，产出首 token 与 KV，然后把 KV 发走，本机不长期持有。
- **Token 池**：只做 token 生成，用连续批处理提高利用率，KV 在这里一直留到请求结束。
- **混合池**：空闲或轻载的机器临时切换身份。从 P 池借来的机器保持「prompt 机」身份处理过期请求，等另一个方向的队列清空就回到原池；反过来也一样。切换身份没有可察觉的开销。

池比例怎么定？论文先按预期负载与输入/输出长度分布静态划好；当 CLS 发现某方向的待处理队列超过阈值，就去混合池找机器；混合池也满了，就去对面池「借」一台机器干反方向的活；如果负载分布长期偏离假设，才做粗粒度的重新划池（re-purposing）。

论文还比较了四种机器组合（Table V，成本与功耗都相对 DGX-A100 归一化）：

| 变体 | Prompt 机 | Token 机 | 相对成本 | 相对功耗 |
| --- | --- | --- | --- | --- |
| Splitwise-AA | DGX-A100 | DGX-A100 | 1× / 1× | 1× / 1× |
| Splitwise-HH | DGX-H100 | DGX-H100 | 2.35× / 2.5× | 1.75× / 1.75× |
| Splitwise-HHcap | DGX-H100 | DGX-H100（限功耗） | 2.35× / 2.5× | 1.75× / 1.23× |
| Splitwise-HA | DGX-H100 | DGX-A100 | 2.35× / 1× | 1.75× / 1× |

HHcap 是把 token 机的功耗压到额定 70%（每 GPU 上限 50%）；HA 是拿 H100 做 prompt、A100 做 token。这张表里最值得抄的是后两行：**token 阶段不缺算力，缺带宽**。所以要么给 token 机降功耗，要么直接换上一代卡。论文的理由写在 Table IV 之后：A100 在 token 阶段更省电、更省成本。

{{fig:splitwise-arch|三个机器池与两级调度：CLS 为新请求同时配对 prompt 机与 token 机；空闲时机器在混合池里换身份；KV 从 prompt 池经 IB 单边 put 到 token 池。}}

## KV 怎么传：单边 put + 逐层重叠

这是整个设计里最硬的一笔工程账。KV 的体积随提示词长度线性长，而它必须在 token 机开始解码前到位。

**体积有多大。** 按论文 Table III，BLOOM-176B 是 70 层、hidden 14336、112 个头（标准 MHA，头维 128），fp16 下每 token 的 KV 是 4 MiB 量级；Llama2-70B 是 80 层、hidden 8192、32 个头。以 BLOOM-176B 算：

```python
# BLOOM-176B（70 层 / 112 头 / 头维 128 / fp16，标准 MHA）：Splitwise 表 III 的模型配置
kv_tok = 2 * 70 * 112 * 128 * 2
print("每 token KV: %.2f MiB" % (kv_tok / 1024**2))
for L in (512, 2048, 8192):
    vol = L * kv_tok
    print("L=%5d: KV=%5.2f GiB  串行传输 @50GB/s=%6.1f ms  @25GB/s=%6.1f ms"
          % (L, vol / 1024**3, vol / 50e9 * 1e3, vol / 25e9 * 1e3))
one_layer = 2048 * kv_tok / 70
print("2048 token 的单层 KV: %.1f MiB → 25 GB/s 下 %.1f ms" % (one_layer / 1024**2, one_layer / 25e9 * 1e3))
```

```output
每 token KV: 3.83 MiB
L=  512: KV= 1.91 GiB  串行传输 @50GB/s=  41.1 ms  @25GB/s=  82.2 ms
L= 2048: KV= 7.66 GiB  串行传输 @50GB/s= 164.4 ms  @25GB/s= 328.8 ms
L= 8192: KV=30.62 GiB  串行传输 @50GB/s= 657.7 ms  @25GB/s=1315.3 ms
2048 token 的单层 KV: 112.0 MiB → 25 GB/s 下 4.7 ms
```

数字要看比例：论文时代集群的 IB 带宽是每对 GPU 25–50 GB/s（Table I 记 A100 机 200 GBps、H100 机 400 GBps 的 IB），2048 token 的提示词光串行搬 KV 就要 164–329 ms，而 A100 上 coding 负载的 TBT 中位数才 52 ms。**整块搬完再开解，必然把 TBT 打穿**——论文也直接承认「即便用快 IB，大提示词的传输开销也可能是 TBT 的可观部分」。

所以 Splitwise 做了三件事：

1. **逐层传（layer-wise）。** prompt 机每算完一层，就立刻把这一层的 KV 发出去，同时继续算下一层。最后一层发完，token 机只需要等最后一个尾巴。这就是「非重叠尾巴在 A100 集群约 8 ms、H100 集群约 5 ms」的来源。论文还说，逐层传输让 token 机可以更早开始 token 阶段，prompt 机也能更早释放 KV 显存。
2. **小提示词走串行传。** 论文实现了串行与逐层两种方式，按批里的 token 数选：H100 上提示词小于 512 时用串行（逐层同步的开销反而显出来），更大的用逐层。
3. **实现用 MSCCL++ 的零拷贝单边 put。** prompt 机直接把数据写进 token 机的显存，接收端不用发接收指令；每层发完用一个 semaphore 通知，同步走的是同一条 IB 连接；同一批里每个请求一个 semaphore（可能去不同的 token 机）；KV 块在 vLLM 里按块传，块连续时合并成一次传输，减少传输次数。

{{fig:splitwise-kv-transfer|算一段、发一段：预填充每完成一段就把对应的 KV put 出去，与后续计算重叠；token 机拿到首 token 就能开工，多出来的只有最后一块的尾巴（实测约 5–8 ms）。}}

论文量化的效果是：把 KV 传输与预填充重叠后，对端到端的开销是 0.8%；对用户可见的只有第二个 token 的到达时间——Splitwise 给第二个 token 增加 16.5% 延迟，而串行传输是 64%。这个数字要和上面的 164–329 ms 串行账放在一起读：**不是传输变便宜了，而是传输被藏进了预填充时间里**。

!!! hint "为什么一定要在调度时就同时选定两台机器"
    如果先算 prompt、算完再去找 token 机，KV 传输就只能串行落在关键路径上（164–329 ms 那种量级）。Splitwise 的 CLS 在请求到达时就同时分配 prompt 机与 token 机，于是 prompt 机一开始算，就知道该往哪儿发、发什么，逐层 put 才能进行。

## 调度怎么做：CLS 与 MLS 两级

**CLS（cluster-level scheduler）** 管机器池与路由：维护 prompt / token / 混合三个池；为每个新请求选一对机器；监控每个池的待处理队列；按阈值从混合池或对面池借机器；负载长期失衡时重新划池。它不碰批内细节。

**MLS（machine-level scheduler）** 在每台机器上维持待处理队列与批处理：prompt 机用分块批处理，token 机用连续批处理，混合池里的机器用「混合连续批处理」。机器级调度还有一个细节：发生抢占后给「老 token」按年龄提高优先级，并限制每个请求被抢占的次数——避免请求饥饿和来回抢占。

**池比例是搜出来的，不是拍脑袋。** 论文用一个事件驱动的集群模拟器，把「prompt 机数 × token 机数」当二维搜索空间：性能模型（实测训练，MAPE < 3%）估各输入/输出长度下的 TTFT/TBT，模拟器把生产 trace 灌进去，对每个配置算 P50/P90/P99 的 TTFT、TBT、E2E 九项 SLO，全部满足才进入候选，再按目标（吞吐 / 成本 / 功耗）挑最优。论文举的例子：coding 负载 70 RPS，Splitwise-HH 最省成本的点是 **27 台 prompt + 3 台 token**（9:1）。模拟器做过端到端校准：在生产负载上跑了 5 万次迭代以上。

!!! example "为什么比例会到 9:1"
    coding 负载的提示词长但输出很短，prompt 阶段算力需求大；token 阶段虽然占用时间长，但每步很轻，一台 token 机能同时挂很多请求。反过来，conversation 负载输出长、提示词短，比例会往 token 机那边偏。这就是为什么 Splitwise 不设一个通用的「对半开」比例，而是按 trace 搜。

## 收益来自哪里：两笔独立的账

Splitwise 的收益不是「某一步更快」，而是**两笔账可以分开优化**：

- **机器选型独立。** token 机可以降功耗（HHcap）或换成上一代卡（HA），因为 token 阶段不需要最新算力。
- **资源配比独立。** 不必为「万一有长提示词」给每台机器都留出凑合跑 prompt 的余量和 KV 空间；prompt 机算完就把 KV 送走，token 机只负责挂住正在生成的请求。

论文摘要给的数字（比较口径：事件驱动模拟器 + 两类生产 trace，模型 BLOOM-176B / Llama2-70B，基线是混跑集群）：

- **相对现行集群：吞吐最多 +40%（1.4×），同时成本 −20%**；或者
- **成本与功耗预算相同：吞吐 2.35×**。

{{fig:splitwise-results|论文两个口径的收益：吞吐 +40% 时成本降 20%，或在相同成本与功耗预算下把吞吐做到 2.35 倍；都是上界，条件是模拟器 + 生产 trace。}}

这里要诚实标注两件事：这些数字来自**模拟器 + 生产 trace**，不是大规模线上部署的结果（论文说模拟器做过硬件实验与生产负载校准）；「1.4× / 2.35×」是不同约束下的两个上界，不要混成一个数字用。

## 代价与失败模式

1. **传输尾巴与网络依赖。** 逐层传输把尾巴压到一层，但前提是 prompt 机与 token 机之间的 IB 带宽够；跨机房或只有以太网的集群，2048 token 的 KV 就要 150 ms 以上，任何重叠都救不了。
2. **池碎片化。** 池比例是按预期负载划的，负载一偏，一边排队一边闲置。Splitwise 的解法是混合池与借调，但它有代价：机器在两种身份间切换带来调度复杂度，混合池里的机器还要同时维护两种身份的状态。负载越极端，碎片越难消。
3. **短提示词的收益很小。** 论文自己也强调小提示词时 KV 传输的开销相对显眼；而且短提示词的预填充本来就不是算力受限（见 [为什么分离]({{base}}/project/llm-inference/pd-why/)），拆出去的收益有限。
4. **故障：从头重算。** 论文写得很直白：prompt 机或 token 机挂了，请求就从头重跑，和当时的其他推理系统一样；另一种办法是把 prompt 算完的 KV 检查点到中间节点再恢复，论文把它列为可探索方向。
5. **CLS 的可扩展性。** 单点集群调度器在超大集群上可能成为瓶颈，论文提到分区或复制调度可以缓解（列为正交方向）。
6. **它是一个研究方法。** 模拟器开源，硬件实验用 8 卡 DGX 级机器 + vLLM 做验证；今天生产里更常见的是 vLLM/SGLang 的连接器 + 独立的路由层（见 [vLLM 的 PD 实现]({{base}}/project/llm-inference/pd-vllm/) 与 [容量规划]({{base}}/project/llm-inference/pd-capacity/)）。

## 与 DistServe 的差别

两篇论文互引为同期工作，但侧重不同：Splitwise 拆的是**机器池**，关心吞吐 / 成本 / 功耗，在模拟器里搜机器配比；[DistServe]({{base}}/project/llm-inference/distserve/) 拆的是**实例与并行方案**，关心 TTFT/TPOT 的 SLO 达成率与每卡 goodput，并给出了真实的 32 卡 A100 实验。调度手段也不同：Splitwise 是 CLS 配对 + 混合池，DistServe 是中央控制器 FCFS + token 预算批 + 解码端「拉」KV。[Mooncake]({{base}}/project/llm-inference/mooncake/) 进一步把 KV 本身做成了跨机资源池（本组下一页）；vLLM 里怎么实现放在 [连接器家族]({{base}}/project/llm-inference/pd-vllm/)。

## 这一步留下的结论

- 拆开可以让两阶段各自用最合适的硬件与并行度，并让机器配比跟着负载形态走；这是后面所有变形的共同出发点。
- KV 传输必须与计算重叠（逐层 put），否则搬运时间比计算还长——这是分离设计的第一个硬约束。
- 池比例是搜索变量，不是常数；碎片与突发负载逼出了「混合池 / 弹性」这一族变形（见 [其他变形]({{base}}/project/llm-inference/pd-variants/)）。
