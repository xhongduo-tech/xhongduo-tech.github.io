---
title: Mooncake：KVCache 中心化与传输引擎
summary: Mooncake 是 Kimi 的推理平台（FAST'25）：把预填充池、解码池与跨机的 KVCache 池（CPU DRAM + SSD）分开，用前缀哈希把 KV 块管成可复用资源；Conductor 按「命中前缀 + 排队」估预计 TTFT 选预填充实例，过载时把负载判断提前到预填充之前并用系统级预测避免反相振荡；传输侧用基于 GPUDirect RDMA 的 Messenger / Transfer Engine 做拓扑感知选路与多网卡分片。论文报告模拟场景吞吐最高 +525%、真实 trace 回放可多处理 75% 的请求，条件与口径在本页逐条标注。
points:
  - 把 KV cache 当成可调度的资源池
  - 传输引擎：拓扑感知、多链路
  - 调度器：预测、预取与早期拒绝
  - 论文报告的收益与适用条件
src: "[Mooncake (arXiv 2407.00079)](https://arxiv.org/abs/2407.00079) · [Mooncake 仓库](https://github.com/kvcache-ai/Mooncake) · [Mooncake 文档](https://kvcache-ai.github.io/Mooncake/) · [FAST'25 论文 PDF](https://www.usenix.org/system/files/fast25-qin.pdf) · [Transfer Engine 设计文档](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/index.md)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [llm-inference/pd-why, llm-inference/splitwise, llm-inference/distserve, llm-inference/pd-transport, llm-inference/pd-variants]
tags: [Mooncake, KVCache, Conductor, Transfer Engine, 早期拒绝, 拓扑感知]
---

## 场景：Kimi 的流量把三个矛盾摆到了台面上

Mooncake 是 Moonshot AI 的 Kimi 推理平台（论文 FAST'25，arXiv 2407.00079）。它与其他 PD 分离工作的区别是：目标规模是真实大规模在线服务，算法是围绕「KVCache 在整簇里怎么放、怎么找、怎么搬」设计的，而不是只把两阶段拆开。

论文开头给了三个背景事实：

1. **负载 Diversity 大且上下文越来越长。** 论文从线上采样了 1 小时的请求做开源 trace，只保留到达时间、输入/输出 token 数与重映射后的块哈希（不放用户内容）。长上下文请求的输入可以是输出的 10–100 倍。
2. **过载是常态。** 与传统研究「假设所有请求都要处理」不同，Kimi 的用户量在快速增长，调度器要决定「收还是拒」。
3. **GPU 机器的资源利用不均。** 每台机器有大量空闲的 CPU、DRAM、SSD 与 RDMA 网卡，这些资源以前没参与推理。

于是 Mooncake 把系统的中心从「GPU 算力」换成了「KVCache」：KV 前缀命中多少，直接决定预填充要算多少；KV 放得下多少，决定整簇能接多少长上下文请求。

## 把什么拆开：两个计算池 + 一个 KVCache 池

Mooncake 的拆分比 Splitwise、DistServe 多了一层：

- **Prefill 池**：低算力成本、强调 TTFT；论文 5.1 节讨论了长上下文的并行方式——跨节点 TP 每层要做两次昂贵的 RDMA all-reduce，序列并行（SP / Ring Attention）网络开销更小但 MFU 仍不如单机 TP，理想的部署是「TP 组」与「SP 组」分开，只在需要保 TTFT SLO 时才把请求派给 SP 组。
- **Decode 池**：强调 TBT，靠连续批处理提高并发。
- **KVCache 池**：把整簇空闲的 CPU DRAM、NVMe SSD 与 RDMA 带宽编成一个分页的、带前缀哈希的缓存池。每个块带一个由「自身内容 + 前缀哈希」算出的键，用于去重；淘汰可用 LRU / LFU 或按请求特征决定。

一个请求在 Mooncake 里的流程（论文 §2）：

1. Conductor 选一对 (P, D)，把能复用的前缀 KVCache 尽量搬到选中的 prefill 实例；
2. prefill 实例**分块与按层**完成预填充，并把新生成的 KV 持续流式传给对应的 decoding 实例；
3. decoding 实例加载 KV，加入连续批开始生成。

{{fig:mooncake-arch|Mooncake 的骨架：P 池与 D 池分开，KVCache 池把 CPU DRAM / SSD 做成跨机缓存，Conductor 选 (P, D) 对，传输走 Messenger / Transfer Engine；KV 的前缀命中与搬运时机由全局元数据决定。}}

!!! hint "为什么把 KV 放到 CPU DRAM 里也能赚"
    GPU 显存只够看「现在正在跑的请求」，而线上流量里系统提示词、长文档、多轮对话前缀会被反复命中。CPU DRAM 比显存便宜、容量大得多：一台机器的 DRAM 与 SSD 空着也是空着。只要「搬运代价 + 显存代价」小于「重算预填充的代价」，缓存池就赚钱。

这笔账可以粗略估一下（以 LLaMA2-70B 同架构的 GQA 模型、每台机器 1 TB DRAM 的量级估计为例）：

```python
# 70B 级 GQA 模型（80 层、8 个 KV 头、头维 128、fp16；与论文里的 dummy 模型同架构）
KV_TOK = 2 * 80 * 8 * 128 * 2
DRAM_MACHINES = 10 * 1e12            # 量级估计：10 台机器 × 每台约 1 TB CPU DRAM
pool_tokens = DRAM_MACHINES / KV_TOK
print(f"每 token KV: {KV_TOK / 1024:.0f} KiB")
print(f"KVCache 池可容 {pool_tokens / 1e6:.1f}M token，约 {pool_tokens / 131072:.0f} 条 128K 上下文的 KV")
vol = 128 * 1024 * KV_TOK
print(f"128K 提示词的 KV: {vol / 1024**3:.1f} GiB；50 GB/s 传完要 {vol / 50e9 * 1e3:.0f} ms")
print(f"按 80 层逐层传，每层约 {vol / 80 / 50e9 * 1e3:.1f} ms，可以藏在预填充计算里")
```

```output
每 token KV: 320 KiB
KVCache 池可容 30.5M token，约 233 条 128K 上下文的 KV
128K 提示词的 KV: 40.0 GiB；50 GB/s 传完要 859 ms
按 80 层逐层传，每层约 10.7 ms，可以藏在预填充计算里
```

## KV 怎么传：Messenger / Transfer Engine 的两件事

Mooncake 的传输分两层看：论文讲机制，开源仓库讲组件。

### 论文：边算边传（layer-wise）

论文 5.2 节说，请求的 KV 如果大小为 $S$、处理时间为 $T$，它占显存的成本是 $S \cdot T$。分块预填充会拉长 $T$（因为块要和其他解码请求交错），反而增加占用。于是 Mooncake 利用「预填充逐层计算」这个性质，把 KV 的 load / store 与计算重叠：

- 每层注意力计算开始前，等这一层的 KV 异步加载完成，同时触发下一层的加载；
- 注意力算完后，发起这一层 KV 的异步存储；
- 全部层算完，再等所有异步存储完成。

论文给的结果是：overlap 之后，prefill 实例的执行时间约等于「load 时间」与「store 时间」中的较大者（而不是二者之和）。再叠上前端/尾端的边界开销，按层传输带来的额外延迟就很小。论文 5.1 节还提到它不是只靠一块网卡：跨节点的传输与跨 CPU/GPU/SSD 的搬运都在同一个传输层里。

### 仓库：拓扑感知与多链路（Transfer Engine）

开源仓库（2026-12-23 的 main，版本 0.3.12.post1）里对应的组件是 `mooncake-transfer-engine`，论文 v5 把它叫 Messenger。两个核心抽象（`docs/source/design/transfer-engine/index.md`）：

- **Segment**：一段可以被远端读写的地址空间，RAM Segment（DRAM / VRAM）或 NVMe-oF Segment；进程把显存或内存里的 buffer 注册进去，每个 buffer 可以有独立的 rkey 与网卡亲和。
- **BatchTransfer**：把多个本地地址与多个远端地址之间的读写打包成一个异步批次，像「更灵活的全散 / 全聚」，用 `getTransferStatus` 轮询完成。

**拓扑感知选路。** 每台服务器启动时生成一张拓扑矩阵并广播到集群：矩阵给每一类内存位置（如 `cpu:0`、`cuda:3`）排出一张**首选 NIC 列表**与**备选 NIC 列表**。正常情况下只从首选列表里挑：优先本地 NUMA，或者只过本显卡的 PCIe switch 做 GPUDirect RDMA，避开 UPI / PCIe 带宽瓶颈。代码在 `include/topology.h` 的 `Topology` / `TopologyMatrix`（`preferred_hca`、`getMatrix()`）。

**多链路。** 一个请求超过 64 KB 就切成多片，每片可选不同路径，多张 RDMA 网卡并行——这就是文档里的 multi-NIC bandwidth aggregation。连接按需建立、有连接池（endpoint pooling）上限，避免端点过多拖慢请求处理。另有自动故障转移、多协议（`TransferEngine` 的 Transport 实现，当前仓库的 `src/transport/` 下有 rdma、tcp、nvlink、intranode_nvlink、shm、nvmeof、hip、ascend、efa、cxi、ub、kunpeng、hylink、maca、musa、sunrise_link 等），元数据可以走 etcd / Redis / HTTP，也可以完全点对点（`P2PHANDSHAKE`，不需要元数据服务）。

{{fig:mooncake-transfer|传输引擎的两个抽象与选路：每台机器维护「内存位置 → 首选/备选 NIC」的拓扑矩阵；一次 BatchTransfer 按本地地址与远端地址各选一张网卡建 RDMA 连接，大传输切片后并行，失败走备选 NIC。}}

**Store 的角色（控制/数据分离）。** 仓库里的 `mooncake-store` 把客户端贡献的内存/存储编成分布式对象池：Master Service 只做放置决策与返回副本描述符，不转发对象字节；对象被打散到多个段并可多副本；容量不够时向本地 SSD/NVMe 或分布式对象存储溢出。这与论文里“KVCache 池”的定位一致，也是“多链路”在集群尺度上的另一层含义（多台机器的多档内存抽出来当一个池）。

!!! warning "读源码时要注意：开源版 Conductor 的定位已经变了"
    论文里 Conductor 是全局调度器（选 (P, D)、估 TTFT、提前拒绝）。但 0.3.12 的仓库里，`mooncake-conductor` 的文档写的是：**给缓存感知路由器用的 KV-cache 索引器**——订阅 vLLM / SGLang 与 Store 的块事件，维护全局前缀缓存表，对外提供 HTTP（默认 :13333）与 RPC（:13334）的查询接口（`docs/source/design/conductor/conductor-architecture-design.md`）。也就是说论文里的全局调度器并没有完整开源，开源给出的是它的「全局视图」那一半；要做论文里的事，需要自己在这层上面写调度策略。引用时请分开：论文口径与仓库口径不是同一个东西。

## 调度怎么做：预测、预取与早期拒绝

调度是 Mooncake 的重头，特别是针对「TTFT 与 TBT 两类 SLO 同时要」与「过载是常态」两个约束。

### 缓存感知的预填充调度：预估 TTFT 而不是数请求

论文 Algorithm 1 的骨架：

1. 把请求的 prompt 按块大小 $B$ 切块，算块哈希（块内容加上前一块的哈希，链式）；
2. 在预填充实例池里找「命中前缀最长」的实例（`FindBestPrefixMatch`）；
3. 对每个实例估两段时间：**排队时间** $T_{queue}$（该实例已排的活）与**预填充计算时间** $T_{prefill}$（按请求长度与命中长度）；
4. 若某个实例比「最佳命中」少得不多（$\text{best\_prefix} / \text{prefix}$ 小于一个平衡阈值），就走 cache-aware 路径，直接选 $T_{queue} + T_{prefill}$ 最小的；
5. 否则（命中在别的机器上更多），把多出来的那段前缀**搬过来**：按搬运长度与链路估 $T_{transfer}$，比 $T_{transfer} + T_{prefill} + T_{queue}$；
6. 三个候选里取 TTFT 最小的 (P, D)；SLO 不可达则直接向上层返回 HTTP 429。

这就是目录里说的「预测」与「预取」：预测的是「在哪个实例上、搬不搬、要等多久」，预取的是「把命中前缀从远端 CPU 内存先加载到目标实例的显存，给请求起跳」。

{{fig:mooncake-scheduler|Conductor 的调度流程：哈希分块 → 找最佳前缀 → 逐实例估 T_queue + T_prefill → 命中不够时把前缀搬过来再算 → 取 TTFT 最小；SLO 不可达直接 429。}}

### 缓存分布的均衡：热点块迁移

前缀缓存只在某些机器上，就没人愿意把请求派到命中更少的机器，于是热点的机器更热、冷门机器更冷。论文 6.2 节的做法是：不用「预测每个块未来会被用多少次」（工作负载变化太快且服务在增长，预测不准），而是用**启发式的自动热点迁移**：把热点 KVCache 块复制到多台预填充实例，减少“想去的机器太热、只能去没命中的机器”的情况。

### 过载与早期拒绝：一个反直觉的坑

既然会被拒，为什么不在预填充之前就拒？Mooncake 的早期拒绝（Early Rejection）就是这么做的：请求到了，先看 P 池与 D 池里更满的那个，如果太满就拒。这样比「先算完预填充、再被解码池拒掉」少白做。

但论文发现它带来一个反直觉的问题：**反相振荡。** 他们观察了 20 台机器的集群在 20 分钟内的实际负载，P 与 D 的负载出现强弱交替的摆动，机器越少、预填充时间越长越明显。原因是：判拒用的是「这一刻的 D 负载」，而你准备的请求要到「预填充之后」的将来才进 D——拿滞后一个预填充时长的旧信息做决策，就会滞后与相位错开。

解法是「基于预测的早期拒绝」（§7.4）：不再看当前负载，而是**预测「这些请求完成预填充之后」的 D 负载**。逐请求预测输出长度不可行（代价高、过载时更不准），所以用的是系统级预测：假设每个请求的解码时长近似均匀 $t_d$，把当前在服务与排队中的请求推到「当前时刻 + 预填充耗时」后再算 D 的批量与 TBT 状态，用这个来判收不收。

{{fig:mooncake-overload|左：用当前 D 负载提前判，信息滞后一个预填充时长，P 与 D 的负载反相振荡；右：预测「预填充之后」的 D 负载，两池负载同向，既不白算也少误拒。}}

!!! example "比例预设：论文自己也承认的局限"
    论文在公开数据集实验里发现 2P+2D 的 TTFT 反而不如 3P+1D：原因是 P 与 D 的需求不成比例。论文的现实做法是按长期稳定的需求**预设**比例，只处理轻微临时失衡，把更灵活的部署与角色转换留给以后。这与 Splitwise 的可伸缩混合池是一个思路，也是 [其他变形]({{base}}/project/llm-inference/pd-variants/) 里「弹性分离」的伏笔。

## 收益与适用条件

{{fig:mooncake-results|论文四类结果的配置与口径：公开数据集 +20% / +40%；模拟长上下文 +50%～525%；真实 trace 回放 10P+10D vs 20M 可多处理 75% 请求；过载场景靠提前拒绝与预测。}}

把口径摆清楚，避免把不同数字混用：

- **公开数据集（ArXiv Summarization / L-Eval）**：4 台机器的 3P+1D 与 2P+2D，对 4 台 vLLM 混跑（vLLM-[4M]）。结果在满足 SLO 下吞吐 +20%（ArXiv）与 +40%（L-Eval）。
- **模拟长上下文**：同样的 3P+1D、2P+2D 与 vLLM-4M。长请求把 vLLM 的解码拖时，vLLM 只能逐条处理；Mooncake 的分离让 TBT 不破 SLO，吞吐 +50%～525%。这是**模拟数据**，不是线上数字。
- **真实 trace 回放**：10P+10D 对 20 台 vLLM（各 20 台机器），TTFT 上限 30 s、TBT 上限 0.1 s。结果：两边的 TTFT 几乎 100% 达标；Mooncake 的 TBT 约 100% 达标，而 vLLM 只有 57%；Mooncake 可多处理约 75% 的请求。注意所有实验用的都是「与 LLaMA2-70B 同架构的 dummy 模型」来复现，不是真实线上模型。
- **过载场景（§8.2）**：比较「不用早期拒绝」与「早期拒绝 + 预测」的最大可处理请求数；论文的结论是提前到预填充之前拒绝、并用预测避免振荡能减少无效预填充。

适用条件可以总结成四条：

1. **长上下文占比高、前缀复用率高**（系统提示词、RAG 文档块、多轮对话）。
2. **集群有富余的 CPU / DRAM / SSD 与 RDMA 网络**，能凑成跨机缓存池。
3. **过载是常态**，需要「收/拒」决策；且 P 与 D 的比例在一段时间内相对稳定。
4. **模型不是超大 MHA**（GQA / MLA 让 KV 变小，搬运与缓存都更便宜）。

## 代价与失败模式

1. **元数据与缓存一致性。** 前缀哈希、块删除事件、多副本与多档介质（GPU/CPU/SSD）之间的关系要维护；开源后 Conductor 变成索引器这件事本身就说明：这份全局元数据是生产系统里最重的一部分。
2. **预测依赖假设。** 系统级预测假设解码时长近似均匀 $t_d$；如果输出长度分布突变（比如一批长思维链请求），预测会偏，拒绝策略要么误拒、要么又振荡。
3. **固定比例的代价。** 论文自己也测出 2P:2D 在 TTFT 上输给 3P:1D；比例定错时一池排队一池空闲，需要更动态的角色转换才能根治。
4. **传输的悬空窗口。** KV 在 prefill 显存与 KV 池之间流时，任何一端的故障都可能导致请求重算；缓存块本身也可能被淘汰后请求还不知道。这需要上层有重试与幂等设计。
5. **复杂度与运维面。** Transfer Engine、Store Master、Conductor、多种传输协议、多个 GPU 厂商……这套东西是为了千万级 token 的集群服务的；小集群照搬只会得到一个新故障源。
6. **基准上的诚实限定。** 525% 来自模拟、75% 来自 trace 回放、20K 量级的数据集实验用的是 dummy 模型；引用时必须连条件一起引。

## 与 Splitwise、DistServe 的关系

- 三者都认同「阶段拆开、KV 走网络」；Mooncake 多了一层：**KV 本身是一个可调度、可复用、可跨机存放的资源**。
- Splitwise 用机器池与 CLS 配对；DistServe 用实例 + 并行度解耦 + FCFS/拉式 KV；Mooncake 用 KVCache 池 + Conductor 的 TTFT 估计调度 + 过载时的预测式拒绝。
- 实现层面：vLLM 的连接器（[连接器家族]({{base}}/project/llm-inference/pd-vllm/)）与传输细节（[KV 传输]({{base}}/project/llm-inference/pd-transport/)）单独在下一组展开；Mooncake Store 作为共享缓存在不少引擎里被用来做 L3；昇腾侧也接入了 Mooncake 的传输与 EPD（见 [PD 分离下]({{base}}/project/llm-inference/pd-vllm/) 与昇腾组的 [ascend-pd]({{base}}/project/llm-inference/ascend-pd/)）。

## 下一步

- 看完三家，再看其他变形：[Tetris、Dynamo 与混合形态]({{base}}/project/llm-inference/pd-variants/)。
- 想知道工程上怎么配置 vLLM 的分离连接器、KV 块怎么传、容量与故障怎么算：[vLLM 的 PD 实现]({{base}}/project/llm-inference/pd-vllm/)、[KV 传输]({{base}}/project/llm-inference/pd-transport/)、[容量规划]({{base}}/project/llm-inference/pd-capacity/)。
