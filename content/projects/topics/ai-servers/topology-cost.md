---
title: 拓扑与通信代价：为什么跨机通信贵
summary: 通信代价可以写成 T = α + S/B：小消息被启动时延卡住，大消息被带宽卡住。交换的节点数 N 只影响很小的环因子，而链路从 450 GB/s 换成 50 GB/s 就是 9 倍——这让 TP 留在机内、PP/EP/DP 跨机、PD 分离要算 KV 带宽，成为可推导的规则而不是经验。
src: "[NVIDIA HGX H100](https://developer.nvidia.com/blog/?p=46100) · [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/) · [Quantum-X800 文档](https://networking-docs.nvidia.com/xdrswitcheshw/latest/introduction) · [Mooncake（FAST'25）](https://arxiv.org/abs/2407.00079) · [Atlas 900 A3 SuperPoD](https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [ai-servers/ascend-interconnect, ai-servers/infiniband-roce, ai-servers/nvlink-nvswitch, llm-inference/roofline, llm-inference/pd-transport]
tags: [拓扑, 通信代价, 并行策略, PD 分离]
points:
  - 通信代价的简单模型
  - 拓扑感知：哪些通信要避免
  - 并行策略怎样跟着拓扑选
---

## 把四页的数字收进一个模型

前面四页分别看了机内的 NVLink/NVSwitch、机间的 InfiniBand/RoCE、兜底的 PCIe/CXL 和昇腾的 HCCS/超节点。它们能放进同一个式子，因为任何一次通信都只干两件事：**启动**，然后**搬数据**。用 Hockney 模型：

$$T(S) = \alpha + \frac{S}{B}$$

其中 $S$ 是消息字节数，$B$ 是有效带宽，$\alpha$ 是启动时延（跨几跳、走哪层协议栈、kernel 怎么启动）。两条线的交叉点就是拐点：$S^* = \alpha B$。小于拐点时加带宽几乎没用，大于拐点时减时延几乎没用。

{{fig:topology-cost-model|通信代价 T = α + S/B 在双对数坐标下的两条直线：NVLink（α≈1 µs、B=450 GB/s）与 IB（α≈2 µs、B=50 GB/s）。横轴是消息大小，纵轴是一次通信的耗时。}}

代几个数字进去（均为量级估计）：

| 链路 | α（启动时延） | B（单向） | 拐点 S* = αB |
| --- | --- | --- | --- |
| NVLink 4 | 量级 1 µs | 450 GB/s | 约 450 KB |
| IB NDR 400G | 量级 2 µs | 50 GB/s | 约 100 KB |
| PCIe 5.0 x16 | 量级 2 µs | 63 GB/s | 约 126 KB |

**这张表解释了两类通信的不同命运：** 一个 16 KiB 的解码张量（典型 TP all-reduce）在三条链路上都远小于拐点——决定它快慢的是 α 和步数；一个 64 MiB 的预填充张量远大于拐点——决定它快慢的是 B。把它们混为一谈，就会得出「互联带宽不重要」或「时延不重要」这种片面结论。

## 集合通信：N 只决定一个很小的因子，B 才是命门

推理里最多的是集合操作。以环 all-reduce 为例，每个节点先 reduce-scatter 再 all-gather，总时间：

$$T_{AR} = \frac{2(N-1)}{N} \cdot \frac{S}{B} + 2(N-1)\,\alpha$$

注意第一项的系数：N=2 是 1.0，N=8 是 1.75，N=64 是 1.97，N→∞ 才到 2。**把并行从 8 卡扩到 64 卡，带宽项只多 12%。** 但把链路从 NVLink 换成了 IB，带宽项直接乘 9。

{{fig:topology-cost-ring|一次 64 MiB all-reduce 的带宽项耗时：N 从 8 到 64 带宽项只涨 12%（环因子 1.75→1.97），NVLink 换 IB 涨 9 倍。}}

第二项（启动时延）则是另一幅景象：N=8 时一轮 14 步，N=64 时 126 步。所以：**传输大批量数据时扩大 N 几乎免费；频繁传小消息时 N 越大越痛。** 这就是为什么大消息的 DP（梯度、激活）可以跨机，而小消息、高频率的 TP all-reduce 要留在机内。

## 一张带宽阶梯

把前面各页的数字放到同一张图上，得到推理链路的顺序：

{{fig:topology-cost-ladder|从 HBM 到 NVMe 的带宽阶梯（对数尺度示意）：HBM 3.35 TB/s → NVLink 450 GB/s → 8×400G 网卡聚合 400 GB/s → PCIe 5.0 x16 63 GB/s → 单口 400G IB 50 GB/s → 单口 200GbE 25 GB/s → NVMe ~7 GB/s。}}

读这张阶梯要记住两点：

1. **每一级差的不是 10%，而是 2 到 10 倍。** PCIe 5.0（63）与 NVLink（450）差 7 倍；NVLink（450）与单口 400G IB（50）差 9 倍。跳一级就跳一个数量级。
2. **「整机 8 张网卡的聚合 400 GB/s」≈ 单卡 NVLink 的 450 GB/s。** 所以一台 8 卡机的全网卡出口，只能抵一张卡在机内的流量能力：这也从反面说明为什么超节点（把 scale-up 域做大）有价值。

## 拓扑感知：哪些通信要避开

「拓扑感知」听着抽象，落到工程上就是三句避免：

1. **避免跨机的小消息频繁集合通信。** 判据就是拐点表：消息远小于 S* 时，α 和步数主导。TP 的 all-reduce 在解码阶段只有 16 KiB 量级，跨机一步多几微秒，乘上每层两次 × 层数 × token 数就是可观延迟。所以 TP 默认不跨机。
2. **避免让一条流只用一个网卡。** 环 all-reduce 的一条链一次只走一个端口（50 GB/s）；8 张网卡的 400 GB/s 聚合带宽只有在多流并发（多块 KV、多专家、多方向）时才用得上。Mooncake 在 8 条 400G 链路上做到 190 GB/s，靠的就是多链路并行而不是单流更快。
3. **避免让通信对象跳到「远」的 rail。** 在 rail 优化拓扑里，同号 GPU 之间一跳，跨 rail 要上 spine 再多一跳；EP 的 all-to-all 若把 peer 分布在所有 rail 上，就会同时吃满上行与下行。

还有一个常被忽视的干扰项：**PCIe 上行**。即使 GPU 间的 all-reduce 走的是 NVLink，只要同时有 KV 卸载、权重流式加载、或网卡 GPUDirect RDMA，这些都会占用 PCIe 上行；它们与 NVLink 不冲突，但会互相争抢主机内存带宽与 NIC 队列。

## 并行策略怎么跟着拓扑选

把前四页的回路合成一张表（这就是平时调参时心里快速过一遍的「选型表」）：

| 并行 / 流量 | 通信模式 | 频率与消息大小 | 建议所在的域 |
| --- | --- | --- | --- |
| TP（张量并行） | all-reduce | 每层 2 次，预填充大 / 解码小 | 单 NVLink / UB 域（8 卡；超节点内可到 32–72） |
| PP（流水线并行） | p2p 激活 | 每微批边界，一次较大 | 跨机可接受（点对点、大块） |
| EP（专家并行，MoE） | all-to-all | 每层 1–2 次，中等 | 跨机，靠 rail 优化 + 应对分层 |
| DP（数据并行） | all-reduce 梯度/归约 | 每步周期，大消息 | 跨机，可与计算重叠 |
| PD 分离的 KV | 块传输 | 每请求（或每层分层）一次，发布集中 | 同域优先；跨机需多网卡 + 多流 |

这张表背后只有两个判断：**消息小且频繁的（TP）留在最高带宽、最低时延的域；消息大且可编排的（PP / DP / KV）才去跨机。** 至于 “跨机” 的网络选 IB 还是 RoCE，按上一页的取舍表看运维与规模：规模越大、越受得了专用网络的，越选 IB；已有以太网运维体系、成本敏感的，选 RoCEv2，但记得配好 PFC / ECN。

## PD 分离能不能做：算一笔带宽账

PD 分离的本质是把预填充与解码从同一批卡上拆开，代价是多了一条 KV 传输。这条传输在单请求层面可能只是一笔小费，但在高 QPS 下就是硬带宽账：

**单请求层面**：32K token 的 KV 是 4 GiB，

{{fig:topology-cost-pd|把 32K token 的 4 GiB KV 搬一次的时间：同机 NVLink 9.5 ms、8×400G 网卡聚合 10.7 ms、PCIe 5.0 68 ms、单口 400G 86 ms、单口 200GbE 172 ms。}}

**吞吐层面**：把 QPS × 平均上下文长度 × 128 KiB 加起来，就是 PD 分离必须持续提供的 KV 带宽：

| 场景 | 每秒 KV 流量 | 需要的网口（按 400G ≈ 50 GB/s，打八折 40 GB/s） |
| --- | --- | --- |
| 5 QPS × 8K token | 5.2 GB/s ≈ 42 Gb/s | 1 个 |
| 50 QPS × 8K token | 52 GB/s ≈ 420 Gb/s | 约 2 个（留余量） |
| 5 QPS × 32K token | 21 GB/s ≈ 168 Gb/s | 1 个 |
| 50 QPS × 32K token | 210 GB/s ≈ 1.68 Tb/s | 约 6 个（= 整机 8 网卡） |

读法：**短上下文 + 低 QPS，PD 分离的网络账很宽；长上下文 + 高 QPS，KV 流量会把一台机器的 8 张网卡吃满。** 所以生产上的 PD 分离往往还要叠加三个手段：同域摆放（NVLink / UB 域内解决）、KV 量化或压缩（fp8 直接减半）、前缀缓存（相同前缀不重传）。

还有一个容易被抹掉的成本：KV 传输不产出任何 token，所以它直接加在 TTFT 上。把 86 ms 加在一个本来 1.3 s 的 32K 预填充上，用户感知不到；把 86 ms 加在一个 200 ms 的短请求上，TTFT 就翻了半倍。**PD 分离的收益与代价都要按请求分布算，而不是按平均值算。**

## 深入：α 到底由什么决定，以及为什么 all-to-all 为什么更贵

<details class="deep" markdown="1">
<summary>同样是跨机，为什么 EP 的 all-to-all 比 PP 的点对点更吃拓扑？</summary>

先说 α：它不是一个硬件常数，而是「跳数 × 单跳时延 + 协议栈开销 + 软件启动」的合成。同一张网卡，TCP 的回环时延是数十微秒，换成 userspace verbs 的 RDMA 能降到个位数微秒；同一对 GPU，过一次 PCIe 交换机与直连 NVLink 差一个数量级。所以降 α 的三条路正好对应三层：少一跳（拓扑）、换协议栈（RDMA、kernel bypass）、减少同步步数（网内归约、合并小包）。

再说 all-to-all。MoE 的专家并行里，每个 token 被 top-k 路由到 k 个专家，若专家分布在 N 张卡上，一次 all-to-all 每张卡要向外发送的字节数接近它与所有对端的交换量之和，而不是环 all-reduce 那种 2(N-1)/N 倍分摊。换句话说，**all-to-all 对分带宽（bisection）的占用随 N 增长，而环 all-reduce 几乎不随 N 增长**——这就是为什么 EP 对 rail 拓扑与对分带宽特别敏感，而 PP 的点对点只占一条端到端路径。

</details>

## 自己算一遍

```python
def allreduce_ms(size_bytes, n, alpha_us, bw_gbs):
    """环 all-reduce：带宽项 + 2(N-1) 步启动时延"""
    steps = 2 * (n - 1)
    return (2 * (n - 1) / n) * size_bytes / (bw_gbs * 1e9) * 1e3 + steps * alpha_us / 1000

print("拐点 S* = α × B：小于它时加带宽没有用")
for name, a, b in [("NVLink", 1.0, 450), ("IB 400G", 2.0, 50), ("PCIe 5.0", 2.0, 63)]:
    print(f"  {name:>8}: α={a} µs, B={b} GB/s → 拐点 {a * b:.0f} KB")

print("\n64 MiB all-reduce：N 与链路各换一档")
S = 64 * 1024**2
for n, name, a, b in [(8, "NVLink", 1.0, 450), (8, "IB 400G", 2.0, 50),
                      (64, "NVLink", 1.0, 450), (64, "IB 400G", 2.0, 50)]:
    lat = 2 * (n - 1) * a / 1000
    print(f"  N={n:>2} {name:>8}: {allreduce_ms(S, n, a, b):.2f} ms（其中启动时延 {lat:.2f} ms）")

print("\nPD 分离的 KV 带宽账（每 token 128 KiB）")
for qps, toks in [(5, 8192), (50, 8192), (5, 32768), (50, 32768)]:
    gb_s = qps * toks * 128 * 1024 / 1e9
    print(f"  {qps:>2} QPS × {toks:>5} token → {gb_s:6.2f} GB/s = {gb_s * 8:6.0f} Gb/s → 需 {gb_s / 40:.1f} 个 400G 端口（打八折）")
```

```output
拐点 S* = α × B：小于它时加带宽没有用
    NVLink: α=1.0 µs, B=450 GB/s → 拐点 450 KB
   IB 400G: α=2.0 µs, B=50 GB/s → 拐点 100 KB
  PCIe 5.0: α=2.0 µs, B=63 GB/s → 拐点 126 KB

64 MiB all-reduce：N 与链路各换一档
  N= 8   NVLink: 0.27 ms（其中启动时延 0.01 ms）
  N= 8  IB 400G: 2.38 ms（其中启动时延 0.03 ms）
  N=64   NVLink: 0.42 ms（其中启动时延 0.13 ms）
  N=64  IB 400G: 2.89 ms（其中启动时延 0.25 ms）

PD 分离的 KV 带宽账（每 token 128 KiB）
   5 QPS ×  8192 token →   5.37 GB/s =     43 Gb/s → 需 0.1 个 400G 端口（打八折）
  50 QPS ×  8192 token →  53.69 GB/s =    429 Gb/s → 需 1.3 个 400G 端口（打八折）
   5 QPS × 32768 token →  21.47 GB/s =    172 Gb/s → 需 0.5 个 400G 端口（打八折）
  50 QPS × 32768 token → 214.75 GB/s =   1718 Gb/s → 需 5.4 个 400G 端口（打八折）
```

## 常见误区

1. **以为并行度越大带宽就越够**：环因子只从 1.75 到 1.97，扩并行不降低带宽需求。
2. **只看平均带宽不看拐点**：小消息阶段加带宽是白花钱，降 α（跳数、网内归约、步数）才是正事。
3. **拿 400 Gb/s 当 400 GB/s**：单位差 8 倍，是非常常见的算术错。
4. **以为 PD 分离只有传输成本**：KV 传输直接抬高 TTFT，且与并发量乘起来才是网络账。
5. **以为跨机并行是免费的**：TP 一旦跨机，就要按上一页的 IB/RoCE 带宽重算每层耗时。

## 把这一组串起来

五页下来只有一条主线：**带宽阶梯（HBM > NVLink > 整机网卡 > PCIe ≈ 单口 IB > 单口 200GbE）决定了一次通信落在 α 主导还是 B 主导，而消息的大小与频率是由并行策略决定的。** 想提高并行度时，先问这次通信的消息有多大、多久一次、要跨几级阶梯——答案就在这张表里。

再往前一步，就是把互联参数换算成推理指标：显存决定并发、带宽决定解码速度、互联决定并行效率——那是下一个分组「硬件如何决定推理」要做的事。
