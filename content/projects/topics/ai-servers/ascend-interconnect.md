---
title: 昇腾互联：HCCS、参数面网络与超节点
summary: 昇腾的互联分三层：机内 8 卡靠 HCCS 全互联（双向 392 到 784 GB/s），机间靠 RoCE 参数面网络，而超节点（384 卡、统一内存编址）把 scale-up 域扩到机柜级——用系统带宽补单卡差距，也让 PD 分离的 KV 传输留在域内。
src: "[Atlas 900 A3 SuperPoD](https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod) · [Atlas 950 SuperPoD 官方发布](https://e.huawei.com/cn/news/2026/solutions/computing/atlas-950-superpod) · [CloudMatrix384 论文](https://arxiv.org/abs/2506.12708) · [昇腾社区](https://www.hiascend.com/hardware/cluster?tag=900a3)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [ai-servers/infiniband-roce, ai-servers/nvlink-nvswitch, ai-servers/topology-cost, ai-servers/ascend-servers, llm-inference/ascend-stack, inference-deployment/ascend-setup, inference-deployment/ascend-serve, llm-inference/ascend-pd]
tags: [昇腾, HCCS, 超节点, 灵衢]
points:
  - 昇腾卡间互联与机间网络
  - 超节点形态解决什么
  - 与 NVLink 体系的对照
---

## 昇腾的直接问题：单卡带宽差一截，怎么办

前两页的 NVIDIA 体系有一条清晰的带宽梯队：卡间 NVLink 900 GB/s（双向），机间 InfiniBand 400 Gb/s 一口。昇腾（Ascend）面对的是同一个问题，但手牌不同：单卡算力与生态追赶的同时，**它以「更大的 scale-up 域」作为补偿**。这页不讲算力，只讲它的三层互联：HCCS（卡间）、超节点统一总线（灵衢）、以及 RoCE（机间），并把它们放回「并行策略与 PD 分离能不能做」这条主线上。

先记住三个数字：昇腾 A2 的卡间互联双向 392 GB/s；A3 的 D2D 双向 784 GB/s、384 卡统一编址；到了 Atlas 950 SuperPoD 是 1024 卡、256 TB 全局统一内存、官方口径的 TB 级互联带宽与 3 µs RTT。

## 卡间：HCCS 与超节点总线

HCCS（Huawei Cache Coherence System）是昇腾 NPU 之间的高速互联，提供内存语义的直接访问与高带宽的集合通信；它也是 HCCL 集合通信库默认的物理承载。昇腾几代计算形态的卡间带宽如下：

{{fig:ascend-interconnect-hccs|昇腾卡间互联带宽（双向）与 NVIDIA NVLink 4/5 的对照。条长在同一尺度上，可以看到 A3 的 D2D 已经接近 H100、但仍低于 B200。}}

| 形态 | 卡间互联 | 单卡互联带宽（双向） | 备注 |
| --- | --- | --- | --- |
| Atlas 800I A2（910B） | HCCS Fullmesh | 392 GB/s | 8 卡机内全互联；机间 8×200GE RoCE |
| Atlas 800T A3（910C） | D2D（灵衢） | 784 GB/s | 1:1 无收敛；可组成超节点 |
| CloudMatrix 384 | UB 统一总线 | 392 GB/s 单向 | 384 NPU + 192 鲲鹏 CPU 全互联 |
| Atlas 950 SuperPoD | 灵衢 | 官方称 TB 级 | 1024 卡、256 TB 统一编址、RTT 3 µs |

表中 A2/A3 的整机数字按华为官方规格页口径整理；CloudMatrix384 的「每颗昇腾 910C 单向 392 GB/s」来自论文 arXiv:2506.12708，注意论文给的是**单向**，换算成双向约 784 GB/s，与 A3 的 D2D 数值一致。Atlas 950 SuperPoD 的「TB 级带宽」出自华为 2026 年 7 月的官方新闻，官方没有给出单卡具体数值。

!!! hint "为什么 A3 要把多机组成超节点"
    A2 的 8 卡机内已经 HCCS Fullmesh 全互联，效果类似一台「没有 NVSwitch 的 8 卡机」：8 卡之间能跑满带宽，但跨机回到 RoCE 的 200/400GE（25/50 GB/s 一级）。A3 把 384 卡做成一个超节点：12 个计算柜 + 4 个总线设备柜，全部靠液冷——机间网络的那「50 GB/s 一档」被直接绕过了。

## 三层平面：UB、RDMA 与 VPC

CloudMatrix384 的论文把超节点的通信分成三个平面，这个切分很值得记住，因为后面每一类推理流量都会落到其中一个平面上：

{{fig:ascend-interconnect-planes|CloudMatrix384 的三重通信平面：UB 负责超节点内 scale-up，RDMA（RoCE）负责超节点之间，VPC 负责接入数据中心网络。}}

- **UB 平面**：超节点内的非阻塞全互联，把 384 个 NPU 与 192 个 CPU 直接连起来，每颗 910C 单向 392 GB/s；论文特别强调它支持全局统一编址、以内存语义通信，参数同步不需要序列化与多一次拷贝。
- **RDMA 平面**：超节点之间及与外部 RDMA 系统互通，当前用 RoCE（标准 RDMA 软件栈）；
- **VPC 平面**：通过擎天网卡接入数据中心网络，每节点单向 400 Gbps，标准以太网与 IP，可选 UBoE。

这也解释了一个常见困惑：为什么超节点还要保留 RoCE？因为超节点只解决一个域内的事，一个模型服务集群依然要跨超节点、进存储、出业务网；三层平面各管一段，和 NVIDIA「NVLink / InfiniBand / 数据中心以太网」的分工是一个道理。

## 超节点解决什么：把两跳变一跳

普通 8 卡机跨机通信是两跳：NPU 的 HCCS 出到本机网卡，经过 RoCE 交换机到对端网卡，再上对端 NPU。超节点则把 384 张（或 950 的 1024 张）NPU 挂在同一张全光互联的 UB 网上、统一编址：

{{fig:ascend-interconnect-superpod|左边是 8 卡机加 RoCE 网卡的两跳结构；右边是超节点：384 卡全光全互联、统一内存编址，Atlas 950 把规模推到 1024 卡。}}

代价也要说清楚：全光互联意味着光模块数量极大（384 张卡每个端口一对）、故障域巨大，所以官方材料强调冗余（昇腾公开展示材料提到超节点七平面全光互联冗余、光链路切换）；整柜液冷也拉高了供电与占地。而且超节点的「大域」只在域内有效，出了域还是 400 Gb/s 一级的 RoCE。

补充一个术语：昇腾集群的机间网络常按用途分成**参数面**（训练/推理并行时的参数与梯度同步，RoCE 承载）、存储面（读数据集与 checkpoint）与业务面（对外服务）；其中参数面就是前面算过的跨机 all-reduce / all-to-all 的载体，它的 200/400GE 端口数与 rail 排布直接决定跨机并行效率。这篇按行业常见划分口径描述，具体机型以官方组网手册为准。

## 与 NVIDIA 体系对照

| 维度 | NVIDIA（H100 / B200） | 昇腾（A2 / A3 / 950） |
| --- | --- | --- |
| 卡间带宽 | NVLink 4/5：900 / 1800 GB/s 双向 | HCCS 392、D2D 784 GB/s 双向 |
| 机内交换 | NVSwitch 全互联 | HCCS fullmesh；超节点 UB 全互联 |
| scale-up 域 | 8 卡；NVL72 整柜 72 卡 | 8 卡；A3 384 卡；950 1024 卡 |
| scale-out | IB NDR/XDR 400/800 Gb/s | RoCE 200/400GE |
| 统一编址 | NVL72 的 NVLink 域（130 TB/s） | 超节点 48 TB（A3）/ 256 TB（950） |
| 单跳时延 | <1 µs（量级估计） | 200 ns（A3 官方）；RTT 3 µs（950 官方） |

读法：NVIDIA 的强项是**单卡带宽与软件生态**（900 / 1800 GB/s 对 392 / 784 GB/s）；昇腾的强项是**域的大小**（384 / 1024 卡统一编址 vs 单机 8 卡、整柜 72 卡）。两条路线回答的是同一个问题：张量并行与专家并行需要多大的全互联域。

## 对并行与 PD 分离的意义

**一、机内 TP。** 8 卡 64 MiB all-reduce，A2 用 392 GB/s 双向（单向约 196 GB/s）：0.60 ms；A3 用 784 GB/s 双向（单向 392）：0.30 ms；对比 H100 的 0.26 ms。单看机内，A2 的 TP all-reduce 比 H100 慢约 2.3 倍，A3 已接近。

**二、跨机 TP。** 把 TP 从 8 扩到 64 时，NVIDIA 必须跨机走 IB（50 GB/s 一口），昇腾则可以留在 UB 域内。若按单向 392 GB/s 估，N=64 的环公式只比 8 卡多 12% 时间（约 0.33 ms），仍与机内同量级——这正是「用域的大小补带宽差距」的具体含义。

**三、PD 分离。** 4 GiB KV（32K token）在 UB 域内搬约 11 ms；跨超节点走单口 400G 是 86–100 ms，八口聚合才回到 13–20 ms。所以昇腾上的 PD 分离，最佳形态是**同一个超节点内 prefill 与 decode 分池**；一旦跨超节点，就要按上一页的方法做多网卡聚合与块级并发。

**四、软件怎么接。** vLLM-Ascend 的通信调用栈如下：

{{fig:ascend-interconnect-stack|vLLM-Ascend 的通信调用栈：集合通信走 HCCL/HCCS，PD 分离的 KV 传输则单独走 kv_p2p / pd_pool 与 Mooncake 连接器。}}

- **集合通信**：`vllm-ascend/vllm_ascend/distributed/device_communicators/pyhccl.py` 通过 `HCCLLibrary.hcclAllReduce` 直接调 HCCL；`npu_communicator.py` 的 `all_reduce` 在 `world_size == 1` 时短路，否则先试量化 all-reduce，再交给父类（torch.distributed 的 HCCL 后端）。
- **PD 专用并行组**：`vllm_ascend/distributed/parallel_state.py` 的 `init_ascend_model_parallel` 除了常规 DP/TP/PP/EP 组，还建了 PD 专用组：`pd_tp_ratio` / `pd_head_ratio` 让 prefill 与 decode 的 TP 规模分开配置，另有 kvpp（KV 层并行）组。这说明「PD 分离下两边的并行度可以不一样」是被显式支持的。
- **KV 传输**：`vllm_ascend/distributed/kv_transfer/` 下有 `kv_p2p/mooncake_connector.py`（及多个变体）、`kv_pool`、`pd_pool`、`sparse_kv_offload` 与 `ascend_multi_connector.py`：同机可走显存 IPC / UB，跨机走 Mooncake 的 RDMA 传输引擎。

## 深入：灵衢总线与「逻辑超节点」

<details class="deep" markdown="1">
<summary>384 卡的超节点，为什么还能拆成 16/32/64 卡的小组用？</summary>

超节点把 384 张 NPU 连在一个全光 UB 网络里、全局统一编址，但不是一个「必须整块卖」的封闭系统。华为官方规格写明 Atlas 900 A3 SuperPoD 支持 16 / 32 / 64 / 128 / 256 / 384 卡多种逻辑超节点：在大域里划出多个小域，每个小域内部通信仍旧走 UB 内存语义，小域之间再退回网络语义。这样一套硬件既能跑大模型的大规模并行，也能切成多个服务。

另一头是往「冷」与「小」走：同一代的 Atlas 850E 是风冷超节点，官方口径支持扩展至 96 卡、内存带宽 4.0 TB/s，面向现有风冷机房。把这几条产品线摆在一起看，选择其实是同一个问题的两个维度：要多大域（96 / 384 / 1024），以及机房能接受液冷还是只能风冷。

</details>

## 自己算一遍

```python
def allreduce_ms(size_mib, n, bw_gbs):
    """环 all-reduce，bw_gbs 为单向有效带宽"""
    return (2 * (n - 1) / n) * size_mib * 1.048576 / bw_gbs   # MiB→MB 后 MB/(GB/s) 即毫秒

S = 64.0
print("8 卡 64 MiB all-reduce（单向带宽）:")
for name, bw in [("A2 HCCS 392 双向→196", 196), ("A3 D2D 784 双向→392", 392),
                 ("UB 392 单向", 392), ("NVLink 4 450 单向", 450), ("IB 400G 50 单向", 50)]:
    print(f"  {name:>24}: {allreduce_ms(S, 8, bw):.2f} ms")

kv_bytes = 32768 * 128 * 1024           # 32k token × 128 KiB/token = 4 GiB
print(f"\n32k token KV = {kv_bytes / 1024**3:.1f} GiB，点对点搬运：")
for name, bw in [("UB 内 392 GB/s", 392), ("8×400G 聚合 400 GB/s", 400),
                 ("单口 400G 50 GB/s", 50), ("单口 200GE 25 GB/s", 25)]:
    print(f"  {name:>22}: {kv_bytes / (bw * 1e9) * 1e3:.1f} ms")
```

```output
8 卡 64 MiB all-reduce（单向带宽）:
        A2 HCCS 392 双向→196: 0.60 ms
         A3 D2D 784 双向→392: 0.30 ms
                 UB 392 单向: 0.30 ms
           NVLink 4 450 单向: 0.26 ms
             IB 400G 50 单向: 2.35 ms

32k token KV = 4.0 GiB，点对点搬运：
           UB 内 392 GB/s: 11.0 ms
      8×400G 聚合 400 GB/s: 10.7 ms
         单口 400G 50 GB/s: 85.9 ms
        单口 200GE 25 GB/s: 171.8 ms
```

两段输出对着看：机内提升靠带宽翻倍（392→784），跨域提升靠域变大（不让流量出 UB）；而 PD 分离的可行性完全取决于 KV 传完之后落在哪个量级（10 ms 与 100 ms 是两种产品形态）。

## 常见误区

1. **把 392 GB/s 当单向**：A2 的 392 GB/s 是双向，单向约 196 GB/s；CloudMatrix384 论文的 392 GB/s 才是单向。
2. **以为超节点内所有通信都走 UB**：超节点之间与出网仍走 RoCE / VPC 平面。
3. **以为 384 卡是一个「大号 8 卡机」**：大域能让 TP/EP 开得更大，但需要算法与通信库匹配（all-to-all 类算子、KV 分块、分层并行组）。
4. **拿不同口径的数字对喷**：A3 的 784 GB/s 是双向 D2D，CloudMatrix384 的 392 GB/s 是单向 UB，换算后基本是同一量级。

## 接下一页

五套体系（NVLink、InfiniBand/RoCE、PCIe/CXL、HCCS/超节点）的数字散落在各页，最后一页把它们摆进一张带宽阶梯，给出通信代价模型，并回答最初的问题：并行策略与 PD 分离，该怎么跟着拓扑选。
