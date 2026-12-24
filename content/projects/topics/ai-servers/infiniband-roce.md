---
title: InfiniBand 与 RoCE：机间怎么连
summary: 出了 NVLink 域，并行与 PD 分离都要靠机间网络：InfiniBand 与 RoCEv2 都能做到单口 400 Gb/s 到 800 Gb/s、单跳 1–5 µs，但前者用专用链路和交换机，后者跑在以太网上要靠 PFC/ECN 兜底，取舍在运维与生态而不在带宽。
src: "[NVIDIA InfiniBand](https://www.nvidia.com/en-us/networking/products/infiniband/) · [Quantum-X800 Q3400 文档](https://networking-docs.nvidia.com/xdrswitcheshw/latest/introduction) · [InfiniBand Trade Association](https://www.infinibandta.org/) · [Mooncake（FAST'25）](https://arxiv.org/abs/2407.00079)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [ai-servers/nvlink-nvswitch, ai-servers/pcie-cxl, ai-servers/topology-cost, ai-servers/ascend-interconnect, llm-inference/pd-transport, inference-deployment/nvidia-multi, llm-inference/parallel-comm]
tags: [InfiniBand, RoCE, RDMA, 机间网络]
points:
  - 两种方案的差别与取舍
  - 交换机、网卡与线缆
  - 延迟与带宽的量级
---

## 跨出机箱之后：一次跨机 all-reduce 贵多少

上一页算过：8 卡做一次 64 MiB 的 all-reduce，在 NVLink 上 0.26 ms。现在把模型切成 16 份，分到两台 8 卡机器上，通信就要跨主机——每台机器的出口是 8 张 400 Gb/s 网卡，合计 400 GB/s，但**一次 all-reduce 的一条环路只能走一张网卡的一个方向**，也就是 50 GB/s。

同样 64 MiB、N=16 卡：环因子 2(16−1)/16 = 1.875，带宽部分 $1.875 \times 67.1\text{ MB} / 50\text{ GB/s} = 2.52$ ms。再乘每层两次、80 层，约 400 ms。这就是为什么「跨机张量并行」几乎没人做，除非把整个超节点做成一个域（下一个昇腾页与 NVIDIA 的 NVL72 都在干这件事）。

跨机通信真正承担的是另外三类活：流水线并行（PP，每层只传边界的激活）、专家并行（EP，MoE 的 all-to-all）、以及 PD 分离里的 KV cache 传输。它们的共同点是「消息更大、次数更少、能提前编排」，所以更适合交给机间网络。这一页把机间网络的两个主角拆开。

## 两种方案：同一套 RDMA 语义，两种承载方式

InfiniBand（IB）是一套从物理层到传输层的完整规范，由 InfiniBand 贸易协会（IBTA）维护：专用链路、专用交换机、原生的寻址（LID/GID）和基于信用的流控——**链路层就把拥塞与丢包管住了**，交换机不需要为丢弃重传负责。RoCEv2（RDMA over Converged Ethernet v2）则把 IB 的传输层语义（Verbs、可靠连接 RC、内存注册与 RDMA 读写）搬到了 UDP/IP 之上，可以跑在标准以太网交换机和光模块上。

{{fig:infiniband-roce-stack|左边是有完整链路层与网络层的 InfiniBand；右边是 RoCEv2：保留同一套传输层 RDMA 语义，但走 UDP/IP 和以太网。}}

两者对上层几乎是一回事：NCCL / HCCL 都通过 Verbs 接口调用 RDMA，程序看到的是「注册显存缓冲区 → 远端按地址读写 → 完成队列」。差别都在下层：

| 维度 | InfiniBand | RoCEv2 |
| --- | --- | --- |
| 链路与交换机 | 专用，原生信用流控 | 标准以太网，需 PFC / ECN 防丢包 |
| 网内计算 | 交换机内 SHARP 归约 | 取决于交换机厂商与部署 |
| 生态与供应商 | 基本由 NVIDIA（原 Mellanox）主导 | 多厂商，可复用现有以太网运维体系 |
| 运维难度 | 专用网络，配好即跑 | PFC 死锁、ECN 水线是常见坑 |
| 单价 | 高 | 较低 |

取舍不在带宽——两边都能做到 400 Gb/s 到 800 Gb/s 的端口——而在两处：**一是运维**（RoCEv2 要精心配置 PFC/ECN，配错会雪崩式掉速），**二是网内归约与生态**（SHARP 能在交换机里做部分归约，IB 天然支持）。

## 交换机、网卡与线缆

别被「400G/800G」里的 G 骗了：那是 **Gb/s（小写 b，比特）**，换算成字节要除以 8。单口 200 / 400 / 800 Gb/s 分别是 25 / 50 / 100 GB/s 的单向带宽。一台 8 卡机器每卡配一张网卡，整机出口就是：

{{fig:infiniband-roce-tiers|一台 8 卡机器在 HDR / NDR / XDR 三代网卡下的全网卡带宽（单向标称）。}}

三代主力器件对应关系（按 NVIDIA 公开资料）：

- **HDR**：200 Gb/s 端口，上一代平台。
- **NDR**：400 Gb/s 端口，Quantum-2 交换机为 64 口 × 400 Gb/s，搭配 ConnectX-7 系列网卡。
- **XDR**：800 Gb/s 端口，Quantum-X800 的 Q3400-RA/Q3401-RD 是 4U 144 口 × 800 Gb/s（72 个 OSFP 光笼，整机 115.2 Tb/s），搭配 ConnectX-8 SuperNIC；NVIDIA 文档写明其 200 Gb/s 每通道 SerDes 的两级 fat-tree 可接最多 10,368 张网卡。

一个 8 卡机器的 8 张网卡怎么接到交换机？主流做法是 **rail 优化拓扑**：每张 GPU 的第 k 张网卡固定接到第 k 台 leaf 交换机（rail k）。这样同一台机器里编号相同的 GPU 之间通信只走一台 leaf（一跳），不同 rail 的通信才上 spine 多一跳。并行策略（尤其是 EP 的 all-to-all）把通信对象排到同一个 rail 里，就等于把跨机路径「拉直」了。

{{fig:infiniband-roce-rail|rail 优化拓扑示意（8 卡机简化为 4 卡 4 网卡）：每张卡配一张网卡，同号卡接同一台 rail 交换机，同 rail 通信一跳直达。}}

线缆是常被低估的成本项：8 卡机 × 数十台机 + 两级 fat-tree，光模块与线缆数量往往是交换机口数的几倍。NVIDIA 的 144 口 Q3400 这类高 radix 交换机存在的意义之一，就是把三层网络压成两层、减少光模块数量。

## 延迟与带宽的量级

| 链路 | 单跳时延量级 | 来源/口径 |
| --- | --- | --- |
| InfiniBand NDR 端到端 | 1–2 µs | 二手对比资料，量级估计 |
| RoCEv2 端到端 | 2–5 µs | 二手对比资料，量级估计 |
| TCP/IP 以太网 | 数十 µs | 量级估计（协议栈与重传开销） |
| NVLink 域内 | < 1 µs | 量级估计 |

{{fig:infiniband-roce-latency|四种链路的单跳时延量级（条形为对数示意）：IB 比 RoCEv2 低约 1–3 µs，而两者都比 NVLink 高一个量级。}}

这些微秒在推理里怎么变成毫秒、再变成「能不能做 PD 分离」？把它们代进两个算例。

### 算例一：KV 块的传输时间

取 32 层、8 个 KV 头、头维 128、bf16 的模型，每个 token 的 KV 是 $2 \times 32 \times 8 \times 128 \times 2 = 128\text{ KiB}$。vLLM 的 KV 按块管理，一块常为 16 个 token，即 2 MiB。

- 2 MiB 走单口 400G（50 GB/s）不到 50 µs，比一次 32K prompt 的预填充（百毫秒到秒级）小三个量级，所以**块级别的 PD 分离是可行的**。
- 但一个 32K token 的请求，KV 是 4 GiB：单口 50 GB/s 要 80 多毫秒（算上协议效率约 100 ms），直接加在首字延迟（TTFT）上。**要么在同一个 NVLink 域内搬（约 10 ms），要么用 8 张网卡聚合（约 10–25 ms），要么就让上下文别太长。**

### 算例二：小消息的启动时延

16 卡环 all-reduce 一轮是 2(N−1)=30 步。即使每步启动时延只有 1 µs，一轮就是 30 µs；预填充每层两次、80 层是 4.8 ms，解码时每步都做就是 4.8 ms/步——这比很多场景里解码一步本身还长。这解释了为什么小消息的 all-reduce 要尽量留在 NVLink 域里，或者用 tree / 网内归约这类步数更少的算法。

## 软件怎么用这些网卡

**vLLM 的 PD 分离传输**：KV 从预填充实例到解码实例走 `vllm/distributed/kv_transfer/kv_connector/` 下的连接器。以 NIXL 连接器为例（`kv_connector/v1/nixl/`）：预填充实例配 `kv_role='kv_producer'`，解码实例配 `kv_role='kv_consumer'`（`connector.py` 的初始化报错文案就这么要求）；`connector.py` 注释写明同机对端走 UCX 的 `cuda_ipc`，跨机的对端则由 NIXL 后端走 RDMA，数据准备与拉取分为 push / pull 两条路径（同目录 `push_worker.py`、`pull_worker.py`）。

**Mooncake 的 Transfer Engine**：FAST'25 的 Mooncake 论文（arXiv:2407.00079）报告其传输引擎在 8 条 400 Gb/s 链路上达到 190 GB/s、在 4 条 200 Gb/s 链路上达到 87 GB/s，约为同链路 TCP 的 4.6 倍，并做了拓扑感知、NUMA 亲和与故障绕行。同一份工作也把 CPU 内存、DRAM 与 SSD 上的闲置空间汇成集群级 KV 缓存池——这提醒一件事：**能不能做 PD 分离，不只看单条链路多快，还看能否把多张网卡、多个对端并行喂满。** 仓库 `Mooncake` 中 `mooncake-transfer-engine` 是独立的 C++ 组件，vLLM 通过 `kv_connector/v1/mooncake_store/` 接入。

## 深入：为什么 RoCEv2 的运维比 IB 难

<details class="deep" markdown="1">
<summary>PFC 与 ECN 到底在补什么洞——为什么配错会雪崩？</summary>

InfiniBand 用基于信用的流控：发送端先确认接收端有缓冲区才发，所以链路层不丢包，不需要重传，也不会有拥塞时的大量重传风暴。RoCEv2 跑在以太网上，以太网默认「拥塞就丢」；RDMA 的可靠连接一旦丢包要回退重传，吞吐会骤降。于是 RoCEv2 用两套机制补：PFC（优先级流控）在端口快满时发暂停帧，让上游停发，避免丢包；ECN（显式拥塞通知）在交换机上给包头打标记，发送端据此降速（DCQCN 等算法）。

麻烦在于两者都是「要调」的：PFC 配错会产生暂停帧风暴，一张拥塞的端口会把上游与上游的上游一起停住；ECN 的水线设错则要么不生效、要么过早起作用。所以 RoCEv2 不是「带宽到了就一样」，而是一套需要有人持续看着的工程；小规模、同厂商、流量形状稳定的部署里它很好用，大规模异构时，IB 的「专网专管」省心很多。

</details>

## 自己算一遍

```python
KV_PER_TOKEN = 2 * 32 * 8 * 128 * 2          # 2(K/V) × 32 层 × 8 KV 头 × 128 维 × bf16 = 128 KiB

def xfer_ms(nbytes, bw_gbs, eff=0.85, alpha_us=3.0):
    """点对点搬运：有效带宽打 0.85 折，再加一次启动时延"""
    return nbytes / (bw_gbs * 1e9 * eff) * 1e3 + alpha_us / 1000

print(f"每 token KV = {KV_PER_TOKEN / 1024:.0f} KiB")
for name, bw in [("单口 200GbE", 25), ("单口 400G NDR", 50), ("单口 800G XDR", 100),
                 ("8×400G 整机", 400), ("NVLink 单向", 450)]:
    blk = xfer_ms(16 * KV_PER_TOKEN, bw)
    ask = xfer_ms(32768 * KV_PER_TOKEN, bw)
    print(f"{name:>12} {bw:>3} GB/s: 16-token 块 {blk * 1000:7.1f} µs，32k prompt {ask:6.1f} ms")
```

```output
每 token KV = 128 KiB
   单口 200GbE  25 GB/s: 16-token 块   101.7 µs，32k prompt  202.1 ms
 单口 400G NDR  50 GB/s: 16-token 块    52.3 µs，32k prompt  101.1 ms
 单口 800G XDR 100 GB/s: 16-token 块    27.7 µs，32k prompt   50.5 ms
   8×400G 整机 400 GB/s: 16-token 块     9.2 µs，32k prompt   12.6 ms
   NVLink 单向 450 GB/s: 16-token 块     8.5 µs，32k prompt   11.2 ms
```

看最后两行就能读出 PD 分离的工程约束：块小的时候，微秒级的时延项占了大头，**多流并发**（多块同时传）才能把网卡吃满；上下文一长，总量变大，单口的带宽成为硬上限——这就是为什么生产上的跨机 PD 分离要么配 8 张网卡的聚合、要么把上下文切短、要么干脆用超节点把传输留在域内。

## 常见误区

1. **把 400 Gb/s 写成 400 GB/s**：差 8 倍。
2. **拿整机 8 卡聚合的 400 GB/s 估单流 all-reduce**：环 all-reduce 的一条链只用一个端口（50 GB/s）；多网卡只有在多流（多块 KV、多个专家、多个方向）时才用得上。
3. **以为 RoCEv2「打开 PFC」就等效 IB**：配置不当会出现 PFC 风暴与死锁，性能可能远低于 IB；集群规模越大，IB 的运维优势越实在。
4. **只看平均带宽不看尾时延**：PD 分离里 KV 传输拖尾会直接抬高 TTFT 的 p99。
5. **以为 IB 的「无损」就没有拥塞**：信用流控避免丢包，但热点链路上的速率下降仍然存在；SHARP 与拓扑排布仍然重要。

## 接下一页

跨机看完了，回到机器里面：GPU 与 CPU、网卡、NVMe 之间那条通用总线是 PCIe，而 CXL 想在它上面加一层「内存语义」。下一页算清 PCIe 代际、CXL 能做什么，以及权重加载和 KV 卸载各走哪条路。
