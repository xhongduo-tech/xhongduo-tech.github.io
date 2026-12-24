---
title: PCIe 与 CXL：CPU 与加速卡之间
summary: PCIe 是 GPU 与 CPU、网卡、NVMe 之间唯一通用的总线，Gen5 x16 单向约 63 GB/s（约为 NVLink 4 单向的七分之一）、Gen6 约 121 GB/s（约三分之一）；CXL 在 PCIe 上加了内存语义，适合放「大而冷」的权重与 KV，不适合热路径。
src: "[PCI-SIG PCIe 6.0 发布（Business Wire）](https://www.businesswire.com/news/home/20220111005018/zh-CN) · [PCI-SIG](https://pcisig.com/) · [CXL Consortium](https://www.computeexpresslink.org/) · [vLLM KV 卸载连接器源码](https://github.com/vllm-project/vllm/tree/main/vllm/distributed/kv_transfer/kv_connector/v1)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [ai-servers/checkpoint-loading, ai-servers/kv-offload-path, ai-servers/nvlink-nvswitch, ai-servers/infiniband-roce]
tags: [PCIe, CXL, 权重加载, KV 卸载]
points:
  - PCIe 代际与带宽
  - CXL 能带来什么
  - KV 卸载与权重加载走哪条路
---

## 一条绕不开的通用总线

前两页的 NVLink 和 InfiniBand 都是「专用快车道」。但一张加速卡还要和三类设备打交道：CPU 与主机内存（启动、采样、参数同步）、网卡（RDMA 发送）、NVMe 固态盘（加载权重）。这三条路无一例外要走 PCIe。所以 PCIe 从来不快在「绝对带宽」，它快在「覆盖面」：几乎所有外设都挂在它上面。

既然 GPU 之间可以走 450 GB/s 单向的 NVLink，为什么权重还要从盘里经 PCIe 慢慢搬、为什么 KV 卸载走 PCIe 就变慢？因为路径固定：NVMe → PCIe 交换机 → 主机内存 → PCIe → HBM，每一跳都要交 PCIe 的过路费。这一页把这条过路费算清楚。

## PCIe 代际：每代翻倍，仍差一个数量级

PCIe 的速率单位是 **GT/s**（每秒十亿次传输），不是 Gb/s。编码方式不同，换算出的有效带宽也不同：

| 代际 | 速率 / 通道 | 编码 | x16 单向标称 | x16 单向可用（约） |
| --- | --- | --- | --- | --- |
| PCIe 4.0 | 16 GT/s | 128b/130b | 32 GB/s | 31.5 GB/s |
| PCIe 5.0 | 32 GT/s | 128b/130b | 64 GB/s | 63 GB/s |
| PCIe 6.0 | 64 GT/s | PAM4 + Flit（1b/1b） | 128 GB/s | 121 GB/s |
| PCIe 7.0 | 128 GT/s | PAM4 + Flit | 256 GB/s | 242 GB/s（标称值减半） |

PCIe 6.0 由 PCI-SIG 在 2022 年 1 月正式发布，速率从 5.0 的 32 GT/s 翻倍到 64 GT/s，x16 双向带宽 256 GB/s；它改用 PAM4 信号并引入轻量 FEC/CRC 来压误码率。实际可用带宽要扣掉编码与协议开销：5.0 的 x16 单向约 63 GB/s，6.0 约 121 GB/s；官方口头常报「双向」，所以你会看到 128 / 256 GB/s 这种数字，那正好是表中单向的两倍。

{{fig:pcie-cxl-gen|PCIe 4.0 到 7.0 的 x16 单向带宽，并把 NVLink 4 的单卡单向 450 GB/s 放在同一尺度上作对照。}}

把这张图记住一个比例就够了：**PCIe 5.0 x16 的单向带宽（63 GB/s）只有 NVLink 4 单卡单向（450 GB/s）的七分之一左右。** 这就是为什么 GPU 之间的全归约不能走 PCIe，而必须靠 NVSwitch。

## 拓扑：CPU、GPU 与 PCIe 交换机的位置

一台典型 8 卡机器里，PCIe 的角色是「中转站」：GPU 的下行通往 CPU、网卡、NVMe；GPU 之间的高速流量走上方的 NVLink 域。

{{fig:pcie-cxl-topology|典型的连接关系：GPU 之间走 NVLink（不经过 PCIe）；GPU 到 CPU、网卡、NVMe、CXL 内存扩展要经过 PCIe 交换机。}}

图里有两条值得记住的细节：

1. **GPUDirect RDMA**：网卡可以直接对 GPU 显存做 DMA，绕过 CPU 与主机内存的两次拷贝。但数据仍然要过 PCIe——所以「绕过 CPU」不等于「绕过 PCIe」，机间带宽仍以 PCIe 的出口为上限。
2. **一台主机里的多条上行**：若 8 张卡、每张都配一个 x16 的 Gen5 口，上行带宽需求就超过多数主板的 PCIe lane 总数，实际产品会按比例分配（例如 GPU 用 x16，网卡用 x8 或 x16）。**买机器时要看 PCIe 拓扑是否「均衡」，而不是只看 PCIe 代数。**

## CXL：在 PCIe 上长出的内存语义

CXL 是 PCIe 物理层之上的协议复用：CXL.io（兼容 PCIe 的 I/O）、CXL.cache（一致性缓存）、CXL.mem（让 CPU 以普通 load/store 指令访问扩展内存）。CXL 1.1/2.0 跑在 PCIe 5.0 的 32 GT/s 上，CXL 3.0/3.1 跑在 64 GT/s 上（与 PCIe 6.0 同一代速率），并支持内存池化与交换机互联。

它能带来什么？一句话：**突破本地 DIMM 插槽与通道数带来的容量上限，把内存变成可池化、可扩大的资源。** 放在推理场景里对应两件事：主机内存不足以容纳被卸载的权重或 KV 时，可以扩一部分慢一点的内存；多台机器共享内存池时，可以放共享的权重副本。

它的代价在时延：

{{fig:pcie-cxl-latency|本地 DRAM、CXL 扩展内存、NVLink 对端显存与跨 PCIe 显存的访问时延量级（均为量级估计，条形为对数示意）。}}

本地 DRAM 约 80–100 ns；CXL 内存扩展按量级估计在 200–400 ns（比本地 DRAM 慢几倍）；跨 PCIe 访问对端显存的量级是 1–2 µs。这意味着 CXL 适合放「大而冷」的数据：被换出的权重、长上下文里不再被热的 KV 页、共享前缀；**不适合**放在每步解码都要读的热路径上——解码 step time 通常只有十几到几十毫秒，而一次慢内存访问就比 HBM 多出数百纳秒，量变积累成停顿。

CXL 的设备分三类：Type 1 是只带缓存的加速器，Type 2 是带本地内存的加速卡（GPU / 加速器），Type 3 是内存扩展设备（最常见的 CXL 内存条与内存池）。在推理机房的实际落地里，最常见的是 Type 3：把主机内存从 1–2 TB 扩到数倍，用于放被卸载的权重、长上下文的冷 KV 页与前缀缓存；而 Type 2 的设备目前更多是生态方向而不是主流配置。读规格时看到「支持 CXL 2.0」要追问一句：支持的是 CXL.io（仅兼容 PCIe）、CXL.mem（内存语义）还是两者都有，链路是 x8 还是 x16——带宽差一倍，x8 的 CXL 内存甚至比双通道本地 DDR 还慢。

!!! hint "CXL 和 NVLink-C2C 是不同的东西"
    两者都能做「CPU 与 GPU 之间的一致性互联」，但 NVLink-C2C 是 NVIDIA 专有链路（Grace 与 Blackwell 之间），不走 PCIe；CXL 是开放的行业标准，走 PCIe 物理层。不要把 CXL 当成 NVLink 的平价替代品。

## KV 卸载与权重加载：两条路各要多久

**权重加载（冷启动）**：15 GiB 的 8B 模型 fp16 权重，从 NVMe 读进来、经 PCIe 写入 HBM。瓶颈是 PCIe 与盘：单块 PCIe 5.0 NVMe 的顺序读约 7 GB/s 量级，经 PCIe 5.0 x16 的上限 63 GB/s。

**KV 卸载（运行中）**：显存不足时把 KV 页换到主机内存或 CXL 内存，需要时再换回。以 4 GiB KV 为例：

{{fig:pcie-cxl-kv-time|把 4 GiB KV（32K token 的 GQA 模型）搬到下一层所需要的时间：HBM 内、NVLink、8 张 400G 网卡、PCIe 5.0 x16、单口 400G。}}

这张图给出三个结论：

1. **卸载到主机内存（走 PCIe）比在 HBM 内读慢约 50 倍**：4 GiB 要 68 ms。若每步解码都要换入一个 4 GiB 的 KV，解码的步频就被打死了。
2. **卸载只对「不常换入的冷 KV」划算**：例如被抢占后长时间不用、或长对话的老前缀。
3. **换 8 张网卡聚合走 RDMA（10.7 ms）反而比 PCIe 快**：这就是 Mooncake 把 KV 池放在 CPU 内存里、用多个网卡传输的原因——瓶颈在盘与 PCIe，不在网络。

## 源码：卸载走哪条连接器

vLLM 的 KV 传输与卸载接口都在 `vllm/distributed/kv_transfer/kv_connector/v1/` 下，同目录下几种路径并存：

- `simple_cpu_offload_connector.py`、`offloading_connector.py`：把 KV 块换到主机内存（CPU offload），走的就是本页说的 PCIe 路径；
- `mooncake_store/`、`nixl/`：走 RDMA 网卡，把 KV 送到远端或分布式缓存；
- `kv_connector/v1/umbp/`：面向大规模池化的另一套连接器实现。

连接器不改变显存的块布局，只是把「块拷贝」的目标地址从 HBM 换成主机内存或网卡注册的内存区——所以它的带宽上限始终是总线带宽。

## 深入：PCIe 6.0 为什么还没普及到推理机上

<details class="deep" markdown="1">
<summary>带宽翻倍、标准也发布了，为什么升级慢？</summary>

PCIe 6.0 把速率从 32 GT/s 提到 64 GT/s，代价是信号从 NRZ 换成 PAM4（每个 UI 传 2 比特），噪声容限变小，必须加轻量级 FEC 与 CRC，再加上 256 字节的 FLIT 编码。这意味着一整段链路需要更强的信号处理、更多 retimer、更高功耗与更严的走线损耗预算（标称通道损耗预算从上一代的 36 dB 收紧到 32 dB）。

对推理服务器来说，GPU 之间走的是 NVLink，不靠 PCIe；真正吃 PCIe 的是网卡、NVMe 与 CXL 设备。400G 网卡只需要 x16 Gen5（约 63 GB/s 留出余量）；除非要堆到 800G 网卡或做 CXL 内存池，否则 Gen5 已经把需求盖住。所以 Gen6 先出现在交换芯片、SSD 与高端 GPU 上，整机与线缆生态的换代仍在走。

</details>

## 自己算一遍

```python
GIB = 1024 ** 3 / 1e9          # 1 GiB 等于多少 GB（十进制），避免 GiB/GB 混用

def pcie_gbs(gen):
    """各代 x16 单向可用带宽（GB/s，已扣编码与协议开销的量级值）"""
    return {4: 31.5, 5: 63.0, 6: 121.0}.get(gen, 63.0)

def xfer_ms(gb, bw_gbs):
    return gb / bw_gbs * 1000

print("15 GiB 权重从盘加载到 HBM（盘 7 GB/s，PCIe 按代际）：")
for gen in (4, 5, 6):
    bw = pcie_gbs(gen)
    print(f"  Gen{gen}: 盘 7 GB/s → {xfer_ms(15 * GIB, 7.0):.0f} ms；纯 PCIe {bw:>5.1f} GB/s → {xfer_ms(15 * GIB, bw):.0f} ms")

print("4 GiB KV 卸载到主机内存（PCIe 5.0 x16，63 GB/s，不含协议开销）：")
print(f"  {xfer_ms(4 * GIB, 63.0):.0f} ms；而在 HBM 内读一遍（3.35 TB/s）只要 {xfer_ms(4 * GIB, 3350):.1f} ms")
```

```output
15 GiB 权重从盘加载到 HBM（盘 7 GB/s，PCIe 按代际）：
  Gen4: 盘 7 GB/s → 2301 ms；纯 PCIe  31.5 GB/s → 511 ms
  Gen5: 盘 7 GB/s → 2301 ms；纯 PCIe  63.0 GB/s → 256 ms
  Gen6: 盘 7 GB/s → 2301 ms；纯 PCIe 121.0 GB/s → 133 ms
4 GiB KV 卸载到主机内存（PCIe 5.0 x16，63 GB/s，不含协议开销）：
  68 ms；而在 HBM 内读一遍（3.35 TB/s）只要 1.3 ms
```

输出里 15 GiB 权重那一行说明一个常被忽略的事实：**加载慢的往往是盘而不是 PCIe**；而当 KV 卸载发生时，数据在盘与总线之间往返，68 ms 一次的代价决定了它只能用于冷数据（与上面那张图一致：4 GiB ÷ 63 GB/s ≈ 68 ms）。

## 常见误区

1. **把 PCIe 的 GT/s 当 GB/s**：PCIe 5.0 x16 是 32 GT/s、单向 63 GB/s，不是 256 GB/s（那是 6.0 的双向标称）。
2. **以为 GPUDirect 就不用过 PCIe**：它只绕过了 CPU 和主机内存，DMA 仍走 PCIe 根端口。
3. **把 CXL 当「更快的显存」**：CXL.mem 是纳秒到百纳秒级的慢速扩展，带宽也只有 PCIe 级别，放不进解码热路径。
4. **忽略 PCIe 拓扑均衡**：8 卡 + 8 网卡同时跑，实际吞吐可能被上行 lane 数卡住。

## 接下一页

到这里，NVIDIA 体系的三层链路（NVLink 机内、InfiniBand/RoCE 机间、PCIe 兜底）就齐了。下一张看国产体系：昇腾的 HCCS 卡间互联、灵衢超节点，以及它在带宽阶梯上站的位置。
