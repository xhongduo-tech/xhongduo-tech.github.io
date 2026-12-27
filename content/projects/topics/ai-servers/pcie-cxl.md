---
title: PCIe 与 CXL：CPU 与加速卡之间
summary: 八个 400G 端口为什么不能保证一张卡在 11 ms 内收到 4 GiB？从 PCIe 单向有效载荷、共享上行和 GPU 入口做三次约束检查，再用并发深度估算 CXL 扩展内存的访问代价。
src: "[PCI-SIG 6.0 与 7.0 FLIT 字节划分](https://pcisig.com/blog/pcie-70-specification-next-generation-performance-meet-needs-advanced-ai-applications-webinar) · [PCI-SIG 7.0 规格问答](https://pcisig.com/faq?field_category_value%5B%5D=pci_express_7.0) · [CXL 2.0](https://computeexpresslink.org/wp-content/uploads/2024/02/CXL-2.0-Specification.pdf) · [GPUDirect RDMA](https://docs.nvidia.com/cuda/gpudirect-rdma/) · [GPUDirect Storage](https://docs.nvidia.com/gpudirect-storage/overview-guide/index.html) · [vLLM v0.35.0 连接器](https://github.com/vllm-project/vllm/tree/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1)"
verified: 2026-12-27
updated: 2026-12-27
math: true
ran: Python 3.12.16
see_also: [ai-servers/checkpoint-loading, ai-servers/kv-offload-path, ai-servers/nvlink-nvswitch, ai-servers/infiniband-roce]
tags: [PCIe, CXL, 权重加载, KV 卸载]
points:
  - PCIe 代际与带宽
  - CXL 能带来什么
  - KV 卸载与权重加载走哪条路
---

## 一条绕不开的通用总线

一份采购清单写着「八个 400G 端口」。若要把 4 GiB 的 KV 从远端搬到 GPU，先确认这批 KV 最后是分散进入八张卡，还是集中进入一张卡。集中时，最后一个入口就可能比八个网口的总和慢六倍。

以下讨论常见的离散 GPU 与 PCIe 互联。主机暂存的加载路径可以是 NVMe 读到主机 DRAM，再将权重复制到 GPU。若平台、驱动与文件系统支持 GPUDirect Storage，存储到显存的数据路径可绕开 CPU 侧中转缓冲。CPU 与 GPU 也可能采用 NVLink-C2C 等独立互联。先画实际路径，再把传输时间相加。

## PCIe 代际：每代翻倍，仍差一个数量级

PCIe 规格以每条 lane 的 GT/s 表示速率。以下代际中，用标称数值乘实际协商宽度再除以 8，得到单向原始 GB/s。双向总和再乘二。第六代和第七代的标称值已包含 PAM4 的速率提升，别再多乘一个 2。

| 代际 | 每 lane 速率 | x16 单向原始 | x16 双向合计 | 单向留给下一级的上限 |
| --- | --- | --- | --- | --- |
| Gen4 | 16 GT/s | 32 GB/s | 64 GB/s | 扣 128b/130b 编码后约 31.51 GB/s |
| Gen5 | 32 GT/s | 64 GB/s | 128 GB/s | 扣 128b/130b 编码后约 63.02 GB/s |
| Gen6 | 64 GT/s | 128 GB/s | 256 GB/s | FLIT 内 TLP 区约 118 GB/s |
| Gen7 | 128 GT/s | 256 GB/s | 512 GB/s | FLIT 内 TLP 区约 236 GB/s |

最后一列有意写出扣掉了什么。Gen6、Gen7 的 256 字节 FLIT 里，236 字节放事务层包（TLP），6 字节放数据链路层信息（DLP），CRC 与 FEC 各占 8 和 6 字节。Gen6 x16 的 $128\times242/256=121$ GB/s 仍包含 DLP。只取 TLP 区得到 $128\times236/256=118$ GB/s，**里面还有包头**。不能把任何一列直接用作应用拷贝速度。

{{fig:pcie-cxl-gen|按原始标称值比较不同代际。PCIe x16 是一个端口，NVLink 4 是 HGX H100 8 卡版本的单卡链路总和。}}

GPU 可以在允许 P2P 的 PCIe 拓扑上运行归约。是否值得改走 NVLink，应看实际算法、消息谱和排队。用 450 除以 63 得到的比值只对理想大块单向传输有参考意义。

## 拓扑：CPU、GPU 与 PCIe 交换机的位置

检查实际协商的速率和链路宽度、每张卡与网卡所属的交换机、CPU 插槽和 NUMA 节点。分别画出冷启动、主机卸载与远端传输三条数据路径，标明哪些链路会被共用。

{{fig:pcie-cxl-topology|一种示意连接。GPU 和网卡在同一 PCIe 交换机下，内存扩展则接在支持 CXL 的主机端口上。箭头仅示意连接，传输可双向进行。}}

GPUDirect RDMA 能让网卡直接访问已注册的 GPU 显存。若对应事务在交换机内转发，可以不经 CPU 根端口。若需跨主机桥或退回主机缓冲，约束就不同。实测时分开做单流与多流、读与写，同步观察设备间路径和上行计数增量。单流快而多流总速率几乎不变时，优先排查共享段和内存控制器。

## CXL：在 PCIe 上长出的内存语义

CXL 复用 PCIe 物理链路技术。CXL.io 用于设备发现、配置与 I/O。CXL.cache 允许设备一致地缓存主机内存，CXL.mem 让主机访问设备内存。以 CXL 2.0 为例，Type 1 支持 io 与 cache，Type 2 同时支持三者，Type 3 用 io 与 mem 提供内存扩展。只看到主板有 PCIe 插槽不能推断具备 CXL.mem，需核对主机端口、交换路径、设备和系统配置。

**扩容要同时问并发深度。** 假设每次未命中都需要独立取回 64 B，平均一次往返延迟为 $L$，有 $D$ 个独立请求在途。只按延迟推算，持续带宽不超过 $64D/L$，还要和链路、内存本身的上限取最小值。下图固定两档假设延迟，对照相同的访问目标。

{{fig:pcie-cxl-latency|假设每次独立取 64 B，目标 16 GB/s。100 ns 时平均需要 25 个在途访问，300 ns 时需要 75 个。这组数用于敏感性分析，未对具体 DRAM 或 CXL 设备计时。}}

若数据结构必须等前一次读取才能得到下一地址，即使接口支持很多并发，程序也发不出去。相反，批量搬运连续的冷前缀有机会利用预取、并行与重叠。读写模式、NUMA 放置和缓存命中都要控制后再比较。把内存池分配给多个主机，也不自动意味着能同时共享同一份权重页。

!!! hint "CXL 和 NVLink-C2C 是不同的东西"
    两者都能做「CPU 与 GPU 之间的一致性互联」，但 NVLink-C2C 是 NVIDIA 专有链路（Grace 与 Blackwell 之间），不走 PCIe；CXL 是开放的行业标准，走 PCIe 物理层。不要把 CXL 当成 NVLink 的平价替代品。

## KV 卸载与权重加载：两条路各要多久

**权重加载。** 假设读入的权重文件正好 15 GiB，盘的持续读带宽为 7 GB/s，主机到单卡链路上限取 63 GB/s。若先读完再复制，理想数据时间约为 2.30 + 0.26 = 2.56 秒。充分分块、两段能完美流水时，下界趋近 2.30 秒，还要另计首尾开销、反序列化和模型初始化。这里 7 GB/s 是教学输入，不是某代 NVMe 的上限。

**KV 传输。** 32 层、每层 8 个 KV 头、头宽 128、K 和 V 都用双字节，单位置共 $32\times8\times128\times2\times2=131072$ B。32768 个位置正好 4 GiB。忽略分块、元数据、共享和复制。

{{fig:pcie-cxl-kv-time|相同尺寸的单段带宽下界。HBM 项只读一次，不能当作完整拷贝。八口聚合一项要求数据可分流且两端路径无共享瓶颈。}}

1. 单张 GPU 只经一条 Gen5 x16 接收时，八口总共 400 GB/s，最后一段最多约 63 GB/s，理想下界约 68.2 ms。反向再搬回去要另算。
2. 数据均匀分给八张 GPU，每张独立连接一个 400G 网口，且两端均能并行时，单路只需搬 512 MiB。理想下界才降到约 10.7 ms。若多路共同经过一个 63 GB/s 上行，仍要按共享容量限制。
3. 一路分配了 40% 的载荷，即使余下七路完全均衡，该路以 50 GB/s 传完也要约 34.4 ms。查看最慢分片比只看全机平均利用率更有帮助。

## 源码：卸载走哪条连接器

在 vLLM v0.35.0，沿 `vllm/distributed/kv_transfer/kv_connector/v1/` 检查实际启用的连接器和后端。

- `simple_cpu_offload_connector.py`、`offloading_connector.py` 需要核对主机缓冲、块大小和实际换入、换出量。主机内存换入不必从盘读取。
- `nixl/` 和 `mooncake_store/` 提供不同传输与存储路径。不能仅凭连接器名称认定本次走了 RDMA。
- 基类的 `get_required_kvcache_layout` 可以要求特定 KV 布局。预填充侧和解码侧 TP 数不同，还要看 `nixl/tp_mapping.py` 如何把头分配到远端 rank。存在重排、重复传输或暂存时，记录物理字节数和逻辑命中量。

## 深入：PCIe 6.0 为什么还没普及到推理机上

<details class="deep" markdown="1">
<summary>带宽翻倍、标准也发布了，为什么升级慢？</summary>

这里讨论升级条件，不对某个时间点的市场渗透率作判断。Gen6 引入 PAM4、FLIT、FEC 与 CRC，一条路径的速率还取决于端点、交换机、主机端口和实际协商结果。只升级主板，旧端点仍可能降速运行。

400G 端口单向标称 50 GB/s，用 Gen5 x16 的编码后 63 GB/s 作为初筛还留有余量，若只协商到 x8 就只剩约 31.5 GB/s。800G 端口则是 100 GB/s，单条 Gen5 x16 即使给足全部容量也送不满。对具体网卡还要看是否有第二条主机接口，以及双向并发是否受别处限制。

</details>

## 自己算一遍

这段代码用同一个单位函数比较单段和多段，下界假定各段可以并行。把 `shared` 从 400 改成 63，就能模拟多路共享一个较窄入口。

```python
from math import ceil

def ms(data_bytes, gbps):
    return data_bytes / (gbps * 10**6)

for gen, gt in [(4,16), (5,32), (6,64), (7,128)]:
    raw = gt*16/8
    ratio = 128/130 if gen < 6 else 236/256
    print("Gen", gen, "单向原始与分层扣减 GB/s", raw, round(raw*ratio, 2))

size = 15*2**30
disk, link = ms(size,7), ms(size,63)
print("权重串行与理想流水下界 ms", round(disk+link), round(max(disk,link)))

kv = 32768*32*8*128*2*2
assert kv == 4*2**30
for name, largest, shared in [("单卡入口",1/8,63), ("八路均衡",1/8,400),
                              ("八路偏斜",0.4,400)]:
    lower = max(ms(kv,shared), ms(kv*largest,50))
    print(name, "下界 ms", round(lower,1))

for ns in (100,300):
    print(ns, "ns，16 GB/s 所需平均在途数向上取整", ceil(16*ns/64))
```

```output
Gen 4 单向原始与分层扣减 GB/s 32.0 31.51
Gen 5 单向原始与分层扣减 GB/s 64.0 63.02
Gen 6 单向原始与分层扣减 GB/s 128.0 118.0
Gen 7 单向原始与分层扣减 GB/s 256.0 236.0
权重串行与理想流水下界 ms 2557 2301
单卡入口 下界 ms 68.2
八路均衡 下界 ms 10.7
八路偏斜 下界 ms 34.4
100 ns，16 GB/s 所需平均在途数向上取整 25
300 ns，16 GB/s 所需平均在途数向上取整 75
```

物理部署中，先用一条独立路径测持续值，再逐条增加并发。若测得延迟低于推导下界，优先核对有效字节是否减少、计时是否只到提交或开始得太晚，以及传输是否绕开了假定的共享段。

## 常见误区

1. **把 PCIe 的 GT/s 当 GB/s**：PCIe 5.0 x16 是 32 GT/s、单向 63 GB/s，不是 256 GB/s（那是 6.0 的双向标称）。
2. **混淆绕过主机缓冲和绕过 PCIe。** 在同一交换机下可能无需到达根端口，但仍占用端点链路。
3. **只问 CXL 能扩多大。** 同时问访问粒度、可用并发与实际热数据命中率。
4. **忽略 PCIe 拓扑均衡**：8 卡 + 8 网卡同时跑，实际吞吐可能被上行 lane 数卡住。

## 接下一页

到这里，NVIDIA 体系的三层链路（NVLink 机内、InfiniBand/RoCE 机间、PCIe 兜底）就齐了。下一张看国产体系：昇腾的 HCCS 卡间互联、灵衢超节点，以及它在带宽阶梯上站的位置。
