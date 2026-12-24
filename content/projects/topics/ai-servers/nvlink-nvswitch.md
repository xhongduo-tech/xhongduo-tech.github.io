---
title: NVLink 与 NVSwitch：机内 GPU 怎么连
summary: 机内互联是并行推理的第一道带宽门槛：NVLink 把单卡双向带宽从 160 GB/s 推到 1.8 TB/s，NVSwitch 把 8 卡乃至 72 卡变成全互联域，两者一起决定张量并行能开多大、一次 all-reduce 要多久。
points:
  - NVLink 的带宽与代际
  - NVSwitch 解决什么问题
  - 全互联拓扑对张量并行的意义
src: "[NVIDIA NVLink 与 NVLink Switch](https://www.nvidia.com/en-us/data-center/nvlink/) · [Introducing NVIDIA HGX H100](https://developer.nvidia.com/blog/?p=46100) · [第三代 NVSwitch](https://developer.nvidia.com/blog/?p=53977) · [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [ai-servers/accelerator-card, ai-servers/infiniband-roce, ai-servers/topology-cost, llm-inference/roofline, ai-servers/ascend-interconnect, ai-servers/nvidia-servers, inference-deployment/nvidia-multi, ai-servers/pcie-cxl]
tags: [NVLink, NVSwitch, 张量并行, all-reduce]
---

## 先问一个具体问题：8 张卡之间，一次 all-reduce 要多久

张量并行（TP）的代价几乎全写在 all-reduce 上：把一层的矩阵按列或按行切成 8 份分给 8 张卡，每张卡算完自己那一份，就要把结果加起来再发给所有人。一个 Transformer 层里，注意力之后一次、MLP 之后一次，共两次。

这次通信要搬的数据量是「token 数 × 隐藏维 × 每元素字节数」。取一个常见的形状：预填充阶段 4096 个 token、隐藏维 8192、bf16，那么：

$$S = 4096 \times 8192 \times 2 = 64\text{ MiB}$$

8 张卡做环 all-reduce 的时间是 $\frac{2(N-1)}{N} \cdot \frac{S}{B}$，8 卡时前面的系数是 1.75。同样 64 MiB，落在不同链路上：

{{fig:nvlink-nvswitch-allreduce|同一张 64 MiB 的张量，在 NVLink、PCIe、InfiniBand 三条链路上做一次 8 卡 all-reduce 的耗时（条长按时延比例绘制）。}}

把这张图乘上「每层两次 × 80 层」，差别就从毫秒级放大到几百毫秒：NVLink 上约 42 ms，InfiniBand 上约 376 ms。**并行策略不是先看算力，而是先看链路站在哪一档。** 这一页只回答第一档：机箱里面那几条线。

## NVLink：一条不走 PCIe 的专用总线

为什么 GPU 之间不直接用 PCIe？因为 PCIe 是为「主机连外设」设计的通用 I/O 总线：PCIe 5.0 x16 的单向标称带宽是 64 GB/s（扣掉编码开销约 63 GB/s），而且任何两张卡之间的通信都要穿过 CPU 的 root complex，沿途还要和其他设备共享。GPU 之间的 all-reduce 又频繁又是突发的大流量，走这条路等于把高速路引进了市政街道。

NVLink 的做法是把 GPU 之间连成点对点的专用链路，不经过 CPU、不经过主机内存、不经过 PCIe root complex。协议上支持直接读写对端显存（load/store）、原子操作和一致性访问，CUDA 用 peer-to-peer 访问和统一虚拟地址空间把它暴露给程序。每张卡上有多条链路，每条链路有固定的收发带宽，于是单卡带宽就是「链路数 × 单链路速率」：

{{fig:nvlink-nvswitch-bandwidth|每张加速卡的双向互联带宽：PCIe 5.0 x16 与 NVLink 五代。绿条是当前主力 B200 的 NVLink 5，黄条是上一代 H100 的 NVLink 4。}}

| 代际 | 架构（代表卡） | 链路数 / 卡 | 双向带宽 / 卡 |
| --- | --- | --- | --- |
| NVLink 1 | Pascal（P100） | 4 | 160 GB/s |
| NVLink 2 | Volta（V100） | 6 | 300 GB/s |
| NVLink 3 | Ampere（A100） | 12 | 600 GB/s |
| NVLink 4 | Hopper（H100） | 18 | 900 GB/s |
| NVLink 5 | Blackwell（B200） | 18 | 1.8 TB/s |
| NVLink 6 | Vera Rubin（Rubin） | 未核实 | 3 TB/s |

其中 Hopper 与 Blackwell 的数字来自 NVIDIA 官方页面（HGX H100 的第四代 NVLink 双向 900 GB/s；GB200 NVL72 的第五代 NVLink 每 GPU 1.8 TB/s），前几代按 NVIDIA 各代架构白皮书的公开口径整理；第六代来自 NVIDIA 的 NVLink 页（每 GPU 3 TB/s 双向，是上一代的 1.7 倍、PCIe Gen6 的 12 倍），链路数本页未核实。

读这张表要抓住一个容易被忽略的单位：**表里是「双向」**，也就是收加发合计。做带宽预算时真正管用的是单向——H100 单卡单向 450 GB/s。下一节的算例全部用单向数字。

!!! warning "900 GB/s 不是单向 900"
    官方规格里的 NVLink 带宽是双向合计。拿它去算「传一个 1 GiB 张量要多久」会低估一倍。按单向 450 GB/s，1 GiB 至少要 2.3 ms；按 900 GB/s 估会得到 1.1 ms，和实测对不上。

## NVSwitch：从「相邻才能直连」到全交叉开关

有了 NVLink 还差一步。如果只允许两张卡之间直连（mesh），8 张卡要两两连通需要每卡 7 条以上链路，跨板走线也越来越难；更糟的是，GPU0 到 GPU3 要经过 3 跳，同一段链路被多对通信共享——这在 8 卡同时 all-reduce 时就是拥塞。

{{fig:nvlink-nvswitch-crossbar|左边是没有 NVSwitch 的点对点直连：非相邻卡要多跳、共享链路；右边是 NVSwitch 交叉开关：任意两卡一跳直达。}}

NVSwitch 是一颗交叉开关（crossbar）芯片：每张 GPU 的 NVLink 接到交换机上，交换机保证任意两张卡之间的通路都是「一跳」且互不阻塞。HGX H100 的 8 卡板卡上有 4 颗第三代 NVSwitch，每张 H100 的 18 条 NVLink 全部接到它们上；8 张卡每卡单向 450 GB/s，合计 3.6 TB/s 的截面带宽。NVIDIA 官方给出的对比是：HGX H100 借助第四代 NVLink 和第三代 NVSwitch，all-reduce 性能是 HGX A100 的 3 倍。第三代 NVSwitch 还把一部分集合操作（多播与 SHARP 网内归约）下沉到交换机里做，这是「3 倍」的一部分来源。

交换机并不能无限放大域。它的意义在于把「同一个机箱内的 8 张卡」变成一个全互联单元：

{{fig:nvlink-nvswitch-domain|NVLink 域的三种规模：8 卡机内的 HGX H100、72 卡一整柜的 GB200 NVL72（全互联 130 TB/s）、256 卡的 NVLink Switch System（57.6 TB/s）。}}

- **8 卡机内**：HGX H100，NVLink 4，单卡 900 GB/s 双向、单向 450 GB/s。
- **72 卡一整柜**：GB200 NVL72，把 72 颗 Blackwell GPU 用 NVLink Switch 系统连成一个域，官方口径为全互联 130 TB/s、每 GPU 1.8 TB/s；代价是整柜液冷、NVLink 铜缆数量与机箱功耗。
- **256 卡**：NVLink Switch System，NVIDIA 称最高 256 张 H100、57.6 TB/s 全互联带宽；本质上是把 NVSwitch 的交叉开关扩到机柜间，代价是专用线缆与整系统价格。

代价也要说清楚：NVSwitch 是额外的芯片、额外的板卡布线和额外功耗，而且域越大，线缆与冷却成本越陡（NVL72 做成整柜液冷就是这个原因）。更关键的是**跨出这个域，带宽立刻掉一个数量级**——这就是为什么下一页的 InfiniBand 必须和本页连起来读。

## 全互联拓扑对张量并行的意义

把前面的数字换成张量并行的决策规则，有三条：

**第一，TP 基本只能待在 NVLink 域内。** 因为 TP 每层两次 all-reduce。若 8 卡放在一个超节点里，每次 64 MiB 的 all-reduce 是 0.26 ms；换到跨机 IB 就是 2.35 ms，每层多花 4 ms 左右，80 层就是 300 多毫秒——单是通信就把预填充拖成另一个量级。所以除了把 384 / 1024 卡做成一个域的超节点方案，业界默认的 TP 上限就是单机 8 卡（或 NVL72 内的 72 卡）。

**第二，解码阶段的小消息看的是时延，不是带宽。** 解码每步每卡只有 1 个 token，TP 要 all-reduce 的张量是 8192 × 2 字节 = 16 KiB。16 KiB 按 450 GB/s 传只要 0.04 µs，但一次 all-reduce 有启动时延 α（跳数、协议栈、软件开销，量级 1–5 µs）。8 卡环一轮是 2(N−1)=14 步，每层两次，80 层就是 2240 步；按每步 2 µs 估算约 4.5 ms，这已经能与 H100 上 70B 模型 TP8 的解码每步（十几到几十毫秒量级）相比。**所以小消息时，NVSwitch 的全互联（步数更少、能够做网内归约）比单纯提高链路速率更值钱。**

**第三，软件在尽力把通信藏进计算里。** vLLM 里有两层证据：

1. 它有一套自己的「自定义 all-reduce」（`vllm/distributed/device_communicators/custom_all_reduce.py`），只用在同机、P2P 可见、卡数为 2/4/6/8 的 TP 组；启动时检查 NVLink/PCIe P2P 访问，若拓扑不满足「全互联或 2 卡」且同机卡数 >2 就禁用。它还按 SM 架构和卡数给消息大小设上限（`all_reduce_utils.py` 的 `CUSTOM_ALL_REDUCE_MAX_SIZES`：H100 这一档 2 卡 64 MiB、8 卡 256 KiB，Blackwell 这一档 8 卡 1 MiB），超过上限就退回 NCCL——因为这个自定义 kernel 在「同机小消息」这一段最划算。
2. 它把 TP all-reduce 放到通信流上，与另一个微批的计算重叠（`vllm/distributed/parallel_state.py` 的 `_all_reduce_out_place`，注释写明 all-reduce-overlap：每个 TP all-reduce 在通信流上跑，同时另一个微批在算）。

但重叠不是免费的：它需要双微批才有内容可重叠，单流解码时该等还是要等。

## 自己算一遍

把公式写成代码，换形状换链路都能复算：

```python
def ring_allreduce_ms(size_bytes, n, bw_gbs, alpha_us=0.0):
    """环 all-reduce：2(N-1)/N 次搬运 + 2(N-1) 步启动时延"""
    steps = 2 * (n - 1)
    bw_ms = (2 * (n - 1) / n) * size_bytes / (bw_gbs * 1e9) * 1e3
    return bw_ms + steps * alpha_us / 1000

S = 4096 * 8192 * 2                      # prefill 4096 token × hidden 8192 × bf16
print(f"prefill all-reduce 张量 S = {S / 1024**2:.0f} MiB")
for name, bw in [("NVLink 4 单向", 450), ("PCIe 5.0 x16", 63), ("IB NDR 400G", 50)]:
    t = ring_allreduce_ms(S, 8, bw)
    print(f"{name:>14} {bw:>3} GB/s: 一次 {t:.3f} ms，80 层 x2 次 = {t * 160:.0f} ms")

D = 8192 * 2                             # decode 每步每卡的 all-reduce 张量
print(f"decode 张量 {D / 1024:.0f} KiB：纯搬运 {D / 450e9 * 1e6:.2f} µs")
for a in (1.0, 2.0, 5.0):
    per_step = ring_allreduce_ms(D, 8, 450, alpha_us=a) * 160
    print(f"  启动时延 {a} µs/步 → 每步解码 160 次 all-reduce 共 {per_step:.1f} ms")
```

```output
prefill all-reduce 张量 S = 64 MiB
   NVLink 4 单向 450 GB/s: 一次 0.261 ms，80 层 x2 次 = 42 ms
  PCIe 5.0 x16  63 GB/s: 一次 1.864 ms，80 层 x2 次 = 298 ms
   IB NDR 400G  50 GB/s: 一次 2.349 ms，80 层 x2 次 = 376 ms
decode 张量 16 KiB：纯搬运 0.04 µs
  启动时延 1.0 µs/步 → 每步解码 160 次 all-reduce 共 2.3 ms
  启动时延 2.0 µs/步 → 每步解码 160 次 all-reduce 共 4.5 ms
  启动时延 5.0 µs/步 → 每步解码 160 次 all-reduce 共 11.2 ms
```

最后一组数字就是「为什么解码阶段互联时延比带宽更敏感」：搬运只要 0.04 µs，启动时延每步 1 µs 就多 1 ms 多。

## 深入：NVSwitch 里那步「网内归约」省了什么

<details class="deep" markdown="1">
<summary>为什么交换机里做归约能加速 all-reduce，而不仅仅是少走几跳？</summary>

标准环 all-reduce 里，每张卡把收到的部分和再传给下一张卡，归约运算发生在 GPU 上。第三代 NVSwitch 支持多播（把一份数据同时送给多张卡）与 SHARP 网内归约：多张卡把各自的部分和发给交换机，交换机在数据路径上就完成相加，再把结果分发出去。好处是 GPU 不再承担 reduce 那一步的算术与读写，且网内归约的流量不随节点数线性增长。

代价是它对消息与传统算法有要求：不是任意 all-reduce 都能自动走网内归约，需要通信库（NCCL 的 NVLS 路径）与特定拓扑、特定对齐的支持；小消息下省下的时间有限。vLLM 的代码里能看到这两条路线并存：通用的 `pynccl`（走 NCCL）与自己写的 `custom_all_reduce` / `nvlink_fabric` 路径，按硬件与消息大小选择。读源码时如果看到「同一个 all-reduce 有三条实现」，原因就在这里。

</details>

## 常见误区

1. **把双向带宽当单向用**：900 GB/s 是收加发，单向 450 GB/s。
2. **以为 TP 开到 16 卡能摊薄权重读**：第 9–16 张卡在另一个 NVLink 域里，每层 all-reduce 都要跨网卡，省下的显存抵不过通信。
3. **以为 NVSwitch 是全卡共享一份带宽**：它是非阻塞交叉开关，8 卡并发时每卡都能跑满单向 450 GB/s；真正的瓶颈是出域那一段。
4. **忽略小消息时延**：带宽算出来只占几微秒的 all-reduce，实际耗时由启动时延和步数决定。

## 接下一页

NVLink 与 NVSwitch 解决的是「机箱里面（最多一个机柜）」的问题。一旦模型装不进 8 张卡，或者 PD 分离要把 KV 从预填充机搬到解码机，链路就换成了 InfiniBand 或 RoCE——同样的 all-reduce 公式，带宽从 450 GB/s 掉到 50 GB/s。下一页拆开看这两种机间网络。
