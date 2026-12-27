---
title: NVLink 与 NVSwitch：机内 GPU 怎么连
summary: 从单卡双向 900 GB/s 推到八卡截面，再核对一条 64 MiB 的归约。用一对一、四对四和七对一三种流量说明，全互联仍然会有端点瓶颈。
points:
  - NVLink 的带宽与代际
  - NVSwitch 解决什么问题
  - 全互联拓扑对张量并行的意义
src: "[NVIDIA NVLink 与 NVLink Switch](https://www.nvidia.com/en-us/data-center/nvlink/) · [Introducing NVIDIA HGX H100](https://developer.nvidia.com/blog/?p=46100) · [第三代 NVSwitch](https://developer.nvidia.com/blog/?p=53977) · [GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/) · [Pascal](https://developer.nvidia.com/blog/inside-pascal/) · [Volta 与 Ampere 互联](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html) · [PCIe 点对点路径](https://docs.kernel.org/driver-api/pci/p2pdma.html) · [NCCL Tests 带宽定义](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)"
verified: 2026-12-27
updated: 2026-12-27
math: true
ran: Python 3.12.16
see_also: [ai-servers/accelerator-card, ai-servers/infiniband-roce, ai-servers/topology-cost, llm-inference/roofline, ai-servers/ascend-interconnect, ai-servers/nvidia-servers, inference-deployment/nvidia-multi, ai-servers/pcie-cxl]
tags: [NVLink, NVSwitch, 张量并行, all-reduce]
---

## 先问一个具体问题：8 张卡之间，一次 all-reduce 要多久

以普通稠密 Transformer 为例。张量并行（TP）将同一层的计算分配到多个 rank。注意力输出投影和前馈下投影使用行并行，各产生一次归约。这里假设没有算子融合或序列并行，每张卡负责一个 rank，两次调用存在先后依赖。

一次归约的逻辑输入张量大小是「本步词元数 × 隐藏维 × 每元素字节数」。假设一次预填充处理 4096 个词元，隐藏维 8192，使用 bf16。

$$S = 4096 \times 8192 \times 2 = 64\text{ MiB}$$

只计算标准环 all-reduce 的传输项。每卡发出 $2(N-1)S/N$ 字节，同时接收等量数据。若收发能并行、每卡单向带宽为 $B$，则时间为 $2(N-1)S/(NB)$。8 卡时每卡发送 112 MiB。下面暂时用规格上限代替有效带宽，忽略每步延迟、协议、共享链路和计算。

{{fig:nvlink-nvswitch-allreduce|8 卡标准环单次传输项的理想估计。每卡逻辑输入为 64 MiB，收发可并行。三条曲线只改变单向带宽。}}

再假设每层两次、80 层都用相同的形状，调用之间没有重叠。单向 450 GB/s 与 50 GB/s 下的传输项约为 42 ms 和 376 ms。若真正部署时只有部分边跨机，或者使用了分层归约，必须换成该拓扑的通信计划重算。

## NVLink：一条不走 PCIe 的专用总线

GPU 之间也可以经 PCIe 通信。Gen5 x16 单向标称 64 GB/s，扣除 128b/130b 编码后约 63 GB/s。若两卡挂在同一交换机且路由策略允许，点对点事务可以在交换机内完成，无须绕行 CPU 根端口。若跨主机桥、访问控制改变路由或上行口被共享，性能又会不同。

NVLink 给支持的设备提供额外的高速链路。下面比较的是特定配置下**单卡各条链路收发合计**的上限。不能拿同名 GPU 的另一种封装直接代入。比如 NVIDIA 的 HGX H100 资料中，8 卡配置写的是单卡双向 900 GB/s，4 卡变体是 300 GB/s。

{{fig:nvlink-nvswitch-bandwidth|PCIe 5.0 x16 与六代 NVLink 的标称双向带宽。与下文单向预算比较前，先将收发合计折半。}}

| 代际 | 架构（代表卡） | 每卡最多链路数 | 双向带宽 / 卡 |
| --- | --- | --- | --- |
| NVLink 1 | Pascal（P100） | 4 | 160 GB/s |
| NVLink 2 | Volta（V100） | 6 | 300 GB/s |
| NVLink 3 | Ampere（A100） | 12 | 600 GB/s |
| NVLink 4 | Hopper（H100） | 18 | 900 GB/s |
| NVLink 5 | Blackwell（B200） | 18 | 1.8 TB/s |
| NVLink 6 | Vera Rubin（Rubin） | 36 | 3 TB/s |

表中采用十进制 GB/s 与 TB/s。后三代的数量取自 NVIDIA NVLink 规格比较中的最大链路数，不能据此推定某块板卡已连接全部链路。实际验收需另查连接状态、方向与流量分布。

以下均以 HGX H100 8 卡配置为例，假设收发对称，单卡发送和接收的上限各为 450 GB/s。

!!! warning "900 GB/s 不是单向 900"
单向拷贝 1 GiB 即 1,073,741,824 字节。除以 450×10⁹ B/s 得约 2.39 ms。误用双向 900 GB/s 会得到约 1.19 ms。两者都是除法推算，未计入协议与排队。

## NVSwitch：从「相邻才能直连」到全交叉开关

四张卡只连成一条链时，从 GPU0 经过 GPU1、GPU2 到 GPU3，要由程序或通信库安排三段传输。直连也可以做成全网状，8 张卡每张都要有 7 个邻居。固定总链路数下，分给某一个邻居的直连带宽就可能很少。交换结构的价值在于按通信关系复用端口。

{{fig:nvlink-nvswitch-crossbar|左图选的是线形直连示例，右图用一个逻辑交换结构表示经 NVSwitch 的连接。物理芯片数量与逻辑图不同。}}

HGX H100 的 8 卡版本使用 4 颗第三代 NVSwitch，各 GPU 连接到全部 4 颗交换芯片。把 8 张卡分为各 4 张的左右两组，区分三项上限。

| 发送关系 | 每个方向的约束 | 理想带宽 |
| --- | --- | --- |
| 左边一张卡发往右边一张 | 一发一收，均为 450 GB/s | 单向 450 GB/s |
| 左边四张分别发往右边四张 | 四个发送口与四个接收口 | 单向 1.8 TB/s |
| 左右同时四对四互发 | 两个方向均满载 | 双向截面 3.6 TB/s |

这解释了 NVIDIA 资料中的 3.6 TB/s 截面带宽。若七张卡都给第八张发送不同的数据，接收端只有 450 GB/s。即使交换结构完全无阻塞，平均分给七个发送端也只有约 64.29 GB/s。下面用独立数据传输验证这个边界，暂不允许网内归约或多播。

```python
from collections import Counter

def endpoint_limit(pairs):
    tx = Counter(a for a, _ in pairs)
    rx = Counter(b for _, b in pairs)
    degree = max([*tx.values(), *rx.values()])
    each = 450 / degree  # 所有流等速，单位 GB/s
    return round(each, 2), round(len(pairs)*each, 2)

forward = [(i, i+4) for i in range(4)]
for pattern in [forward[:1], forward,
                forward + [(b,a) for a,b in forward],
                [(i,7) for i in range(7)]]:
    print(len(pattern), "条流：每流、合计 GB/s", endpoint_limit(pattern))
```

```output
1 条流：每流、合计 GB/s (450.0, 450.0)
4 条流：每流、合计 GB/s (450.0, 1800.0)
8 条流：每流、合计 GB/s (450.0, 3600.0)
7 条流：每流、合计 GB/s (64.29, 450.0)
```

这个计算只给端点约束。对具体机器还要在每个方向加入链路与交换上行约束，再看底层集合算法是否改变流量。

{{fig:nvlink-nvswitch-domain|NVLink 域的三种规模：8 卡机内的 HGX H100、72 卡一整柜的 GB200 NVL72（全互联 130 TB/s）、256 卡的 NVLink Switch System（57.6 TB/s）。}}

- **8 卡机内**：HGX H100，NVLink 4，单卡 900 GB/s 双向、单向 450 GB/s。
- **72 卡一整柜**：GB200 NVL72，把 72 颗 Blackwell GPU 用 NVLink Switch 系统连成一个域，官方口径为全互联 130 TB/s、每 GPU 1.8 TB/s；代价是整柜液冷、NVLink 铜缆数量与机箱功耗。
- **256 卡**：NVLink Switch System，NVIDIA 称最高 256 张 H100、57.6 TB/s 全互联带宽；本质上是把 NVSwitch 的交叉开关扩到机柜间，代价是专用线缆与整系统价格。

130 TB/s 接近 72 × 1.8 TB/s 的总和。57.6 TB/s 是 NVIDIA 在另一套系统上公布的 all-to-all 带宽。架构、方向、统计对象和通信模式都要核对，不能用两个系统数字直接作单流速度排名。

## 全互联拓扑对张量并行的意义

**先看域边界。** 选择 TP 规模时查实际通信组。8 卡机器的板内互联和一个 72 卡机柜的高速域不同。先确认查询头、KV 头和权重形状能否按预期切分，再比较缩短的计算时间能否覆盖多出来的同步。

**小消息先数调用。** 仍取隐藏维 8192，单词元解码、bf16，每次调用的逻辑输入为 16 KiB。标准 8 卡环每卡发送 28 KiB，在 450 GB/s 上的纯传输项约 0.064 µs。若人为设单个通信步骤固定耗时 2 µs，则 14 步就有 28 µs 固定成本。把它和[集合通信]({{base}}/project/llm-inference/parallel-comm/)的 4096 维例子比较，前者单次输入翻倍，环步数并未变。

**最后看库实际做了什么。** vLLM v0.35.0 的自定义归约有拓扑、张量、尺寸与调度条件。即使通过尺寸检查，也未必被分派到该实现。带有独立微批时还可能使用 `all-reduce-overlap`。可从[分布式并行]({{base}}/project/llm-inference/parallelism/)的尺寸反例入手，按实际设备时间线确认有没有重叠。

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
print(f"decode 逻辑输入 {D//1024} KiB，环每卡发送 {14*D//8//1024} KiB")
print(f"纯传输项 {ring_allreduce_ms(D, 8, 450)*1000:.3f} µs")
for a in (1.0, 2.0, 5.0):
    per_step = ring_allreduce_ms(D, 8, 450, alpha_us=a) * 160
    print(f"  固定项 {a} µs/通信步 → 每个解码步 160 次归约共 {per_step:.2f} ms")
```

```output
prefill all-reduce 张量 S = 64 MiB
   NVLink 4 单向 450 GB/s: 一次 0.261 ms，80 层 x2 次 = 42 ms
  PCIe 5.0 x16  63 GB/s: 一次 1.864 ms，80 层 x2 次 = 298 ms
   IB NDR 400G  50 GB/s: 一次 2.349 ms，80 层 x2 次 = 376 ms
decode 逻辑输入 16 KiB，环每卡发送 28 KiB
纯传输项 0.064 µs
  固定项 1.0 µs/通信步 → 每个解码步 160 次归约共 2.25 ms
  固定项 2.0 µs/通信步 → 每个解码步 160 次归约共 4.49 ms
  固定项 5.0 µs/通信步 → 每个解码步 160 次归约共 11.21 ms
```

160 次归约共有 2240 个环步骤。每个通信步骤固定时间多 1 µs，一整个解码步多 2.24 ms。实际使用树形、定制内核或网内归约时，不能再沿用 2240 这个系数。

## 深入：NVSwitch 里那步「网内归约」省了什么

<details class="deep" markdown="1">
<summary>为什么交换机里做归约能加速 all-reduce，而不仅仅是少走几跳？</summary>

标准环要让各卡转发分片并在 GPU 上做局部加法。第三代 NVSwitch 支持多播和 SHARP 网内归约。若库与操作都支持，可在交换路径上先合并数据，再分发结果。七对一的反例假设接收方需要七份原始数据。若接收方只需要逐元素求和，就有机会把七份输入先合并成一份等长结果，原先的端点流量模型变了。

对照 NCCL Tests 时，`algbw` 是逻辑输入除以时间，`busbw` 对 all-reduce 再乘 $2(N-1)/N$。后者是等效带宽，无法证明某一条物理链路超出上限。设备是否走网内归约要查库日志、设备轨迹与端口计数。

</details>

## 常见误区

1. **把双向带宽当单向用**：900 GB/s 是收加发，单向 450 GB/s。
2. **把 TP 规模当成跨机判断。** 同样 16 个 rank 可能位于一个高速域，也可能跨越多条更慢的链路。
3. **把全互联理解成每对设备独享满速。** 多条流进同一张卡时要共享接收端口。
4. **忽略小消息时延**：带宽算出来只占几微秒的 all-reduce，实际耗时由启动时延和步数决定。

## 接下一页

跨出实际的高速互联域后，先查要经过几个网络端口，是否能并行，以及多条流是否共享某个上行。下一页讨论 InfiniBand 与 RoCE。
