---
title: 昇腾服务器形态：推理卡、训练卡与超节点
summary: 昇腾用「卡片 / 8 卡整机 / 384–1024 卡超节点」三层产品覆盖推理与训练：单芯片指标低于同代 NVIDIA，但靠灵衢总线把大域做出来；选型先分清 910 与 950、风冷与液冷。
points:
  - 昇腾产品线的分工
  - 推理场景常用形态
  - 与 NVIDIA 方案的对照
src: "[昇腾社区产品页](https://www.hiascend.com/hardware/cluster) · [Atlas 900 A3 SuperPoD](https://www.hiascend.com/hardware/cluster?tag=900a3) · [Atlas 800I A2 服务器](https://www.hiascend.com/hardware/ai-server?tag=800A2) · [Atlas 150 加速卡](https://www.hiascend.com/hardware/accelerator-card?tag=150) · [Atlas 850E 风冷超节点彩页](https://e.huawei.com/cn/documents/products/computing/00d84d1821b64e059c34fdcb0e77e743) · [华为全联接大会 2025 芯片路线图（证券时报）](https://www.stcn.com/article/detail/3345926.html)"
verified: 2026-12-23
updated: 2026-12-23
math: false
ran: Python 3.14
see_also: [ai-servers/ascend-interconnect, ai-servers/nvidia-servers, ai-servers/other-accelerators, ai-servers/power-cooling, llm-inference/ascend-stack, llm-inference/vllm-ascend-arch, inference-deployment/ascend-setup, inference-deployment/ascend-serve]
tags: [昇腾, Atlas, 910, 950, 超节点, 灵衢]
---

## 先分清三层：芯片、整机、超节点

「一台昇腾服务器」这句话至少有三层含义：一张 PCIe 加速卡、一台 4U/10U 的 8 卡整机、或者由 4 个机柜组成、含 384 张卡的超节点。昇腾的产品页把它们分成 NPU 处理器、加速卡、服务器、液冷/风冷超节点四类，选型的第一步是确认自己在问哪一层。

{{fig:ascend-servers-lineup|昇腾产品线的三层结构：芯片决定内存与算力，卡片决定单机密度，整机与超节点决定互联域的大小。}}

## 产品线分工：一颗芯片，四种封装

**加速卡：给「一机多卡、每卡一个小模型」的推理场景。** Atlas 300I A2 推理卡用一颗昇腾 910，集成 20 个 AI Core，配 32 GB（800 GB/s）或 64 GB（1.6 TB/s）HBM，FP16 算力 280 TFLOPS、INT8 560 TOPS，PCIe 5.0 x16，功耗 300/350 W，双槽全高全长。官方文档把它的典型场景写成搜索推荐与内容审核——这类负载模型小、卡多、对单卡互联要求低。2026 年的新品 Atlas 150 换成昇腾 950PR：84 GB HBM、1.4 TB/s，FP16 425 TFLOPS、mxFP4 1561 TFLOPS，PCIe 5.0 x16（双向 128 GB/s），单卡功耗不超过 600 W，还能通过专属灵衢连接器做 2 卡（424 GB/s）或 4 卡（318 GB/s）直连。

**整机：8 卡域的主力。** 昇腾的整机都以 8 颗 910 起步，靠型号区分推理/训练与风冷/高密：

- **Atlas 800I A2（推理）**：4U，8×910，4×鲲鹏 920；FP16 2.24 PFLOPS；8×64 GB（1.6 TB/s）或 8×32 GB（0.8 TB/s）；8×200GE RoCE 直出；4 个 2.6 kW 电源（2+2），风冷。官方特性页写「8 卡 Fullmesh 392 GB/s」。
- **Atlas 800T A2（训练）**：4U，8×910，4×鲲鹏 920；FP16 3.0 PFLOPS（64 GB 版）或 2.5 PFLOPS；8×64 GB、1.6 TB/s；同样 8×200GE；最大输入功耗 5.8 kW，风冷。
- **Atlas 800I A3（推理）**：10U，8×910，4×鲲鹏 920；FP16 4.48 PFLOPS；8×128 GB 或 64 GB，带宽 3.2 TB/s；D2D 双向 784 GB/s；8×400GE RoCE 直出，另有 56×400GE 总线口；6 个 3.0 kW 电源，最大输入功耗 14.6 kW，仍然风冷。
- **Atlas 650E（950DT）**：单机 8×昇腾 950DT；mxFP4 12.48 PFLOPS、mxFP8/FP8/HiF8 6.43 PFLOPS、FP16/BF16 3.40 PFLOPS；8×96 GB HBM、4.0 TB/s；单机 8×784 GB/s，双机通过灵衢做到 2×8×1.68 TB/s；每 NPU 400 Gbps 的 UBoE 或 RoCE；30 个风扇模组，风冷。

{{fig:ascend-servers-forms|四种整机形态的官方规格对照：同一颗 910 在 4U 风冷与 10U 高密机箱里的算力与带宽并不相同。}}

!!! hint "为什么同一颗 910，800I A3 的 FP16 是 800I A2 的两倍"
    官方页给的 800I A2 是 2.24 PFLOPS（8 卡合计）、800I A3 是 4.48 PFLOPS（8 卡合计），正好一倍；同时 800I A3 的片上内存变成 8×128 GB / 3.2 TB/s，功耗从 4U 的 2+2×2.6 kW 变成 10U 的 5+1×3.0 kW（最大 14.6 kW）。这是「把频率、HBM 容量与供电一起抬上去」的结果，也意味着它不能塞进普通的 4U 风冷机位。

## 超节点：用灵衢把域从 8 卡拉到 384 / 1024 卡

昇腾与 NVIDIA 最不一样的地方在这里：单芯片指标低一截，但用总线把 「一个域」 做大。

- **Atlas 900 A3 SuperPoD**：最大 384 张昇腾 910（128 GB 版）高速互联，**48 TB 片上内存统一编址**，FP16 算力 307.2 / 288.7 / 240.3 PFLOPS（对应不同配置），D2D 双向 784 GB/s，总线带宽 1:1 无收敛，单跳时延 200 ns；形态是 12 个计算柜（47U，液冷）+ 4 个总线设备柜（47U，风冷），支持 16/32/64/128/256/384 卡的逻辑超节点。
- **Atlas 950 SuperPoD**：最大 1024 张昇腾 950DT，每颗 96 GB、4.0 TB/s，合计 96 TB 片上内存；算力最高 1 EFLOPS mxFP8/FP8/HiF8、2 EFLOPS mxFP4；每柜最大 64×1.68 TB/s 双向互联，16 个计算柜 + 4 个灵衢互联柜，整柜供电 100 kW，支持 256 TB 全局内存统一编址，可配 64 卡或 1024 卡。
- **Atlas 850E（风冷超节点）**：把超节点做进风冷机房。单计算节点 14U，8×950DT，mxFP4 14.27 PFLOPS，8×96 GB、4.0 TB/s，单机 8×1.68 TB/s（合计 13.4 TB/s 互联），最大输入功耗 15.6 kW；通过灵衢互联设备可组成 32 / 64 / 96 / 768 NPU 的超节点，配套的灵衢 550 Box C 是 4U 风冷设备、交换容量 76.8 Tbps。

{{fig:ascend-servers-superpod|scale-up 域的规模：单机 8 卡 → 384 卡（900 A3）→ 1024 卡（950 SuperPoD）；域越大，一柜的功耗与散热要求越高。}}

把这些数字自己乘一遍，可以核对官方口径：

```python
rows = [
    ("Atlas 900 A3 SuperPoD", 384, 128, 0.784),   # 卡数, 每卡 GB, 每卡双向互联 TB/s
    ("Atlas 950 SuperPoD", 1024, 96, 1.68),
    ("Atlas 850E 风冷节点", 8, 96, 1.68),
    ("Atlas 650E 单机", 8, 96, 0.784),
]
for name, n, gb, link in rows:
    tb_dec = n * gb / 1000     # 按 1 GB = 10^9 B 的十进制 TB
    tib = n * gb / 1024        # 按内存条口径的 GiB（128 GiB × 384 = 48 TiB）
    agg = n * link             # TB/s 聚合（按每卡双向链路计）
    print(f"{name}: {n} 卡 × {gb} GB = {tb_dec:.1f} TB（十进制） = {tib:.1f} TiB；聚合互联 {agg:.2f} TB/s")
print()
print(f"950 SuperPoD 算力: 1024 × 1 PFLOPS(FP8) 量级 = {1024 / 1000:.2f} EFLOPS")
```

```output
Atlas 900 A3 SuperPoD: 384 卡 × 128 GB = 49.2 TB（十进制） = 48.0 TiB；聚合互联 301.06 TB/s
Atlas 950 SuperPoD: 1024 卡 × 96 GB = 98.3 TB（十进制） = 96.0 TiB；聚合互联 1720.32 TB/s
Atlas 850E 风冷节点: 8 卡 × 96 GB = 0.8 TB（十进制） = 0.8 TiB；聚合互联 13.44 TB/s
Atlas 650E 单机: 8 卡 × 96 GB = 0.8 TB（十进制） = 0.8 TiB；聚合互联 6.27 TB/s

950 SuperPoD 算力: 1024 × 1 PFLOPS(FP8) 量级 = 1.02 EFLOPS
```

结果要看单位口径：384 卡 × 128 GB 按十进制是 49.2 TB，但按内存条口径（128 GiB）正好是 48 TiB——官网写的「48 TB 统一编址」对应的就是后者；1024 × 96 GB 同理是 98.3 TB 十进制、96.0 TiB，对应官网的 96 TB（NVIDIA 标 288 GB 走的是十进制，两家口径不同）。聚合互联：1024 × 1.68 TB/s = 1.72 PB/s（官网写「总带宽高达 1.72 PB/s」），8 × 1.68 = 13.44 TB/s（850E 彩页写 13.4 TB/s）。

## 迭代改进点：从 910 到 950，以及一处要核对的数字

2025 年 9 月华为全联接大会公布的路线图是：2026 年一季度昇腾 950PR、四季度 950DT，2027 年四季度 960，2028 年四季度 970；从 950 起采用自研 HBM（950PR 用 HiBL 1.0、950DT 用 HiZQ 2.0），微架构从 SIMD 升级到 SIMD/SIMT，互联带宽从 784 GB/s 提到 2 TB/s。

到了 2026 年 12 月的产品页，能买到的规格是：**950PR 装在 Atlas 150 卡上：84 GB HBM、1.4 TB/s；950DT 装在 650E / 850E / 950 SuperPoD 上：96 GB HBM、4.0 TB/s、每卡互联 1.68 TB/s**。路线图当时的报道值与最终产品页并不一致（有的写 950PR 128 GB / 1.6 TB/s、950DT 144 GB / 4.0 TB/s，不同媒体甚至把两个型号的数字互换了）。注意：这类数字以官方产品页和合同规格为准，本文所有昇腾数字都取 2026-12-23 访问的产品页；路线图只当方向看。

{{fig:ascend-servers-vs-nvidia|两条路线的对照：单卡内存与算力 NVIDIA 领先，scale-up 域的规模昇腾更大，scale-out 网卡 NVIDIA 每 GPU 800G、昇腾每 NPU 400G。}}

## 软件与生态：vLLM-Ascend 的位置

昇腾的硬件形态要配 CANN 与推理框架才能落地。开源社区里，vLLM 的昇腾适配由独立仓库 vllm-ascend 维护（本仓库克隆的基线是 main @ 853b568，2026-12-23），其中包含昇腾专用的 attention 后端、图模式、量化与 PD 分离支持。这意味着两件事：推理栈版本要成组升级（CANN → vllm-ascend → vLLM 上游）；新模型与新量化格式的适配节奏取决于这个仓库，而不是 vLLM 上游。同代硬件下，「纸面规格」与「现成支持」可能差一个版本；模型结构如果是刚发布的新形态，先确认 vllm-ascend 的支持列表，再决定要不要把超节点写进方案。

另外，超节点的「384 卡 / 1024 卡像一台计算机一样工作」是硬件域的规模，不是软件免费得到的：集合通信（HCCL）能否在 384 卡上跑满、并行策略（TP/EP/DP）怎么切、故障时怎么降级，才是超节点项目真正的工作量。

## 风冷与液冷的分界

昇腾产品线里风冷与液冷的分界很清楚：4U 的 800I A2（2+2×2.6 kW）与 800T A2（最大 5.8 kW）是风冷；10U 的 800I A3（最大 14.6 kW）仍是风冷，但需要更强的机柜配电；900 A3 SuperPoD 的计算柜与 950 SuperPoD 全部液冷；850E 把超节点做回风冷（单节点最大 15.6 kW 加风冷灵衢互联设备）。对机房的要求因此分成三档：普通机柜能放 800I A2 与部分 800I A3 配置，高功率机柜才放得下 850E 节点，液冷机房才承接 900 A3 / 950。

最后提醒：昇腾的规格表通常按「整机 / 整柜」给算力，FP16、FP8、mxFP4 分别列；跨厂商比较时务必把口径对齐到「单卡、同精度」。不同精度之间不能直接换算，因为硬件对稠密与稀疏的支持、以及量化的实现效率都不同。

## 推理场景常用形态怎么挑

| 场景 | 推荐形态 | 理由 | 要确认 |
| --- | --- | --- | --- |
| 搜索推荐 / 内容审核，一机多卡 | Atlas 300I A2（32/64 GB） | 单卡小模型、卡间不通信 | 槽位与功耗（300/350 W） |
| 中小模型推理，单机放得下 | Atlas 800I A2（4U） | 8 卡 Fullmesh，风冷、4U 通用 | 显存 64 还是 32 GB 版本 |
| 大模型推理、要更大显存与带宽 | Atlas 800I A3（10U）或 650E | 128 GB×8 / 96 GB×8，3.2 / 4.0 TB/s | 机柜能不能吃 14.6 kW |
| 需要跨机张量并行 / 大 MoE | 900 A3（384 卡）或 950 SuperPoD | 一个总线域装下 48–96 TB 片上内存 | 液冷、总线柜、整柜供电 |
| 只有风冷机房但要超节点 | Atlas 850E（32–768 卡） | 风冷 14U 节点 + 灵衢互联设备 | 单节点 15.6 kW 的配电与散热 |
| 训练 | Atlas 800T A2 或 900 A3 | 训练对 FP16 算力与互联更敏感 | 训练卡与推理卡的算力差 |

## 与 NVIDIA 的对照该看哪几行

- **单卡片上内存**：B200 是 180 GB、8 TB/s；910 是 64/128 GB、1.6/3.2 TB/s；950DT 是 96 GB、4.0 TB/s。单卡放模型，昇腾更依赖多卡切分。
- **单卡算力**：B200 的 FP16 量级是单卡 2 PFLOPS 级（由 8 卡整机反推）；910 单卡约 280 TFLOPS（300I A2 文档给的值）。差一个数量级，靠超节点规模补。
- **scale-up 域**：NVL72 是 72 卡、20 TB HBM、130 TB/s；昇腾是 384 卡（48 TB）或 1024 卡（96 TB），每卡 D2D 784 GB/s 到 1.68 TB/s。看的是「一个域里能放多少参数与 KV」。
- **scale-out 网络**：NVIDIA 每 GPU 800G ConnectX-8；昇腾每 NPU 400G（RoCE 或 UBoE）。跨超节点组网时，昇腾需要更多网口或更多级联。
- **软件栈**：NVIDIA 是 CUDA；昇腾是 CANN 加 vllm-ascend 等适配层，版本要对齐。

## 常见误区

1. **把「384 超节点」当成一台机器**：它是 12 个计算柜 + 4 个总线柜；功率、承重、液冷管路都要按机房级项目算。
2. **把 910 与 950 混着报价**：800I A2/A3、800T A2 用 910，650E/850E/950 SuperPoD 用 950DT，Atlas 150 卡用 950PR；HBM 容量、带宽、互联带宽都不同代。
3. **忽略功耗上限**：800I A2 是 4U、2+2×2.6 kW，800I A3 是 10U、最大 14.6 kW，850E 节点最大 15.6 kW——同一个机柜能放几台，先算配电。
4. **只看 FP16 算力不看内存带宽**：解码阶段是带宽受限，950DT 的 4.0 TB/s 比 FP16 数字更能解释推理速度。

## 接下一页

昇腾之外，还有 AMD、Intel、TPU 与一批国产加速卡。它们的软件栈成熟度差在哪、什么场景值得考虑，见[其他加速卡]({{base}}/project/ai-servers/other-accelerators/)。昇腾互联的细节（HCCS、灵衢、参数面网络）见[昇腾互联]({{base}}/project/ai-servers/ascend-interconnect/)。

---

**来源与核对**：Atlas 900 A3 SuperPoD 与 Atlas 950 SuperPoD 的规格、Atlas 650E 与 Atlas 800I A3 的规格来自昇腾官网产品页（2026-12-23 访问）；Atlas 800I A2 与 800T A2 的规格来自昇腾官网产品页（经搜索索引转载核对）；Atlas 850E 的 14.27 PFLOPS、13.4 TB/s、15.6 kW 与灵衢 550 Box C 来自华为彩页；Atlas 300I A2 的 280 TFLOPS / 32-64 GB 来自昇腾文档转载；Atlas 150 加速卡的 84 GB / 1.4 TB/s / 1561 TFLOPS 来自昇腾官网加速卡页；950 系列路线图与 910C 参数来自 2025-09 全联接大会报道（证券时报、中国产业经济信息网）。B200 单卡 FP16 为按整机算力换算的量级估计。
