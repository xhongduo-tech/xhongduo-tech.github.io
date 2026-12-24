---
title: 加速卡解剖：芯片、HBM 与板卡形态
summary: 加速卡由计算芯片、HBM 与板卡三部分组成：HBM 用 1024 位宽的堆叠把带宽做到 TB/s 级，代价在封装与良率；SXM、PCIe、OAM 三种形态决定卡间互联、单卡功耗与机箱高度，也决定推理能做多大并行。
points:
  - GPU 与 NPU 的芯片结构差别
  - HBM 为什么又快又贵
  - SXM、PCIe、OAM 三种形态
  - 板卡功耗与散热上限
src: "[NVIDIA HGX H100/H200/B200 组件与规格](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components) · [NVIDIA H200 产品页](https://www.nvidia.com/en-us/data-center/h200/) · [NVIDIA H100 产品页](https://www.nvidia.com/en-us/data-center/h100/) · [NVIDIA NVLink 文档](https://www.nvidia.com/en-us/data-center/nvlink/) · [华为 Atlas 800T A2 维护与服务指南](https://support.huawei.cn/enterprise/zh/doc/EDOC1100317204/667a2ac8) · [华为 Atlas 800I A2 规格](https://www.hiascend.com/hardware/ai-server?tag=800A2)"
verified: 2026-12-23
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [ai-servers/host-cpu-mem, ai-servers/power-cooling, ai-servers/server-anatomy, llm-inference/roofline, llm-inference/memory-ledger, ai-servers/nvlink-nvswitch, llm-inference/quant-algos, llm-inference/map]
tags: [GPU, 昇腾, HBM, SXM, 功耗]
---

## 一张卡上其实只有三样东西

把加速卡从机箱里拔出来，看到的是三部分：中间一块大芯片（计算阵列 + 缓存 + 显存控制器），紧贴它的一圈显存堆叠与硅中介层，以及承载它们的板卡（供电模块、互联通道、散热口）。推理的每一个指标最终都能对回这三样：算力决定预填充多快，显存容量与带宽决定能不能装下、解码多快，板卡形态决定它能不能和别的卡一起干活、能不能塞进你的机箱。

## 芯片：GPU 与 NPU 的结构差别

**GPU（以 H100 为例）**。H100 的核心是大量流多处理器（SM），每个 SM 里同时有第四代 Tensor Core、通用 CUDA Core、共享内存与调度器，外加 Transformer Engine 与 FP8 支持（NVIDIA H100 产品页）。它的设计取向是通用并行：图形、科学计算、注意力、采样都能映射上去，代价是相当一部分面积和功耗花在通用控制与缓存上。到了 Blackwell，B200 把两个接近光罩极限的裸片用高带宽互连（NVIDIA 称为 NV-HBI，10 TB/s 量级，NVIDIA Blackwell 架构资料）拼成一颗逻辑 GPU——原因很直接：单颗裸片已经做不下更多的计算单元和显存控制器了。

**NPU（以昇腾 910B 为例）**。华为官方维护指南给出的规格：单颗 AI 处理器 313 或 376 TFLOPS FP16（视选配）、64 GB 片上内存、1,600 GB/s 带宽、最大功耗 400 W、通过 PCIe 4.0 x16 与 CPU 互联、每颗提供 7 条 HCCS 互联链路。它的核心是面向矩阵运算的 AI Core（Cube 单元为主，配 Vector 与标量单元），把大块矩阵乘交给专用阵列，控制逻辑比 GPU 精简。对照看：910B 的 FP16 算力为 313/376 TFLOPS、显存带宽 1.6 TB/s，两项都低于 H100/H200 同代（H100 SXM 3.35 TB/s、H200 4.8 TB/s）；带宽约为 H100 SXM 的 48%——对大模型推理来说，这个差距比峰值算力的差距更直接。

两者的**共同点**更值得记住：

1. 都把最大的面积给了矩阵乘阵列（Tensor Core / Cube），因为 Transformer 的绝大部分计算是矩阵乘；
2. 都把高带宽显存和芯片放在同一个封装上，用宽总线而不是高频率换带宽；
3. 都配大容量片上缓存（L1/L2/SRAM）来减少对显存的访问，因为每读一次显存都要花能量和时间。

**差别在软件与算子形状**。GPU 保留了细粒度线程调度，适合形状多变的算子（attention、MoE 路由、采样、量化反量化）；NPU 的 Cube 阵列效率高度依赖算子形状与编译栈，所以 vLLM-Ascend 这类适配层的工作重点是融合算子与图优化。选型时问一句「这个模型结构在目标芯片上有没有现成的高效算子」比看峰值 TFLOPS 更有用。

昇腾 910C 的显存口径要分清来源级别：**128 GB / 3.2 TB/s 这组数字有官方整机页可查**——昇腾官网的 Atlas 800I A3（8×128 GB、3.2 TB/s）与 Atlas 900 A3 SuperPoD（128 GB 版）都写了这组值，见[昇腾服务器]({{base}}/project/ai-servers/ascend-servers/)；但**单芯片层面**没有与 910B 维护指南同等粒度的规格页，「双 910B 裸片合封」这类结构描述仍属分析推断。所以本页把 128 GB / 3.2 TB/s 当作**整机口径**引用，不当作单芯片定论。

## HBM：为什么又快又贵

显存带宽的公式很朴素：**带宽 = 总线位宽 × 每引脚速率**。DDR5 一条通道 64 bit、GDDR6 每颗 32 bit，靠把引脚速率拉到 20 Gb/s 以上来追带宽，代价是功耗与信号完整性。HBM 走相反路线：把 8 层 DRAM 裸片用硅通孔（TSV）竖着堆在一个基础逻辑裸片上，整栈拉出 **1024 bit** 宽的总线，再和 GPU 一起放在硅中介层上走线；每引脚只跑 8 Gb/s 左右，带宽就到 1 TB/s 每栈。

{{fig:accelerator-card-hbm-stack|左：HBM 的 8 层堆叠与 2.5D 封装；右：用「位宽 × 引脚速率」反推出三代 NVIDIA 卡的每栈带宽与引脚速率。}}

用官方给的总容量与总带宽，可以反推每栈带宽和引脚速率：

| 卡 | 显存 | 带宽 | 每 GB 带宽 |
| --- | --- | --- | --- |
| H100 SXM | 80 GB HBM3 | 3.35 TB/s | 41.9 GB/s |
| H200 SXM | 141 GB HBM3e | 4.8 TB/s | 34.0 GB/s |
| B200 SXM | 180 GB HBM3e | 8.0 TB/s | 44.4 GB/s |
| 昇腾 910B | 64 GB | 1.6 TB/s | 25.0 GB/s |

再把总带宽拆到每一栈，反推每引脚速率（栈数按总容量与公开封装资料推断）：

| 卡 | 推算栈数 | 每栈带宽 | 每引脚速率 |
| --- | --- | --- | --- |
| H100 SXM | 5 栈 × 16 GB | 670 GB/s | 5.2 Gb/s |
| H200 SXM | 6 栈 × 24 GB | 800 GB/s | 6.25 Gb/s |
| B200 SXM | 8 栈 × 24 GB | 1,000 GB/s | 7.8 Gb/s |

容量与带宽来自 NVIDIA HGX 参考架构表（H100 80 GB/3.35 TB/s、H200 141 GB/4.8 TB/s、B200 180 GB/8 TB/s）与华为 Atlas 800T A2 维护指南（64 GB/1,600 GB/s）。**栈数与每栈容量是按总容量和公开封装资料推断的**（16 GB、24 GB 是 HBM3/HBM3e 常见栈容量档位），NVIDIA 规格页直接给出的只有总容量与总带宽；H200 的 141 GB 是 6×24 GB 的可用容量。

**为什么贵，贵在哪**：

- **良率**：8 层 DRAM 逐层堆叠，任何一层失效整栈报废，测试与筛选成本随层数上升；
- **封装**：需要硅中介层与更大封装面积，2.5D 封装本身比普通 PCB 贴片贵一个档次；
- **功耗效率**：超宽总线降频工作，每 bit 传输能耗显著低于 GDDR（具体 pJ/bit 数字是量级估计，各家口径不同）——省下的功耗预算可以给算力，这也是数据中心卡坚持用 HBM 的理由；
- **容量受限**：每栈容量只有 16/24 GB，H100 用 5 栈只能到 80 GB；H200 换成 HBM3e 后 6 栈就到 141 GB，**同一颗计算裸片只换显存就换来 76% 容量和 43% 带宽**。

对推理的含义只有两句：**容量决定能不能装下**（权重 + KV cache，见[显存账本]({{base}}/project/llm-inference/memory-ledger/)），**带宽决定解码每步多快**（每步把全部权重与 KV 读一遍）。H200 换 HBM3e 的收益主要落在前者：容量 +76%，单 token 极限只快 43%。

## 板卡形态：SXM、PCIe 与 OAM

同一代芯片通常会做成不同形态的板卡，形态决定三件事：卡间互联带宽、单卡可用的功耗、整机要几 U。

{{fig:accelerator-card-form-factors|三种形态并排：SXM 走 NVLink 基板，PCIe 标卡只有 PCIe 主机口，昇腾 OAM 模组走 HCCS 8 卡 Full Mesh。}}

| 形态 | 代表 | 卡间互联 | 单卡功耗 | 典型系统 |
| --- | --- | --- | --- | --- |
| SXM 基板 | H100 SXM、H200 SXM、B200 SXM | NVLink 4 900 GB/s（H100）、NVLink 5 1.8 TB/s（B200） | 700W（H100 SXM 标称）；B200 每 GPU 可配至 1 kW | 4U 8 卡整机，风冷或液冷 |
| PCIe 标卡 | H100 PCIe、H200 NVL | PCIe 5.0 x16（单向约 63 GB/s），可加 NVLink 桥 | 350W（H100 PCIe 标称）、600W（H200 NVL） | 通用 2U/4U，1–8 卡灵活配 |
| OAM / 昇腾 8 卡模组 | 昇腾 910B | HCCS 7 链路，每卡最大 392 GB/s，8 卡 Full Mesh | 400W（最大功耗） | 4U 风冷，如 Atlas 800I A2 |

几个来源与口径要说清：

- SXM 的 NVLink 带宽来自 NVIDIA 产品页（H100 第四代 NVLink 900 GB/s；GB200 第五代 NVLink 1.8 TB/s）；HGX B200 文档写明「每 GPU 可配至 1 kW」。
- H200 NVL 是双槽 PCIe 卡、600W TGP、141 GB HBM3e，并支持 4 路 NVLink 桥（NVIDIA 开发者博客）；H100 PCIe 的 350W 是 NVIDIA 产品资料的常见标称值，本次未在官方规格表里逐项复核。H100 PCIe 的显存规格也低于 SXM 版本（渠道资料标为 HBM2e、约 2 TB/s，量级参考）。
- 昇腾 910B 的 400W、64 GB、1.6 TB/s、PCIe 4.0 x16、7 条 HCCS 链路每卡最大 392 GB/s，来自华为 Atlas 800T A2 维护与服务指南；Atlas 800I A2 是风冷 4U、8 卡 Full Mesh（华为产品页）。

形态的代价也很实际：SXM 卡坏了通常要整板或整机处理，运维颗粒度粗，但换来 8 卡全互联 NVLink；PCIe 标卡可以按需插 1–8 张、坏了换一张，但没有 NVLink 全互联时张量并行会走 PCIe 或网卡，跨卡通信立刻变成瓶颈（通常只做单卡或 2 卡 NVLink 桥）。昇腾的 8 卡模组介于两者之间：卡间有 HCCS Full Mesh，但主机接口是 PCIe 4.0 x16，单卡与主机通信的上限低于 PCIe 5.0。

## 板卡功耗与散热上限

单卡功耗一路上台阶：H100 PCIe 350W → 昇腾 910B 400W → H200 NVL 600W → H100 SXM 700W（标称）→ B200 HGX 可配 1 kW。到整机柜层面，GB200 NVL72 用约 120 kW 带 72 张 B200 与 36 颗 Grace，折算每个 GPU 卡位约 1.67 kW（含 CPU 与交换机分摊）。

{{fig:accelerator-card-power-ladder|单卡功耗阶梯：350W 到 1 kW 是 3 倍，到 NVL72 的每卡位折算约 1.67 kW 再翻一截；颜色表示对应的散热方式。}}

功耗上限不是厂商随意定的，它同时顶在三堵墙上：

1. **散热**：芯片面积有限，1 kW 的热流密度靠空气吹已经需要极高风量与风压，噪声和机柜热点都受不了；冷板把热量直接交给液体，才有余量（第 4 页展开）。
2. **供电**：8 张 1 kW 的卡就是 8 kW，加上两颗 CPU、32 条内存、6 张网卡，整机电源模块要给到 6×3.3 kW 的输入容量（DGX B200 用户指南）。
3. **收益曲线**：解码阶段是带宽受限的，功耗帽压低频率时，显存带宽几乎不变，因此 tok/s 的下降往往小于频率的下降（量级判断，需按具体负载实测）。这也是数据中心把功耗预算优先给显存与互联的原因。

## 自己算一遍

用官方容量与带宽反推每栈参数，再算解码的带宽上限：

```python
def stack_bw(gbps_per_pin, bits=1024):
    """一栈 HBM 的带宽（TB/s）= 位宽 × 每引脚速率 ÷ 8"""
    return bits * gbps_per_pin * 1e9 / 8 / 1e12

print(f"HBM3e 9.6 Gb/s × 1024 bit = {stack_bw(9.6):.2f} TB/s 每栈（JEDEC 常见配置）")
print(f"8 栈 × 8.0 Gb/s = {8 * stack_bw(8.0):.1f} TB/s（B200 规格 8 TB/s）")

specs = {"H100 SXM": (80, 3.35, 5), "H200 SXM": (141, 4.8, 6),
         "B200 SXM": (180, 8.0, 8), "昇腾 910B": (64, 1.6, None)}
for name, (cap, bw, stacks) in specs.items():
    s = f"{name}: {cap} GB, {bw} TB/s, 每 GB {bw*1000/cap:.1f} GB/s"
    if stacks:
        per_stack = bw * 1000 / stacks
        s += f", {stacks} 栈 → 每栈 {per_stack:.0f} GB/s ≈ {per_stack/128:.1f} Gb/s/引脚"
    print(s)

# 解码带宽上限：每个 token 至少把权重读一遍
for name, params, bw in [("70B bf16", 70e9, 4.8e12), ("70B bf16", 70e9, 8.0e12), ("8B bf16", 8e9, 4.8e12)]:
    w = params * 2
    print(f"{name} @ {bw/1e12:.1f} TB/s: 每 token {w/bw*1e3:.1f} ms → 上限 {bw/w:.1f} tok/s")
```

```output
HBM3e 9.6 Gb/s × 1024 bit = 1.23 TB/s 每栈（JEDEC 常见配置）
8 栈 × 8.0 Gb/s = 8.2 TB/s（B200 规格 8 TB/s）
H100 SXM: 80 GB, 3.35 TB/s, 每 GB 41.9 GB/s, 5 栈 → 每栈 670 GB/s ≈ 5.2 Gb/s/引脚
H200 SXM: 141 GB, 4.8 TB/s, 每 GB 34.0 GB/s, 6 栈 → 每栈 800 GB/s ≈ 6.2 Gb/s/引脚
B200 SXM: 180 GB, 8.0 TB/s, 每 GB 44.4 GB/s, 8 栈 → 每栈 1000 GB/s ≈ 7.8 Gb/s/引脚
昇腾 910B: 64 GB, 1.6 TB/s, 每 GB 25.0 GB/s
70B bf16 @ 4.8 TB/s: 每 token 29.2 ms → 上限 34.3 tok/s
70B bf16 @ 8.0 TB/s: 每 token 17.5 ms → 上限 57.1 tok/s
8B bf16 @ 4.8 TB/s: 每 token 3.3 ms → 上限 300.0 tok/s
```

结果说明了三件事：B200 的 8 TB/s 约等于 8 栈 × 1024 bit × 8 Gb/s（算出 8.2 TB/s，规格取整为 8 TB/s）；H100 与 H200 的每引脚速率其实只跑了 5.2 与 6.25 Gb/s，说明 HBM 的瓶颈不在引脚速率而在栈数与封装；70B bf16 模型权重约 140 GB，单卡 H200 的带宽上限约 34 tok/s，B200 约 57 tok/s——**这就是单卡解码的物理天花板，任何调度优化都无法突破它**（见 [Roofline]({{base}}/project/llm-inference/roofline/)）。

{{fig:accelerator-card-bandwidth-capacity|容量与带宽并排：H200 每 GB 带宽反而低于 H100，B200 把比值拉回 44 GB/s per GB，昇腾 910B 为 25。}}

<details class="deep" markdown="1">
<summary>HBM 与 GDDR 的取舍：为什么推理卡不用 GDDR</summary>

GDDR 靠高引脚速率（20 Gb/s 以上）补窄位宽（每颗 32 bit），成本低、容量档位多，但功耗与发热集中在 I/O 上；HBM 用 1024 bit 宽总线把引脚速率压到 8 Gb/s 左右，同样带宽下每 bit 的传输能耗更低（量级估计）。对单卡 300W–1kW 的功耗预算，省下来的功率可以直接换成计算单元。代价是封装贵、每栈容量只有 16/24 GB，所以同一颗裸片常常「换显存」就变成新一代产品（H100 → H200）。什么时候不该用 HBM：模型装得下、对成本敏感的边缘或通用推理，像 L40S 这类 48 GB GDDR6、约 864 GB/s、350W 的卡（厂商公布规格）更划算。

</details>

## 常见误区

1. **只看 TFLOPS**。解码阶段每 token 只做两次矩阵乘却要读完整个权重，算力利用率很低；决定 tok/s 的是显存带宽。
2. **把 SXM 的指标当成 PCIe 卡的指标**。同代芯片不同形态，显存规格、功耗、卡间互联都可能不同。
3. **忽略容量与带宽的配比**。H200 容量 +76%、带宽 +43%，长上下文与并发上限受益更大；单 token 速度只快 43%。
4. **把最大板卡功耗当实测功耗**。TDP/TGP 是散热与供电的设计上限，不是平均功耗；估算电费要按实际利用率（第 4 页展开）。
5. **以为 HBM 越大越好**。KV cache 也占显存，容量与并发要一起算；显存装得下但带宽不够，吞吐一样上不去。

## 下一步

卡看完了，回到整机里最容易被低估的两个部件：[宿主 CPU 与主机内存]({{base}}/project/ai-servers/host-cpu-mem/) 讲显存不够时「借内存」的代价；[供电与散热]({{base}}/project/ai-servers/power-cooling/) 讲从 0.4 kW 单卡到 120 kW 机柜的功率账。
