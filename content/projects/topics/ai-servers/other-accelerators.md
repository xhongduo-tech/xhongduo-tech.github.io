---
title: 其他加速卡：AMD、国产与专用芯片
summary: 非 NVIDIA 加速卡的差距不在纸面算力，而在软件栈：AMD 有 ROCm 与上游 vLLM 支持，昇腾有 CANN 与 vllm-ascend，TPU 等专用芯片由云厂商封装；先看显存容量与算子覆盖，再谈性价比。
points:
  - 主要玩家与生态成熟度
  - 软件栈兼容的代价
  - 什么场景值得考虑
src: "[AMD Instinct MI355X](https://www.amd.com/en/products/accelerators/instinct/mi350/mi355x.html) · [AMD Instinct MI455X](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html) · [AMD Helios](https://www.amd.com/helios) · [Google Cloud TPU7x 文档](https://docs.cloud.google.com/tpu/docs/tpu7x) · [NVIDIA RTX PRO 6000](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000) · [vLLM-Ascend 仓库](https://github.com/vllm-project/vllm-ascend)"
verified: 2026-12-23
updated: 2026-12-23
math: false
ran: Python 3.14
see_also: [ai-servers/ascend-servers, ai-servers/nvidia-servers, ai-servers/procurement, llm-inference/vllm-arch]
tags: [AMD, ROCm, TPU, 国产加速卡, 软件栈]
---

## 采购清单上出现非 NVIDIA 卡时，先问什么

假设有人递给你一张报价单：同样的显存容量，AMD 或国产卡便宜不少。这时第一个问题不该是「多少 TFLOPS」，而应该是：**我的推理引擎在它上面有没有人在维护、我的模型算子有没有被覆盖、我的量化格式它支不支持**。这一页按「玩家 → 软件栈 → 什么场景值得」把非 NVIDIA 的加速卡过一遍。

{{fig:other-accelerators-capacity|单卡片上内存容量对比：NVIDIA、AMD、TPU 与昇腾的取向不同；容量只是入场券，带宽与互联决定推理速度。}}

## 主要玩家：各自把筹码押在哪

**AMD Instinct：用内存容量与开放生态对抗。** 官方规格页给出 MI355X（CDNA4，2025-06-12 发布）：288 GB HBM3E，MXFP4 峰值 10.1 PFLOPS、MXFP8 5 PFLOPS、FP16 2.5 PFLOPS。2026-07-23 发布的 MI455X（CDNA5）把 MXFP4 提到 40.3 PFLOPS、MXFP8 20.1 PFLOPS、FP16 5 PFLOPS。更值得看的是整柜：AMD Helios 把 72 颗 MI455X 或 MI450X 与 EPYC「Venice」CPU、Pensando Vulcano 网卡用 UALink 连成一个域，官方页给出的数字是最高 31 TB HBM4、2.9 EF FP4、1.4 EF FP8、260 TB/s scale-up 带宽、43 TB/s scale-out 带宽。对推理来说，这意味着一条「单卡显存更大、整柜域也做到 72 卡」的路线，但用的是 UALink + UEC 这套开放标准，而不是 NVLink。

**Google TPU：只有云上一种买法。** TPU7x（Ironwood）的官方文档给出单芯片 192 GiB HBM、7,380 GB/s HBM 带宽、双向 1,200 GB/s 的片间互联（ICI），一个 Pod 9,216 颗芯片。它不做 PCIe 卡零售，价值在于「按 token 付钱」的弹性与 XLA 编译器的端到端优化；代价是编程范式（JAX/XLA）与云绑定。

**Intel Gaudi、AWS Trainium 等专用芯片**：定位都是「在自家云或整套方案里跑固定的大模型负载」，规格与可用性随代际变化快。本次核对中未取得这几家的官方一手规格页（见文末来源说明），因此不列具体数字；采购前请以厂商规格书为准。

**国产加速卡**：除昇腾（另页展开）外，寒武纪、海光、壁仞、沐曦、摩尔线程、燧原等都有云端训练或推理产品。公开资料里能看到一些规格（例如媒体转述寒武纪思元 690 为双 die 封装、196 GB HBM3、3.2 TB/s，但未见官方规格页），但各家型号、供货与软件支持差异很大，本文不逐家列数字——**国产卡的关键问题从来不是参数，而是「你的框架版本能不能跑起来、出问题谁支持」**。

## 软件栈：兼容代价落在哪一层

{{fig:other-accelerators-stack|软件栈的每一层都要有人为一种新硬件再写一遍：框架、推理引擎适配层、工具链、算子库；硬件越多，维护矩阵越大。}}

兼容的代价具体落在四处：

1. **算子覆盖**。一个新模型发布时，attention 变体、MoE 路由、量化格式（FP8、MXFP4、INT4）在 NVIDIA 上通常首发；其他卡要等适配或回退到慢路径。比如昇腾的推理引擎由独立仓库 vllm-ascend 维护，版本要与 CANN 对齐；AMD 走 ROCm 上游，主流模型能用，但新算子和新量化格式常要等。
2. **集合通信库**。NVIDIA 是 NCCL，AMD 是 RCCL，昇腾是 HCCL；跨机并行的正确性与性能，一半在通信库里，而不是在卡上。
3. **图捕获与编译**。CUDA graph 在 NVIDIA 上是标配；其他平台有各自的图模式或编译路径，延迟与兼容性表现不同。
4. **量化与内核**。同一份权重，换平台可能要从 FP16 或 BF16 重新量化；不同硬件支持的微缩放格式不同（MXFP4、HiF8 等），直接影响显存与速度。

| 玩家 | 软件栈 | 推理引擎支持 | 迁移代价 | 适合场景 |
| --- | --- | --- | --- | --- |
| NVIDIA | CUDA + 官方栈 | vLLM / SGLang / TensorRT-LLM 首发 | 低 | 通用，尤其新模型与新量化 |
| AMD | ROCm + PyTorch | vLLM ROCm 后端 | 中 | 单卡大显存、愿意调优 |
| 昇腾 | CANN + vllm-ascend | vLLM 插件、独立仓库维护 | 中到高 | 信创、供应连续性、超节点 |
| Google TPU | XLA / JAX | 云上框架 | 高 | 云上大规模、固定负载 |
| 国产其他 | 各家 SDK | 零散，多数需定制 | 高 | 特定项目、离线推理 |

## 把玩家按架构分三类

1. **通用 GPU（NVIDIA、AMD）**：算力与显存带宽都堆到最高，靠编程模型与算子库覆盖所有模型，代价是功耗与价格。AMD 的 MI455X 把 MXFP4 推到 40.3 PFLOPS，Helios 整柜走「更大显存 + 更开放标准」（UALink、UEC）的路线。
2. **专用加速器（TPU、Trainium、Gaudi 等）**：为矩阵乘与固定数据流设计，单芯片能效好，但编程范式由厂商定（XLA 或专用编译器），适合大规模固定负载，不适合需要频繁试新算子的团队。
3. **国产通用加速卡（昇腾、寒武纪等）**：硬件上多走「多芯片 + 大互联域」，软件上是各家 SDK 加社区适配。优点是供应与合规，代价是适配节奏跟着厂商与社区版本走。

三类没有绝对优劣：先问「我的模型形状固定吗、团队愿意学新编译器吗、供应是否受约束」，再选路线。

## 怎么读一张加速卡的规格表

拿到规格表，先看四行：HBM 容量与带宽、FP16/FP8/低精度算力各是多少、片间互联带宽与协议、功耗与板卡形态。最后一行常被忽略，却决定能不能装机：PCIe 卡能塞进通用服务器，OAM/SXM 模组需要整机厂的载板设计，整机柜方案要按柜交付。再往后是软件：驱动、通信库、推理引擎对这张卡的支持版本，以及你要用的量化格式有没有现成内核。

## 什么场景值得考虑

{{fig:other-accelerators-decision|三条合理的动机：显存容量优先、供应与合规、超大规模固定负载；其余情况先算迁移与运维的总账。}}

三条判断的顺序建议固定下来：

- **先看显存账本**：模型权重加目标并发的 KV 能不能放下？容量是硬门槛，没有就是没有。同样 288 GB 的单卡，能放下 70B 的 FP16 权重（约 140 GB）再加上相当多的 KV，而 96 GB 卡需要两张甚至四张。
- **再看引擎支持**：目标卡有没有可用的 vLLM / 官方推理栈版本？能不能跑你要的量化格式？
- **最后算总账**：卡价只是分子；迁移、调优、排障、备件周期与团队学习成本都在分母里。只省了分子，分母可能翻倍。

## 算一遍：显存容量差多少

拿 70B 的 FP16 模型（权重约 140 GB）和 16 GiB 的 KV 预算做对照：

```python
def cards_needed(weight_gb, kv_gb, card_gb, usable=0.9):
    usable_gb = card_gb * usable
    need = weight_gb + kv_gb
    return need, usable_gb, -(-int(need) // int(usable_gb))

for card in (32, 64, 84, 96, 128, 180, 192, 288, 432):
    need, usable, n = cards_needed(140, 16, card)
    print(f"单卡 {card:>3} GB（可用 {usable:5.1f} GB）→ 需要 {n} 卡放 70B FP16 + 16 GiB KV")
```

```output
单卡  32 GB（可用  28.8 GB）→ 需要 6 卡放 70B FP16 + 16 GiB KV
单卡  64 GB（可用  57.6 GB）→ 需要 3 卡放 70B FP16 + 16 GiB KV
单卡  84 GB（可用  75.6 GB）→ 需要 3 卡放 70B FP16 + 16 GiB KV
单卡  96 GB（可用  86.4 GB）→ 需要 2 卡放 70B FP16 + 16 GiB KV
单卡 128 GB（可用 115.2 GB）→ 需要 2 卡放 70B FP16 + 16 GiB KV
单卡 180 GB（可用 162.0 GB）→ 需要 1 卡放 70B FP16 + 16 GiB KV
单卡 192 GB（可用 172.8 GB）→ 需要 1 卡放 70B FP16 + 16 GiB KV
单卡 288 GB（可用 259.2 GB）→ 需要 1 卡放 70B FP16 + 16 GiB KV
单卡 432 GB（可用 388.8 GB）→ 需要 1 卡放 70B FP16 + 16 GiB KV
```

（usable=0.9 是「权重 + KV + 激活 + 预留」里留给前两项之外那一份的粗略假设；上线前要用引擎的显存剖析实测。）

还有一条实用建议：把目标卡放进你现有的压测流水线跑一遍——同一份模型、同一份请求分布，量出 TTFT、TPOT 与吞吐。厂商公布的峰值算力与显存带宽是理想值，推理引擎在非 NVIDIA 平台上的实测效率，往往比规格表上的差值更能决定最终性价比。

## 迭代改进点：为什么生态成熟度是时间函数

- **第一代**：卡先有（算力与显存），推理引擎只支持基础算子，量化与并行策略缺失——能跑，但慢。
- **第二代**：主流引擎接上（例如 vLLM 有 ROCm 后端、昇腾有 vllm-ascend），新模型开始有人适配；通信库与图捕获补齐。
- **第三代**：新模型、新量化格式首发日即有支持——目前只有 CUDA 做到这一点。

所以「能不能用」不是一个静态答案。给一张卡六个月时间，它的软件栈可能完全不同；采购时与其看今天的适配列表，不如看**维护团队与版本节奏**：谁在修 bug、多久发一次版、你要的模型在不在支持列表里。

## 常见误区

1. **只比 TFLOPS**：推理的解码阶段卡在显存带宽，预填充才卡算力；两个数字要分开看。
2. **把整机规格当单卡规格**：AMD Helios 的「31 TB HBM4、2.9 EF FP4」是 72 卡整柜的合计；昇腾 900 A3 的 307 PFLOPS 是 384 卡合计。
3. **忽略量化格式支持**：FP16 能跑，不代表 MXFP4 / FP8 能跑；同一张卡对量化格式的支持往往比算力更能决定上线速度。
4. **以为迁移只是换个 PyTorch 设备名**：通信库、图捕获、算子回退与新模型适配才是主要工作量。

## 接下一页

把同样的视角缩到桌面与端侧：统一内存的 Mac、迷你主机与单卡工作站各能跑多大的模型，见[工作站与端侧]({{base}}/project/ai-servers/edge-workstations/)。昇腾的整机与超节点形态见[昇腾服务器形态]({{base}}/project/ai-servers/ascend-servers/)。

---

**来源与核对**：MI355X 的 288 GB HBM3E 与算力数字、MI455X 的 CDNA5 算力来自 AMD 官方产品页；Helios 的 72 颗 GPU、31 TB HBM4、2.9 EF FP4、1.4 EF FP8、260 TB/s scale-up 来自 AMD Helios 页；TPU v7 的 192 GiB、7,380 GB/s、1,200 GB/s ICI 与 9,216 颗 Pod 来自 Google Cloud TPU7x 文档。Intel Gaudi、AWS Trainium 与国产卡（除昇腾外）本次未取得官方一手规格页，文中只作定性描述，不写具体数字；寒武纪思元 690 的规格来自媒体与百科转述，属未核实信息。RTX PRO 6000 仅用于容量对照，来源见工作站页。
