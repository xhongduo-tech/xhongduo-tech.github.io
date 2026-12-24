---
title: 整机解剖：机箱、主板、CPU、内存与加速卡
summary: 一台 8 卡智算服务器不是「8 张卡插在主板」：显存、主机内存、PCIe、存储与网卡各占一条带宽台阶，一条请求从网卡进来、经 CPU 分词、在 GPU 上预填充与解码再回去，CPU 只在关键路径的起点和终点出现。
points:
  - 机箱形态与主板布局
  - 宿主 CPU 在推理里做什么
  - 内存、显存与存储的三级分工
  - 一条请求的数据怎样在部件之间流动
src: "[NVIDIA HGX H100/H200/B200 组件与规格](https://docs.nvidia.com/reference-architectures/hgx-ai-factory-h100-h200-b200/components) · [NVIDIA DGX H100/H200 用户指南](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html) · [华为 Atlas 800I A2 规格](https://www.hiascend.com/hardware/ai-server?tag=800A2) · [AMD EPYC 9184X 规格](https://www.amd.com/zh-cn/products/processors/server/epyc/4th-generation-9004-and-8004-series/amd-epyc-9184x.html) · [Intel Xeon 8480C 规格](https://www.intel.com.tw/content/www/tw/zh/products/sku/231730/intel-xeon-platinum-8480c-processor-105m-cache-2-00-ghz/downloadsandsupport.html) · [vLLM 输入处理源码](https://github.com/vllm-project/vllm/blob/main/vllm/v1/engine/input_processor.py)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [ai-servers/accelerator-card, ai-servers/host-cpu-mem, ai-servers/power-cooling, inference-deployment/env-basics]
tags: [整机, 显存, PCIe, 主机内存]
---

## 先看一台真实的 8 卡整机

假设你要上线一个 70B 模型，机房里到货一台 4U 8 卡服务器。先把机箱盖打开，对着 NVIDIA DGX H100/H200 用户指南的组件表逐项点名：

- **加速卡**：8 张 H100（合计 640 GB 显存）或 8 张 H200（合计 1,128 GB 显存）。
- **宿主 CPU**：2 颗 Intel Xeon 8480C，每颗 56 核（基础 2.0 GHz / 全核 2.9 GHz / 最高 3.8 GHz）。
- **卡间交换**：4 颗第四代 NVSwitch，提供 900 GB/s 的 GPU 间带宽。
- **主机内存**：32 条 DIMM，共 2 TB 系统内存。
- **本地存储**：2 块 1.92 TB NVMe M.2（系统盘，RAID 1）+ 8 块 3.84 TB NVMe U.2（数据盘，RAID 0）。
- **网络**：4 张 OSFP 集群卡（共 8 路 ConnectX-7 单口，每路 400 Gb/s）+ 2 张双口 ConnectX-7（存储与带内管理）。
- **供电与带外**：6 个电源模块，4+2 冗余；1 块 BMC（支持 Redfish/IPMI）。

这张表里没有可有可无的零件：卡决定算力与显存，CPU 与内存决定卡怎么被喂数据、请求怎么进出，NVSwitch 决定 8 张卡能不能当一张用，网卡决定跨机怎么并行，电源与风扇决定所有部件能同时跑多满。本组后面三页分别把加速卡、宿主 CPU 与内存、供电散热拆开；这一页先把整机地图画出来。

{{fig:server-anatomy-blueprint|整机部件布局：左边是 8 卡基板与 NVSwitch，右边是两颗 CPU 与 32 条 DIMM，下面一排是存储、网卡与电源。}}

## 机箱形态与主板布局：为什么 8 卡普遍是 4U

把上面那张表放到机箱里，就能看出布局的约束：

1. **面积被 8 个卡位吃掉**。8 个 SXM 模块连同散热器或冷板、再加上 NVSwitch 基板，基本占满主板区域。NVIDIA 认证的 HGX H100/H200/B200 系统有 4 卡与 8 卡两种，其参考架构按 8 卡建；DGX H100/H200 与 DGX B200 都是 8 卡整机。
2. **PCIe 插槽要另找位置**。网卡、DPU、NVMe 都走 PCIe，需要 riser 卡转接，所以机箱后半部留给 riser 与存储背板。
3. **风道要穿过整排卡**。4U 的高度换来更大的迎风面积和散热器体积；8 张 700W–1kW 的卡串联在一条风道上，任何一张卡的尾气都会加热下一张。

换一个体系看昇腾：Atlas 800I A2 是 4U 机架服务器，8 个昇腾 910、4 颗鲲鹏 920、32 个 DDR4 插槽（最高 3200 MT/s）、最多 3 个 PCIe 4.0 扩展插槽、4 个 2.6 kW 热插拔电源（2+2 冗余）、风冷 8 风扇模组（N+1 冗余），整机尺寸 175×447×790 mm。它的 8 个 NPU 通过 HCCS 做成 8 卡 full mesh，每个 NPU 直出 200GE RoCE 接口（整机 8×200GE）。布局逻辑与 HGX 一样：**卡间互联留在卡板上，主机接口走 PCIe，网络直出**。

### 主板上的通道预算

主板布局本质上是 PCIe 通道的分配题。以 Intel 规格页给的 Xeon 8480C 为例：每颗 80 条 PCIe 5.0 lane、8 个内存通道；双路共 160 条 lane。做一个量级估算：

- 8 张 SXM 卡各需一条 PCIe Gen5 x16 与主机通信：8 × 16 = 128 条；
- 4 张 OSFP 集群卡 + 2 张双口 ConnectX-7 卡，各按 x16 计：6 × 16 = 96 条；
- 合计 224 条，已经超过双路 160 条。

所以 8 卡整机不可能把每个设备直连 CPU，而是用 PCIe switch 做扇出；卡与卡之间的大流量数据则走 NVSwitch，不占 PCIe。**PCIe 在这台机器上是「控制与主机数据面」，不是卡间数据面**——这条结论会一直用到后面对互联的讨论。

## 宿主 CPU 在推理里做什么

把推理拆成动作，CPU 只负责四件事，但每一件都在关键路径上：

1. **分词与去分词**。提示词进入引擎后先由 tokenizer 变成 token id；输出阶段把采样出的 token 增量拼回文本。vLLM 里这两段分别在 `vllm/v1/engine/input_processor.py`（持有 tokenizer）和 `vllm/v1/engine/output_processor.py` + `detokenizer.py`（增量去分词）。它们每请求一次或每输出 token 一次，以 CPU 单核为主。
2. **调度与内核发射**。调度器（vLLM 的 EngineCore）在 CPU 上决定每一步跑哪些请求、分多少 token；worker 每步把算子发射到 GPU。单步发射开销会随算子数增长，CUDA graph 这类手段就是为了把 CPU 从发射路径上挪开（常见做法，第 2 组会展开）。
3. **权重加载**。进程启动时，模型文件经 safetensors 迭代器读进主机内存再拷到显存（`vllm/model_executor/model_loader/default_loader.py` 里有单线程、多线程与 fastsafetensors 几种迭代器）。它只在启动时发生，决定冷启动时间。
4. **卸载时的数据搬运**。显存不够时把权重或 KV 放在主机内存，由 CPU 侧或 DMA 搬运——这是[宿主 CPU 与主机内存]({{base}}/project/ai-servers/host-cpu-mem/)整页的主题。

一个常见误解是「采样在 CPU 上做」。在 vLLM 的 V1 架构里，采样路径在 GPU 侧（`vllm/v1/worker/gpu/sample/sampler.py`，含 top-k/top-p、penalties、bad words 等状态）。CPU 不碰 logits，它只收采样后的 token id。

{{fig:server-anatomy-request-path|一条请求经过的部件顺序：CPU 出现在起点（分词）和终点（去分词），GPU 占住预填充与解码；PCIe 热路径上只搬 token id 与采样结果。}}

## 显存、主机内存与存储：三级分工

把一台 8 卡 H200 节点的存储层级摊开，每一级装什么、有多大、有多快：

| 层级 | 装什么 | 容量（8 卡节点） | 带宽（量级） |
| --- | --- | --- | --- |
| HBM3e 显存 | 权重、KV cache、激活 | 141 GB × 8 = 1,128 GB | 4.8 TB/s × 8 = 38.4 TB/s |
| DDR5 主机内存 | 权重加载副本、分词/调度缓冲、卸载区 | 2 TB（32 条 DIMM） | 单路 8 通道约 307 GB/s，双路约 614 GB/s |
| NVMe SSD | 模型文件、镜像、KV 落盘 | 8 × 3.84 TB（RAID 0） | 单盘约 7 GB/s（Gen4 量级） |
| 网络 | 跨节点权重与 KV、请求 | 4 × 400 Gb/s = 200 GB/s | 单口 400G 约 50 GB/s 单向 |

表中显存容量与带宽取自 NVIDIA HGX 参考架构表（H200 单卡 141 GB、4.8 TB/s，8 卡节点合计 1.1 TB、38.4 TB/s）；主机内存容量取自 DGX H100/H200 用户指南；其余带宽是按平台规格推算的量级值，下一节用代码复算。

{{fig:server-anatomy-memory-ladder|带宽阶梯（对数刻度）：从 HBM 到 NVMe 跨了约三个数量级，每降一档，同一份数据的搬运时间就多一个量级。}}

## 一条请求的数据怎样在部件之间流动

按时间顺序把图里的六个阶段落到部件上：

1. **请求到达**：网卡收包，CPU 上的服务框架解析 HTTP/JSON，请求入队。
2. **分词（CPU）**：tokenizer 把提示词变成 token id 数组，量级是 KB。
3. **调度 + H2D 拷贝**：调度器分配 KV 块，把 token id 经 PCIe 拷到显存（上行，KB 级）。
4. **预填充（GPU）**：读全部权重，一次前向算出提示词的 KV 写入显存——算力受限。
5. **解码循环（GPU）**：每步读权重 + 全部 KV，采样出一个 token——带宽受限。
6. **回传（CPU → 网卡）**：采样结果（几十字节）回 CPU，增量去分词成文本，流式写回连接；请求结束后 KV 块被释放。

看清一条线就够：**热路径上 PCIe 只搬 KB 级数据**。所以「PCIe 带宽决定解码速度」是错的；PCIe 真正影响的是启动时权重加载、显存不够时的卸载、KV 换入换出，以及并行时主机侧的通信。显存带宽才决定解码每步多快。

端到端时间也要分两段记：首字延迟 TTFT ≈ 排队 + 分词 + H2D + 预填充；每输出一个 token 的间隔 TPOT ≈ 解码一步的时间 + 去分词与回传的零头。CPU 那两段单次只有几十微秒到毫秒级，但躲不掉。

## 自己算一遍

把上面的带宽和加载时间算清楚，避免把不同层级的数字混着用：

```python
HBM = 4.8e12                              # H200 单卡 HBM3e 带宽（B/s）
PCIE5 = 32e9 * 16 * 128 / 130 / 8         # PCIe 5.0 x16 单向：32 GT/s × 16 lane × 128b/130b ÷ 8
DDR5_8CH = 8 * 8 * 4.8e9                  # 单路 8 通道 DDR5-4800：8 通道 × 8 字节 × 4.8 GT/s

print(f"PCIe 5.0 x16 单向: {PCIE5/1e9:.1f} GB/s")
print(f"单路 8 通道 DDR5-4800: {DDR5_8CH/1e9:.1f} GB/s")
print(f"双路 8 通道: {2*DDR5_8CH/1e9:.1f} GB/s")
print(f"HBM ÷ PCIe = {HBM/PCIE5:.0f} 倍；HBM ÷ 双路 DDR5 = {HBM/(2*DDR5_8CH):.1f} 倍")

for name, cap in [("H100 80 GB", 80), ("H200 141 GB", 141), ("B200 180 GB", 180)]:
    print(f"{name} × 8 = {cap*8} GB 显存")

w = 15e9                                  # 8B 模型 bf16 权重约 15 GB
nvme = 7e9                                # 单盘 NVMe Gen4 量级
print(f"15 GB 权重：HBM {w/HBM*1e3:.1f} ms；PCIe 5.0 {w/PCIE5*1e3:.1f} ms；NVMe {w/nvme:.2f} s")
```

```output
PCIe 5.0 x16 单向: 63.0 GB/s
单路 8 通道 DDR5-4800: 307.2 GB/s
双路 8 通道: 614.4 GB/s
HBM ÷ PCIe = 76 倍；HBM ÷ 双路 DDR5 = 7.8 倍
H100 80 GB × 8 = 640 GB 显存
H200 141 GB × 8 = 1128 GB 显存
B200 180 GB × 8 = 1440 GB 显存
15 GB 权重：HBM 3.1 ms；PCIe 5.0 238.0 ms；NVMe 2.14 s
```

算完看三个结论：PCIe 5.0 x16 单向约 63 GB/s，是 HBM 带宽的 1/76；双路 8 通道 DDR5-4800 约 614 GB/s，是 HBM 的 1/7.8；同一份 15 GB 权重，从 HBM 读完只要 3.1 ms，从一块 NVMe 盘读完要 2.1 秒——这就是「每 token 读显存」与「冷启动读盘」之间三个数量级的差距。

!!! warning "别把三个容量混着用"
    显存决定能装下多少权重与 KV；主机内存决定能缓存多少文件与卸载区；本地盘只决定冷启动要等多久。三者带宽差 7.8 倍（主机内存对显存）和 10 倍（PCIe 对主机内存），任何「借内存」的方案都要按这条链上最慢的一段算时间。

<details class="deep" markdown="1">
<summary>为什么推理服务器不直接用「大内存 + CPU」？</summary>

一台 8 卡节点的主机内存是 2 TB、双路 DDR5 带宽约 614 GB/s，而 8 张 H200 的显存合计 1.1 TB、带宽 38.4 TB/s。主机内存容量是显存的 1.8 倍，带宽却只有显存合计带宽的 1/62。把 70B 模型（bf16 约 140 GB）放在主机内存里用 CPU 推理，每 token 读一遍权重至少要 140 GB ÷ 614 GB/s ≈ 228 ms，带宽上限约 4 tok/s；同样的模型放进一张 H200 的显存，带宽上限是 34 tok/s，8 张卡再按并行切分。加速卡存在的理由不是「CPU 算不动」，而是主机内存喂不动。

</details>

## 常见误区

1. **用 GPU 数量估整机能力**。同样 8 张卡，CPU 与网卡配得弱，跨机并行和权重加载就先卡住。
2. **以为 CPU 核数越多推理越快**。热路径上 CPU 只用少量核做分词和调度；核多只在 CPU 侧重活（卸载、编译、预处理）时有意义。
3. **把 PCIe 带宽当显存带宽**。差 76 倍；PCIe 出问题只会在加载、卸载和主机侧通信上体现。
4. **忽略 NUMA 亲和**。每颗 CPU 管一半 PCIe 与一半内存通道，网卡与卡跨 CPU 会多绕一跳；工程上把同一张卡与其网卡放在同一个 NUMA 节点（常见做法）。

## 下一步

整机地图到手，下一站拆开其中最大的一块：[加速卡解剖]({{base}}/project/ai-servers/accelerator-card/) 讲芯片、HBM 与板卡形态；如果你更关心「显存不够怎么办」，直接读 [宿主 CPU 与主机内存]({{base}}/project/ai-servers/host-cpu-mem/)。
