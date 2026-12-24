---
title: 工作站与端侧：单卡、Mac 与迷你主机
summary: 端侧能不能跑一个模型，先过两道门：容量（权重放得下吗）与带宽（每 token 要读多少字节）；统一内存卖容量、独显卖带宽，迷你主机与 Mac Studio 的差别主要在第二道门。
points:
  - 统一内存与独显的差别
  - 端侧设备的算力与内存边界
  - 什么模型能在上面跑
src: "[Apple Mac Studio 规格](https://www.apple.com/mac-studio/specs/) · [NVIDIA DGX Spark 规格](https://www.nvidia.cn/support/dgx-spark) · [NVIDIA DGX Station](https://www.nvidia.com/en-us/products/workstations/dgx-station) · [NVIDIA RTX PRO 6000 Blackwell](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000) · [AMD Ryzen AI Max+ 395](https://www.amd.com/en/products/processors/desktops/ryzen/ryzen-ai-halo/ryzen-ai-max-plus-395.html)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [ai-servers/host-cpu-mem, ai-servers/nvidia-servers, llm-inference/memory-ledger, llm-inference/roofline, ai-servers/checkpoint-loading, inference-deployment/edge-llamacpp, inference-deployment/edge-mobile]
tags: [Mac, 统一内存, DGX Spark, 工作站, 端侧推理]
---

## 桌边能不能跑 70B：先过两道门

「我这台机器能不能跑 70B？」答案由两个数决定：**内存容量**够不够放下权重（加一点 KV），以及**内存带宽**够不够让解码不慢。桌面设备在这两项上做了完全不同的取舍：Mac Studio 与迷你主机用统一内存把容量做大（最高 512 GB），单卡工作站用 GDDR7 把带宽做高（96 GB 显存）。把它们放在同一张容量—带宽图上，选型就清楚了。

{{fig:edge-workstations-spectrum|容量—带宽二维地图：越靠右容量越大、越靠上带宽越高；迷你主机与 DGX Spark 在左侧中部，Mac Studio 在右上方，单卡 RTX PRO 6000 在左上角。}}

## 统一内存与独显：两种取舍

**统一内存**（Mac、DGX Spark、Ryzen AI Max 系列）把 CPU 与 GPU 放在同一块物理内存上，GPU 能寻址整块容量，不必把模型在两块内存之间搬。好处是容量大、能用上整机内存；代价是带宽由内存位宽和速率决定：

$$\text{内存带宽} = \text{数据率} \times \frac{\text{位宽}}{8}$$

以 AMD Ryzen AI Max+ 395 为例：LPDDR5X 8000 MT/s、128 GB，官方页给出 256 GB/s；按公式验算：8000 MT/s × 32 B（256-bit）= 256 GB/s。DGX Spark 是 256-bit 位宽、LPDDR5X、128 GB 统一内存，NVIDIA 规格页给出 273 GB/s。

**独立显存**（RTX PRO 6000、RTX 5090）给 GPU 一块单独的 GDDR7：容量小（96 GB / 32 GB），但带宽高。RTX PRO 6000 Blackwell 的官方规格表给出 96 GB GDDR7（带 ECC）、PCIe Gen 5 x16、功耗 400–600 W（服务器版）与 600 W（工作站版），**但表里没有列显存带宽**；常见资料写 1,792 GB/s，本页未在官方页面核到，仍按约 1.8 TB/s 的量级估计处理。CUDA 生态与算子覆盖最全；跨卡只能走 PCIe 或 NVLink 桥，显存不能合并成一个大池子。

{{fig:edge-workstations-unified-discrete|统一内存与独显的四点差别：容量、带宽、是否要搬数据、跨卡扩展方式。}}

## 设备对照：容量、带宽、定位

| 设备 | 内存 / 显存 | 带宽 | 算力或定位 | 适合 |
| --- | --- | --- | --- | --- |
| 迷你主机（Ryzen AI Max+ 395） | 128 GB LPDDR5X | 256 GB/s | Radeon 8060S 40 CU，120 W | 小模型与原型 |
| DGX Spark（GB10） | 128 GB 统一内存 | 273 GB/s | 1 PFLOPS FP4，140 W | 开发验证，4 台可组网 |
| Mac Studio M5 Max | 48–128 GB | 614 GB/s | 40 核 GPU | 本地推理与微调小模型 |
| Mac Studio M5 Ultra | 256 / 512 GB | 1.2 TB/s | 80 核 GPU | 放得下 70B FP16 级 |
| DGX Station | 748 GB 一致性内存 | 未核实 | GB300 桌面超算，20 PFLOPS | 桌面超级计算机 |
| RTX PRO 6000 工作站 | 96 GB GDDR7 | 约 1.8 TB/s（量级，官方表未列） | 4000 TOPS FP4（稀疏），600 W | 单卡跑 70B Q4 |

## 什么模型能在上面跑

先把权重算出来：参数量 × 每参数字节数。FP16 是 2 字节/参数；Q4 量化按有效约 0.5–0.6 字节/参数（含缩放因子等开销，取 0.55）。70B 的 FP16 权重约 140 GB，Q4 约 38.5 GB——**差 3.6 倍，量化的第一价值就是把模型塞进端侧内存。**

{{fig:edge-workstations-fit|模型权重的字节数（上）与设备的可用内存（下）：同一把尺子下，哪些模型放得进 96 GB、128 GB、512 GB、748 GB。}}

对照就能读出结论：

- **96 GB 单卡**：能跑 70B Q4（约 38.5 GB）并留下几 GB 给 KV；70B FP16（140 GB）放不下。
- **128 GB 统一内存**：32B Q4（约 17.6 GB）很轻松，70B Q4（约 38.5 GB）可以放，但要省着给 KV 留空间（还要给系统留几 GB）。
- **512 GB 的 Mac Studio**：70B FP16（140 GB）放得下，甚至能再放一份；200B 级 Q4（约 110 GB）也能放。
- **748 GB 的 DGX Station**：官方定位是「最高 1 万亿参数」的模型——那是 1T 的 Q4 量级。

## 解码速度：带宽除以每 token 的字节数

解码阶段每生成一个 token，都要把权重读一遍（批大小 1 时）。于是理论速度有个简单上界：

$$\text{token/s} \lesssim \frac{\text{内存带宽}}{\text{每 token 读取的字节数}} \approx \frac{\text{内存带宽}}{\text{权重字节数}}$$

{{fig:edge-workstations-decode|32B Q4（约 17.6 GB）在各设备上的理论解码速度上界：从迷你主机的 15 tok/s 到 M5 Ultra 的 68 tok/s，差在带宽。}}

```python
def q4_bytes(params_b):
    return params_b * 0.55  # GB，含缩放因子等开销的粗略估算

def fp16_bytes(params_b):
    return params_b * 2.0

devices = [
    ("迷你主机 256 GB/s", 256),
    ("DGX Spark 273 GB/s", 273),
    ("Mac Studio M5 Max 614 GB/s", 614),
    ("Mac Studio M5 Ultra 1200 GB/s", 1200),
    ("RTX PRO 6000 ~1800 GB/s", 1800),
]
for name, bw in devices:
    print(f"{name}:")
    for params, label in ((32, "32B Q4"), (70, "70B Q4"), (70, "70B FP16")):
        gb = q4_bytes(params) if "Q4" in label else fp16_bytes(params)
        fits = "放得下" if gb + 4 <= (96 if "RTX" in name else 128 if ("Spark" in name or "迷你" in name) else 512) else "放不下"
        print(f"  {label:>8}: {gb:6.1f} GB → {bw / gb:6.1f} tok/s（{fits}）")
    print()
# 位宽与带宽的验算
print("LPDDR5X 8000 MT/s × 256 bit =", 8000 * (256 // 8), "GB/s")
print("Thunderbolt 5 120 Gb/s =", 120 / 8, "GB/s")
```

```output
迷你主机 256 GB/s:
    32B Q4:   17.6 GB →   14.5 tok/s（放得下）
    70B Q4:   38.5 GB →    6.6 tok/s（放得下）
  70B FP16:  140.0 GB →    1.8 tok/s（放不下）

DGX Spark 273 GB/s:
    32B Q4:   17.6 GB →   15.5 tok/s（放得下）
    70B Q4:   38.5 GB →    7.1 tok/s（放得下）
  70B FP16:  140.0 GB →    1.9 tok/s（放不下）

Mac Studio M5 Max 614 GB/s:
    32B Q4:   17.6 GB →   34.9 tok/s（放得下）
    70B Q4:   38.5 GB →   15.9 tok/s（放得下）
  70B FP16:  140.0 GB →    4.4 tok/s（放得下）

Mac Studio M5 Ultra 1200 GB/s:
    32B Q4:   17.6 GB →   68.2 tok/s（放得下）
    70B Q4:   38.5 GB →   31.2 tok/s（放得下）
  70B FP16:  140.0 GB →    8.6 tok/s（放得下）

RTX PRO 6000 ~1800 GB/s:
    32B Q4:   17.6 GB →  102.3 tok/s（放得下）
    70B Q4:   38.5 GB →   46.8 tok/s（放得下）
  70B FP16:  140.0 GB →   12.9 tok/s（放不下）

LPDDR5X 8000 MT/s × 256 bit = 256000 GB/s
Thunderbolt 5 120 Gb/s = 15.0 GB/s
```

注意最后两行：LPDDR5X 的 256 GB/s 与 AMD 页一致；Thunderbolt 5 的 120 Gb/s 换算过来只有 15 GB/s——**这就是为什么用几台 Mac 通过雷雳组网，跨机解码会立刻撞上通信墙**（量级估计，实际协议效率更低）。

## 迭代改进点：端侧这两年补的是带宽

- **早期**：统一内存只解决「放得下」，带宽 100–200 GB/s 级，解码只有个位数 tok/s。
- **M 系列 Ultra**：把带宽推到 800 GB/s 级（Apple M5 Ultra 官方规格给出 1.2 TB/s、最高 512 GB 内存），70B 级模型在桌边可用了。
- **DGX Spark（GB10）**：把 CUDA 生态带进统一内存形态，128 GB、273 GB/s、最高 1 PFLOPS FP4，并给每台配 ConnectX-7 200 Gb/s，支持最多 4 台组小集群——端侧的第一次「多节点」尝试。
- **DGX Station**：把 748 GB 一致性内存与 20 PFLOPS 塞进桌边，定位是「1T 参数的开发机」。

## 把大模型塞进端侧：三个手法

1. **量化**：FP16 换成 Q4，权重缩小约 3.5 倍（70B 从 140 GB 降到约 40 GB），代价是质量；端侧大内存机型的价值就在于「放得下 FP16，可以不用量化」。
2. **MoE**：总参数大、每 token 只激活一小部分专家。权重仍然要全部放进内存（总参数决定容量门槛），但解码每步只读被激活的专家（激活参数决定读取字节数与速度）。所以看到一个「200B 总参、20B 激活」的 MoE，容量按 200B 算、速度按 20B 算。
3. **部分卸载**：放不下的层留在内存或盘上，按层换入。每步都要多一次 PCIe 或盘访问（64 GB/s 或 14 GB/s 量级），解码速度常常掉到个位数 token/s，只适合「能跑就行」的场景。

## 在桌边跑模型用什么

- **llama.cpp**：GGUF 格式 + mmap，CPU、Metal（Mac）、CUDA 都有后端，内存不够时用 mmap 按需读；是端侧最通用的选择。
- **MLX**：Apple Silicon 的数组框架，能吃统一内存与 Metal，适合在 M 系列上做推理与实验。
- **Ollama 等封装**：把 llama.cpp 包成服务，换来易用性，调参空间更少。
- **vLLM（CUDA 工作站）**：在单卡 RTX PRO 6000 这类工作站上，用 vLLM 能拿到连续批处理与前缀缓存；统一内存的 Mac 上没有这条路径。

还有一个常被忽略的环节是**预填充**：端侧 iGPU 的算力远低于独显，长提示词的 TTFT 往往比「token/s 上界」难看。实用做法是短上下文、开前缀缓存，把长提示词的预填充留给服务器。

## 一个具体算例：512 GB 的 Mac Studio 跑 70B

假设你买了一台 512 GB、1.2 TB/s 的 Mac Studio，想跑 70B FP16。权重 140 GB，放得下。按带宽算，解码上界是 1200 ÷ 140 ≈ 8.6 tok/s；换成 70B Q4（约 38.5 GB），上界变成 1200 ÷ 38.5 ≈ 31 tok/s——同一台机器，量化让速度差 3.5 倍。

再算 KV：70B 若按 80 层、8 个 KV 头、头维 128、fp16 计，每 token 约 320 KiB，8192 token 的上下文就是约 2.5 GiB 每请求；四个并发吃掉 10 GiB，512 GB 依然宽裕，但 128 GB 的统一内存就要精打细算。

功耗与噪声也值得一起算：迷你主机整机在百瓦级（AMD 页给出的 120 W 是处理器级 TDP），Mac Studio 规格页写最大连续功率 480 W，单卡 RTX PRO 6000 是 600 W。桌边设备「愿不愿意一直开着」，往往由这两项决定。

## 端侧推理的三种典型工作流

1. **本地文档问答**：7B–32B、Q4 即可，128 GB 统一内存足够，关键是提示词别太长——端侧弱在预填充算力，长上下文会让 TTFT 变得难看。
2. **本地代码助手**：32B 级 Q4，权重约 17.6 GB，单卡 96 GB 显存或 128 GB 统一内存都放得下；解码速度按带宽在 15–70 token/s 之间。
3. **70B 级模型评测**：要 70B FP16 就得上 512 GB Mac Studio、DGX Station 或多卡服务器；这一步的瓶颈从容量变成预填充算力，适合离线评测而不是交互式对话。

还要预留系统余量：操作系统、IDE、浏览器都共用同一块统一内存。买 128 GB 的机器，实际能留给模型的往往只有 100–110 GB，算「放不放得下」时要留出 10–20% 的缓冲。

- **代际差异在内存**：从 M2 Ultra 到 M5 Ultra，统一内存封顶从 192 GB 走到 512 GB、带宽从 800 GB/s 走到 1.2 TB/s。这条曲线说明端侧的核心指标不是算力，而是内存容量与带宽；同理，迷你主机从 64 GB 走到 128 GB，才第一次能碰 70B 级模型。

## 常见误区

1. **只看算力（TOPS/PFLOPS）**：端侧解码几乎完全由带宽决定；算力决定的是预填充有多快。
2. **把「统一内存」当成免费显存**：系统与桌面本身要占几 GB，KV cache、上下文长度都会吃掉余量；512 GB 也不是「512 GB 全部给模型」。
3. **忽略预填充**：iGPU 的预填充算力远低于独显，长提示词的 TTFT 可能明显比 token/s 上界更难看。
4. **以为 Q4 无损**：量化会掉质量，70B Q4 与 70B FP16 的差距在推理/数学任务上更明显；能用 FP16 就别用 Q4（大内存机型的价值就在这里）。

## 接下一页

模型文件从哪里来、怎么进显存，是下一个问题：[模型文件怎么加载]({{base}}/project/ai-servers/storage-io/)。桌边设备的显存与内存分工，回到[宿主 CPU 与主机内存]({{base}}/project/ai-servers/host-cpu-mem/)。

---

**来源与核对**：Mac Studio 的 M5 Max（614 GB/s、128 GB 上限）与 M5 Ultra（1.2 TB/s、512 GB 上限）来自 Apple 官方规格页（2026-12-23 访问）；DGX Spark 的 128 GB、256-bit、273 GB/s、140 W TDP、ConnectX-7 200 Gb/s 来自 NVIDIA 支持页规格表；Ryzen AI Max+ 395 的 128 GB / 256 GB/s / 40 CU 来自 AMD 官方页；DGX Station 的 748 GB、20 PFLOPS、1T 参数来自 NVIDIA 产品页；RTX PRO 6000 的 96 GB GDDR7（带 ECC）、4000 TOPS FP4 稀疏、600 W、PCIe Gen 5 x16 来自 NVIDIA 官方规格表（2026-12-24 访问），该表未列显存带宽——1.8 TB/s 与 DGX Station 的带宽均为量级估计（未核实）。Q4 的 0.55 字节/参数为估算系数。
