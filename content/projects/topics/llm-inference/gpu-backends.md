---
title: GPU 后端：CUDA、Metal、Vulkan、SYCL
summary: 同一套 ggml 图通过设备注册表与调度器落到不同后端：CUDA/HIP、Metal、Vulkan、SYCL、OpenCL、CANN 等各自声明设备类型与缓冲；层卸载不是越多越快，要扣掉 KV 与计算缓冲，多卡则按 layer / tensor 分裂。
points:
  - 各后端覆盖的设备与成熟度
  - 卸载层数怎么选，为什么不是越多越好
  - 混合卸载与统一内存
src: "[ggml-backend-reg.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-backend-reg.cpp) · [多 GPU 文档](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md) · [构建文档](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) · [llama-model.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-model.cpp)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14.6
see_also: [llm-inference/cpu-path, llm-inference/ggml, llm-inference/llama-vs-vllm, llm-inference/roofline, llm-inference/llama-server, inference-deployment/edge-llamacpp]
tags: [CUDA, Metal, Vulkan, SYCL, 层卸载, 多 GPU, 统一内存]
---

## 同一个 GGUF，插上显卡该快多少

CPU 上 7B Q4_K_M 每秒个位数到十几 token，插一张消费级显卡后常见能到几十甚至上百 token/s（量级）。llama.cpp 能让同一份 GGUF 在 NVIDIA、AMD、Apple Silicon、Intel GPU、昇腾 NPU 上跑起来，靠的不是给每个设备写一套推理框架，而是 ggml 的后端抽象：**后端只提供设备属性、缓冲分配和算子内核，模型图与调度逻辑共用一份**。

这一页讲三件事：llama.cpp 目前有哪些后端、它们各自覆盖什么设备；`-ngl`（卸载层数）是怎么起作用的、为什么不是越大越好；多卡与统一内存下怎么做混合卸载。

## 后端清单与设备类型

后端的注册表在 `ggml/src/ggml-backend-reg.cpp:125-179`，能看到的注册项包括：CUDA、Metal、HRX、SYCL、Vulkan、WebGPU、zDNN、VirtGPU、OpenCL、ZenDNN、Hexagon、CANN、BLAS、RPC、OpenVINO、ET、CPU。每项是否编进可执行文件取决于构建选项，`docs/build.md` 里逐项给出构建方法与依赖。

{{fig:gpu-backends-map|三类设备上的后端：独立 GPU、共享主机内存的 IGPU、以及加速器/远程/CPU 后端。}}

设备类型由后端自己声明，枚举是 `CPU / GPU / IGPU / ACCEL / META`（`ggml/include/ggml-backend.h:139-149`）：

| 类型 | 含义 | 代表后端 |
| --- | --- | --- |
| GPU | 独立显存 | CUDA（NVIDIA；HIP/ROCm 复用同一后端）、Vulkan、SYCL、CANN |
| IGPU | 用主机内存的集成 GPU | Metal（Apple Silicon）、Vulkan / OpenCL 的集显路径、WebGPU |
| ACCEL | 与 CPU 协作的加速器 | BLAS、AMX、ZenDNN、OpenVINO 等 |
| META | 包裹多个设备的虚拟设备 | `--split-mode tensor` 的张量并行 |
| CPU | 系统内存 | ggml-cpu |

成熟度要分开说（以下为基于仓库文档与支持的**常见判断**，不是精确排名）：**CUDA 与 Metal** 是两条主路径，文档与 CI 覆盖最全，Flash Attention、量化内核与多卡（CUDA）支持完整；**Vulkan、SYCL、OpenCL、CANN** 覆盖较广的用户群，但内核覆盖与性能依版本与设备而变；**WebGPU** 面向浏览器与 WASM；**RPC** 把远端机器注册成设备；**BLAS / ZenDNN / OpenVINO / HRX** 主要加速 CPU 侧的大矩阵乘或特定平台。选后端时先问：这个模型结构需要的算子（尤其 Flash Attention、MoE、量化类型）在该后端有没有实现，而不是只看「支持 GPU」。

设备选择在命令行：`--list-devices` 列出名字与显存，`-dev / --device` 指定用哪些（`common/arg.cpp:2823-2838`）；NVIDIA 也可以用环境变量 `CUDA_VISIBLE_DEVICES` 在系统层过滤（`docs/multi-gpu.md`）。

## 层卸载：n_gpu_layers 到底怎么切

`-ngl / --gpu-layers` 表示**最多把多少层放进显存**，取值可以是整数、`auto` 或 `all`（`common/arg.cpp:2903-2926`）；默认 `auto`（`common_params.n_gpu_layers = -1`，`common/common.h:511`）。模型侧的规则是：

```cpp
// src/llama-model.cpp:2661
return params.n_gpu_layers >= 0 ? params.n_gpu_layers : hparams.n_layer_all + 1;
```

也就是负值一律视为「全部 `n_layer_all + 1` 层（含输出层）」。真正决定落在哪几层的是 `i_gpu_start = max(n_layer_all + 1 - n_gpu_layers, 0)`（`llama-model.cpp:1971`）：从末尾往前数，后面 `n_gpu_layers` 层放 GPU，前面的留在 CPU。**输入层始终留在 CPU**（1986 行注释：offload 输入层收益很小），输出层可以单独上 GPU（`llama-model.cpp:1996` 的 `pimpl->dev_output`）。KV cache 跟着它所属的层走（`docs/multi-gpu.md` 对 layer split 的说明）；`offload_kqv` 控制注意力与 KV 的算子是否上 GPU，默认 `true`（`include/llama.h:425`、`llama-context.cpp:4936`）。

{{fig:gpu-backends-offload|部分卸载：层 4–27 与输出层在 GPU，层 0–3 在 CPU，CPU 段与 GPU 段的交界处每层拷一小行激活。}}

### 为什么不是越多越好

把能放的层都塞进显存看似最优，实际有四个约束：

1. **显存不是只有权重。** KV cache（每 token 约 \(2 \times L \times H_{kv} \times d \times b\) 字节）与计算缓冲也占显存。`-ngl` 拉满后如果留给 KV 的空间不够，要么被迫缩上下文（`--fit` 会尝试），要么直接 OOM（`docs/multi-gpu.md` 的排障表把「降低 `--ctx-size` → 降低 `--parallel` → 最后降 `-ngl`」列为顺序）。**算能放几层时必须先扣 KV 与计算缓冲。**
2. **跨设备边界的拷贝与同步。** 部分卸载时，图被切在 CPU 段与 GPU 段之间，每个边界要拷隐藏状态并同步等待。每份拷贝只有 \(2 \times n_{embd}\) 字节（4096 维 fp16 = 8 KiB，量级），但同步本身是延迟。
3. **iGPU / 统一内存没有独立的「第二份显存」。** Apple Silicon 的 Metal 与部分 Vulkan/OpenCL 设备是 IGPU 类型，权重与 KV 都从主机内存分。此时「卸载到 GPU」只改变谁来算，不改变可用容量；系统还要留内存给别的程序。`llama-model.cpp:2111` 的注释也说明，模型超过 Metal 缓冲时需要部分卸载。
4. **模型太大溢出到系统内存由 CPU 算得慢得多。** 这是部分卸载真正的性能悬崖：哪怕只剩一层在 CPU，整体速度可能降到 CPU 层成为瓶颈。`--fit`（默认 on，`common/common.h:514` 的 `fit_params=true`）会在启动时按设备空闲显存自动调整未显式指定的模型与上下文参数，就是为了避免这种情况。

### 自己算一遍：能放几层

```python
LAYERS, KV_HEADS, HEAD_DIM, CTX = 28, 4, 128, 4096
WEIGHT = 4.4e9          # 7B 级 Q4_K_M 权重（量级）
GIB = 2**30

kv_ctx = 2 * LAYERS * KV_HEADS * HEAD_DIM * 2 * CTX   # f16 KV
per_layer = WEIGHT / (LAYERS + 1)                    # 28 个重复层 + 输出层
print(f"每层权重约 {per_layer / 1e6:.1f} MB；4096 上下文 KV = {kv_ctx / GIB:.2f} GiB")
for vram in (3, 4, 6, 8):
    free = vram * GIB - kv_ctx - int(0.5 * GIB)   # 预留 0.5 GiB 计算缓冲
    n = min(LAYERS + 1, int(free // per_layer))
    print(f"{vram} GiB 显存 → 可用 {free / GIB:4.2f} GiB → 可卸载 {n:2d}/{LAYERS + 1} 层")
print("一个 CPU/GPU 边界每 token 的激活拷贝：", 2 * 4096, "B（4096 维 fp16 单行）")
```

```output
每层权重约 151.7 MB；4096 上下文 KV = 0.22 GiB
3 GiB 显存 → 可用 2.28 GiB → 可卸载 16/29 层
4 GiB 显存 → 可用 3.28 GiB → 可卸载 23/29 层
6 GiB 显存 → 可用 5.28 GiB → 可卸载 29/29 层
8 GiB 显存 → 可用 7.28 GiB → 可卸载 29/29 层
一个 CPU/GPU 边界每 token 的激活拷贝： 8192 B（4096 维 fp16 单行）
```

## 多卡：layer、row 与 tensor

多卡时切分方式由 `-sm / --split-mode` 选（`docs/multi-gpu.md`）：

- **`layer`（默认）**：流水线并行，每张卡放一段连续层，KV 跟着层落卡；所需通信只有相邻卡的激活传递，对互联要求低，优先考虑「先把模型装下」。
- **`row`（已弃用）**：按行切稠密权重；文档明确说它被 `tensor` 取代，新部署不要用。
- **`tensor`（实验）**：张量并行，权重与 KV 都切到多卡，每层要做跨卡规约，需要快互联；要求 Flash Attention 开启、KV cache 不量化（`f32`/`f16`/`bf16`），且仅对部分架构实现——MoE/混合架构、Mamba/RWKV、部分其他架构会直接报错「not implemented for architecture」。NCCL 在编译期开启（`-DGGML_CUDA_NCCL=ON` 默认打开），否则多卡性能受限；ROCm 上的 RCCL 默认关闭。

{{fig:gpu-backends-split|三种 split 模式的切法：layer 按层流水、row 按行切、tensor 在每层内切分并要求跨卡规约；下方是统一内存与选型顺序。}}

比例分配用 `-ts / --tensor-split`（例如 `-ts 3,1` 让 GPU 0 拿 75%），`-mg` 指定 `none` 模式下用哪张卡（`docs/multi-gpu.md` 参数表）。`GGML_CUDA_P2P` 环境变量可选开启 CUDA peer-to-peer 直连，但文档提醒在部分主板/IOMMU 设置下可能崩溃或输出错误。

## 统一内存与混合卸载

同一份输出质量下，混合卸载要回答的是「哪些算子在哪个设备上划算」：

- **优先保证权重与 KV 都放得下的最大层数。** 用上面的账本算出 `-ngl`，而不是无脑 `-ngl all`；`--fit` 默认会帮你做这件事，但显式指定参数后它不再覆盖。
- **iGPU 看总内存而不是显存。** Apple Silicon 上系统内存就是显存，模型页可以零拷贝被 Metal 读；瓶颈常在内存带宽与容量争用，而不是「显卡慢」。`llama-model.cpp:2111` 注释专门提到超过 Metal 缓冲时要部分卸载。
- **MoE 模型可把专家留在 CPU。** 仓库提供 `--n-cpu-moe` / `-ncmoe`（`common/arg.cpp:2852`）把指定数量的 MoE 层专家留在 CPU 内存，只把注意力等放 GPU；这是混合卸载最实用的形态之一（具体收益需实测）。
- **`-ot / --override-tensor`**（`common/arg.cpp:2839`）可按张量名模式指定缓冲类型，例如把 embedding 或某些投影留在 CPU，适合显存刚好差一点的场景。

## 常见误区

1. **以为编进了后端就能用。** 设备要能被 `--list-devices` 看到；驱动、后端是否支持该量化类型与该算子都会决定它是跑在 GPU 还是被调度器回退到 CPU。
2. **`-ngl` 越大越好。** 要扣掉 KV cache 与计算缓冲；上下文一长，全卸载经常 OOM 或挤掉上下文。
3. **在 Mac 上把它当独立显存。** Metal 是 IGPU，统一内存要和系统、KV 一起分。
4. **多卡按核数线性加速。** layer 模式是流水线，延迟收益有限；tensor 模式对互联与 NCCL 敏感，且是实验特性。
5. **忘了排障顺序。** 显存不够时先降 `-c`（KV ∝ ctx），再降 `-np`，最后才降 `-ngl`（`docs/multi-gpu.md`）。

下一步：[llama-server]({{base}}/project/llm-inference/llama-server/) 看这套推理能力如何变成 HTTP 服务：槽位、连续批处理与提示词缓存。
