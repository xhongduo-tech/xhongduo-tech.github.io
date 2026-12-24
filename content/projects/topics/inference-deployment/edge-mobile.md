---
title: 手机与浏览器上的推理
summary: 手机与浏览器是两条完全不同的路：App 里可以埋原生 llama.cpp、MLC、LiteRT-LM 或 ExecuTorch 并选模型格式；网页里只能靠 WebGPU，且要过浏览器版本与 GPU 厂商两道门。端上的真上限不是算力而是内存、首次加载与发热，算下来 1–4B 才现实，很多场景根本不值得在端上跑。
points:
  - 移动端运行时
  - 浏览器里的 WebGPU 路线
  - 内存与发热限制
src: "[WebGPU 实现状态 wiki](https://github.com/gpuweb/gpuweb/wiki/Implementation-Status) · [WebLLM](https://github.com/mlc-ai/web-llm) · [MLC LLM](https://github.com/mlc-ai/mlc-llm) · [LiteRT-LM](https://github.com/google-ai-edge/LiteRT-LM) · [ExecuTorch](https://github.com/pytorch/executorch) · [llama.cpp Android 文档](https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md) · [Android NDK NNAPI 页](https://developer.android.com/ndk/guides/neuralnetworks) · [MDN navigator.onLine](https://developer.mozilla.org/en-US/docs/Web/API/Navigator/onLine)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14.6
see_also: [inference-deployment/edge-llamacpp, inference-deployment/edge-hybrid, llm-inference/quantization-families, llm-inference/llama-server, llm-inference/cpu-path, ai-servers/edge-workstations]
tags: [移动端, WebGPU, WebLLM, MLC LLM, LiteRT-LM, ExecuTorch, 发热, 内存]
---

## 两个问题，两套约束

「手机上能不能本地跑一个模型」其实是两个不同的问题：

- **App 内本地推理**：可以把原生库、模型文件、加速后端都打进安装包，约束是**发版节奏、包体、内存上限、发热**。
- **浏览器内推理**：只能靠浏览器暴露的 WebGPU，模型要从网上下载进内存，约束是**浏览器版本、GPU 厂商白名单、没有 mmap 的双份内存**。

两条路都不看「算力够不够」——手机 SoC 的 NPU 标称算力早就够做 2B 模型的矩阵乘。端上真正卡住你的是：**内存装不装得下、第一次加载要多久、连续跑十分钟会不会被降频**。

这一页只讲端侧特有的东西。量化档位与块结构见 [量化家族]({{base}}/project/llm-inference/quantization-families/)，laptop / 边缘盒子上的 llama.cpp 部署见 [llama.cpp 端侧部署]({{base}}/project/inference-deployment/edge-llamacpp/)。版本号都是 2026-12-23 从各仓库的 release / tag 读到的；手机厂商的 NPU 细节核实不到的地方都标「未核实」。

## 四条路线

{{fig:edge-mobile-routes|四条路线：模型格式、加速单元、当前版本。同一行里的文字就是选型时最先要问的三件事——模型要什么格式、能落到哪个加速单元、这个仓库现在什么状态。}}

| 路线 | 模型格式 | 加速单元 | 版本（2026-12） |
| --- | --- | --- | --- |
| 原生 llama.cpp 绑定 | GGUF | CPU（KleidiAI）、Metal、OpenCL、Hexagon | main @ 962e7fd |
| MLC LLM | ML 编译产物（TVM） | Metal、OpenCL（Adreno/Mali）、Vulkan、CUDA | v0.20.0（2026-07-07） |
| LiteRT-LM | `.litertlm` | GPU、NPU 委托 | v0.21.0（2026-12-17） |
| ExecuTorch | `.pte` | XNNPACK 与平台委托 | v1.6.0（2026-11-12） |
| 浏览器 WebGPU | MLC web 模型库 / GGUF（llama.cpp） | WebGPU | WebLLM v0.2.89（2026-11-17） |

### 原生 llama.cpp 绑定：GGUF 能直接跑

Android 有三条入口，仓库里都写了（`docs/android.md`）：Android Studio 导入 `examples/llama.android`、Termux 里当 Linux 命令行走、以及 NDK 交叉编译。交叉编译的硬性开关是 `-DGGML_NATIVE=OFF`（宿主机 CPU 不是目标 CPU）、`-DGGML_OPENMP=OFF`、`-DGGML_LLAMAFILE=OFF`、`-DLLAMA_OPENSSL=OFF`，目标是 `arm64-v8a`、`ANDROID_PLATFORM=android-28`。

仓库里的 Android 绑定（`examples/llama.android/lib/build.gradle.kts`）比文档更保守，参数值得照抄：`compileSdk 36`、`minSdk 33`、NDK `29.0.13113456`、CMake `3.31.6`，ABI 只留 `arm64-v8a` 与 `x86_64`，并打开 `GGML_BACKEND_DL=ON` 与 `GGML_CPU_ALL_VARIANTS=ON`。含义是：**把 CPU 内核按指令集（SME2 / AMX 等）编成多个动态库，运行时按机型挑**；`docs/android.md` 说这样既能在最新旗舰上吃到新指令，也能在老设备上自动退化，不需要手工配置。手机机型的碎片化，靠的就是这一层。

iOS 走 XCFramework：`build-xcframework.sh` 给出最低 iOS 16.4、macOS 13.3，`GGML_METAL=ON`、`GGML_METAL_EMBED_LIBRARY=ON`、`GGML_OPENMP=OFF`，产物直接在 Swift 包当 binaryTarget 用（`docs/xcframework.md`）。也就是说 iOS 上**默认就是 Metal 加速**，不用自己写计算内核。

### MLC LLM：先编译，再运行

MLC LLM 基于 Apache TVM，把模型编译成针对目标设备的可执行产物（模型库），再通过 MLCEngine 提供 REST / Python / JS 接口。与 llama.cpp 的差别是**编译期就固定了形状与算子**：换来更少的运行时开销，代价是换模型、换量化、换上下文长度都要重新编译。当前版本 v0.20.0（2026-07-07），仓库同时有 `v0.26.dev0` 标签在走开发线。

### 框架运行时：LiteRT-LM 与 ExecuTorch

- **LiteRT-LM**（Google，v0.21.0，2026-12-17）：README 写明覆盖 Android、iOS、Web、桌面与 IoT（如 Raspberry Pi），支持多模态与工具调用；release notes 里提到 GPU 专用的 int8 KV cache、新的 GPU 内存系统、WebGPU 设备丢失恢复等。它是「一套运行时装到多个平台」的思路。
- **ExecuTorch**（PyTorch，v1.6.0，2026-11-12）：从 PyTorch 模型出发，`torch.export` 捕获、按目标硬件优化、再用 C++ / Python / Swift / Kotlin / JS 运行；README 里 LLM 相关能力包括量化文本模型、长上下文、工具调用、投机解码，以及一个实验性的 OpenAI 兼容本地服务。

这两条的共同点是**模型必须转成各自格式（`.litertlm` / `.pte`）**，而且 NPU 路径依赖厂商委托与算子覆盖：**同一个模型在 A 机型走 NPU、在 B 机型悄悄回退 CPU** 是这条路的典型风险（常见现象，公开的逐机型覆盖表本次未核实）。上线前必须把「实际跑了哪个加速器」打进埋点。

另外，Android 的 NPU 路径已经不再走 NNAPI：Google 把它标记为弃用，改由 LiteRT、厂商委托或 ExecuTorch 接手（本次未从 Android 官方文档逐字核实弃用的具体 API level，以你的 targetSdk 对应文档为准）。

### 浏览器 WebGPU 路线

Web 上只有一条路：WebGPU。两个代表实现：

- **WebLLM**（v0.2.89，2026-11-17）：MLC 的浏览器端引擎，OpenAI API 兼容，权重是预编译好的 web 模型库（私有格式），不是 GGUF；必须 WebGPU，没有 fallback 到 CPU。
- **llama.cpp 的 WebGPU 后端**：`-DGGML_WEBGPU=ON`（`ggml/CMakeLists.txt:232`），依赖 Dawn；浏览器方向用 Emscripten + Dawn 的 `emdawnwebgpu` 绑定（`docs/build.md:844-860`），还支持 `wasi:webgpu`（`:877`）。这条路能直接吃 GGUF，但构建链比原生复杂，且文档写明「当前实现对齐到 Dawn 的某个 commit」。

WebGPU 的可用性要按「浏览器 + 平台 + GPU 厂商」三件一起看：

{{fig:edge-mobile-browser-support|WebGPU 支持矩阵（2026-12-23 读取 gpuweb 实现状态 wiki）。绿色是默认开，灰色是未落地或未默认开；Android 上差的是 GPU 厂商（Samsung Xclipse），不是 Android 版本。}}

三行最重要的结论：

1. **Chrome Android 12+ 在 2026 年已是默认开**（121 起，覆盖 ARM/Qualcomm/Intel GPU），Android 16+ 的 Imagination GPU 在 139 起默认开；Samsung Xclipse 仍标 TBD。
2. **Safari 26 在 macOS 26 / iOS 26 / iPadOS 26 / visionOS 26 默认开**——iOS 上的浏览器不再只有原生 App 一条路。
3. **Firefox 在 Android 与 Linux 仍未默认开**（Android 需 flag），桌面 Windows 从 141、Apple Silicon Mac 从 145（macOS 26+）起默认开。

上线前的检查点不是看 UA，而是在页面里实测适配器与它的限额：

```js
// 检查点：能不能跑、跑多大的模型、要切几块 buffer
if (!("gpu" in navigator)) throw new Error("webgpu: unavailable");
const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error("webgpu: no adapter");
const info = adapter.info ?? (await adapter.requestAdapterInfo?.()) ?? {};
console.log({
  vendor: info.vendor, architecture: info.architecture,
  maxBufferSize: adapter.limits.maxBufferSize,                       // 规范默认 256 MiB（未逐浏览器核实）
  maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize, // 规范默认 128 MiB
});
```

最后一行决定了工程做法：WebGPU 规范给出的默认单缓冲上限是「几百 MiB」量级，而 2B 模型的 Q4 权重就有 1.4 GiB，**必须切成多块 buffer 上传**（WebLLM / MLC 的模型库就是按块组织的）。如果你看到浏览器里加载 2B 模型就报 device lost，先查这个限额与显存总量。

## 内存与发热：手机上真正的上限

### 首次加载：读盘 + 上传 + 预热

{{fig:edge-mobile-firstload|2.2 GiB 模型第一次启动的时间账（上）与浏览器里的内存峰值（下）。App 里可以 mmap 按需读，浏览器没有 mmap，权重在内存里和 GPU 缓冲里各有一份。}}

手机上没有「磁盘」，只有 UFS 闪存与页缓存。首次加载由四段组成：顺序读权重、校验/解析 GGUF、映射与上传 GPU 缓冲、预热跑一遍。按 UFS 顺序读约 2 GB/s、上传约 5 GB/s 估（量级）：

- 2B `Q4_K_M`（约 1.4 GiB）：约 1 s；
- 4B `Q4_K_M`（约 2.5 GiB）：约 1.75 s；
- 8B `Q4_K_M`（约 4.6 GiB）：约 3.2 s。

这只是「读完 + 上传」，不含校验与预热。浏览器里更贵：没有 mmap，权重先下载进内存（或 Cache API），再上传成 GPU buffer，**峰值内存接近模型大小的两倍**——2 GiB 的模型在浏览器里可能要 4 GiB 的峰值占用，这在 8 GiB 的手机上是致命的。

所以模型包体要这样处理：**不要打进安装包**（1–5 GiB 的安装包不现实，应用商店的包体限制本次未逐套核实），改为首次启动按需下载 + 校验哈希 + 落盘缓存（Android App 私有目录 / iOS Application Support / 浏览器 Cache API）。代价是首次体验要等下载，所以要给「正在下载第几块、大概还要多久」的进度，而不是一个转圈。

### 内存：整机共享，App 有硬上限

移动端每个 App 有自己的内存上限（Android 用 `ActivityManager.getMemoryClass()` 这类公开接口能拿到估计值；iOS 上超标会被 jetsam 杀掉——具体阈值随机型与系统版本变化，**未核实**）。实践上的三条：

1. **模型要么 mmap，要么明确算进预算**：App 里用 `-lm mmap`（或默认 auto）让权重落页缓存，第一次 prefill 之后再读就快；但页缓存被系统回收后下一次又慢。
2. **KV 是第二个大头**：8B 级模型 q8_0 KV 约 68 KiB/token（见 [llama.cpp 端侧部署]({{base}}/project/inference-deployment/edge-llamacpp/)），8K 上下文 0.54 GiB，手机上要按 2K–4K 起步。
3. **浏览器峰值约两倍**：按「模型 + KV + 计算缓冲」的两倍做容量判断。

### 发热：先降级，再硬扛

{{fig:edge-mobile-thermal|热状态阶梯与降级动作。左边是正常，右边是过热；枚举来自 iOS 的 ProcessInfo.ThermalState 与 Android 的 PowerManager.getCurrentThermalStatus（API 29+），具体触发温度由系统决定。}}

手机 SoC 一热就降频，延迟跟着翻倍。两个平台都给了热状态的公开接口：iOS `ProcessInfo.thermalState`（`nominal / fair / serious / critical`，iOS 11+），Android `PowerManager.getCurrentThermalStatus()`（API 29+，从 `THERMAL_STATUS_NONE` 到 `CRITICAL` 等）。做法是把热状态接进决策：

- `nominal`：全速，线程数用默认（llama.cpp 里 `-t -1` 会解析成物理核数，`common/common.cpp:312-317`）；
- `fair`：降到物理核的 3/4，上下文收紧一档；
- `serious`：降到一半，关投机解码，`-c` 再缩；
- `critical`：暂停本地推理，切云端或静态回复，并在 UI 上说明原因。

注意**阈值本身由系统定**（具体温度和分级线未核实，厂商也各不相同），所以别把「多少度」写死，直接读状态枚举。另外别用满所有核：桌面端的默认线程数在手机上会让 CPU 长期满负荷，降线程比降模型更划算（端侧还留 1–2 个核给 UI 与网络）。

### 自己算一遍：手机上能给多少 token/s

解码每步要读一遍被激活的权重（带宽受限），所以速度上限 ≈ 带宽 ÷ 每 token 字节数：

```python
# 手机内存带宽按 LPDDR5X 量级取 45 / 60 / 90 GB/s（示例，未逐机型核实）
for bw_gbs in (45, 60, 90):
    parts = []
    for name, p, bpw in (("2B", 2, 4.8), ("4B", 4, 4.8), ("8B", 8, 4.9)):
        b = p * 1e9 * bpw / 8
        parts.append(f"{name} {bw_gbs * 1e9 / b:5.1f}")
    print(f"带宽 {bw_gbs:2d} GB/s → 上限 " + "，".join(parts) + " tok/s")

print()
# 首次加载：读盘 + 上传 GPU；顺序读按 2 GB/s、上传按 5 GB/s（量级）
for name, size in (("2B Q4_K_M", 1.4), ("4B Q4_K_M", 2.5), ("8B Q4_K_M", 4.6)):
    read_s, up_s = size / 2.0, size / 5.0
    print(f"{name:9s} {size:.1f} GiB：读盘 {read_s:.2f} s + 上传 {up_s:.2f} s ≈ {read_s + up_s:.2f} s（不含校验与预热）")

print()
# 为什么是带宽受限：一步解码的读字节数 ÷ 带宽，与同期算力能做的浮点运算相比
bw, tflops = 60e9, 3.0                          # 60 GB/s、3 TFLOP/s 有效算力（示例量级）
for name, p, bpw in (("4B", 4, 4.8), ("8B", 8, 4.9)):
    b = p * 1e9 * bpw / 8
    t = b / bw
    need, have = 2 * p, tflops * 1e12 * t / 1e9   # 每权重约 2 次浮点运算
    print(f"{name}：读 {b / 1e9:.2f} GB → {t * 1000:.1f} ms/token；同期算力可做 {have:.0f} GFLOP，"
          f"一步只需约 {need:.0f} GFLOP → 余量 {have / need:.0f}×，带宽是瓶颈")
```

```output
带宽 45 GB/s → 上限 2B  37.5，4B  18.8，8B   9.2 tok/s
带宽 60 GB/s → 上限 2B  50.0，4B  25.0，8B  12.2 tok/s
带宽 90 GB/s → 上限 2B  75.0，4B  37.5，8B  18.4 tok/s

2B Q4_K_M 1.4 GiB：读盘 0.70 s + 上传 0.28 s ≈ 0.98 s（不含校验与预热）
4B Q4_K_M 2.5 GiB：读盘 1.25 s + 上传 0.50 s ≈ 1.75 s（不含校验与预热）
8B Q4_K_M 4.6 GiB：读盘 2.30 s + 上传 0.92 s ≈ 3.22 s（不含校验与预热）

4B：读 2.40 GB → 40.0 ms/token；同期算力可做 120 GFLOP，一步只需约 8 GFLOP → 余量 15×，带宽是瓶颈
8B：读 4.90 GB → 81.7 ms/token；同期算力可做 245 GFLOP，一步只需约 16 GFLOP → 余量 15×，带宽是瓶颈
```

读法：

- **60 GB/s 的手机，4B 的 Q4 上限是 25 tok/s、8B 是 12 tok/s**，这是 100% 带宽利用率的上限；真实有效利用常在一半左右（量级估计），也就是 4B 约 10–12 tok/s、8B 约 5–6 tok/s。
- 所以手机上的现实区间是 **1–4B**：2B 舒服，4B 可用，8B 只能做「短问题、等一会儿」。
- 第四段输出说明为什么「算力不是瓶颈」：即使按 3 TFLOP/s 估，同期算力余量仍有 15 倍，时间全花在读权重上。换更大的模型、更低的比特，收益都在「少读字节」上。

## 什么时候根本不值得在端上跑

{{fig:edge-mobile-worth|六条判定：五条指向不值得在端上跑，最后一条（数据绝不出端）是端侧唯一不可替代的理由。}}

逐条说清楚，避免「先做了再说」：

1. **速度天花板 < 1 token/s**：前面算出 8B 在手机上是 5–12 tok/s 的上限，若换成 14B 或更低带宽的机型，一步 300 ms 以上，交互就崩了。**先把上表算一遍，再决定要不要立项。**
2. **长上下文是主场景**：KV 与 ctx 成正比，8K 上下文已经把 4B 的可用内存吃掉一块，首字延迟也会跟着涨。
3. **需要多步工具调用或强推理**：1–4B 的模型在工具调用成功率上普遍不可靠（经验判断，未核实具体基准）——这类需求应该路由到云端（见 [端云协同]({{base}}/project/inference-deployment/edge-hybrid/)）。
4. **模型要频繁换**：模型一旦进 App 就绑在发版节奏上；浏览器里的模型库还要用户重新下载。你换模型的速度会被端侧拖慢。
5. **长时间会话、热与电量敏感**：热节流之后的延迟不可预测，用户体感是「越用越卡」。
6. **数据合规要求绝不出端**：这是唯一反过来强烈支持端侧的理由。有这一条时，前面五条都得让路——但要把能力预期（小模型会答错）明确告诉用户，并配「不清楚就说不知道 + 本地检索兜底」。

!!! hint "一个便宜的判定"
    先把「云端版本」上线，用日志回答两个问题：多少比例的请求可以接受 1–4B 的回答质量？这部分的 TTFT 和云端差多少？两个数出来，端侧要不要做、做多大，自然有答案。

## 接下一页

端侧跑起来之后，真正的问题变成**分工**：哪些请求留在端上、哪些交给云端、断网了怎么办、成本怎么算。下一页 [端云协同]({{base}}/project/inference-deployment/edge-hybrid/) 给一份可执行的判定清单与成本模型。
