---
title: llama.cpp 端侧部署
summary: 端侧先算账再选模型：权重 + KV + 计算缓冲 + 系统预留必须装进设备内存，量化档位按内存阶梯选；编译先用默认后端跑通再按设备加一个；服务化用显式 -c、-np 与 --kv-unified-per-slot 把每槽上下文钉死，别让默认的 4 个槽位和 8192 MiB 提示词缓存把内存吃光。
points:
  - 选模型与量化档位
  - 编译与后端选择
  - 服务化与并发
src: "[llama.cpp 构建文档](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md) · [Android 文档](https://github.com/ggml-org/llama.cpp/blob/master/docs/android.md) · [XCFramework](https://github.com/ggml-org/llama.cpp/blob/master/docs/xcframework.md) · [MoE cache](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md) · [llama-server 文档](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) · [gguf 量化工具](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14.6
see_also: [llm-inference/quantization-families, llm-inference/llama-server, llm-inference/gpu-backends, llm-inference/cpu-path, llm-inference/llama-vs-vllm, ai-servers/edge-workstations, inference-deployment/edge-mobile, inference-deployment/edge-hybrid]
tags: [llama.cpp, 端侧, GGUF, 量化, 编译, 后端, llama-server, KV cache]
---

## 场景：一台 8 GiB 的盒子要跑 llama-server

设备是 8 GiB 内存的边缘盒子或一台旧笔记本，要给局域网里的两三台设备提供一个本地对话接口。在云上这个问题是「买多大的显卡」，在端侧是**没有任何余量**：权重、KV、计算缓冲、系统、页面缓存抢同一块内存，超了就是 OOM 或者被系统杀掉进程。

所以顺序固定为四步，每一步都有检查点：

1. **算内存账**：权重 + KV + 计算缓冲 + 系统预留，选模型与量化档位；
2. **编译并确认后端被识别**：`--list-devices` 里看得到，才算能选；
3. **量一次**：`llama-bench` 量 pp（预填充）与 tg（生成）速度（示例量级）；
4. **服务化**：显式 `-c`、`-np`、`--kv-unified-per-slot` 启动 `llama-server`，再压一次并发。

这一页只写端侧特有的部分。llama.cpp 的接口细节（槽位、连续批处理、提示词缓存）见 [llama-server]({{base}}/project/llm-inference/llama-server/)，后端算子覆盖与卸载层数见 [GPU 后端]({{base}}/project/llm-inference/gpu-backends/)，量化块结构见 [量化家族]({{base}}/project/llm-inference/quantization-families/)。源码引用是 llama.cpp `main @ 962e7fd`（2026-12-24），参数默认值以这份源码为准；命令请先在你的环境里验证。

## 第一步：内存账本

{{fig:edge-llamacpp-budget|8 GiB 设备装 8B 模型的五项账。灰色是系统与其它应用，蓝色是权重，绿色是 KV，黄色是计算缓冲，紫色是余量；任何一项变大都是从余量里拿。}}

四项成本各有公式：

- **权重**：参数量 × 平均比特/权重 ÷ 8。注意是**文件平均** bpw，不是某一个张量的类型；`Q4_K_M` 的文件平均在 4.5–4.9 bpw，取决于有多少张量被升级到 Q6_K。
- **KV cache**：每 token 的字节数是
  $$\text{KV 字节/token} = 2 \times L \times (H_{kv} \times d) \times b$$
  其中 $L$ 是层数、$H_{kv}$ 是 KV 头数、$d$ 是头维、$b$ 是每元素字节（f16 为 2，q8_0 约 1.0625）。源码里 `n_embd_k_gqa = 头维 × KV 头数`（`src/llama-hparams.cpp:160-169`），K 与 V 是两个张量（`src/llama-kv-cache.cpp:263-264`），长度都是 `n_ctx_seq`（`src/llama-model.cpp:3245`）。
- **计算缓冲**：与 `n_ubatch`（默认 512，`common/common.h:490`）和批大小相关，端侧常见量级 0.3–0.8 GiB；精确值用 `--fit-print` 打印。
- **系统与其它应用**：整机共享内存时按 25% 预留是一个保守起点，移动端还要更高。

下面把账算一遍。权重用文件平均 bpw，KV 按统一的 4K 上下文、q8_0 KV 估（假设写进注释）：

```python
GIB = 2**30

def weights_gib(params_b, bpw):
    return params_b * 1e9 * bpw / 8 / GIB

def kv_gib(ctx, n_layer, n_head_kv, head_dim, bytes_per_elem):
    per_tok = 2 * n_layer * n_head_kv * head_dim * bytes_per_elem
    return per_tok * ctx / GIB

N_LAYER, N_KV, D = 32, 8, 128          # 8B 级结构（与 Llama-3.1-8B 同构）
for name, bpe in (("f16", 2.0), ("q8_0", 1.0625), ("q4_0", 0.5625)):
    per = 2 * N_LAYER * N_KV * D * bpe
    print(f"KV {name:5s}: {per / 1024:6.1f} KiB/token → 4096 token {per * 4096 / GIB:.3f} GiB，"
          f"8192 token {per * 8192 / GIB:.3f} GiB")

print()
KV_4K = kv_gib(4096, N_LAYER, N_KV, D, 1.0625)          # 统一按 4K ctx、q8_0 KV 估
MODELS = [("2B", 2, 4.8), ("4B", 4, 4.8), ("8B", 8, 4.9), ("14B", 14, 4.9),
          ("32B", 32, 4.9), ("70B", 70, 4.9)]
for dev in (4, 8, 16, 24, 32, 64):
    reserve = max(1.0, 0.25 * dev)                      # 系统与其它应用（量级）
    budget = dev - reserve - 0.5                        # 再扣 0.5 GiB 计算缓冲
    fits = [f"{name} 权重 {weights_gib(p, bpw):.1f}" for name, p, bpw in MODELS
            if weights_gib(p, bpw) + KV_4K <= budget]
    print(f"{dev:2d} GiB：可用 {budget:5.1f} GiB → 放得下 {', '.join(fits) if fits else '无'}")
```

```output
KV f16  :  128.0 KiB/token → 4096 token 0.500 GiB，8192 token 1.000 GiB
KV q8_0 :   68.0 KiB/token → 4096 token 0.266 GiB，8192 token 0.531 GiB
KV q4_0 :   36.0 KiB/token → 4096 token 0.141 GiB，8192 token 0.281 GiB

 4 GiB：可用   2.5 GiB → 放得下 2B 权重 1.1
 8 GiB：可用   5.5 GiB → 放得下 2B 权重 1.1, 4B 权重 2.2, 8B 权重 4.6
16 GiB：可用  11.5 GiB → 放得下 2B 权重 1.1, 4B 权重 2.2, 8B 权重 4.6, 14B 权重 8.0
24 GiB：可用  17.5 GiB → 放得下 2B 权重 1.1, 4B 权重 2.2, 8B 权重 4.6, 14B 权重 8.0
32 GiB：可用  23.5 GiB → 放得下 2B 权重 1.1, 4B 权重 2.2, 8B 权重 4.6, 14B 权重 8.0, 32B 权重 18.3
64 GiB：可用  47.5 GiB → 放得下 2B 权重 1.1, 4B 权重 2.2, 8B 权重 4.6, 14B 权重 8.0, 32B 权重 18.3, 70B 权重 39.9
```

读表方法：8B 级模型每 token 的 KV 在 f16 下是 128 KiB，4096 token 就是 0.5 GiB；把 KV 换成 q8_0 变成 0.27 GiB，换来装得下 8B 的 8 GiB 设备。表里 8 GiB 那一行只能放下 4B，16 GiB 才轮到 8B——**这就是端侧「内存决定模型」而不是「算力决定模型」的意思**。

!!! warning "端侧不要依赖 -c 的默认值"
    `-c` 默认是 0，含义不是「小上下文」，而是「取模型训练上下文」（`common/common.h:488`；`src/llama-context.cpp:241` 的 `params.n_ctx == 0 ? hparams.n_ctx_train : params.n_ctx`）。现代模型训练上下文常见 32K–128K，8B 在 128K 下光 KV 就要 16 GiB（f16）。`--fit` 默认开启（`common/common.h:514`），会按空闲内存调整**未显式给出**的参数，每设备留 1 GiB 余量、最小上下文 4096（`common/common.h:516,519`），但它是兜底不是设计：端侧一律显式给 `-c`。

## 第二步：选模型与量化档位

{{fig:edge-llamacpp-tiers|按内存选档位。最右列是留给上下文的余量：同一行里模型越大、上下文越长，余量越薄；表里数字都是示例量级。}}

| 设备内存 | 首选 | 备选 | 常见错误 |
| --- | --- | --- | --- |
| 4 GiB | 1–2B `Q4_K_M` | `Q4_0`（老内核兼容） | 装 4B 再开 8K 上下文 |
| 8 GiB | 3–4B `Q4_K_M` | 7–8B `Q4_K_M` + 4K ctx | 拿 8B 开 32K 上下文 |
| 16 GiB | 8–14B `Q4_K_M`～`Q6_K` | 8B `Q8_0` | 直接放 f16 权重（14.9 GiB） |
| 32 GiB | 14–32B `Q4_K_M`/`Q5_K_M` | MoE + 专家留 CPU | 以为 MoE 更省内存 |
| 64 GiB 以上 | 32–70B `Q4_K_M` | 70B `Q6_K` | 按模型上限开上下文 |

量化档位的挑选顺序：

1. **默认 `Q4_K_M`**：4.5 bpw 起、内核覆盖最全、社区文件最多。它和 `Q4_0` 同为 4.5 bpw，但每 32 个权重一组 6-bit scale/min，质量明显更好（差别见 [量化家族]({{base}}/project/llm-inference/quantization-families/)）。
2. **精度敏感 → `Q6_K`**（6.5625 bpw，体积比 Q4_K 大约 +46%）或 `Q8_0`（8.5 bpw）。
3. **体积优先 → `Q3_K_M` / `IQ4_XS`**（4.25 bpw）。IQ 系列用非线性码本，其中 IQ2/IQ1 必须带 imatrix 才能量化（`src/llama-quant.cpp:3317-3336`），端侧跑 imatrix 的成本要算进去。

比换量化更值钱的三个结构杠杆：

- **GQA（分组查询注意力）**：KV 头数越少，KV 越小。8B 的 8 个 KV 头相对 7B 常见的 32 个 KV 头，KV 小 4 倍。
- **MoE**：内存要装下全部专家（所以更贵），但每 token 只读激活的那部分，带宽受限的解码可能更快。装不下时 llama.cpp 有两条路：把专家留在 CPU——`-cmoe / --cpu-moe` 把全部 MoE 权重留在 CPU（`common/arg.cpp:2845`），`-ncmoe N / --n-cpu-moe N` 只把前 N 层的专家留在 CPU（`common/arg.cpp:2852`；`tools/server/README.md:80-81`）；再配 MoE cache：`--moe-cache-mib N`（`common/arg.cpp:2862`，默认 0 关闭）把最常用的专家缓存在设备内存里，小批量（解码）查缓存、大批量（预填充）照常上传。模型比可用内存还大时，`docs/moe-cache.md` 说明会改用 direct I/O 读专家（Linux `O_DIRECT`、Windows unbuffered、iOS `F_NOCACHE`），8 个线程读进环形缓冲并与上传重叠。**这条路线让「模型比内存大」在端侧从不可能变成能跑**，代价是解码受磁盘随机读限制（量级估计）。
- **上下文长度**：KV 与 ctx 成正比。把 `-c` 设成业务真正会用到的长度，不要按模型宣称的上限设。4096 → 8192 时，8B 的 q8_0 KV 从 0.27 GiB 涨到 0.54 GiB。

### 量一次，再改参数

```bash
# 版本：llama.cpp main @ 962e7fd；先在你的环境里验证
cmake -B build && cmake --build build --config Release -j

# 1) 量生成（tg）与预填充（pp）速度：-fa 1、KV 用 q8_0，与生产一致才有意义
./build/bin/llama-bench -m models/qwen3-4b-q4_k_m.gguf -p 512 -n 128 -fa 1 -ctk q8_0 -ctv q8_0

# 2) 看 llama.cpp 自己估的内存（-fit-print 打印估计值，适合对账）
./build/bin/llama-server -m models/qwen3-4b-q4_k_m.gguf -c 4096 -np 2 --fit-print --no-warmup
```

三个检查点：

- 启动日志里 `n_ctx`、`n_ctx_seq`、`kv_unified` 三行与你设的一致（`src/llama-context.cpp:484-490`）；
- 日志里 `llama_kv_cache: size = ... MiB (... cells, ... layers, ... seqs), K (q8_0): ... MiB, V (q8_0): ... MiB` 与手算差得远，说明结构假设错了（换过 GQA 或层数）；
- `llama-bench` 的 `tg` 低于你能接受的下限时就别往下调参数了，先换小一档的模型：延迟是端侧体验的下限（参考 [端侧工作站的容量—带宽地图]({{base}}/project/ai-servers/edge-workstations/)）。

## 第三步：编译与后端选择

{{fig:edge-llamacpp-build|六种设备的第一个后端与第一条命令。顺序是从上到下：先用默认跑通，再按设备加一个后端；每行右侧是检查点。}}

规则只有两条：

- **后端是编译期选项，设备是运行期选择。** 同一个可执行文件可以同时编进多个后端，运行时用 `--device` 选，用 `--list-devices` 看（`common/arg.cpp:2831`；`docs/build.md:911-916`）。GPU 加速不会因为 `-ngl 0` 完全消失，要彻底关用 `--device none`（同处）。
- **先用默认构建跑通，再逐个加后端。** 默认构建是 `cmake -B build && cmake --build build --config Release`（`docs/build.md:34`）。Apple 上 Metal 默认 ON（`ggml/CMakeLists.txt:96-102`、`:240`），`GGML_METAL_EMBED_LIBRARY` 默认跟随 `GGML_METAL`（`:243`），所以 Mac 上不用加任何开关就有 Metal 加速。

其他后端的开关在 `ggml/CMakeLists.txt` 里是显式的选项：`GGML_CUDA`（`:199`）、`GGML_VULKAN`（`:224`）、`GGML_WEBGPU`（`:232`）、`GGML_KLEIDIAI`（`:153`）、`GGML_OPENCL`、`GGML_SYCL`、`GGML_CANN`、`GGML_HIP`、`GGML_OPENVINO`、`GGML_BLAS`。静态链接与体积控制用 `-DBUILD_SHARED_LIBS=OFF`（`docs/build.md:66`）。

三个端侧交叉编译的要点，都来自仓库自己的脚本：

1. **Android 命令行交叉编译**（`docs/android.md`）：必须 `-DGGML_NATIVE=OFF`（宿主机 CPU 不是目标 CPU），`-DGGML_OPENMP=OFF`、`-DGGML_LLAMAFILE=OFF`、`-DLLAMA_OPENSSL=OFF`（NDK 稳定 API 集里没有 OpenSSL），`-DANDROID_ABI=arm64-v8a`、`-DANDROID_PLATFORM=android-28`；不要额外加全局 `-march`。
2. **Android App 绑定**（`examples/llama.android/lib/build.gradle.kts`）：`compileSdk 36`、`minSdk 33`、NDK `29.0.13113456`、CMake `3.31.6`，ABI 只留 `arm64-v8a` 与 `x86_64`，并打开 `GGML_BACKEND_DL=ON`、`GGML_CPU_ALL_VARIANTS=ON`——也就是**把 CPU 内核按指令集编成多个动态库，运行时挑最合适的那个**。这正是端侧机型碎片化的标准解法，值得照抄。
3. **iOS / macOS App**（`build-xcframework.sh`、`docs/xcframework.md`）：用脚本产 XCFramework，脚本头部写着最低 iOS 16.4、macOS 13.3，`GGML_METAL=ON`、`GGML_METAL_EMBED_LIBRARY=ON`、`GGML_OPENMP=OFF`。产物可以直接当 Swift 包的 binaryTarget 用。

高通骁龙 NPU 是另一条线：Hexagon 后端（`docs/backend/snapdragon/README.md`），用 `scripts/snapdragon/build.py --target adb` 走工具链容器，产物里有按硬件版本自动选的 `libggml-htp-vNN.so`（`docs/backend/snapdragon/developer.md`）。它的前置条件（Docker、SDK、工具链版本）比 CPU 路线重得多，建议先跑 CPU/OpenCL 基线，NPU 当加分项，收益在目标机型上实测（量级估计）。

检查点：`./build/bin/llama-server --list-devices` 的输出里要有你打算用 `--device` 指定的设备名；没有就回到 `-DGGML_*` 与驱动，不要继续往下调参数。

## 第四步：服务化与并发

{{fig:edge-llamacpp-kvpool|三个参数的职责：-np 决定槽位数、-c 决定整个 KV 池的 token 数、--kv-unified-per-slot 只是每槽上限。公式旁标注了源码位置，方便你自己复核。}}

8 GiB 设备跑 4B 模型、给两台设备用时，一条可以照着改的命令：

```bash
./build/bin/llama-server \
  -m models/qwen3-4b-q4_k_m.gguf \
  -c 4096 -np 2 --kv-unified-per-slot 2048 \
  -t 4 -fa on -ctk q8_0 -ctv q8_0 \
  --cache-ram 256 --host 0.0.0.0 --port 9931 --api-key "$KEY" --metrics
```

逐项解释（默认值都来自 `main @ 962e7fd`）：

- **`-c 4096`**：KV 池的总 token 数。统一 KV 时 `n_ctx_seq = n_ctx`（`src/llama-context.cpp:467`），非统一时才是 `n_ctx / n_seq_max`（`:470`）；两种模式下 KV 总张量长度都取自 `n_ctx_seq`（`src/llama-model.cpp:3245`）。
- **`-np 2`**：槽位数。不写时是 auto（`-1`），`tools/server/server.cpp:157-160` 把它解析成**4 个槽位 + 统一 KV**。端侧 2 个槽位通常比 4 个稳。
- **`--kv-unified-per-slot 2048`**：每槽上下文上限（`common/arg.cpp:1691`），每槽实际可用是 `min(n_ctx_seq, 该值, n_ctx_train)`（`tools/server/server-context.cpp:5482-5492`）。只给它、不给 `-c` 时，KV 池自动取 `n_parallel × N`（`tools/server/server.cpp:164-174`，启动日志会打印乘积）——上例把 `-c 4096` 换成只写 `--kv-unified-per-slot 2048`，池一样是 2 × 2048 = 4096。
- **`-t 4`**：计算线程。不写时是 `-1`，解析成「用于数学的物理核数」（`common/common.cpp:312-317` → `common_cpu_get_num_math`）。端侧留 1–2 个核给系统和 HTTP 线程。
- **`-fa on`**：Flash Attention 默认 `auto`（`common/common.h:537`）。V 量化依赖 FA 开启（细节见 [llama-server]({{base}}/project/llm-inference/llama-server/)）。
- **`-ctk q8_0 -ctv q8_0`**：KV 量化，可用类型与默认 f16 见 `tools/server/README.md:71-72`。收益是 KV 字节减半（8B：128 → 68 KiB/token），代价是质量与解量化开销。
- **`--cache-ram 256`**：提示词缓存上限，默认 **8192 MiB**（`common/common.h:688`；README:170）。端侧的大坑：这份缓存和 KV 抢内存，建议 0（关闭）或 128–512。
- **`--host 0.0.0.0 --api-key`**：默认只监听 `127.0.0.1`、端口 `9931`（`common/common.h:675,701`）。要对外必须显式加 host 并配 key；更强隔离放反向代理后面。
- **`--metrics`**：开 Prometheus 指标（README:234）；`/slots` 默认就是开的（README:236）。

三条检查命令：

```bash
curl -s localhost:9931/health                          # 就绪看这一个
curl -s localhost:9931/v1/models | head -c 300          # 模型名与上下文长度
curl -s localhost:9931/slots | head -c 400              # 每槽进度、上下文占用
```

并发账用第一步的公式复算：8 GiB 设备只留 0.5 GiB 给 KV，0.5 GiB ÷ 68 KiB ≈ 7.7K token，所以 `-c 8192` 是上限，`-c 16384` 一定超。统一 KV 下所有槽共用一个池：两个槽各要 3000 token 而池只有 4096 时，第二个请求会被 `--kv-unified-preempt`（默认开，`common/common.h:684`；README:176）暂停并在稍后重算——能跑，但延迟不可预测。要让两个槽都稳，把池设成 `n_parallel × 每槽需要`（上例就是 2 × 2048）。

!!! hint "端侧并发不是越多越好"
    端侧 CPU/集显的算力有限，两个槽位已经把每槽的解码速度拉低一半左右（量级）。与其加槽位，不如把 `-c` 调准、把 KV 量化、把提示词缓存关掉。高并发需求请看 [llama.cpp 与 vLLM 的分工]({{base}}/project/llm-inference/llama-vs-vllm/)。

## 端侧常见故障

| 症状 | 大概率原因 | 处置 |
| --- | --- | --- |
| 一启动就 OOM 或被系统杀 | `-c` 取了训练上下文（默认 0） | 显式 `-c`；先跑 `--fit-print` 对账 |
| 第一句特别慢，之后正常 | mmap 首次缺页把权重从磁盘读进页缓存 | `-lm mmap+mlock` 或先发一个预热请求 |
| 两个请求一起来就变慢 | 共用池太小，触发抢占重算 | 抬 `-c`（= `-np × 每槽`）或降 `-np` |
| 跑一会儿越来越卡 | 页面缓存被挤，开始换页 | 换小一档模型/量化；缩 `-c`；关 `--cache-ram` |
| 开了 GPU 卸载但没变快 | 只卸载了一两层，或该后端没有此量化内核 | `--list-devices`；看日志层数；见 [GPU 后端]({{base}}/project/llm-inference/gpu-backends/) |
| 设备发热后掉速 | 系统降频（手机/无风扇盒子） | 降 `-t`、缩 `-c`、关投机解码，见 [手机与浏览器]({{base}}/project/inference-deployment/edge-mobile/) |
| 输出卡在随机位置 | 贪心之外的采样参数，与批大小交互 | 温度 0 + 固定批处理；见 llama-server 的确定性提醒 |

## 接下一页

端侧跑通之后，下一个问题是**这条路的极限在哪**：手机上的运行时与浏览器 WebGPU 路线 [手机与浏览器上的推理]({{base}}/project/inference-deployment/edge-mobile/)，以及什么时候不该在端上硬扛 [端云协同]({{base}}/project/inference-deployment/edge-hybrid/)。
