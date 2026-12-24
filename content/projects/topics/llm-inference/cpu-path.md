---
title: CPU 推理路径：SIMD、线程与内存映射
summary: CPU 上跑大模型，核心是「量化块 × 量化激活的整数点积 + 按行切块的线程池」，速度上限由内存带宽决定；mmap 让权重按需缺页加载，KV cache 量化与提示词缓存则分别省下显存与预填充时间。
points:
  - 算子怎样用 SIMD 指令集加速
  - 线程数与内存带宽的关系
  - 内存映射加载与首次加载延迟
  - KV cache 量化与提示词缓存
src: "[ggml-cpu 源码](https://github.com/ggml-org/llama.cpp/tree/master/ggml/src/ggml-cpu) · [llama-mmap.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-mmap.cpp) · [llama.h 上下文参数](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h) · [llama-server 文档](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14.6
see_also: [llm-inference/ggml, llm-inference/gpu-backends, llm-inference/llama-server, llm-inference/quantization-families, inference-deployment/edge-llamacpp, inference-deployment/edge-mobile, llm-inference/gguf]
tags: [CPU 推理, SIMD, 线程, mmap, KV cache 量化, 提示词缓存]
---

## 一台 8 线程笔记本能跑多快

拿 7B 级模型、Q4_K_M 量化（权重约 4.4 GB 量级）在 8 线程笔记本上跑，解码速度大概落在每秒几个到十几个 token。这个数字由什么决定？拆成三件事：

1. **每步要读多少字节**：4.4 GB 权重 + 当前序列的 KV cache，一步全读一遍；
2. **内存能多快读完**：双通道 DDR5 的实测带宽常见在 40–60 GB/s 量级（量级估计，随内存规格与平台不同）；
3. **算得完吗**：矩阵乘的运算量，用 SIMD 在 CPU 上完成。

用第 2 个数字一除就能看出上限：60 GB/s 读 4.9 GB 要 82 ms，最多约 12 tok/s。**这就是为什么 CPU 推理的第一杠杆是减少要读的字节（量化），第二才是让每一步算得更快。** 这一页把三条路径拆开：SIMD 点积、线程如何切分、以及 mmap / KV 量化 / 提示词缓存这些「非计算」的优化。

## SIMD：量化块 × 量化激活的整数点积

CPU 没有 Tensor Core，靠的是向量指令一次处理一批 int8。llama.cpp 的做法是：权重（如 Q4_K 块）与激活（在线量化成 Q8_K / q8_0 块）都已经是块量化格式，直接做整数点积，最后乘回浮点 scale。

{{fig:cpu-path-simd|Q4_K 权重块与 Q8_K 激活块按 32 元素子块对齐，AVX2 的一个 256-bit 寄存器正好装 32 个 int8。}}

以一个 256 元素的 Q4_K 块为例，它被拆成 8 个 32 元素子块，每块有自己的 6-bit scale 与 min；对应的激活也量化成 8 个 32 元素子块（q4_K 的点积实现用 Q8_K 格式）。每个子块做 32 个 int8 乘加，得到 int32，再乘 `d × sc × d_act` 累加到 float（反量化公式与 scale 见 [量化家族]({{base}}/project/llm-inference/quantization-families/)）。

- **寄存器宽度正好对上子块。** AVX2 是 256 bit = 32 个 int8，一次装下一个子块；AVX-512 VNNI（512 bit）与 ARM NEON/SVE 各有实现，代码放在 `ggml/src/ggml-cpu/arch/x86/quants.c` 与 `arch/arm/quants.c`，同名函数 `ggml_vec_dot_q4_K_q8_K` 按架构分派（x86 版本在 2167 行，ARM 版本在 2706 行）。
- **运行时选指令集。** 编译时开 `GGML_NATIVE` 直接吃本机指令，否则由能力查询 `ggml_cpu_has_avx2()`、`ggml_cpu_has_avx512_vnni()`、`ggml_cpu_has_neon()` 等（`ggml/include/ggml-cpu.h:81-110`）选择实现版本。
- **没有 SIMD 的退路。** `arch-fallback.h` 把通用版本映射成同名函数，数值一致但慢一个量级（量级估计）。
- **权重重排（repack）。** 为了减少随机访问和寄存器换入换出，`ggml/src/ggml-cpu/repack.cpp` 把 q4_0、q4_K、q6_K 等块按 4/8/16 块交错重排（如 `repack_q4_K_to_q4_K_8_bl`，3540-3602 行），通过额外的 buffer type 挂进后端分配（`ggml-cpu.cpp:42-66`）。重排是加载期一次性开销。

## 线程：按行切块，节点末尾等 barrier

一个矩阵乘（`MUL_MAT`）的输出有 `rows` 行；每行是一段连续的权重与激活点积，行与行之间没有依赖。线程池的做法就是把行切成块分给每个线程：`ggml_get_n_tasks()`（`ggml/src/ggml-cpu/ggml-cpu.c:2448` 起）决定每个节点用多少任务，`mul_mat` 这类节点用满 `n_threads`；线程池 `ggml_threadpool` 在每个节点末尾用 barrier 同步，再进入下一个节点。

{{fig:cpu-path-threads|线程只是把行切给多个核并行算；每步仍要读同一份权重，所以速度被内存带宽封顶（左图为示意曲线，不是实测）。}}

参数与默认值：

- `-t / --threads` 默认由 `common_params` 的 `-1` 解析成 `std::thread::hardware_concurrency()`（`common/arg.cpp:1556-1563`）；
- `-tb / --threads-batch` 给 prompt 处理单独设线程数，默认与 `-t` 相同（arg.cpp:1565-1575）；
- llama-context 默认 `n_threads = GGML_DEFAULT_N_THREADS`（`llama-context.cpp:4912-4913`），由调用方覆盖。

**为什么不是线程越多越快？** 解码阶段是带宽受限的：每步读同一份 4.4 GB 权重，8 个线程并行读的总量没有变，反而可能因为抢同一条内存通道、跨 NUMA 访问、超线程争用而更慢。经验做法是线程数取物理核数或略少，然后像下面这样扫一遍：`llama-bench -t 1,2,4,8,16`（工具说明在 `tools/llama-bench/README.md`）。预填充阶段算术强度高，更偏算力受限，可以给 `-tb` 多配线程。

## 内存映射：按需缺页的加载

`llama_model_params.load_mode` 默认 `LLAMA_LOAD_MODE_AUTO`（`common/common.h:522`；枚举在 `include/llama.h:209-216`），在设备支持时选择 `mmap`。核心实现在 `src/llama-mmap.cpp:706-752`：

- `mmap(NULL, file->size(), PROT_READ, flags, fd, 0)` 把整个文件映射为只读（720-723 行）；
- 需要预读且没有 lazy 区间时加 `MAP_POPULATE`，否则页在首次访问时缺页（720-721 行）；
- 之后可用 `posix_madvise(..., POSIX_MADV_RANDOM)` 或顺序提示调整预读策略（736-752 行）；
- `--mlock`（`LLAMA_LOAD_MODE_MLOCK / MMAP_MLOCK`）把页锁在内存里，防止被换出或压缩。

{{fig:cpu-path-mmap|上：GGUF 被 mmap 成只读地址空间，页按需缺页；下：同一模型形状下 KV cache 用 f16、q8_0、q4_0 的每 token 字节数。}}

mmap 带来三个实际影响：

1. **启动快，但首次推理慢。** mmap 本身不读数据；第一次前向才逐页缺页。如果文件在页缓存里，缺页很快；冷启动时第一 token 会慢很多，而且延迟摊在首次 prefill 上。`llama-server` 默认开启 `--warmup`（空跑一次）把页预热（`tools/server/README.md:180`）。`--no-mmap` 则是启动时整块读进堆，启动慢、后续稳。
2. **常驻内存少于文件大小。** 多进程共用页缓存；两个 llama.cpp 进程加载同一个 GGUF，物理内存只存一份页。反之，如果你用 `mlock`，就按文件大小占用锁住的内存。
3. **lazy 模式读大张量。** `lazy_mode` 默认 `AUTO`，只对架构标记且大于 4 GiB 的张量做按行按需读（`llama.h:221-225`），把超大词表或 embedding 张量的读取也推迟。

## KV cache 量化

默认 KV cache 是 f16（`src/llama-context.cpp:4928-4929`；`common.h:626-627`）。`-ctk / --cache-type-k` 与 `-ctv / --cache-type-v` 可以换成 `f32`、`f16`、`bf16`、`f8_e4m3`、`q8_0`、`q4_0`、`q4_1`、`iq4_nl`、`q5_0`、`q5_1`（列表在 `common/arg.cpp:282-293`）。

KV 每 token 的字节数是 \(2 \times L \times H_{kv} \times d \times b\)（2 是 K 和 V，\(b\) 是每元素字节数）。32 层、8 个 KV 头、头维 128：

- f16：128 KiB/token；4096 token 的序列就是 512 MiB；
- q8_0（8.5 bpw）：68 KiB/token，省约 47%；
- q4_0（4.5 bpw）：36 KiB/token，省约 72%。

两个限制与代价：

- **V 量化必须开 Flash Attention。** 代码里在 `!flash_attn` 且 V 为量化类型时直接抛错（`src/llama-context.cpp:680-684`：`quantized V cache was requested, but this requires Flash Attention`）；Flash Attention 默认 `auto`（`common.h:537`），支持时自动开启。
- **量化 KV 会在注意力里多一次按块反量化**，并且对质量的影响比权重量化更敏感。常见做法是 K 与 V 都用 q8_0，或只量化 K；q4_0 的 V 损失明显（常见经验，具体要按任务验输出质量）。

## 提示词缓存

CPU 上预填充同样贵（4096 token 的 prompt 要把权重读一遍以上）。`llama-server` 默认 `cache_prompt = true`（`common/common.h:682`）：新请求进来时与槽位里已有的 token 序列求最长公共前缀（`slot.prompt.tokens.get_common_prefix(input_tokens)`，`tools/server/server-context.cpp:4440-4442`），公共前缀对应的 KV 直接复用，只对后缀做前向。多轮对话里系统提示词与历史只算一次，收益随轮数累积（完整机制与参数见 [llama-server 页]({{base}}/project/llm-inference/llama-server/)）。

相关开关：`--cache-ram` 默认 8192 MiB 的内存提示词缓存（`tools/server/README.md:171-175`）、`--cache-reuse N` 允许用 KV shifting 复用非前缀的匹配块（默认 0 关闭，arg.cpp:3770-3780）、`-ctxcp` 上下文检查点默认每槽位 32 个（README:168）。

## 自己算一遍：带宽上限与 SIMD 工作量

```python
def kv_token_bytes(layers, kv_heads, head_dim, bits):
    return 2 * layers * kv_heads * head_dim * bits / 8


L, H, D = 32, 8, 128
for name, bits in [("f16", 16), ("q8_0", 8.5), ("q4_0", 4.5)]:
    b = kv_token_bytes(L, H, D, bits)
    print(f"KV {name:5s}: {b / 1024:6.1f} KiB/token → 4096 token = {b * 4096 / 2**20:5.1f} MiB")

W = 4.4e9  # 7B 级模型 Q4_K_M 权重（量级）
kv_4096 = kv_token_bytes(L, H, D, 16) * 4096
for bw in (20, 40, 60, 100):
    t = (W + kv_4096) / (bw * 1e9)
    print(f"内存带宽 {bw:3d} GB/s → 每 token {t * 1000:6.1f} ms，带宽上限 {1 / t:5.1f} tok/s")

n_w = 4096
blocks = n_w // 256
print(f"一行 {n_w} 权重 = {blocks} 个 q4_K 块 = {blocks * 8} 个 32 元素子块")
print("AVX2（32 个 int8/寄存器）→ 每个子块 1 次向量点积；一行约", blocks * 8, "次")
```

```output
KV f16  :  128.0 KiB/token → 4096 token = 512.0 MiB
KV q8_0 :   68.0 KiB/token → 4096 token = 272.0 MiB
KV q4_0 :   36.0 KiB/token → 4096 token = 144.0 MiB
内存带宽  20 GB/s → 每 token  246.8 ms，带宽上限   4.1 tok/s
内存带宽  40 GB/s → 每 token  123.4 ms，带宽上限   8.1 tok/s
内存带宽  60 GB/s → 每 token   82.3 ms，带宽上限  12.2 tok/s
内存带宽 100 GB/s → 每 token   49.4 ms，带宽上限  20.3 tok/s
一行 4096 权重 = 16 个 q4_K 块 = 128 个 32 元素子块
AVX2（32 个 int8/寄存器）→ 每个子块 1 次向量点积；一行约 128 次
```

## 常见误区

1. **线程开满 CPU 核就最快。** 解码受内存带宽限制，超线程与跨 NUMA 往往拖慢；用 `llama-bench -t` 找本机拐点。
2. **以为 mmap 消除了加载时间。** 它把加载摊成缺页，冷启动第一次推理仍然慢；预热或 `MAP_POPULATE` 才会把页提前拉进来。
3. **以为量化 KV 不花钱。** 需要 Flash Attention（V 量化），质量更敏感；先试 q8_0。
4. **以为预填充只受算力限制、不需要缓存。** CPU 上预填充很贵，提示词缓存与多槽位复用能省掉大部分重复前缀。
5. **把 llama.cpp 的 Q4_K 当「每次都要反量化成 fp16」。** 点积内核直接吃量化块，激活也量化成 q8 系列。

下一步：[GPU 后端]({{base}}/project/llm-inference/gpu-backends/) 看同一份图怎么在 CUDA、Metal、Vulkan、SYCL 上跑起来，以及层卸载为什么不是越多越好。
