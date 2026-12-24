---
title: ggml 与计算图
summary: ggml 是一个无框架依赖的 C 张量库：张量只记类型、形状、步长、算子与指针；图在运行时按 ubatch 重建，由后端调度器切分到 CPU/GPU 并负责分配与执行。
points:
  - ggml 的张量与算子设计
  - 计算图怎样构建与执行
  - 后端抽象：同一份图跑在不同设备上
  - 与 PyTorch 路线的取舍
src: "[llama.cpp 源码（main @ 962e7fd）](https://github.com/ggml-org/llama.cpp) · [ggml.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h) · [ggml-backend.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml-backend.h)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14.6
see_also: [llm-inference/gguf, llm-inference/cpu-path, llm-inference/gpu-backends, llm-inference/roofline]
tags: [ggml, 计算图, 张量, 后端调度, llama.cpp]
---

## 一个可执行文件加一个模型文件，凭什么能跑

把 Hugging Face 上的模型拷到没有显卡的笔记本上跑起来，通常要装 Python、PyTorch、CUDA 或至少一个推理框架。llama.cpp 走的另一条路：一个没有 Python 依赖的 C/C++ 可执行文件，读一个 GGUF 文件就能推理。这背后不是把 PyTorch 包了一层，而是从底层换了一个张量库——ggml。

ggml 解决的问题只有一个：**用尽量少的依赖，把「量化张量上的矩阵乘 + 注意力」映射到 CPU、Apple GPU、NVIDIA GPU 等不同设备上**。它的取舍写得很直白：没有自动微分、没有动态图解释器、没有庞大的算子生态；换来的是小体积、可控的内存布局、量化类型作为一等公民，以及同一份代码在各种硬件上都能编。

这一页回答四个问题：一个 ggml 张量里存了什么；算子是如何表示的；计算图什么时候构建、什么时候执行；同一张图怎么切给不同后端。

## 一个 ggml_tensor 里有什么

`ggml_tensor` 的结构在 `ggml/include/ggml.h:521`，核心字段就五类：

- **类型** `type`：枚举值，决定每个元素或每个块的字节数（f32、f16、q4_K、q6_K、q8_0……）。
- **形状** `ne[4]`：四个维度上的元素个数。推理里通常是 `{hidden, rows, 1, 1}`，`ne[0]` 是连续维（ggml.h:49 规定 `GGML_MAX_DIMS = 4`）。
- **步长** `nb[4]`：各维的字节跨度。注释写得很清楚：`nb[0] = ggml_type_size(type)`，`nb[1] = nb[0] * (ne[0] / blck_size(type)) + padding`（ggml.h:527-530）。**对量化张量，一行的字节数是按块算的，不是 `ne[0] × 每元素字节`**。
- **算子与参数** `op`、`op_params`：一个节点做哪种运算、带哪些标量参数（例如 RoPE 的维度、LeakyReLU 的斜率）。参数区固定 64 字节（`GGML_MAX_OP_PARAMS`，ggml.h:53），以 int32 数组存放。
- **依赖与数据** `src[10]`（上游节点，`GGML_MAX_SRC = 10`）、`data`（数据指针）、`view_src` / `view_offs`（视图共享）、`name[64]`、`buffer`。

{{fig:ggml-tensor-layout|一个 q4_K 张量的字段与块构成：行内 4096 个权重被切成 16 个 144 字节的块，nb[1]=2304 B 就是从这里来的。}}

以 4096 列的一行 q4_K 权重为例：块大小 256，行内 16 块，每块 144 B，所以 `nb[1] = 2304 B`。这个数在后面的量化、卸载、内存账本里会反复出现。

两个容易忽略的设计：

**没有自动微分（推理路径上）。** ggml 支持训练用的梯度字段（`cgraph.grads`、`grad_accs`），但 llama.cpp 推理只建前向图，不为反向留任何空间。代价是不能用 ggml 直接微调大模型，收益是图更简单、内存更省。

**内存用 arena 管。** `ggml_context` 就是一块 arena（`mem_size`、`mem_buffer`、`no_alloc`，ggml.c:1000-1012），所有张量元数据从这块内存里顺序切；`no_alloc=true` 时只分配元数据，权重与中间结果的数据留给后端 buffer。因此建图阶段几乎没有 `malloc`，临时张量的生命周期靠整块 arena 一次释放，不会碎片化。

常用张量类型的块参数如下（取自 `ggml/src/ggml-common.h` 的结构体与 `static_assert`，再由 `ggml.c:702-824` 的 `type_traits` 登记）：

| 类型 | 块内元素 | 每块字节 | bit/权重 | 典型用途 |
| --- | --- | --- | --- | --- |
| f16 | 1 | 2 | 16 | 高精度权重、KV cache 默认 |
| q4_0 | 32 | 18 | 4.5 | 老式 4-bit 块量化 |
| q8_0 | 32 | 34 | 8.5 | 接近无损的量化、KV cache 量化 |
| q4_K | 256 | 144 | 4.5 | 主流 4-bit 档位 |
| q6_K | 256 | 210 | 6.5625 | 输出层与高敏感张量 |

## 算子：一张固定表，不是一堆 Python 类

ggml 的算子是一个枚举 `enum ggml_op`，从 `GGML_OP_NONE = 0` 开始（ggml.h:327 起），一百来个项，覆盖 `MUL_MAT`、`RMS_NORM`、`ROPE`、`FLASH_ATTN_EXT`、`SOFT_MAX`、`COPY` 到 `CONV_2D`、`SSM_CONV` 等。一个算子对应一个 `ggml_tensor` 节点：`op` 说明做什么，`src[]` 说明对谁做，`op_params` 存标量参数。

构造张量的 API（`ggml_mul_mat`、`ggml_rms_norm`、`ggml_rope_ext` 等）一边推导输出形状，一边把节点登记进 `ggml_context`。形状推导写在 C 里、语义固定，这是与 PyTorch 最大的差别：**改模型结构要改 C++ 图代码，而不是写几行 Python**。llama.cpp 的 `src/models/` 下按架构各有一个构图函数，新架构发布后要有人把它翻译成 ggml 节点。

权重矩阵乘是最重要的算子：`ggml_mul_mat` 的权重可以是 q4_K、q6_K 等块量化类型，激活在线量化成 q8_0 / q8_K，内核直接对量化块做整数点积，再把 scale 乘回去。**量化不是加载时展开成 fp32，而是一路省到内存带宽上**——这正是 [Roofline]({{base}}/project/llm-inference/roofline/) 里「读得少就更快」在 llama.cpp 里的落点。

## 计算图：按 ubatch 重建

图本身是 `ggml_cgraph`（定义在 `ggml/src/ggml-impl.h:384`）：`nodes[]`（可执行节点，按拓扑序）、`leafs[]`（权重、输入等常量张量）、`grads[]` / `grad_accs[]`（训练用）、访问哈希表 `visited_hash_set`、以及可选的 `uid`。默认图容量 `GGML_DEFAULT_GRAPH_SIZE = 2048`（ggml.h:60），需要时可用 `ggml_new_graph_custom` 扩容。

建图只有一步：`ggml_build_forward_expand(graph, out)`（ggml.c:7637）。它从输出节点出发反向遍历 `src[]`，用哈希表去重，把沿途节点按拓扑序填进 `nodes`，把没有上游的常量收进 `leafs`。没有 Python 侧的 tracing，也没有图优化 pass——ggml 的「优化」是手写在各算子和后端内核里的。

llama.cpp 的图**不是建一次用到底**：在 `src/llama-context.cpp` 里，每个 ubatch 都要重新调用建图逻辑，构建当前这一步的 `ggml_cgraph`，再交给调度器执行（`ggml_backend_sched_graph_compute_async`，llama-context.cpp:3549）。原因很直接：

- 解码时 batch = 1，预填充时一个 ubatch 最多 512 个 token，两者的张量形状完全不同；
- 投机解码的验证批、多槽位合批、多模态输入都会改变图的节点集合；
- KV cache 的写入位置、RoPE 偏移每步都在变。

{{fig:ggml-graph-build|从张量表达式到 cgraph：建图只做拓扑排序，节点被调度器切到不同后端，跨设备边界自动插拷贝。}}

动态建图的代价是每步都要遍历节点、判定设备、检查分配；好处是同一套模型代码支持所有 batch 形状。建图是纯指针操作，通常远小于一次前向的计算与读权重时间（量级判断，可用 `ggml/src/ggml.c` 里的耗时统计验证）；调度器会缓存「切分结果与缓冲分配」，只有图结构或节点归属变化时才重新分配（`ggml_backend_sched_alloc_graph`，ggml-backend.cpp:2700 起）。

## 后端抽象：同一份图换设备

ggml 把「在哪算」抽成三层（`ggml/include/ggml-backend.h`）：

1. **注册表（reg）**：列出本编译产物里的后端与设备，支持动态加载（`ggml_backend_load_all`，ggml-backend.h:280）。
2. **设备（device）**：声明设备类型（`CPU / GPU / IGPU / ACCEL / META`，ggml-backend.h:139-149）、内存信息、支持哪些算子（`supports_op`）、用哪种缓冲（`buffer_type`）。
3. **后端实例（backend）**：真正的执行流，接收整张图异步计算（`ggml_backend_graph_compute_async`，ggml-backend.h:110）。

把图分给多个后端的是调度器 `ggml_backend_sched`（ggml-backend.h:328）。用法固定：`ggml_backend_sched_new(backends, bufts, n_backends, graph_size, parallel, op_offload)`，然后 `sched_alloc_graph` + `sched_graph_compute`。调度器按数组顺序优先，把每个节点分给第一个 `supports_op` 返回 true 的设备；一条边跨越两个 split 时自动插入拷贝；模型权重也可以按张量指定不同的缓冲类型（例如把某类权重放 CPU 的 repack 缓冲）。核心切分逻辑在 `ggml/src/ggml-backend.cpp:1535` 的 `ggml_backend_sched_split_graph`。

`ggml/src/ggml-backend-reg.cpp:125-179` 能看到的注册项包括 CUDA、Metal、HRX、SYCL、Vulkan、WebGPU、zDNN、VirtGPU、OpenCL、ZenDNN、Hexagon、CANN、BLAS、RPC、OpenVINO、ET、CPU——具体编进哪些由 CMake 选项决定（`docs/build.md` 有各后端的构建说明）。

{{fig:ggml-backend-sched|一张图在调度器里的五步：建图、切分、分配、异步计算、读回；图的形状每步都变，但切分与分配会复用。}}

迭代改进就发生在这里：早期 ggml 的各后端是「一个大 switch」式的 op 分发；现在统一成「backend 接口 + 调度器」，新增一个设备只实现 buffer、设备属性与 kernel，模型图代码不感知。权重重排（repack）也通过额外的 buffer type 接入同一套分配流程（`ggml/src/ggml-cpu/repack.cpp`、`ggml-backend.h` 的 `buffer_type` 接口）。

## 和 PyTorch 路线的取舍

| 维度 | ggml / llama.cpp | PyTorch / vLLM 路线 | 代价落在哪 |
| --- | --- | --- | --- |
| 分发 | 单个 C++ 可执行文件 | Python + 框架 + 驱动栈 | 端侧友好；依赖少；新能力跟随慢 |
| 建图 | C 代码每 ubatch 重建 | Python 构图 + 编译/图捕获 | 改模型要写 C++；迭代慢 |
| 量化 | 量化块是张量类型，mul_mat 直接吃 | 加载时反量化或融合 kernel | 低比特省带宽；格式相对少 |
| 并发 | 槽位 + 统一 KV + 连续批（见 llama-server 页） | 分页 KV + 高并发调度 | 小并发主场；大吞吐另说 |
| 生态 | 架构移植由仓库支持列表决定 | 新模型通常先在 HF/vLLM 出现 | 覆盖窄；跟踪快 |

什么时候**不该**用这条路线：多租户高并发、需要张量并行/流水线并行吃满多卡、需要复杂的结构化输出与多 LoRA 热切换、或者模型刚发布还没有 llama.cpp 支持。这些场景放到 [vLLM 页]({{base}}/project/llm-inference/vllm-arch/) 和 [选型页]({{base}}/project/llm-inference/llama-vs-vllm/) 展开。

## 算一遍：张量到底占多少字节

把上面的步长规则写进代码，核对几个真实形状的 f16 与 q4_K 体积：

```python
BLOCK = {"f32": (1, 4), "f16": (1, 2), "q4_0": (32, 18), "q8_0": (32, 34),
         "q4_K": (256, 144), "q6_K": (256, 210)}


def row_bytes(n0, dtype):
    blk, size = BLOCK[dtype]
    assert n0 % blk == 0
    return n0 // blk * size


def tensor_bytes(shape, dtype):
    rest = 1
    for d in shape[1:]:
        rest *= d
    return row_bytes(shape[0], dtype) * rest


print("q4_K 行步长 nb[1] =", row_bytes(4096, "q4_K"), "B")
for name, shape in [("blk.0.attn_q.weight", (4096, 4096)),
                    ("blk.0.ffn_down.weight", (4096, 11008)),
                    ("token_embd.weight", (4096, 128256))]:
    f16 = tensor_bytes(shape, "f16")
    q4k = tensor_bytes(shape, "q4_K")
    print(f"{name:22s} f16 {f16/2**20:8.1f} MiB | q4_K {q4k/2**20:7.1f} MiB | 比值 {f16/q4k:.2f}")
```

```output
q4_K 行步长 nb[1] = 2304 B
blk.0.attn_q.weight    f16     32.0 MiB | q4_K     9.0 MiB | 比值 3.56
blk.0.ffn_down.weight  f16     86.0 MiB | q4_K    24.2 MiB | 比值 3.56
token_embd.weight      f16   1002.0 MiB | q4_K   281.8 MiB | 比值 3.56
```

## 常见误区

1. **把 ggml 和 GGUF 当成一回事。** ggml 是张量库与类型体系；GGUF 是文件格式，下一页单独讲。
2. **以为图建一次就静态复用。** llama.cpp 每个 ubatch 按当前形状重建图；被复用是切分与缓冲分配。
3. **以为换后端要把模型重写一遍。** 未实现的算子由调度器回退到 CPU split，跨设备边界自动拷贝。
4. **以为量化张量要先反量化成浮点。** `mul_mat` 直接读量化权重，激活在线量化成 q8 系列做整数点积，量化省掉的字节直接变成速度。

下一步：[GGUF 格式与模型转换]({{base}}/project/llm-inference/gguf/) 看这些张量和它们的元数据是怎么装进一个文件的。
