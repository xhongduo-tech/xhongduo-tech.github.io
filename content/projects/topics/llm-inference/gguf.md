---
title: GGUF 格式与模型转换
summary: GGUF v3 把权重、超参数、分词器数组与聊天模板装进一个对齐的文件：头部 24 字节，随后是键值元数据、张量信息、按 32 字节对齐的张量数据，可直接 mmap。
points:
  - GGUF 的结构：键值元数据与张量区
  - 从 safetensors 转 GGUF 的流程
  - 为什么要把分词器一起放进文件
src: "[GGUF 头文件 gguf.h](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/gguf.h) · [gguf.cpp](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/gguf.cpp) · [convert_hf_to_gguf.py](https://github.com/ggml-org/llama.cpp/blob/master/convert_hf_to_gguf.py) · [quantize 工具说明](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14.6
see_also: [llm-inference/ggml, llm-inference/quantization-families, llm-inference/cpu-path, llm-inference/quantization]
tags: [GGUF, 文件格式, 模型转换, 分词器, mmap]
---

## 一个文件发过去就能跑

同事拿到模型最想要的不是一堆目录说明，而是一个文件：拷过去，`llama-server -m model.gguf` 就能起。要让它成立，文件里必须同时有：权重张量、结构超参（层数、头数、头维、上下文长度）、分词器（词表、合并规则、特殊 token）和聊天模板（Jinja 字符串）——少任何一样都得让用户另配，配错就输出乱码或格式错误。

GGUF（GGML Universal File）就是按这个目标设计的容器。它是当前 llama.cpp 唯一支持的模型格式：`GGUF_MAGIC` 为 `"GGUF"`，`GGUF_VERSION = 3`，默认对齐 32 字节（`ggml/include/gguf.h:42-47`）；读取时 GGUF v1 已直接拒绝，版本高于 3 也会报错（`ggml/src/gguf.cpp:475-507`）。

## 文件布局

{{fig:gguf-layout|GGUF v3 的顺序布局：24 字节文件头 → 键值元数据 → 张量信息 → 对齐填充 → 张量数据区。}}

按读取顺序（`ggml/src/gguf.cpp:442` 起），文件是：

1. **文件头 24 字节**：magic `GGUF` 4 B、`version` 4 B、`n_tensors` 8 B、`n_kv` 8 B（`struct.pack("<IQQ", ...)` 的 20 字节加上 magic）。
2. **键值元数据区**（`n_kv` 条）：每条是 `key`（长度前缀字符串）、`type`（u32）、`value`。类型枚举有 13 种（`gguf.h:54-71`）：`UINT8`、`INT8`、`UINT16`、`INT16`、`UINT32`、`INT32`、`FLOAT32`、`BOOL`、`STRING`、`ARRAY`、`UINT64`、`INT64`、`FLOAT64`。数组是 `type=9` 之后再跟元素类型、长度与全部元素，词表就是靠它存的。
3. **张量信息区**（`n_tensors` 条）：每条存张量名、维度数 `n_dims`、各维大小 `ne[]`、ggml 类型、以及**相对数据区起点的偏移 `offset`**（u64）。`gguf_tensor_info` 的定义只有 `ggml_tensor t` 加 `uint64_t offset`（gguf.cpp:214-217）。
4. **对齐填充**：数据区起点与每个张量的 offset 都要对齐到 `general.alignment`，默认 `GGUF_DEFAULT_ALIGNMENT = 32`（gguf.h:45-47）。
5. **张量数据区**：各张量按 offset 紧排；由于偏移对齐到 32 字节，**整个数据区可以直接 `mmap` 成只读内存**，张量指针指向映射里的位置，不需要读进一份堆内存。

元数据键在 `src/llama-arch.cpp` 有完整表：通用键如 `general.architecture`、`general.name`、`general.file_type`、`general.quantization_version`、`general.alignment`（206-222 行）；分词器键如 `tokenizer.ggml.model`、`tokenizer.ggml.tokens`、`tokenizer.ggml.token_type`、`tokenizer.ggml.scores`、`tokenizer.ggml.merges`、`tokenizer.ggml.bos_token_id` / `eos_token_id` 等（489-508 行）；以及 `tokenizer.chat_template`（515 行）。各架构自己的超参键（层数、头数、RoPE 参数）也混在这套 `<arch>.*` 键里。

## 为什么把分词器一起放进文件

{{fig:gguf-selfcontained|左边旧格式只装权重，分词器和模板靠外部文件与命令行约定；右边 GGUF 一个文件装齐四样东西。}}

旧版 ggml 格式只解决「权重怎么放」，分词器在外部 `tokenizer.model` 或参数里配，模板靠命令行。这在实验期没问题，一旦分发就出两类故障：

- **词表配错**：token id 与权重训练时不一致，模型会「胡言乱语」而不是报错；
- **模板配错**：少一个 system 角色或特殊 token，对话模型质量骤降。

GGUF 把 `tokenizer.ggml.tokens`（数组）、`token_type`、`merges`（BPE 合并规则）、`scores` 与特殊 token id 当作普通元数据写进同一个文件，再加一份 Jinja 模板字符串。加载时 `llama-vocab` 从这个 `gguf_context` 还原词表与模板，同一份权重在 CLI、`llama-server` 与第三方运行时里分词结果一致。代价是：**换模板或改特殊 token 只能改 GGUF 元数据**（或靠服务器参数覆盖），不能像 Hugging Face 目录那样随手改一个 json。

## 从 safetensors 到 GGUF：两步

{{fig:gguf-convert-flow|转换分两步：convert_hf_to_gguf.py 把 Hugging Face 目录装进 GGUF 容器（数值不变），llama-quantize 再决定量化档位与 imatrix。}}

**第一步，转容器**：`convert_hf_to_gguf.py` 读 Hugging Face 目录里的 safetensors 与配置文件，按 `gguf-py/gguf/tensor_mapping.py` 把 HF 张量名映射成 ggml 名称，用 `gguf-py` 的写入器生成 GGUF。关键参数（`convert_hf_to_gguf.py:52-93`）：

| 参数 | 作用 |
| --- | --- |
| `--outtype` | f32 / f16 / bf16 / q8_0 / tq1_0 / tq2_0 / auto；auto 保留支持的 FP8 权重，否则选最高保真度的 16 位类型 |
| `--outfile` | 输出路径；默认按输入模型名生成，`{ftype}` 会被替换成 outtype |
| `--vocab-only` | 只导出词表 |
| `--split-max-size` / `--split-max-tensors` | 拆成多片 GGUF |
| `--bigendian` | 生成大端机器可用的文件 |
| `--target-model-dir` | EAGLE-3 / DFlash / DSpark 草稿模型套用目标模型的分词器与层索引 |
| `--mtp` / `--dspark` | 导出模型自带的 MTP 头或 DSpark 草稿 |

**第二步，量化**：`llama-quantize` 读高精度 GGUF（f32/f16/bf16）写出目标档位，例如 `Q4_K_M`、`Q6_K`、`IQ4_XS`。它支持 `--imatrix` 引入重要性矩阵、`--pure` 全部张量用同一类型、`--allow-requantize` 对已量化张量再量化、`--leave-output-tensor` 保留输出层精度等（`tools/quantize/README.md`）。**转换不改数值，只换容器；量化才丢精度**——所以母本 GGUF 应当保留，想换档位只需重跑第二步。

## 自己算一遍：头部、元数据与对齐偏移

下面的代码按格式规范写出 24 字节文件头，并按 `general.alignment = 32` 计算三个 q4_K 张量的对齐偏移（只做算术推演，不读写真实文件）：

```python
import struct

ALIGN = 32


def align_up(x, a=ALIGN):
    return (x + a - 1) // a * a


header = b"GGUF" + struct.pack("<IQQ", 3, 42, 3)
print(f"文件头 = {len(header)} B：magic 4 + version 4 + n_tensors 8 + n_kv 8")

# 每个张量按 block_q4_K（256 元素 / 144 B）计算字节数
def q4k_bytes(n0, n1):
    assert n0 % 256 == 0
    return (n0 // 256) * 144 * n1


items = [("token_embd.weight", 4096, 128256),
         ("blk.0.attn_q.weight", 4096, 4096),
         ("blk.0.attn_k.weight", 4096, 1024)]

off = 0
for name, n0, n1 in items:
    off = align_up(off)
    size = q4k_bytes(n0, n1)
    print(f"{name:22s} offset={off:>12d}  size={size:>12d} B ({size / 2**20:7.2f} MiB)  offset%32={off % 32}")
    off += size
print(f"数据区总大小 = {off} B ≈ {off / 2**30:.2f} GiB；最后一块不需要补齐")
print(f"若元数据+张量信息区结束在 140 B：32 B 对齐后数据区从 {align_up(140)} 开始，64 B 对齐则是 {align_up(140, 64)}")
```

```output
文件头 = 24 B：magic 4 + version 4 + n_tensors 8 + n_kv 8
token_embd.weight      offset=           0  size=   295501824 B ( 281.81 MiB)  offset%32=0
blk.0.attn_q.weight    offset=   295501824  size=     9437184 B (   9.00 MiB)  offset%32=0
blk.0.attn_k.weight    offset=   304939008  size=     2359296 B (   2.25 MiB)  offset%32=0
数据区总大小 = 307298304 B ≈ 0.29 GiB；最后一块不需要补齐
若元数据+张量信息区结束在 140 B：32 B 对齐后数据区从 160 开始，64 B 对齐则是 192
```

## 对齐为什么重要：与 mmap 的关系

对齐 32 字节有两个作用：一是让每个张量的起点满足 SIMD / GPU 对内存对齐的期望；二是让张量数据区成为一段干净的、可从文件偏移直接映射的区域。llama.cpp 加载时把整个文件（或数据区）`mmap` 进来，张量指针直接指向映射地址，权重不必先拷进堆——这也是为什么「文件有多大，启动就要占多少内存」在 mmap 下并不成立：只有真正被读到的页才会缺页进入内存（见 [CPU 推理路径]({{base}}/project/llm-inference/cpu-path/)）。

另外，多片 GGUF（`gguf-split` 生成）也共享同一套元数据与张量信息格式；跨端大端小端由 `--bigendian` 与读取时的字节序检查处理（`gguf.cpp` 里对 version 做的端序判定）。

## 从文件到内存：加载时做了什么

加载路径把上面几段读成一个 `gguf_context`（`gguf_init_from_file`，`ggml/include/gguf.h:85`）。参数 `gguf_init_params` 有两个字段：`no_alloc` 只解析元数据、不建张量数据区；`ctx` 非空时顺便创建一个 `ggml_context` 来承载张量元数据（gguf.h:73-80）。llama.cpp 的加载流程在 `src/llama-model-loader.cpp` 与 `src/llama-model.cpp`：

- 先读元数据键，按 `general.architecture` 找到架构对应的超参（层数、头数、RoPE 参数等）与张量清单；
- 再按张量信息里的 `offset` 与 `type` 规划缓冲（设备显存或主机内存，配合 mmap 时直接指向文件映射）；
- 加载时检查张量名称、形状、类型是否齐全，`llama_model_params.check_tensors`（默认 false，`llama-model.cpp:3310`）可开启逐值校验，用于排查损坏或错误来源的文件；
- 多片 GGUF 由加载器按 `split.count` 等元数据把各片拼起来，对上层代码透明。

这也是 GGUF 与运行时的分工：**文件格式只负责「自描述 + 对齐 + 可映射」，怎么放到内存、哪些放 GPU 是 llama.cpp 加载器与后端调度器的事**（见 [ggml 与计算图]({{base}}/project/llm-inference/ggml/) 与 [GPU 后端]({{base}}/project/llm-inference/gpu-backends/)）。

## 常见误区

1. **把 GGUF 当压缩包。** 它不做压缩；体积变小靠的是张量量化，量化发生在 `llama-quantize` 阶段。
2. **以为转换时选 q8_0 再量化就没问题。** 可以先转 bf16/f16 母本，再针对同一母本产出 Q4_K_M、Q6_K、IQ4_XS 等；对已量化文件再量化会叠加误差，需要 `--allow-requantize`。
3. **以为 `tokenizer.chat_template` 可随时改。** 它写在 GGUF 元数据里；换模板要么重新转换/改元数据，要么用服务器参数覆盖。
4. **以为不是 2 的幂的维度也行。** 量化块的维度必须能被块大小整除（`ggml_quantize_chunk` 断言 `start % blck_size == 0`），转换与量化失败的常见原因就是某张量行宽不被 32/256 整除。

下一步：[量化家族]({{base}}/project/llm-inference/quantization-families/) 把这 144 字节、210 字节的块逐一拆开，看 Q4_K、Q6_K 与 IQ 码本各自怎么省 bit、怎么保精度。
