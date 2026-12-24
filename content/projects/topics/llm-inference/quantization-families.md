---
title: 量化家族：Q4_0、K 量化、IQ 量化与 imatrix
summary: 所有量化都是块量化：一块权重共享缩放，省下的是块头的开销。Q4_0 用 32 权重块，K 量化用 256 权重超块加 6-bit 子块缩放，IQ 系列用非线性码本换更低比特，imatrix 按列重要性给误差加权。
points:
  - 块量化：一次量化一小块，共享缩放
  - Q4_0、Q4_K、Q6_K 的差别
  - IQ 系列：用码本换更低比特
  - 重要性矩阵 imatrix 怎样改善低比特质量
  - 质量与速度的取舍表
src: "[ggml-common.h 块结构](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h) · [ggml-quants.c](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c) · [llama-quant.cpp](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-quant.cpp) · [imatrix 工具说明](https://github.com/ggml-org/llama.cpp/blob/master/tools/imatrix/README.md)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14.6
see_also: [llm-inference/cpu-path, llm-inference/gguf, llm-inference/quantization, llm-inference/roofline, inference-deployment/edge-llamacpp, inference-deployment/edge-mobile, inference-deployment/model-prep, llm-inference/quant-algos]
tags: [量化, Q4_K, Q6_K, IQ, imatrix, bpw]
---

## 8 GiB 内存的笔记本，怎么装下 8B 模型

8B 参数、fp16 权重，光权重就要 8e9 × 2 B ≈ 14.9 GiB，8 GiB 内存的笔记本连加载都做不到。把每权重压到 4.5 bit 左右，体积降到约 4.2 GiB，剩下的内存才够放 KV cache 与上下文。这就是 llama.cpp 量化家族要解决的事：**在 4～6 bit/权重区间尽量保住质量，同时让解码时读得更少**（见 [Roofline]({{base}}/project/llm-inference/roofline/)：解码是带宽受限的）。

llama.cpp 的量化类型都定义在 `ggml/src/ggml-common.h` 的结构体里，内核在 `ggml/src/ggml-quants.c`，类型表在 `ggml/src/ggml.c` 的 `type_traits`。这一页把块结构、bit 账和 imatrix 逐项拆开，所有 bpw 都能用结构体字段复算。

## 块量化：一块权重共享一个缩放

如果把每个权重单独量化成 4 bit 并各带一个 fp16 scale，光 scale 就 16 bit，比权重本身还大。所以量化**按块进行**：每块 32 或 256 个权重共享缩放（有的还有最小值），块内元素只存 4 bit / 2 bit / 6 bit 的整数 `q`。

最简形式是 0 系列的 Q4_0：

$$x \approx d \cdot (q - 8), \qquad q \in \{0,\dots,15\}, \qquad d = \frac{\max_i x_i}{-8}$$

参考实现 `quantize_row_q4_0_ref`（`ggml/src/ggml-quants.c:110-145`）做的就是：找块内绝对值最大的元素，令 `d = max / -8`，把每个元素除以 `d` 后四舍五入到 0..15（代码里是 `MIN(15, (int8_t)(x*id + 8.5f))`），两个 4-bit 值拼成一个字节。反量化在 `dequantize_row_q4_0`（462-479 行）：`(qs & 0xF) - 8` 再乘 `d`。

Q4_0 的块是 32 个权重：2 B 的 fp16 scale + 16 B 的 nibble，共 18 B，bpw = 18 × 8 ÷ 32 = **4.5**。块头的 2 B 摊到 32 个权重上是 0.5 bit，比 4 bit 多了 12.5%。

{{fig:quantization-families-block|三种块的字节构成：Q4_0 是 32 权重块，Q4_K 把 256 权重切成 8 个子块、各有 6-bit scale 与 min，Q6_K 用 ql+qh 拆 6 bit。}}

## 从 Q4_0 到 K 量化：把缩放做细

Q4_0 的问题在于**一个块里只有一个对称缩放**。权重里只要有离群值，`d` 就被它拉大，其余权重的量化误差一起变大；而离群值在 LLM 权重里并不少见。Q4_1 补了一个最小值 `m`，把对称量化改成仿射：

$$x \approx d \cdot q + m$$

代价是块头从 2 B 变成 4 B（`d` 与 `m` 两个 fp16），Q4_1 每 32 个权重 20 B = 5.0 bit/权重。

K 量化的思路是把「块」拆成两层：**超块 256 个权重，内部 8 个子块各 32 个元素，每个子块有自己的 6-bit scale 与 6-bit min**，再由超块的两个 fp16（`d`、`dmin`）统一缩放这些 6-bit 值。以 `block_q4_K` 为例（`ggml-common.h:355-370`）：

- `d` 2 B、`dmin` 2 B：超块级 fp16 缩放；
- `scales[12]`：8 个 scale + 8 个 min，每个 6 bit，共 16 × 6 = 96 bit = 12 B；
- `qs[128]`：256 个 4-bit 值；
- 合计 2 + 2 + 12 + 128 = **144 B / 256 权重 = 4.5 bit/权重**。

和 Q4_0 同样是 4.5 bpw，但 **Q4_K 的每个 32 元素子块都有自己的 6-bit scale 与 min（仿射），超块的 fp16 `d` / `dmin` 只是给这些 6-bit 值再套一层统一缩放**：离群值只影响 32 个权重，而且每个子块都能独立平移。块头总开销仍是 0.5 bit/权重（16 B ÷ 256，与 Q4_0 的 2 B ÷ 32 相同），却把「每 32 权重 1 个 fp16 scale」换成了「8 组 6-bit scale+min 加超块 fp16 缩放」，有效精度明显更高。

其他 K 类型的字节账（同一个 256 超块）：

| 类型 | 结构（字段字节） | 每块字节 | bpw |
| --- | --- | --- | --- |
| Q2_K | d+dmin 4 + scales 16 + qs 64 | 84 | 2.625 |
| Q3_K | hmask 32 + qs 64 + scales 12 + d 2 | 110 | 3.4375 |
| Q4_K | d+dmin 4 + scales 12 + qs 128 | 144 | 4.5 |
| Q5_K | d+dmin 4 + scales 12 + qs 128 + qh 32 | 176 | 5.5 |
| Q6_K | ql 128 + qh 64 + scales 16 + d 2 | 210 | 6.5625 |

Q6_K 的细节值得单独看：它没有把 6 bit 紧排，而是**低 4 bit 存 `ql`（128 B），高 2 bit 存 `qh`（64 B），再加 16 个 int8 子块缩放（每 16 个权重一个）与一个 fp16 `d`**。反量化时 `q = (4bit | (2bit << 4)) - 32`，乘 `d × sc`（`dequantize_row_q6_K`，ggml-quants.c:1949-1977）。这种排布是为了让 SIMD 用按字节/按字读取的方式一次取 32 个值。

### Q4_K_M 不是「每张量都用 Q4_K」

下载模型时常见的 `Q4_K_M`、`Q5_K_M`、`Q3_K_S` 是**混合档位**：同一文件里不同张量用不同类型。`src/llama-quant.cpp` 决定每个张量的落点，例如：

- `Q4_K_M` 下注意力输出权重 `wv` 等关键张量按 `use_more_bits` 升级到 `Q6_K`（720-729 行）；
- 前几层的 `ffn_down` 等敏感位置同样会升到 `Q5_K` 或 `Q6_K`（669-730 行）；
- `--pure` 关闭混合，所有可量化张量统一类型（`tools/quantize/README.md`）。

所以 `Q4_K_M` 文件的实际平均 bpw 通常**高于** 4.5，具体取决于模型结构与层数。这张表只说「某个张量」时的 bpw，不是文件平均值。

## IQ 系列：用查表代替线性缩放

量化到 1～3 bit 时，线性网格 `q = 0..2^n-1` 太粗。IQ（I-quant）系列改用**非线性码本**：码本里放的是被证明对高斯/近似高斯权重更优的一组重建值或向量（网格），量化就是挑最接近的码字。

- `IQ4_NL` 用 16 个非线性重建值 `kvalues_iq4nl`（`ggml-common.h:1156`），反量化就是查表 `d × kvalues_iq4nl[q]`（`ggml-quants.c:2850`），每 32 权重 18 B = 4.5 bpw，与 Q4_0 同体积但网格更优。
- `IQ2_XXS` 用 256 项网格 `iq2xxs_grid`（每项是一个 8 元素打包的 uint64，`ggml-common.h:596`），2 bit/权重 + 符号位，8 个权重共享一个 scale：2 + 32×2 = 66 B / 256 权重 = **2.0625 bpw**。
- `IQ2_XS` 网格扩到 512 项（`ggml-common.h:663`）并加 8 个 4-bit scale：74 B = **2.3125 bpw**；`IQ2_S` 82 B = 2.5625 bpw。
- 更低：`IQ1_S` 50 B（1.5625 bpw）、`IQ1_M` 56 B（1.75 bpw）用 2048 项 1-bit 网格；`IQ3_XXS` 98 B（3.0625 bpw）。
- 另有 `IQ4_XS`：256 权重 136 B = 4.25 bpw，用 6-bit 子块缩放（`scales_h` + `scales_l`），比 Q4_K 更省。

{{fig:quantization-families-bpw|各量化类型的 bpw：从 1.5625 的 IQ1_S 到 16 的 F16，蓝/绿/紫分别对应 0 系列、K 系列、IQ/TQ 系列。}}

码本带来的代价有两个：一是量化时要在码本里搜索（比线性取整慢），二是反量化要读表、难以像 K 量化那样直接用乘法指令重排。**推理速度上 IQ 通常比同 bit 的 K 量化慢（量级判断，随硬件与内核实现不同，建议用 `llama-bench` 实测）**，所以 4-bit 档位里 Q4_K_M 更常用，IQ4_XS 用于追求更小体积，2-bit 档位才更多考虑 IQ2/IQ1。

## imatrix：按列重要性加权

低比特量化里最疼的不是「平均误差大」，而是「重要权重误差大」。Transformer 的每一层权重矩阵，不同输入列对输出 logits 的影响差别很大；imatrix 就是把这个差别量出来。

`llama-imatrix` 用校准文本（如 `wiki.train.raw`）跑一遍前向，统计每层激活的平方和，得到每个输入列一个重要性权重 `qw[l]`（`tools/imatrix/README.md`）。量化时把它乘进误差目标：在 `quantize_row_q4_K_impl`（`ggml-quants.c:1563-1590`）里，权重是

$$w_l = q_{w,l} \cdot \sqrt{\sigma^2 + x_l^2}$$

其中 \(\sigma^2\) 是当前子块的均方值、\(x_l\) 是权重本身。也就是说：**激活大的列要更准确，量化器在搜 scale / min 与取整时优先照顾它们**；离群值带来的误差被权重压低，而重要列被保住。

{{fig:quantization-families-imatrix|imatrix 的链路：校准文本 → 逐层前向统计激活 → 每列重要性向量 → 加权量化；量化函数里的 weights[l] 就是从这里来的。}}

两个实现事实：

1. **有些类型没有 imatrix 就不能量化**。ggml 层 `ggml_quantize_requires_imatrix()` 对 IQ2_XXS、IQ2_XS、IQ1_S 直接断言（`ggml/src/ggml.c:8351-8371`）；llama-quant 层 `tensor_requires_imatrix()` 对 IQ3_XXS、IQ2_XXS、IQ2_XS、IQ2_S、IQ1_M、IQ1_S（除 token_embd / output 张量）要求 imatrix（`src/llama-quant.cpp:3317-3336`）。这些 IQ 类型在 `type_traits` 里 `from_float_ref = NULL`，普通参考量化器都没有。
2. **imatrix 存成 GGUF 文件**（`--output-format gguf`，默认），用 `llama-quantize --imatrix imatrix.gguf` 传入；工具还提供 `--dkl-probe` 逐个张量测「单独量化到 q2_K/q4_0 的输出 KL 散度」，用来找出最敏感的张量。

效果衡量用困惑度（perplexity）或与高精度输出的 KL 散度（`tools/quantize/README.md`）。校准集应贴近你的目标语料；imatrix 能明显改善低比特质量，但**不能把 2-bit 变成 6-bit**。

## 质量与速度的取舍

| 类型 | bpw | 需要 imatrix | 相对速度（经验） | 适用场景 |
| --- | --- | --- | --- | --- |
| Q4_0 | 4.5 | 否 | 快，内核成熟 | 老模型、兼容优先 |
| Q4_K_M | ≈4.5+ | 否（有更好） | 快，主流默认 | 通用首选 |
| Q6_K | 6.5625 | 否 | 稍慢、体积大 | 接近无损 |
| IQ4_XS | 4.25 | 否 | 中，查表 | 体积优先的 4-bit |
| IQ2_XXS | 2.0625 | **是** | 慢 | 内存极紧 |
| IQ1_S/M | 1.5625/1.75 | **是** | 慢、质量损失大 | 极限压缩 |
| TQ1_0/TQ2_0 | 1.6875/2.0625 | 否 | 中 | 三进制特化 |

「相对速度」是常见的量级判断，不是精确承诺：实际取决于 CPU 指令集、是否重排（repack）、GPU 后端是否实现了对应内核。**决定速度的首先是字节数（bpw 与量化 KV），其次才是反量化指令的开销。**

## 自己复算一遍

```python
# 每块字节数直接来自 ggml/src/ggml-common.h 的结构体与 static_assert
BLOCKS = {
    "q4_0":   (32,  2 + 16),
    "q4_1":   (32,  4 + 16),
    "q8_0":   (32,  2 + 32),
    "q2_K":   (256, 4 + 16 + 64),
    "q3_K":   (256, 2 + 64 + 32 + 12),
    "q4_K":   (256, 4 + 12 + 128),
    "q5_K":   (256, 4 + 12 + 128 + 32),
    "q6_K":   (256, 2 + 16 + 192),
    "iq2_xxs": (256, 2 + 64),
    "iq2_xs":  (256, 2 + 64 + 8),
    "iq2_s":   (256, 2 + 64 + 16),
    "iq3_xxs": (256, 2 + 96),
    "iq1_s":   (256, 2 + 32 + 16),
    "iq1_m":   (256, 32 + 16 + 8),
    "iq4_xs":  (256, 2 + 2 + 4 + 128),
    "tq1_0":   (256, 2 + 4 + 48),
    "tq2_0":   (256, 2 + 64),
}
for name, (qk, size) in BLOCKS.items():
    print(f"{name:8s} QK={qk:3d}  block={size:3d} B  bpw={size * 8 / qk:7.4f}")

print("q4_K 6-bit 打包：16 × 6 bit =", 16 * 6, "bit =", 16 * 6 // 8, "B（即 uint8_t scales[12]）")

P = 7e9  # 7B 参数，只算权重
for name in ("q4_0", "q4_K", "iq4_xs", "q6_K"):
    qk, size = BLOCKS[name]
    gib = P * (size * 8 / qk) / 8 / 2**30
    print(f"7B @ {name:6s}: {gib:5.2f} GiB")
```

```output
q4_0     QK= 32  block= 18 B  bpw= 4.5000
q4_1     QK= 32  block= 20 B  bpw= 5.0000
q8_0     QK= 32  block= 34 B  bpw= 8.5000
q2_K     QK=256  block= 84 B  bpw= 2.6250
q3_K     QK=256  block=110 B  bpw= 3.4375
q4_K     QK=256  block=144 B  bpw= 4.5000
q5_K     QK=256  block=176 B  bpw= 5.5000
q6_K     QK=256  block=210 B  bpw= 6.5625
iq2_xxs  QK=256  block= 66 B  bpw= 2.0625
iq2_xs   QK=256  block= 74 B  bpw= 2.3125
iq2_s    QK=256  block= 82 B  bpw= 2.5625
iq3_xxs  QK=256  block= 98 B  bpw= 3.0625
iq1_s    QK=256  block= 50 B  bpw= 1.5625
iq1_m    QK=256  block= 56 B  bpw= 1.7500
iq4_xs   QK=256  block=136 B  bpw= 4.2500
tq1_0    QK=256  block= 54 B  bpw= 1.6875
tq2_0    QK=256  block= 66 B  bpw= 2.0625
q4_K 6-bit 打包：16 × 6 bit = 96 bit = 12 B（即 uint8_t scales[12]）
7B @ q4_0  :  3.67 GiB
7B @ q4_K  :  3.67 GiB
7B @ iq4_xs:  3.46 GiB
7B @ q6_K  :  5.35 GiB
```

## 常见误区

1. **把单张量 bpw 当文件平均 bpw。** `Q4_K_M` 里有张量升级到 Q6_K，实际平均高于 4.5。
2. **以为 Q4_K 和 Q4_0 只是换了个名字。** 两者都是 4.5 bpw，但 Q4_K 多了 6-bit 子块 scale/min 与超块 fp16 缩放，精度明显更好，代价是块头结构与解码略复杂。
3. **不跑 imatrix 就量化 IQ2/IQ1。** 会在量化阶段直接失败或被迫回退到别的类型。
4. **以为量化只省磁盘不省时间。** 解码阶段每步都要读全部权重，bpw 降低直接减少读取字节，是带宽受限场景的主要加速来源。
5. **以为 KV cache 量化和权重量化是一回事。** KV 量化是运行时对 K/V 的块量化（见 CPU 路径页），对质量更敏感，常常只量化 K 或只用 q8_0。

下一步：[CPU 推理路径]({{base}}/project/llm-inference/cpu-path/) 看这些量化块怎么被 SIMD 线程读进寄存器，以及 mmap 与 KV cache 量化如何影响端侧表现。
