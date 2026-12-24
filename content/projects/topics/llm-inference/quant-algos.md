---
title: 量化算法：GPTQ、AWQ、SmoothQuant、FP8、W4A8
summary: 量化误差 ≈ 步长 × 敏感度。GPTQ 用二阶信息把每列误差摊给后面的列；AWQ 按激活幅度保护约 1% 的显著通道；SmoothQuant 用等价变换把激活的通道离群搬给权重，换来 W8A8；FP8 与 W4A8 能不能跑，先看硬件有没有对应的张量核。
points:
  - 逐层误差补偿：GPTQ
  - 保护重要通道：AWQ
  - 把难度从激活移到权重：SmoothQuant
  - FP8 与 W4A8 的硬件前提
  - 选型与精度验证
src: "[GPTQ 论文](https://arxiv.org/abs/2210.17323) · [AWQ 论文](https://arxiv.org/abs/2306.00978) · [SmoothQuant 论文](https://arxiv.org/abs/2211.10438) · [vLLM 量化支持矩阵](https://github.com/vllm-project/vllm/blob/main/docs/features/quantization/README.md) · [FP8 文档](https://github.com/vllm-project/vllm/blob/main/docs/features/quantization/llm_compressor/fp8.md) · [INT8 W4A8 文档](https://github.com/vllm-project/vllm/blob/main/docs/features/quantization/llm_compressor/int8_w4a8.md)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [ai-servers/accelerator-card, llm-inference/kv-advanced, llm-inference/quantization, llm-inference/quantization-families, llm-inference/roofline, llm-inference/vllm-perf, llm-inference/ascend-quant]
tags: [量化, GPTQ, AWQ, SmoothQuant, FP8, W4A8, Marlin]
---

## 一个具体问题：为什么同一份 W4 权重，换个算法就像换了个模型

把 70B 模型压到 4 bit，权重从 130 GiB 变成约 34 GiB——但把权重简单地四舍五入（RTN）到最接近的 4-bit 网格上，困惑度往往掉一大截；换成 GPTQ 或 AWQ 生成的 4-bit 权重，在同一评测上几乎不掉。差异不在「bit 数」，在**误差如何分配**：每一列的量化误差对输出的伤害并不相等，伤害 ≈ 误差大小 × 该输入通道的激活幅度 × 下游敏感度。这一页讲四种主流方法（GPTQ、AWQ、SmoothQuant，再加 FP8/W4A8 两种格式）各自如何处理这个乘积，以及硬件门槛怎么决定选型。vLLM 里的加载路径与精度评测流程已在 [量化]({{base}}/project/llm-inference/quantization/) 页，这里只讲算法本身。

{{fig:quant-algos-error-shape|量化误差 = 步长 × 敏感度：一个离群通道既决定了 per-tensor 步长，又是激活幅度最大的那一列；分组、通道保护和等价变换都是在拆这个乘积。}}

## 基础：步长、分组与离群

对称 int 量化把每个数映射到 $2^{b-1}-1$ 个正刻度上，每组共享一个 scale：

$$
\text{step}=\frac{\max|w|}{2^{b-1}-1},\qquad
\text{最大相对误差}=\frac{1}{2^{b-1}-1}.
$$

4-bit 是 1/7 ≈ 14.3%，8-bit 是 1/127 ≈ 0.79%，FP8 e4m3（3 位尾数）的相对步长是 $2^{-3}=12.5\%$（最大舍入误差 6.25%）。缩小步长的办法有两个：**分组**（group-128 每 128 个权重一个 scale，尺度开销 16 bit/128 ≈ 0.125 bit/权重），以及**给重要的通道更小的有效步长**（AWQ）或**把离群从激活挪走**（SmoothQuant）。

## GPTQ：一列一列量化，用二阶信息补偿

GPTQ（arXiv 2210.17323）出发于「逐层最小化输出误差」。对一层线性 $Y=WX$，把校准输入 $X$ 收进来，目标变成 $\min_{\hat W}\|WX-\hat WX\|^2$。它的二阶容忍度由 Hessian $H=2XX^\top$ 给出；按列量化时，把当前列的整数量化误差 $\delta_q=(w_q-\mathrm{quant}(w_q))/[H^{-1}]_{qq}$ 按 $H^{-1}$ 的对应行摊给还没量化的列：

$$
W_{:,q+1:}\leftarrow W_{:,q+1:}-\delta_q\,H^{-1}_{q,q+1:}.
$$

直觉是：还没量化的列是「自由变量」，可以用它们的小幅调整把当前列的错误抵消掉——越往后的列误差被吸收得越多。实现上分块（如 128 列一块）+ 用 Cholesky 分解 $H^{-1}$，避免每列重求逆；act-order（`desc_act=True`）按激活方差从大到小排序列再量化，让最敏感的列先被准确量化。

{{fig:quant-algos-gptq-loop|GPTQ 的主循环：灰列已量化，黄列是当前列 q，蓝列待更新；每量化一列就把误差按 H⁻¹ 摊给后面所有列。}}

写一个 32×64 的玩具版本，在带离群、通道相关的输入上对比 RTN 与 GPTQ：

```python
import numpy as np

rng = np.random.default_rng(0)
out_f, in_f, n_cal = 32, 64, 256
W = rng.normal(size=(out_f, in_f))
W[:, :4] *= 8.0                                           # 少数权重列特别大
Z = rng.normal(size=(n_cal, in_f))
mix = np.linalg.qr(rng.normal(size=(in_f, in_f)))[0]      # 让输入通道相关（H 非对角）
X = Z @ mix
X[:, :4] *= 12.0                                          # 且对应输入通道有离群
Y = W @ X.T
bits, gs = 4, 32
qmax = 2 ** (bits - 1) - 1

def quantize(w, scale):
    return np.clip(np.round(w / scale), -qmax, qmax) * scale

def rt_n(W, gs=32):
    Q = np.empty_like(W)
    for g0 in range(0, W.shape[1], gs):
        blk = W[:, g0:g0 + gs]
        Q[:, g0:g0 + gs] = quantize(blk, np.abs(blk).max() / qmax)
    return Q

H = 2 * X.T @ X
H += 0.01 * H.diagonal().mean() * np.eye(W.shape[1])
Hinv = np.linalg.inv(H)
HinvU = np.linalg.cholesky(Hinv).T                        # 上三角，等价于 GPTQ 官方实现

def gptq_blocked(W, X):
    W = W.copy(); Q = np.zeros_like(W)
    cols = W.shape[1]
    for i1 in range(0, cols, gs):
        i2 = min(i1 + gs, cols)
        W1 = W[:, i1:i2].copy(); Q1 = np.zeros_like(W1); Err1 = np.zeros_like(W1)
        H1 = HinvU[i1:i2, i1:i2]
        scale = np.abs(W1).max() / qmax
        for i in range(i2 - i1):
            w = W1[:, i]
            q = quantize(w, scale)
            Q1[:, i] = q
            Err1[:, i] = (w - q) / H1[i, i]
            W1[:, i:] -= np.outer(Err1[:, i], H1[i, i:])
        Q[:, i1:i2] = Q1
        if i2 < cols:
            W[:, i2:] -= Err1 @ HinvU[i1:i2, i2:]
    return Q

def rel(Q):
    return np.linalg.norm(Y - Q @ X.T) / np.linalg.norm(Y)

print("RTN 4-bit（group-32）输出相对误差:", f"{rel(rt_n(W)):.4f}")
print("GPTQ 4-bit（group-32）输出相对误差:", f"{rel(gptq_blocked(W, X)):.4f}")
```

```output
RTN 4-bit（group-32）输出相对误差: 0.1445
GPTQ 4-bit（group-32）输出相对误差: 0.1278
```

玩具里 GPTQ 把相对误差从约 0.145 降到约 0.128（约 11%）；真实大模型上论文报告的是「175B 参数约 4 GPU 小时量化到 3 或 4 bit，相对未压缩基线可忽略的精度损失；极端 2-bit 下也能给出合理精度」（2210.17323 摘要，OPT/BLOOM 等模型）。

代价与边界：需要校准集收集每层输入与 $H$；层与层之间有依赖（前一层的输出分布决定后一层的输入），必须逐层前向；act-order 让列顺序依赖校准数据，推理内核要按同序重排。**什么时候别用**：没有校准数据或不能跑前向时；对量化后权重做逐位复现（列顺序重排改变累加顺序）；以及在 Calibration 域与线上分布差很多且没有留出评测时。

vLLM 侧：`vllm/model_executor/layers/quantization/auto_gptq.py:104` 的 `AutoGPTQConfig` 目前只接受 `(4, sym)`（`uint4b8`）与 `(8, sym)`（`uint8b128`），权重按 `pack_factor = 32 // weight_bits` 打包进 int32；加载期校验后选 Marlin 内核（`vllm/model_executor/kernels/linear/mixed_precision/marlin.py`，`MarlinLinearKernel` 最低算力 7.5，仅 CUDA）。

## AWQ：保护约 1% 的显著通道

AWQ（arXiv 2306.00978）从两个观察出发：① 不是所有通道同等重要，**保护仅约 1% 的显著权重就能大幅降低量化误差**；② 判断哪些权重通道显著，要看**激活幅度**而不是权重幅度。直接做混合精度（显著通道留 fp16）硬件不友好，所以 AWQ 用等价变换：对显著通道的权重乘 $s>1$、对应激活除 $s$，数学上输出不变，但显著通道的有效量化步长变小：

$$
Y=(X\,\mathrm{diag}(s)^{-1})(\mathrm{diag}(s)\,W).
$$

$s$ 由离线激活统计（每输入通道的平均幅度）确定，网格搜一个指数 $\alpha$ 来最小化层输出误差；不做反向传播、不做重建，因此论文强调它不容易过拟合校准集，能泛化到指令模型、领域数据与多模态模型。

{{fig:quant-algos-awq-smoothquant|两种等价的尺度变换：左边 AWQ 给显著输入通道的权重乘 s、激活除 s（weight-only 保护通道）；右边 SmoothQuant 用 s_j = max|X_j|^α / max|W_j|^(1−α) 把激活离群搬给权重（W8A8）。}}

论文口径：在多种语言建模与领域基准（代码、数学）上优于已有工作；配合 TinyChat，在桌面与移动 GPU 上相对 Hugging Face FP16 有 **>3×** 加速，并让 70B Llama-2 能放到移动 GPU 上（2306.00978 摘要）。注意这是若干因素（4-bit 权重、内核融合、平台相关打包、移动端实现）合起来的端到端口径，不是单算法的加速比。

代价：AWQ 是 **weight-only**（4-bit 权重、激活仍是 16-bit），省显存与读权重的带宽，矩阵乘仍要反量化到 16-bit，所以它**不吃到低精度算力**；需要校准统计激活幅度（或直接用别人产好的 checkpoint）。**什么时候别用**：预填充算力受限时（该考虑 W8A8）；激活离群极端（>100×）时先把离群处理掉。

vLLM 侧：`auto_awq.py:191` 的 `AutoAWQConfig` 注释写明支持 Triton、Marlin、XPU 三个后端，`TYPE_MAP` 只含 `{4: uint4}`（8-bit AWQ 要走 Marlin 后端），仅接受 4-bit，加载时选内核。

## SmoothQuant：把难度从激活移到权重

激活难量化，权重好量化。SmoothQuant（arXiv 2211.10438）用同一个平衡思想，但目标是 **W8A8 INT8**：对每个输入通道 $j$ 取一个平滑因子，把激活的通道离群除到权重上：

$$
s_j=\frac{\max|X_j|^\alpha}{\max|W_j|^{1-\alpha}},\qquad
Y=(X\,\mathrm{diag}(s)^{-1})(\mathrm{diag}(s)\,W).
$$

$\alpha$ 控制难度在激活与权重之间分配（论文常用 0.5 左右；迁移到层里可与 LayerNorm、前一层线性权重折叠，推理时没有额外算子）。它是免训练的，覆盖 OPT、BLOOM、GLM、MT-NLG、Llama-1/2、Falcon、Mistral、Mixtral 等模型的**所有矩阵乘**，论文报告最高 1.56× 加速、2× 显存下降，且 530B 模型可在单节点服务（2211.10438 摘要）。

一个模拟把「为什么有效」看清楚：给输入加两个通道离群，对比直接 per-tensor W8A8 与经过 SmoothQuant 变换后的误差。

```python
import numpy as np

rng = np.random.default_rng(1)
T, din, dout = 256, 128, 64
X = rng.normal(size=(T, din))
X[:, 0] *= 18.0                       # 两个输入通道的离群
X[:, 5] *= 9.0
W = rng.normal(size=(din, dout)) * 0.1
Y = X @ W

def qdq_sym(x, bits=8, axis=None):
    mx = np.abs(x).max(axis=axis, keepdims=True) if axis is not None else np.abs(x).max()
    scale = mx / (2 ** (bits - 1) - 1)
    return np.round(x / scale) * scale

def rel(A):
    return np.linalg.norm(A - Y) / np.linalg.norm(Y)

Y_direct = qdq_sym(X) @ qdq_sym(W)
print("直接 W8A8（per-tensor）相对输出误差:", f"{rel(Y_direct):.4f}")
alpha = 0.5
s = (np.abs(X).max(axis=0) ** alpha) / (np.abs(W).max(axis=1) ** (1 - alpha))
Xs, Ws = X / s, W * s[:, None]
Y_sq = qdq_sym(Xs) @ qdq_sym(Ws)
print("SmoothQuant 后 W8A8 相对输出误差:", f"{rel(Y_sq):.4f}")
print("平滑因子 s 最大值 / 中位数:", f"{s.max() / np.median(s):.1f}x")
```

```output
直接 W8A8（per-tensor）相对输出误差: 0.0638
SmoothQuant 后 W8A8 相对输出误差: 0.0207
平滑因子 s 最大值 / 中位数: 4.4x
```

同一份权重与激活，误差从 0.064 降到 0.021（约 3×）。**什么时候别用**：weight-only（W4A16）场景不需要它；激活离群 >100× 时先考虑 FP8/分块格式；它需要校准，且对 MoE 专家层、LayerNorm 折入要单独验证；Go 折叠出错会把误差引进另一层。

vLLM 侧：核心仓没有内置 SmoothQuant 的离线算法，落地走 llm-compressor 的 `SmoothQuantModifier(smoothing_strength=0.8)`（`docs/features/quantization/llm_compressor/int8_w8a8.md:88-92`）或 Quark 的 AutoSmoothQuant（`docs/features/quantization/quark.md`），产物是 W8A8 checkpoint，加载后由 llm-compressor INT8 路径执行。

## FP8 与 W4A8 的硬件前提

{{fig:quant-algos-fp8-grid|FP8 两种格式的位布局与范围：E4M3 精度高范围小，E5M2 范围大精度低；以及 W8A8 FP8 的硬件门槛。}}

- **FP8 两种格式**：`e4m3`（1+4+3，范围 ±448，相对步长 12.5%）与 `e5m2`（1+5+2，范围 ±57,344，相对步长 25%）。两者都要 scale：per-tensor、per-token、128×128 分块、或 MX 的 1×32 块 E8M0。
- **硬件**：vLLM 文档写得很直接：FP8 W8A8 需要 **计算能力 ≥ 8.9（Ada、Hopper、Blackwell）**，Ampere/Turing 没有 FP8 张量核（`docs/features/quantization/llm_compressor/fp8.md:4,16`；支持矩阵里 FP8 W8A8 只在 Ada、Hopper、AMD GPU 打勾）；AMD MI300 系是 `fp8_fnuz` 格式，vLLM 把 KV scale 乘 2 换算（`kv_cache.py:115`）。
- **MXFP8**：w8a8 只在 SM100+ 原生，其他 GPU 回退 w8a16（`docs/features/quantization/online.md:65`）。
- **FP8 KV**：Hopper + FA3 时连 Q 也量化（`quantized_kvcache.md`）；NVFP4 KV 需要 FLASHINFER_MLA + SM100/103 + FlashInfer 0.7.4+ 与 CUDA 13.4+。
- **W4A8**：4-bit 权重 × 8-bit 激活。先看支持矩阵：vLLM 的 `llm-compressor INT8 (W4A8)` 一行只在 **Arm CPU** 打勾，GPU（Turing…Hopper）都没有（`docs/features/quantization/README.md` 的支持矩阵）；`int8_w4a8.md` 也说明 Arm CPU 上由 KleidiAI 加速，groupwise 精度最好、channelwise 性能最好。这说明 **NVIDIA GPU 上「int4 × int8」没有原生张量核路径**，W4A8 的效率取决于内核是否把反量化融进 MMA，以及激活用的是什么格式。vLLM main 另有一个 `w4afp8` 方法：路由专家用 INT4 group-128 权重 + FP8 激活，其余层用 FP8 block-128，映射到 compressed-tensors 的 W4A8 FP8 MoE（`vllm/model_executor/layers/quantization/w4afp8.py:1-8`）；它的具体 GPU 支持列表本页未核实，按所用内核为准（「未核实」）。
- **llama.cpp 的同类路径**：CUDA 的 `mmq` 内核跑的是「量化权重 × 量化激活」的混合精度矩阵乘（如 `mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>`，`ggml/src/ggml-cuda/mmq.cu:17-30`），在支持 DP4A/MMA 的卡上把反量化融进内积；它不依赖 int4 张量核，靠的是 4-bit 权重 × 8-bit 激活的整数点积。块结构见 [块量化]({{base}}/project/llm-inference/quantization-families/)。

## 选型与精度验证

{{fig:quant-algos-selection|选型顺序：先看瓶颈（解码带宽 vs 预填充算力 vs 只有 CPU/边缘），再看硬件门槛，最后必须走精度验证闭环。}}

| 方法 | 量化对象 | 数据需求 | 硬件前提（vLLM 口径） | 典型失败模式 |
| --- | --- | --- | --- | --- |
| GPTQ | W4A16 / W8A16 | 校准集 + 逐层前向 | Ampere+/Turing/Marlin（SM≥7.5） | 校准域偏差；act-order 重排；无校准时退化 |
| AWQ | W4A16 | 激活统计（离线） | Turing+（Triton/Marlin/XPU） | 预填充无收益；8-bit 需 Marlin |
| SmoothQuant | W8A8 INT8 | 校准集 | Turing+/Ampere+（llm-compressor） | 折叠弄错层；MoE 专家层掉点 |
| FP8 W8A8 | W8A8 FP8 | 校准（per-tensor 可动态） | SM ≥ 8.9（Ada/Hopper/Blackwell） | 硬件不支持；scale 选错 |
| W4A8 INT8 | 4-bit W × 8-bit A | 校准 | **仅 Arm CPU**（支持矩阵）；GPU 无原生路径 | 以为能在 H100 上开 |
| W4A8 FP8 | INT4 专家 × FP8 激活 | 校准 | 映射到 compressed-tensors W4A8 FP8 MoE | 具体 GPU 支持未核实 |

精度验证要分层、成对照：

1. **固定所有能固定的**：seed、温度 0 或固定采样、同一份权重、同一组题；量化前后各跑一遍，比任务准确率（数学、代码、长上下文、领域数据），不只看 perplexity——perplexity 对 1% 级变化不敏感。
2. **逐层加码**：只压权重 → 再压激活 → 再压 KV，每加一层记录一次，出事时能定位是哪一层。
3. **分域留出**：校准集与评测集分域，防止「校准过拟合」；长上下文检索、多跳题必须单独测。
4. **看静默回退**：vLLM 允许某些层回退到 16-bit 激活，`VLLM_STRICT_QUANT_SCHEME=1` 会禁止这种回退（`docs/features/quantization/kernels.md`）；上线前确认日志里选中的内核与精度。
5. **同时测容量与尾延迟**：量化的目标是显存/带宽，回归清单里要有并发上限与 P99，不只是单条速度。

## 常见误区

1. **把 RTN 当 GPTQ**。同样是 4-bit，误差分配方式不同，结果可能差一个档次；先把 `quant_method` 与工具链看清楚。
2. **以为 AWQ 会加速预填充**。它只省权重读取；激活仍是 16-bit，预填充算力受限时该看 W8A8。
3. **在不支持 FP8 的卡上谈 FP8 加速**。SM < 8.9 没有 FP8 张量核，只能走 fp16 回退，省显存不换算力。
4. **以为 W4A8 是 GPU 通用选项**。NVIDIA 支持矩阵里 llm-compressor INT8 W4A8 只在 Arm CPU；GPU 上的 W4A8 是特定内核/格式（如 `w4afp8`）的路径。
5. **只测「能不能跑起来」**。量化误差会在长上下文、数学与代码上放大；固定 seed + 分层消融 + 分域留出是底线。

下一步：[vLLM 的量化加载与内核选择]({{base}}/project/llm-inference/quantization/) 看这些算法产物如何落地；[KV cache 进阶]({{base}}/project/llm-inference/kv-advanced/) 看同一套误差分析怎么用到 KV 上；[Roofline]({{base}}/project/llm-inference/roofline/) 判断你的负载该省带宽还是省算力。
