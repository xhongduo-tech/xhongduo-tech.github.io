---
title: 量化算法：GPTQ、AWQ、SmoothQuant、FP8、W4A8
summary: 用一个会被舍入为零的权重检验误差上界，再用相关性相反的两组输入检查 GPTQ 的补偿能否迁移。对比 AWQ 与 SmoothQuant 的缩放，并从实际内核确认激活精度。
points:
  - 量化步长、半步长界与相对误差
  - 相关性变化如何影响 GPTQ 补偿
  - AWQ 与 SmoothQuant 的成对缩放
  - 核查 FP8 和 W4A8 的实际内核
  - 按层定位与分域验收
src: "[GPTQ 论文](https://arxiv.org/abs/2210.17323) · [作者实现](https://github.com/IST-DASLab/gptq/blob/main/gptq.py) · [AWQ 论文](https://arxiv.org/abs/2306.00978) · [SmoothQuant 论文](https://arxiv.org/abs/2211.10438) · [FP8 格式](https://arxiv.org/abs/2209.05433) · [vLLM 量化支持矩阵](https://docs.vllm.ai/en/latest/features/quantization/) · [vLLM 内核选择](https://github.com/vllm-project/vllm/blob/2bf3418/docs/features/quantization/kernels.md)"
verified: 2026-12-28
updated: 2026-12-28
math: true
ran: Python 3.12.16
see_also: [ai-servers/accelerator-card, llm-inference/kv-advanced, llm-inference/quantization, llm-inference/quantization-families, llm-inference/roofline, llm-inference/vllm-perf, llm-inference/ascend-quant]
tags: [量化, GPTQ, AWQ, SmoothQuant, FP8, W4A8, Marlin]
---

## 一个具体问题：为什么同一份 W4 权重，换个算法就像换了个模型

设模型有 700 亿个权重，只存数值时，16 位约为 130.39 GiB，4 位约为 32.60 GiB。若每 128 个权重共享一个 16 位缩放因子，理想均摊再加 0.125 位，合计约 33.61 GiB。实际还要计入对齐、零点、保留高精度的层和运行时状态。

即便两套方案占用同样多的字节，量化误差也可能落在完全不同的方向上。对线性层 $Y=WX$，输入按列摆放，输出扰动为 $(\hat W-W)X$。两个通道的误差乘上各自输入后，既可能抵消，也可能叠加。先量清楚单个权重错了多少，再看这份误差如何穿过整层。

{{fig:quant-algos-error-shape|整组的最大绝对值决定对称量化的步长。激活大的列会放大相应的误差，但不一定是让权重步长变大的列。}}

## 基础：步长、分组与离群

设一组权重的最大绝对值为 $A>0$。采用对称整数网格，两侧各有 $M=2^{b-1}-1$ 个非零刻度，中间是零。使用精确尺度、就近舍入且没有裁剪时，

$$
\Delta=\frac{A}{M},\qquad
\hat w=\Delta\,\mathrm{round}(w/\Delta),\qquad
|\hat w-w|\leq\frac{\Delta}{2}.
$$

4 位时 $\Delta/A=1/7$，约为 14.29%。除以整组峰值的绝对误差上界为 $1/14$，约为 7.14%。8 位时两者分别是 0.787% 和 0.394%。再换一个分母，逐元素相对误差要除以 $|w|$，很小的非零权重会直接归零，此时相对误差达到 100%。对于恰好为零的权重，这个比值没有定义。

下面按 $A=7$ 构造一组 4 位量化输入，再插入超出标定范围的 9，检查哪一项破坏了半步长界。本文所有实验用 Python 3.12.16，矩阵部分用 NumPy 2.3.5。代码输出来自构造输入的 CPU 计算，没有加载模型或调用量化内核。

```python
peak, limit = 7, 7
step = peak / limit
for w in [0.125, 0.5, 2.25, 7, 9]:
    q = min(limit, max(-limit, round(w / step))) * step
    error = abs(w - q)
    print(w, q, f"按峰值 {error/peak:.2%}", f"按自身 {error/abs(w):.2%}",
          "满足半步长界", error <= step/2)
```

```output
0.125 0.0 按峰值 1.79% 按自身 100.00% 满足半步长界 True
0.5 0.0 按峰值 7.14% 按自身 100.00% 满足半步长界 True
2.25 2.0 按峰值 3.57% 按自身 11.11% 满足半步长界 True
7 7.0 按峰值 0.00% 按自身 0.00% 满足半步长界 True
9 7.0 按峰值 28.57% 按自身 22.22% 满足半步长界 False
```

若把 9 也纳入尺度估计，步长要改成 $9/7$，原先恰可表示的 7 就未必能精确恢复。若希望保留旧网格，应单独记录饱和元素比例和超界幅度。分组能减轻少数离群值对无关权重的影响，代价是保存更多尺度。

## GPTQ：一列一列量化，用二阶信息补偿

沿用上面的矩阵约定。对一行权重，在校准样本上的目标为 $\|(w-\hat w)X\|_2^2$，二阶矩阵为 $H=2XX^\top$。工程上常加一个小的正对角项防止奇异。设当前仍可调整的列集合为 $F$，以 $G=(H_{FF})^{-1}$ 表示这个子问题的逆矩阵。量化其中的第 q 列后，令 $e=w_q-\hat w_q$，为剩余各列做如下补偿。

$$
w_j\leftarrow w_j-e\,\frac{G_{qj}}{G_{qq}},\qquad j\in F\setminus\{q\}.
$$

这个方向使当前列恰好变成指定值，并在二次目标下尽量减小新增误差。下一步的可调集合已经变小，不能直接沿用最初完整逆矩阵的一行。[作者实现](https://github.com/IST-DASLab/gptq/blob/main/gptq.py)对逆矩阵作 Cholesky 分解，用上三角因子逐行更新，再把块外的多次修改合并成矩阵乘法。可选的 act-order 按 $H$ 对角线降序排列，依据是未中心化的平方和。激活均值非零时，它与方差排序可能不同。

{{fig:quant-algos-gptq-loop|灰色列已经固定，黄色是当前列，蓝色列仍可改变。最后一列没有后续自由变量可以接手误差。}}

### 用反例检查校准收益能否迁移

让一行权重为 [0.46, 0.15, 7]，三个数共用步长 1，固定列顺序。第三列只负责确定范围，在实验输入上恒为零。前两列在校准域完全同向，第一列从 0.46 舍入到零后，第二列可以承担大部分损失。若线上两个通道反向，同样的补偿会怎样？

下面为便于检查中间量，采用单行、无分块版本。代码中的 X 每行是一条输入，所以构造 H 时把转置移到左边。两种方法共享同一网格、同一份原始权重。保持通道各自的绝对值不变，只改相关性。

```python
import numpy as np

w = np.array([0.46, 0.15, 7.0])
calib = np.array([[1., 1., 0.], [-1., -1., 0.]])
shift = calib * [1., -1., 1.]
step = max(abs(w)) / 7

def quant(x):
    return np.clip(np.rint(x / step), -7, 7) * step

def compensate(X):
    H = 2 * X.T @ X + 0.04 * np.eye(X.shape[1])
    U = np.linalg.cholesky(np.linalg.inv(H)).T
    a = w.copy()
    for j in range(len(a)):
        q = quant(a[j])
        correction = (a[j] - q) / U[j, j]
        a[j:] -= correction * U[j, j:]
        a[j] = q
    return a

rtn, gptq = quant(w), compensate(calib)
print("逐项舍入", rtn.tolist(), "带补偿", gptq.tolist())
for label, X in [("校准", calib), ("反向", shift)]:
    for method, q in [("RTN", rtn), ("GPTQ", gptq)]:
        delta = X @ (q - w)
        print(label, method, "平均绝对误差", round(abs(delta).mean(), 3))
assert np.array_equal(compensate(np.vstack([calib, shift])), rtn)
```

```output
逐项舍入 [0.0, 0.0, 7.0] 带补偿 [0.0, 1.0, 7.0]
校准 RTN 平均绝对误差 0.61
校准 GPTQ 平均绝对误差 0.39
反向 RTN 平均绝对误差 0.31
反向 GPTQ 平均绝对误差 1.31
```

在校准样本 [1,1,0] 上，原输出 0.61，逐项舍入得到 0，补偿后得到 1。换成 [1,−1,0] 时，原输出 0.31，补偿后却变成 −1，连符号都变了。单个通道的幅度统计完全不变。最后的断言把两类样本等量混合，交叉项正负相消，补偿结果回到逐项舍入。

这里刻意固定量化组和顺序，检验的是误差怎样随相关性传播。它不能估计真实模型的掉点。复核实际产物时，应把校准域、同域留出和跨域留出的层输出误差分开记录，保持各组的掩码、样本长度和输入预处理一致。误差主要出现在跨域时，先调查校准覆盖，再做改变分组、顺序或位宽的单因素对照。

[vLLM 的 AutoGPTQConfig](https://github.com/vllm-project/vllm/blob/2bf3418/vllm/model_executor/layers/quantization/auto_gptq.py)在该提交的类型表里接受对称 4 位和 8 位权重，以 `32 // weight_bits` 作为 int32 打包系数。加载时还会选择实际内核。若希望复核 GPTQ 权重，应另存分组大小、尺度、零点和列重排信息。

## AWQ：保护显著权重时，何时有效步长才会变小

[AWQ 论文](https://arxiv.org/abs/2306.00978)发现，保护约 1% 的显著权重就能大幅降低其测试中的误差。这个观察启发了通道缩放，不代表部署时一定要拿 1% 的权重单独做混合精度。选择重点通道时，作者用校准集上的激活幅度作为依据。

从这里开始，每行是一条输入，权重矩阵按输入通道分行。用正对角矩阵 $S$ 表示通道缩放，有 $XW=(XS^{-1})(SW)$。若原组步长为 $\Delta$，权重放大 $s_j$ 倍后新步长为 $\Delta'$，抵消输入缩放后，第 j 个通道的有效步长是 $\Delta'/s_j$。它只有在 $\Delta'<s_j\Delta$ 时才更小。

例如 [1,7] 共用 4 位对称尺度，放大第一项两倍后峰值仍为 7，第一项的有效步长从 1 降到 0.5。若改为放大第二项两倍，峰值升至 14，第二项的有效步长仍为 1，第一项却增至 2。这里比较的是网格间隔，恰在刻度上的数值本来就可以无误差表示。因此需要搜索缩放参数，用实际层输出打分。

{{fig:quant-algos-awq-smoothquant|两种等价的尺度变换：左边 AWQ 给显著输入通道的权重乘 s、激活除 s（weight-only 保护通道）；右边 SmoothQuant 用 s_j = max|X_j|^α / max|W_j|^(1−α) 把激活离群搬给权重（W8A8）。}}

论文口径：在多种语言建模与领域基准（代码、数学）上优于已有工作；配合 TinyChat，在桌面与移动 GPU 上相对 Hugging Face FP16 有 **>3×** 加速，并让 70B Llama-2 能放到移动 GPU 上（2306.00978 摘要）。注意这是若干因素（4-bit 权重、内核融合、平台相关打包、移动端实现）合起来的端到端口径，不是单算法的加速比。

实际 W4A16 部署中，显存与权重读取可能受益，激活仍为 16 位。应分别测长输入的预填充和逐词元解码，不能把解码阶段的加速率当作整段耗时的改善。

[vLLM 的 AutoAWQConfig](https://github.com/vllm-project/vllm/blob/2bf3418/vllm/model_executor/layers/quantization/auto_awq.py)在这个版本的类型表只接受 4 位。若文件声明不同位宽，先检查加载路径，避免把其他格式的约束套到这个配置类。

## SmoothQuant：把难度从激活移到权重

当少数激活通道集中出现离群值时，直接共用一个尺度容易压低其他通道的分辨率。SmoothQuant 以 **W8A8 INT8** 为目标，给输入通道 $j$ 设置平滑因子，将一部分动态范围转移给权重。

$$
s_j=\frac{\max|X_j|^\alpha}{\max|W_j|^{1-\alpha}},\qquad
Y=(X\,\mathrm{diag}(s)^{-1})(\mathrm{diag}(s)\,W).
$$

这里的两个最大值分别沿样本维和输出维取。令 $\alpha=0.5$，若两个通道峰值均非零，变换后的激活峰值与权重峰值都等于原来两个峰值的几何平均。例如 64 和 1 变成 8 和 8。全零通道应先单独处理，避免除零。实际部署可在满足等价关系时把输入缩放折叠到前面的层，存在多个共享分支时需要逐支核对。[论文](https://arxiv.org/abs/2211.10438)报告最高 1.56 倍加速和约一半的显存使用量，均为作者的实验条件。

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
    scale = np.where(scale == 0, 1.0, scale)
    return np.round(x / scale) * scale

def rel(A):
    return np.linalg.norm(A - Y) / np.linalg.norm(Y)

Y_direct = qdq_sym(X) @ qdq_sym(W)
print("直接 W8A8（per-tensor）相对输出误差:", f"{rel(Y_direct):.4f}")
alpha = 0.5
s = (np.abs(X).max(axis=0) ** alpha) / (np.abs(W).max(axis=1) ** (1 - alpha))
Xs, Ws = X / s, W * s[:, None]
assert np.allclose(Xs @ Ws, Y)
Y_sq = qdq_sym(Xs) @ qdq_sym(Ws)
print("SmoothQuant 后 W8A8 相对输出误差:", f"{rel(Y_sq):.4f}")
print("平滑因子 s 最大值 / 中位数:", f"{s.max() / np.median(s):.1f}x")
```

```output
直接 W8A8（per-tensor）相对输出误差: 0.0638
SmoothQuant 后 W8A8 相对输出误差: 0.0207
平滑因子 s 最大值 / 中位数: 4.4x
```

这里用同一批输入作尺度估计和误差测量，误差由 0.0638 降至 0.0207。程序保留量化后反量化的数值，在常规浮点矩阵乘法中检查输出，没有测量 INT8 硬件速度。接入真实模型时，先关闭量化，核对折叠后的每个分支是否仍与原模型一致。若这一步已经失败，先查缩放轴、共享投影和残差路径。随后再启用量化，用留出请求估计精度变化。

## FP8 与 W4A8 的硬件前提

{{fig:quant-algos-fp8-grid|FP8 两种格式的位布局与范围：E4M3 精度高范围小，E5M2 范围大精度低；以及 W8A8 FP8 的硬件门槛。}}

先按[文档中的两种 FP8 编码](https://github.com/vllm-project/vllm/blob/2bf3418/docs/features/quantization/llm_compressor/fp8.md)核对位宽。E4M3 为 1 位符号、4 位指数、3 位尾数，最大有限值 448。E5M2 为 1、5、2，最大有限值 57344。只在区间 $[1,2)$ 内看相邻刻度，间隔分别为 0.125 和 0.25。指数增加 1 时，绝对步长也翻倍。非正规数区、溢出和存储格式变体要另外查。不能把 0.125 当成任意输入的相对误差。

在 vLLM 提交 `2bf3418` 的 NVIDIA 路线上，文档列出计算能力至少为 8.9 的设备可使用 FP8 W8A8。Turing 或 Ampere 可经 Marlin 走仅权重量化的 W8A16。看到加载成功，还要从启动日志区分使用了哪条路径。

W4A8 只说明权重和激活的位数。[vLLM 支持表](https://docs.vllm.ai/en/latest/features/quantization/)在 llm-compressor INT8 W4A8 这一行只列 Arm CPU，但同页另有 Humming 对低位权重配置 8 位激活的说明。具体检查点、设备、分组和内核必须同时满足条件。不能从某一行推断全部 GPU 的指令能力，或保证任意 W4 权重都能用 W4A8 加速。

## 选型与精度验证

{{fig:quant-algos-selection|选型顺序：先看瓶颈（解码带宽 vs 预填充算力 vs 只有 CPU/边缘），再看硬件门槛，最后必须走精度验证闭环。}}

| 候选方案 | 校准时重点记录 | 部署时验收 |
| --- | --- | --- |
| GPTQ | 输入二阶统计、分组、列顺序 | 对照不同输入域的补偿效果 |
| AWQ | 通道缩放前后的组峰值 | 逐层比较有效步长和输出误差 |
| SmoothQuant | 激活与权重的通道峰值 | 先检查浮点等价性，再启用 W8A8 |
| FP8 | 编码、缩放粒度和超界比例 | 检查实际激活精度与设备后端 |
| W4A8 | 权重分组、激活格式、后端要求 | 线性层和专家层分别核验 |

精度验证要分层、成对照。

1. 在同一批输入上依次改变权重、激活、KV 精度，逐个定位引入差异的环节。在固定前缀下对比分数，另行测量自由生成后的任务表现。
2. 将校准集与评测集分开，分域报告数学、代码、长上下文和任务关键字段的配对变化。业务可接受的退化上限应在看结果之前约定。
3. 依据[内核选择文档](https://github.com/vllm-project/vllm/blob/2bf3418/docs/features/quantization/kernels.md)检查启动日志。若实验要求激活也必须保持低位，在支持的版本设置 `VLLM_STRICT_QUANT_SCHEME=1` 排除回退至 16 位激活的情况。线性层和 MoE 专家层有各自的后端选择。
4. 先在相同并发下比较首词元、逐步时间和任务正确率，再分别扩压，找出满足相同尾延迟目标时的最大合格吞吐。这样才能区分单步执行变快与腾出显存后可以容纳更多请求。

## 常见误区

**把平均误差变小当成每个请求都受益。** 回到 GPTQ 例子。在九条同向、一条反向的评测集里，逐项舍入的平均绝对误差为 $(9\times0.61+0.31)/10=0.58$，补偿后为 $(9\times0.39+1.31)/10=0.482$。总体变好，但反向请求的输出符号错误。若反向请求恰好代表关键业务，平均值无法替它验收。

**认为变换等价就能保证量化等价。** 把 AWQ 示例的输入和权重先在浮点下成对缩放，输出应一致。一旦对变换后的权重舍入，组内其他通道也可能因新峰值而损失精度。两项检查要分别保留。

下一步：[vLLM 的量化加载与内核选择]({{base}}/project/llm-inference/quantization/) 看这些算法产物如何落地；[KV cache 进阶]({{base}}/project/llm-inference/kv-advanced/) 看同一套误差分析怎么用到 KV 上；[Roofline]({{base}}/project/llm-inference/roofline/) 判断你的负载该省带宽还是省算力。
