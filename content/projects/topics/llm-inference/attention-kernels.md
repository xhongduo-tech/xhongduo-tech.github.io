---
title: 注意力内核：FlashAttention 1–4、FlashDecoding 与 FlashInfer
summary: 分块消除了完整的分数矩阵，却可能反复读取 KV。用两段程序检验数值误差与数据搬运，再对照四代 FlashAttention 的硬件条件，判断什么时候值得切分长序列。
points:
  - 分块与在线 softmax：FlashAttention 的核心
  - 从工作划分到异步流水线，四代内核优化了什么
  - FlashDecoding：解码阶段沿序列并行
  - FlashInfer 的定位
src: "[FlashAttention 论文](https://arxiv.org/abs/2205.14135) · [FlashAttention-2 论文](https://arxiv.org/abs/2307.08691) · [FlashAttention-3 论文](https://arxiv.org/abs/2407.08608) · [FlashInfer 论文](https://arxiv.org/abs/2501.01005) · [FlashDecoding 说明](https://princeton-nlp.github.io/flash-decoding/) · [vLLM FA 版本选择](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/backends/fa_utils.py) · [FlashAttention-4 原文 §5](https://arxiv.org/pdf/2603.05451#page=14) · [全屏蔽行约定](https://github.com/Dao-AILab/flash-attention) · [NumPy allclose](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html)"
verified: 2026-12-24
updated: 2026-12-27
math: true
ran: Python 3.12
see_also: [llm-inference/mla-dsa, llm-inference/attention-backends, llm-inference/roofline, llm-inference/paged-attention, llm-inference/vllm-perf, llm-inference/kv-advanced]
tags: [FlashAttention, FlashDecoding, FlashInfer, 在线 softmax, 注意力内核]
---

## 一个具体问题：8K 上下文的注意力，时间花在哪

取 $N=8192$、头维 $d=128$、32 个头、fp16。朴素实现会先算 $S=QK^\top$（$8192\times8192$ 的矩阵），写回 HBM；再做 softmax 写回 $P$；再读 $P$ 乘 $V$。中间两个矩阵每个头占 $8192^2\times 2 = 128$ MiB，32 个头的两份矩阵合计占 8 GiB，若各写一次读一次，逻辑传输量是 16 GiB——明明只为了算一个 $8192\times128$ 的输出。FlashAttention 的出发点不是少算，而是**少搬**：把 Q、K、V 按块装进片上 SRAM，算完一块就扔掉中间的 S/P，只把累加器 O 留在寄存器里。这一页把这条主线拆开，再解释每一代改了什么、解码阶段怎么并行、FlashInfer 又站在什么位置。

{{fig:attention-kernels-hbm-traffic|稠密非因果示例。上半部将 S、P 各写一次读一次，下半部让一个 Q 块常驻，按块重读 K、V。数字表示逻辑字节，缓存命中会改变实际 HBM 流量。}}

## 分块与在线 softmax：FlashAttention 的核心

归一化要知道整行分数的指数和。即使一行能放进片上内存，多个查询行组成的完整分数矩阵也会带来很高的中间存储成本。FlashAttention 用**在线 softmax** 把「先全看再归一化」改成「边看边更新」，维护三个状态：当前行最大值 $m$、配平后的指数和 $\ell$、未归一化的输出 $O$。读入一个 KV 块 $j$ 时：

$$
m_{\text{new}} = \max\bigl(m,\ \mathrm{rowmax}(S_j)\bigr),\qquad
\ell_{\text{new}} = \ell\cdot e^{m-m_{\text{new}}} + \sum e^{S_j-m_{\text{new}}},\qquad
O_{\text{new}} = O\cdot e^{m-m_{\text{new}}} + e^{S_j-m_{\text{new}}}V_j.
$$

旧的 $\ell$ 与 $O$ 都按旧最大值归一化，乘同一个缩放因子 $e^{m-m_{\text{new}}}$ 就换算到新基准下；扫完全部块后除以 $\ell$，结果与整段 softmax **数学上完全等价**（精确注意力，不是近似）。对有限输入，平移后最大的指数项等于 1，有助于防止上溢。全屏蔽行例外：最大值和所有元素都是负无穷，相减会得到 NaN。算法还需要专门处理没有有效元素的块，以及最终分母为零的行。

{{fig:attention-kernels-online-softmax|一个 Q 块常驻 SRAM，依次读入 KV 块；每块只更新 m、l、O 三个状态，旧的 l 与 O 用 e^{m_old−m_new} 缩放到新基准。}}

### 三次能查出问题的对照

测试输入有三行。第一行全可见，第二行前 128 个位置被屏蔽，第三行一个有效位置都没有。最后一行采用 [FlashAttention 接口](https://github.com/Dao-AILab/flash-attention)约定的零向量输出。把块长改成不能整除总长的 127，再把遍历顺序倒过来，检查空块、尾块和缩放是否都正确。

```python
import numpy as np

rng = np.random.default_rng(0)
n, d = 1000, 32
Q = rng.normal(size=(3, d))
K, V = rng.normal(size=(2, n, d))
visible = np.arange(n)[None, :] >= np.array([0, 128, n])[:, None]
scores = Q @ K.T / np.sqrt(d)
ref = np.zeros_like(Q)
for i, valid in enumerate(visible):
    if valid.any():
        s = scores[i, valid]
        w = np.exp(s - s.max())
        ref[i] = w @ V[valid] / w.sum()

def blocked(size, reverse):
    peak = np.full(3, -np.inf)
    den, acc = np.zeros(3), np.zeros_like(Q)
    starts = range(0, n, size)
    for j in (reversed(starts) if reverse else starts):
        sl = slice(j, j + size)
        mask = visible[:, sl]
        rows = mask.any(1)             # 该块整行为空就保留原状态
        s = Q[rows] @ K[sl].T / np.sqrt(d)
        s = np.where(mask[rows], s, -np.inf)
        new = np.maximum(peak[rows], s.max(axis=1))
        alpha = np.exp(peak[rows] - new)
        w = np.exp(s - new[:, None])
        den[rows] = den[rows] * alpha + w.sum(axis=1)
        acc[rows] = acc[rows] * alpha[:, None] + w @ V[sl]
        peak[rows] = new
    return np.divide(acc, den[:, None], out=np.zeros_like(acc),
                     where=den[:, None] > 0)

for size in (100, 127, 1000):
    for reverse in (False, True):
        out = blocked(size, reverse)
        assert np.isfinite(out).all() and not out[2].any()
        assert np.allclose(out, ref, atol=1e-12, rtol=1e-10)
    print(size, "正序、逆序与全屏蔽行均通过")
```

```output
100 正序、逆序与全屏蔽行均通过
127 正序、逆序与全屏蔽行均通过
1000 正序、逆序与全屏蔽行均通过
```

这是 CPU 上的 float64 对照。容差的判定是逐元素绝对差不超过 `1e-12 + 1e-10 × |参考值|`。BLAS、归约顺序和指令融合都会改变最后几位，写死一个最大误差值会造成误报。这里先排除非有限值，再检查接近零的分量；换成 BF16 或 FP8 必须重新评估容差和任务质量。这几行测试能发现实现错误，等价性仍来自前面的递推式。

为便于对照，程序保留了全量 `scores` 和 `visible`。所以不要拿这个 Python 进程的峰值内存证明 GPU 分块内核节省了多少显存。实际内核可按位置生成因果掩码，反向传播保留行统计量并重算中间值。

## 四代内核，各自在等什么

{{fig:attention-kernels-generations|四代内核的改动、论文口径与硬件前提：FA1 的分块、FA2 的并行与工作划分、FA3 的异步与 FP8；各代数字的条件不同，不能横比。}}

**FA1（2022，arXiv 2205.14135）**：提出分块 + 在线 softmax，把注意力的 HBM 访问降下来，显存线性化。论文的训练口径是：GPT-2（序列 1K）快 3×、长程竞技场（1K–4K）快 2.4×、BERT-large 快 15%（相对 MLPerf 1.1 的训练记录）。它证明了「IO-aware」这个视角本身。

**FA2（2023，arXiv 2307.08691）**：FA1 只跑到理论峰值 25–40% FLOPs/s，论文归因于线程块与 warp 之间的分工不好（占用率低或 shared memory 读写过多）。三项改动：① 调整算法减少非 matmul FLOPs（例如把 O 的 rescale 做得更省）；② 即使单个头，也把 Q 切成多块分给不同线程块，提高占用率；③ 块内把 Q 分给不同 warp，减少经 shared memory 的通信。论文口径：比 FA1 约 2×，在 A100 上达到理论峰值的 50–73%；端到端训练最高 225 TFLOPs/s（72% MFU）。这是**同一套数学，改工作划分**。

**FA3（2024，arXiv 2407.08608）**：FA2 在 H100 上只有约 35% 利用率，原因在于没用上 Hopper 的异步能力。三招：① warp specialization：一部分 warp 当生产者用 TMA 搬数据、一部分当消费者用 WGMMA 计算，让数据搬运与计算重叠；② pingpong 调度：在两个 warpgroup 之间交错「块级 matmul」与「softmax」，隐藏 softmax 延迟；③ 低精度：FP8 块量化加不相干处理（Hadamard 旋转），并报告 FP8 FA3 的数值误差比基线 FP8 注意力低 2.6×。论文口径：H100 上比 FA2 快 1.5–2.0×，fp16 最高 740 TFLOPs/s（75% 利用率），fp8 接近 1.2 PFLOPs/s。前提是 **Hopper（SM90）**：TMA、WGMMA 与细粒度异步是硬件特性，换到别的架构这套调度不成立。

**FA4（2026，Blackwell）**。矩阵乘的速度提升后，指数运算和共享内存带宽可能跟不上。FA4 调整异步矩阵乘流水线并使用更大分块，将部分指数计算交给软件实现，按条件做 softmax 重缩放；反向传播还借助张量内存和双线程块矩阵乘减少搬运与原子加。这里要区分数学上的在线归一化与内核为低精度实现所做的数值取舍。

读[论文第 5 节和图 4](https://arxiv.org/pdf/2603.05451#page=14)时先固定横轴。B200、BF16、头维 128，序列从 1K 变化到 32K，批量同时改变以维持总 token 数为 32K。前向相对 cuDNN 9.13.0 的 1.1–1.3 倍、相对 Triton 的 2.1–2.7 倍属于这组基线。图注还指出新版 cuDNN 吸收类似技术后表现接近。不能把其中的最大倍数当作现有服务更换内核的预期收益。

在 [vLLM 的版本选择函数](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/backends/fa_utils.py)中，设备能力只决定候选集。已安装实现、位置偏置、头维和批次一致性要求都可能触发回退。做对照时保留版本、后端日志和实际内核名，先确认两次运行真的使用了不同实现。

## 同一个注意力形状，如何比较搬运量

下面对齐为**非因果、全注意力、每个查询头独立拥有 KV**，一次乘加计两次运算。朴素路径假设 Q、K、V 各读一次，O 写一次，S、P 各写一次读一次。分块路径每个查询块重新扫一遍全部 K、V。忽略掩码、归一化、缓存与对齐开销。

```python
n, d, heads = 8192, 128, 32
one = n * d * heads * 2              # 一个 fp16 张量的字节数
flops = 4 * n * n * d * heads        # QK^T 与 PV 两次矩阵乘
plain = 4 * one + 8 * n * n * heads
print(f"朴素 {plain/1e9:.2f} GB，计算 {flops/1e12:.2f} TFLOP")
for rows in (64, 128, 256):
    scans = (n + rows - 1) // rows
    traffic = 2 * one + 2 * one * scans
    print(f"块高 {rows:3d}，KV 扫描 {scans:3d} 遍，"
          f"{traffic/1e9:.2f} GB，{flops/traffic:.1f} FLOP/B")

# 另算一次 GQA 解码：单请求，32 层，每层有 8 个 KV 头
kv = 32768 * 32 * 8 * 128 * 2 * 2
print(f"历史 KV {kv/2**30:.2f} GiB，按 3.35 TB/s 读取 {kv/3.35e12*1000:.2f} ms")
```

```output
朴素 17.45 GB，计算 1.10 TFLOP
块高  64，KV 扫描 128 遍，17.31 GB，63.5 FLOP/B
块高 128，KV 扫描  64 遍，8.72 GB，126.0 FLOP/B
块高 256，KV 扫描  32 遍，4.43 GB，248.2 FLOP/B
历史 KV 4.00 GiB，按 3.35 TB/s 读取 1.28 ms
```

**反例是块高 64**。即使没有把 S、P 写回，重复扫描 KV 的逻辑字节数仍接近朴素模型。块高翻倍会减少扫描，却可能让寄存器和共享内存压力升高，减少同时驻留的线程块。上表的 256 仅是算术假设。L2 缓存复用、不同循环次序和因果跳块都会改变实测流量，计数时不能把半矩阵的运算量和全矩阵的搬运量混用。

最后一行已切换为**跨 32 层的一次解码**。4 GiB 是每份历史 KV 只读一遍时的字节数，1.28 ms 是在给定带宽下对应的纯传输时间。权重加载、核函数调度和缓存命中没有计入。测量时先固定批量、头数、掩码与精度，记录注意力耗时和真实 DRAM 读写量，再把每步变化与端到端延迟对照。

## FlashDecoding：解码阶段沿序列并行

单请求解码只有一个查询位置。假设一个线程块负责一个 KV 头及对应的查询头，八个 KV 头只产生八个工作块。即便数据量足够大，工作块太少也可能用不满带宽。具体内核还可能沿查询头或其他维度继续切分。

FlashDecoding（Dao 等，2023）加了一条并行轴：**把 KV 序列切成 S 段**，每个 (头, 段) 独立算 partial 注意力和该段的 logsumexp，最后一个小 kernel 按 logsumexp 重缩放并求和。因为每段都带着自己的最大值与归一化因子，合并结果仍是精确的——本质上是在线 softmax 再往外包一层。

{{fig:attention-kernels-flashdecoding|解码只有 1 个 query 时，先按 KV 序列切段并行算 partial（O_s, lse_s），再用一次 combine 合并；并行度从 8 个 CTA 提到 128 个。}}

用同一批输入对比不切分和不同段数，把局部计算与合并两个内核的时间相加。若第一个内核快了，合并开销却增加更多，最终应保留较少的段数。和上面的逆序分块测试一样，还要比较合并输出与参考值；只平均各段的归一化结果会让各段权重相同，长短不等的尾段尤其容易暴露这个错误。

收益口径要写清：FlashDecoding 的博客（原始 CRFM 链接已失效，现以 princeton-nlp 镜像页为准）给出的对比对象是 FlashAttention v2，**极长序列、小 batch** 条件下注意力本身最高快 50×、端到端生成最高 8×。大 batch 解码时 `batch × 头数` 已经填满 GPU，再切段只会多一次合并与一份 lse 的写读——这时候不该用。

## FlashInfer 的定位

FlashAttention 解决的是「单个 kernel 怎么快」，FlashInfer（arXiv 2501.01005）解决的是「服务系统里变长、分页、异构 KV 的注意力怎么写」。它有三块：

1. **KV 存储格式**：用块稀疏格式与可组合格式描述分页 KV，减少冗余访问；
2. **可定制模板 + JIT**：把注意力做成带参数的模板，在部署时按形状、精度、布局即时编译；
3. **负载均衡调度**：在请求动态变化时重新分配工作，同时兼容 CUDA Graph 需要的静态配置。

论文报告的口径是：对比编译器后端，ITL 降 29–69%；长上下文推理延迟降 28–30%；并行生成场景提速 13–17%。它已被 SGLang、vLLM、MLC-Engine 集成；vLLM 的 `flashinfer.py` 同时接 wrapper、`trtllm_batch_decode_with_kv_cache` 与 XQA decode（`vllm/v1/attention/backends/flashinfer.py:17-27`），显存格式也能接 NVFP4。代价是多一层 JIT 编译与版本绑定（例如 NVFP4 MLA 需要特定 FlashInfer 版本与 CUDA 13.4+），并且它没有声明批不变性（见 [Attention 后端全家桶]({{base}}/project/llm-inference/attention-backends/)）。

{{fig:attention-kernels-flashinfer-pos|FlashInfer 站在推理引擎与 GPU 之间：向上提供可定制模板与调度，向下适配 Hopper/Blackwell 的 trtllm-gen、XQA 与 NVFP4 路径。}}

## 各代对照与选择

| 内核 | 目标阶段 | 核心改动 | 论文口径（条件） | 硬件前提 |
| --- | --- | --- | --- | --- |
| FA1 | 训练/预填充 | 分块 + 在线 softmax，不物化 S/P | GPT-2 1K 3×；LRA 1K–4K 2.4×；BERT 15% | 取决于编译实现 |
| FA2 | 训练/预填充 | 少非 matmul、切 Q 块提占用、warp 分工 | 比 FA1 约 2×；A100 峰值 50–73%；训练 225 TFLOPs/s | Ampere+（vLLM 兜底） |
| FA3 | Hopper 预填充/解码 | TMA+WGMMA 异步、warp 特化、pingpong、FP8 | H100 上比 FA2 1.5–2.0×；fp16 740 TFLOPs/s；fp8 近 1.2 PFLOPs/s | Hopper（SM90） |
| FA4 | 训练/预填充 | 异步流水、指数运算与重缩放、张量内存 | B200 BF16 前向图 4，较 cuDNN 9.13.0 为 1.1–1.3× | Blackwell |
| FlashDecoding | 解码（长 KV、小批） | 沿 KV 切段 + logsumexp 合并 | 注意力最高 50×、端到端 8×（极长序列，vs FA2） | 任意（软件切分） |
| FlashInfer | 服务系统 | 块稀疏格式、JIT 模板、负载均衡调度 | ITL −29–69%、长上下文 −28–30%、并行生成 +13–17% | 取决于后端（含 SM100/103） |

## 常见误区

1. **把 FlashAttention 当近似算法**。在线 softmax 与整段 softmax 数学等价；真正的近似是 block-sparse 变体，别混。
2. **只看 FLOPs 不看 HBM**。FA2/FA3 的收益大头来自占用率与数据搬运重叠；[Roofline]({{base}}/project/llm-inference/roofline/) 的账在这里仍然成立。
3. **以为 FA3 到处都能用**。它依赖 Hopper 的 TMA/WGMMA；换架构后要查后端选择和回退日志。
4. **大 batch 解码也开 split-KV**。并行度已够时，切段多一次合并与 lse 写读，可能更慢。
5. **把几代论文的数字横比**。FA1 是 GPT-2/BERT 训练，FA2 是 A100 训练，FA3 是 H100 上相对 FA2 的指标，条件不同。

下一步：[MLA 与稀疏注意力]({{base}}/project/llm-inference/mla-dsa/) 看 576 维潜变量与 DSA 的索引器如何改变这些内核；[PagedAttention]({{base}}/project/llm-inference/paged-attention/) 看分页 KV 如何在非连续块表上喂给这些内核；[性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/) 把内核收益换到端到端实测。
