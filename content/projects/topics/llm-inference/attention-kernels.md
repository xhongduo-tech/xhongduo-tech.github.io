---
title: 注意力内核：FlashAttention 1/2/3、FlashDecoding、FlashInfer
summary: 注意力的瓶颈在 HBM 往返而不只在 FLOPs。FlashAttention 用分块 + 在线 softmax 把 S、P 留在 SRAM；FA2 改工作划分，FA3 用 Hopper 的异步与 FP8；FlashDecoding 沿 KV 序列切分治解码小批；FlashInfer 把注意力做成可定制的内核库。
points:
  - 分块与在线 softmax：FlashAttention 的核心
  - 2 与 3 代分别优化了什么
  - FlashDecoding：解码阶段沿序列并行
  - FlashInfer 的定位
src: "[FlashAttention 论文](https://arxiv.org/abs/2205.14135) · [FlashAttention-2 论文](https://arxiv.org/abs/2307.08691) · [FlashAttention-3 论文](https://arxiv.org/abs/2407.08608) · [FlashInfer 论文](https://arxiv.org/abs/2501.01005) · [FlashDecoding 说明](https://princeton-nlp.github.io/flash-decoding/) · [vLLM FA 版本选择](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/backends/fa_utils.py)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [llm-inference/mla-dsa, llm-inference/attention-backends, llm-inference/roofline, llm-inference/paged-attention, llm-inference/vllm-perf, llm-inference/kv-advanced]
tags: [FlashAttention, FlashDecoding, FlashInfer, 在线 softmax, 注意力内核]
---

## 一个具体问题：8K 上下文的注意力，时间花在哪

取 $N=8192$、头维 $d=128$、32 个头、fp16。朴素实现会先算 $S=QK^\top$（$8192\times8192$ 的矩阵），写回 HBM；再做 softmax 写回 $P$；再读 $P$ 乘 $V$。中间两个矩阵每个头占 $8192^2\times 2 = 128$ MiB，32 个头就是 8 GiB 的中间量来回搬运——明明只为了算一个 $8192\times128$ 的输出。FlashAttention 的出发点不是少算，而是**少搬**：把 Q、K、V 按块装进片上 SRAM，算完一块就扔掉中间的 S/P，只把累加器 O 留在寄存器里。这一页把这条主线拆开，再解释每一代改了什么、解码阶段怎么并行、FlashInfer 又站在什么位置。

{{fig:attention-kernels-hbm-traffic|标准注意力把 S、P 写到 HBM 再读回（4 次往返）；分块实现只在 SRAM 里流一遍 Q、K、V 与 O，每层 HBM 字节从 17.2 GB 降到 8.6 GB。}}

## 分块与在线 softmax：FlashAttention 的核心

难点只有一个：softmax 的分母要看到整行分数才能算，而整行分数装不下 SRAM。FlashAttention 用**在线 softmax** 把「先全看再归一化」改成「边看边更新」，维护三个状态：当前行最大值 $m$、配平后的指数和 $\ell$、未归一化的输出 $O$。读入一个 KV 块 $j$ 时：

$$
m_{\text{new}} = \max\bigl(m,\ \mathrm{rowmax}(S_j)\bigr),\qquad
\ell_{\text{new}} = \ell\cdot e^{m-m_{\text{new}}} + \sum e^{S_j-m_{\text{new}}},\qquad
O_{\text{new}} = O\cdot e^{m-m_{\text{new}}} + e^{S_j-m_{\text{new}}}V_j.
$$

旧的 $\ell$ 与 $O$ 都按旧最大值归一化，乘同一个缩放因子 $e^{m-m_{\text{new}}}$ 就换算到新基准下；扫完全部块后除以 $\ell$，结果与整段 softmax **数学上完全等价**（精确注意力，不是近似）。它同时消掉了数值风险：全程用 $m$ 做减法，不会出现 $e^{88}$ 溢出；反向传播只需存每行的 logsumexp，显存从 $O(N^2)$ 降到 $O(N)$。

{{fig:attention-kernels-online-softmax|一个 Q 块常驻 SRAM，依次读入 KV 块；每块只更新 m、l、O 三个状态，旧的 l 与 O 用 e^{m_old−m_new} 缩放到新基准。}}

写成了一个可运行的检查：对比朴素 softmax 与分块在线 softmax 的输出，并看中间矩阵的大小。

```python
import numpy as np

rng = np.random.default_rng(0)
Br, Bc, d, n = 2, 100, 32, 1000
Q = rng.normal(size=(Br, d)); K = rng.normal(size=(n, d)); V = rng.normal(size=(n, d))
scale = d ** -0.5

S = Q @ K.T * scale
P = np.exp(S - S.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
ref = P @ V

m = np.full(Br, -np.inf); l = np.zeros(Br); O = np.zeros((Br, d))
for start in range(0, n, Bc):
    Sq = Q @ K[start:start + Bc].T * scale
    Vq = V[start:start + Bc]
    m_new = np.maximum(m, Sq.max(axis=1))
    alpha = np.exp(m - m_new)              # 旧状态换到新基准的缩放
    w = np.exp(Sq - m_new[:, None])
    l = l * alpha + w.sum(axis=1)
    O = O * alpha[:, None] + w @ Vq
    m = m_new
out = O / l[:, None]
print("最大绝对误差:", f"{np.abs(out - ref).max():.2e}")
print("朴素中间矩阵 S:", P.shape, "; 分块只存:", (Br, Bc))
```

```output
最大绝对误差: 8.33e-17
朴素中间矩阵 S: (2, 1000) ; 分块只存: (2, 100)
```

误差在 $10^{-16}$ 量级（浮点舍入），证明等价；中间矩阵从 $2\times1000$ 缩到 $2\times100$，与序列长度无关。**这就是 FA1 的全部核心**：tiling + online softmax + 用 IO 复杂度（HBM 读写次数）而非 FLOPs 来衡量注意力。

## 一代到三代：每一版改的是「硬件没吃满的地方」

{{fig:attention-kernels-generations|四代内核的改动、论文口径与硬件前提：FA1 的分块、FA2 的并行与工作划分、FA3 的异步与 FP8；各代数字的条件不同，不能横比。}}

**FA1（2022，arXiv 2205.14135）**：提出分块 + 在线 softmax，把注意力的 HBM 访问降下来，显存线性化。论文的训练口径是：GPT-2（序列 1K）快 3×、长程竞技场（1K–4K）快 2.4×、BERT-large 快 15%（相对 MLPerf 1.1 的训练记录）。它证明了「IO-aware」这个视角本身。

**FA2（2023，arXiv 2307.08691）**：FA1 只跑到理论峰值 25–40% FLOPs/s，论文归因于线程块与 warp 之间的分工不好（占用率低或 shared memory 读写过多）。三项改动：① 调整算法减少非 matmul FLOPs（例如把 O 的 rescale 做得更省）；② 即使单个头，也把 Q 切成多块分给不同线程块，提高占用率；③ 块内把 Q 分给不同 warp，减少经 shared memory 的通信。论文口径：比 FA1 约 2×，在 A100 上达到理论峰值的 50–73%；端到端训练最高 225 TFLOPs/s（72% MFU）。这是**同一套数学，改工作划分**。

**FA3（2024，arXiv 2407.08608）**：FA2 在 H100 上只有约 35% 利用率，原因在于没用上 Hopper 的异步能力。三招：① warp specialization：一部分 warp 当生产者用 TMA 搬数据、一部分当消费者用 WGMMA 计算，让数据搬运与计算重叠；② pingpong 调度：在两个 warpgroup 之间交错「块级 matmul」与「softmax」，隐藏 softmax 延迟；③ 低精度：FP8 块量化加不相干处理（Hadamard 旋转），并报告 FP8 FA3 的数值误差比基线 FP8 注意力低 2.6×。论文口径：H100 上比 FA2 快 1.5–2.0×，fp16 最高 740 TFLOPs/s（75% 利用率），fp8 接近 1.2 PFLOPs/s。前提是 **Hopper（SM90）**：TMA、WGMMA 与细粒度异步是硬件特性，换到别的架构这套调度不成立。

vLLM 里的版本选择把硬件前提写成了代码（`vllm/v1/attention/backends/fa_utils.py:99-107`）：SM90 优先 FA3，SM100 优先 FA4，其余回退 FA2；显式指定 FA3 跑在 Blackwell 上会被拒绝（同文件 120-125 行）。FA4 是 vLLM 在 SM100 上的默认代际，本页未核对它的论文数字，标为「未核实」。

## 把账算一遍：字节、算力与拐点

```python
N, d, H = 8192, 128, 32
std_gb = 8 * N * N * H / 1e9          # S、P 各写读一次，fp16，每层
Br = 128
fa_gb = 4 * N * N * d * H / Br / 1e9  # K/V 按 Q 块重读 N/Br 次
flops = 2 * N * N * d * H / 1e12      # 因果注意力约一半
bw = 3.35e12                          # H100 级 HBM 带宽
print(f"标准实现 HBM 往返: {std_gb:.1f} GB/层 -> {std_gb * 1e9 / bw * 1e3:.1f} ms")
print(f"分块后 K/V 重读:   {fa_gb:.1f} GB/层 (Br={Br}) -> {fa_gb * 1e9 / bw * 1e3:.1f} ms")
print(f"算力: {flops:.2f} TFLOP -> {flops / 0.3:.1f} ms（按 300 TFLOP/s）")
print(f"算术强度: {flops * 1e12 / (fa_gb * 1e9):.0f} FLOP/字节；H100 拐点 ≈ {989 / 3.35:.0f}")
ctx, kvh, layers = 32768, 8, 32
kv_bytes = ctx * layers * kvh * 128 * 2 * 2
print(f"解码一步读 KV: {kv_bytes / 1e9:.2f} GB -> {kv_bytes / bw * 1e3:.2f} ms（按满带宽）")
print(f"8 个 KV 头 × 16 段 = {8 * 16} 个 CTA（H100 有 132 个 SM）")
```

```output
标准实现 HBM 往返: 17.2 GB/层 -> 5.1 ms
分块后 K/V 重读:   8.6 GB/层 (Br=128) -> 2.6 ms
算力: 0.55 TFLOP -> 1.8 ms（按 300 TFLOP/s）
算术强度: 64 FLOP/字节；H100 拐点 ≈ 295
解码一步读 KV: 4.29 GB -> 1.28 ms（按满带宽）
8 个 KV 头 × 16 段 = 128 个 CTA（H100 有 132 个 SM）
```

数字说明了三件事。第一，标准实现每层要搬 17.2 GB、分块后只剩 8.6 GB，约 2× 的差距来自「不物化 S、P」；如果块更大或 SRAM 更小这个比例还会变。第二，分块后算力（1.8 ms）与搬运（2.6 ms）同量级，算术强度约 64 FLOP/字节，仍远低于 H100 的拐点（约 295），所以 kernel 的目标是**让搬运与 Tensor Core 重叠**，而不是只优化 FLOPs。第三，解码只读 KV 就要 4.3 GB、1.3 ms——这解释了为什么解码阶段的第一矛盾是「怎么把带宽吃满」，也就是下面 FlashDecoding 的动机。

## FlashDecoding：解码阶段沿序列并行

预填充有长 query，`(batch, head, query 块)` 三个维度足以填满 GPU。解码每步只有 1 行 query，query 维塌缩，并行度只剩 `batch × KV 头数`：batch=1、8 个 KV 头时只有 8 个线程块，H100 的 132 个 SM 大多数闲着，HBM 带宽也吃不满。

FlashDecoding（Dao 等，2023）加了一条并行轴：**把 KV 序列切成 S 段**，每个 (头, 段) 独立算 partial 注意力和该段的 logsumexp，最后一个小 kernel 按 logsumexp 重缩放并求和。因为每段都带着自己的最大值与归一化因子，合并结果仍是精确的——本质上是在线 softmax 再往外包一层。

{{fig:attention-kernels-flashdecoding|解码只有 1 个 query 时，先按 KV 序列切段并行算 partial（O_s, lse_s），再用一次 combine 合并；并行度从 8 个 CTA 提到 128 个。}}

工程上的对应物在三个地方都看得到：vLLM 的 Triton 统一注意力固定 `NUM_PAR_SOFTMAX_SEGMENTS = 16`（`vllm/v1/attention/backends/triton_attn.py:59`），在 SM120 上网格填不满 SM 时可切到 64 段（同文件 150-168 行的注释）；llama.cpp 的 `flash_attn_ext_vec` 用 `blockIdx.y` 沿 KV 切分、另跑 `flash_attn_combine_results`（`ggml/src/ggml-cuda/fattn-vec.cuh:285, 544-555`，`fattn.cu:93-167`）；FlashAttention 本身的 package 从 2.2 起也带这条路径。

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
| FA1 | 训练/预填充 | 分块 + 在线 softmax，不物化 S/P | GPT-2 1K 3×；LRA 1K–4K 2.4×；BERT 15% | 任意 NVIDIA GPU |
| FA2 | 训练/预填充 | 少非 matmul、切 Q 块提占用、warp 分工 | 比 FA1 约 2×；A100 峰值 50–73%；训练 225 TFLOPs/s | Ampere+（vLLM 兜底） |
| FA3 | Hopper 预填充/解码 | TMA+WGMMA 异步、warp 特化、pingpong、FP8 | H100 上比 FA2 1.5–2.0×；fp16 740 TFLOPs/s；fp8 近 1.2 PFLOPs/s | Hopper（SM90） |
| FlashDecoding | 解码（长 KV、小批） | 沿 KV 切段 + logsumexp 合并 | 注意力最高 50×、端到端 8×（极长序列，vs FA2） | 任意（软件切分） |
| FlashInfer | 服务系统 | 块稀疏格式、JIT 模板、负载均衡调度 | ITL −29–69%、长上下文 −28–30%、并行生成 +13–17% | 取决于后端（含 SM100/103） |

## 常见误区

1. **把 FlashAttention 当近似算法**。在线 softmax 与整段 softmax 数学等价；真正的近似是 block-sparse 变体，别混。
2. **只看 FLOPs 不看 HBM**。FA2/FA3 的收益大头来自占用率与数据搬运重叠；[Roofline]({{base}}/project/llm-inference/roofline/) 的账在这里仍然成立。
3. **以为 FA3 到处都能用**。它依赖 Hopper 的 TMA/WGMMA；Blackwell 上 vLLM 会选 FA4，其他架构回退 FA2。
4. **大 batch 解码也开 split-KV**。并行度已够时，切段多一次合并与 lse 写读，可能更慢。
5. **把几代论文的数字横比**。FA1 是 GPT-2/BERT 训练，FA2 是 A100 训练，FA3 是 H100 上相对 FA2 的指标，条件不同。

下一步：[MLA 与稀疏注意力]({{base}}/project/llm-inference/mla-dsa/) 看 576 维潜变量与 DSA 的索引器如何改变这些内核；[PagedAttention]({{base}}/project/llm-inference/paged-attention/) 看分页 KV 如何在非连续块表上喂给这些内核；[性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/) 把内核收益换到端到端实测。
