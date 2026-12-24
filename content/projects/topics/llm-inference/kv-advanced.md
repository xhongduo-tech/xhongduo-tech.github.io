---
title: KV cache 进阶：量化、压缩、offload 与 CacheBlend
summary: KV cache 的四种进阶手段——低比特量化、稀疏/压缩、卸载到主机内存与磁盘、CacheBlend 选择性重算——都在同一个约束下做交易：省下的字节 vs 丢掉的精度与搬运时间。K 的误差进 exp、V 的误差做线性平均，这是选择格式时的第一条分水岭。
points:
  - KV 量化的误差从哪来
  - 压缩与稀疏：哪些 token 可以丢
  - 卸载到主机内存与磁盘
  - CacheBlend：选择性重算
src: "[量化 KV cache 文档](https://github.com/vllm-project/vllm/blob/main/docs/features/quantization/quantized_kvcache.md) · [KV 卸载使用指南](https://github.com/vllm-project/vllm/blob/main/docs/features/kv_offloading_usage.md) · [KV 卸载架构](https://github.com/vllm-project/vllm/blob/main/vllm/v1/kv_offload/ARCHITECTURE.md) · [CacheBlend 论文](https://arxiv.org/abs/2405.16444) · [FlashAttention-3 论文](https://arxiv.org/abs/2407.08608) · [TurboQuant 配置](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/quantization/turboquant/config.py)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [llm-inference/attention-kernels, llm-inference/benchmarking, llm-inference/memory-ledger, llm-inference/mla-dsa, llm-inference/pd-alternatives, llm-inference/quantization, llm-inference/prefix-caching, ai-servers/kv-offload-path]
tags: [KV cache, 量化, offload, CacheBlend, RAG, 稀疏注意力]
---

## 一个具体场景：32K 文档问答，KV 比权重更能决定并发

拿一个 8B 稠密模型（32 层、8 个 KV 头、头维 128、fp16）做 32K 上下文的文档问答。每 token 的 KV 是 $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ 字节，即 128 KiB；一条 32K 请求就是 4 GiB。权重 15 GiB 锁死不动，80 GiB 的卡剩约 60 GiB：不量化时只能放 15 条，量化到 fp8 后变成 30 条。显存账的细节在 [显存账本]({{base}}/project/llm-inference/memory-ledger/)，这一页只回答下一步：当 KV 本身成了瓶颈，能做的四件事各自解决什么问题、代价是什么、什么时候不该做。

{{fig:kv-advanced-kv-quant-error|同样 1% 的量化噪声落在 K 与 V 上后果完全不同：K 的误差经过 q·k 求和再进 exp，直接改写 softmax 形状；V 的误差只被注意权重线性平均。}}

## KV 量化的误差从哪来

把 KV 从 fp16 压到 fp8，每个元素只有 8 bit。fp8 有两种：`e4m3`（4 位指数、3 位尾数，范围 ±448，相对步长 $2^{-3}=12.5\%$）和 `e5m2`（范围 ±57,344，相对步长 $2^{-2}=25\%$）。每个张量乘一个 scale，量化的舍入误差最大是步长的一半。所以「KV 量化为什么掉点」不是一句「精度不够」能说清的，它取决于三件事：

1. **误差落在 K 还是 V**。K 要先算 $q\cdot k$（$d=128$ 维求和，噪声按 $\sqrt{d}$ 放大），再进指数；V 只做 $\sum_i p_i v_i$ 的加权平均。前者会改变概率分布的形状，后者只是把噪声平均掉。
2. **有没有校准 scale**。vLLM 的文档写得很清楚：`kv_cache_dtype="fp8"` 默认所有 scale 为 1.0，只有用 llm-compressor 做校准才得到真实尺度；per-attention-head 的 scale 目前只在 FlashAttention 后端可用（`docs/features/quantization/quantized_kvcache.md`）。源码里，若 checkpoint 没有 `k_scale`/`v_scale`，`BaseKVCacheMethod.process_weights_after_loading` 把二者设为 1.0 并且只打一条 warning（`vllm/model_executor/layers/quantization/kv_cache.py:157-159`）——它不会替你检查精度。
3. **后端怎么算**。同一个 `kv_cache_dtype="fp8"`，在 FlashAttention 3 后端上连 Q 也被量化成 FP8，在注意力内部全程用 FP8 计算；换后端行为就会变。ROCm 的 `fp8_fnuz` 平台还要把尺度乘 2（`kv_cache.py:115`）。

用一个自包含实验把第 1 条量化：固定一个 query 与 4096 个 key/value，分别只量化 K、只量化 V，看最终输出向量的相对误差。

```python
import numpy as np

rng = np.random.default_rng(0)
d, n = 128, 4096
q = rng.normal(size=d); q /= np.linalg.norm(q)
k = rng.normal(size=(n, d)); k /= np.linalg.norm(k, axis=1, keepdims=True)
v = rng.normal(size=(n, d))

def qdq(x, bits=8, axis=None):
    amax = np.abs(x).max(axis=axis, keepdims=True) if axis is not None else np.abs(x).max()
    step = amax / (2 ** (bits - 1) - 1)
    return np.round(x / step) * step

def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()

scale = 2 * np.sqrt(d)              # 让 logit 幅度约 2（模拟训练后较尖锐的分布）
logits = scale * (k @ q)
p_ref = softmax(logits)
out_ref = p_ref @ v
for bits in (8, 4):
    kq = qdq(k, bits)
    lq = scale * (kq @ q)
    dlog = np.abs(lq - logits).mean()
    tv = 0.5 * np.abs(softmax(lq) - p_ref).sum()
    vq = qdq(v, bits)
    out_err_v = np.linalg.norm(p_ref @ vq - out_ref) / np.linalg.norm(out_ref)
    out_err_k = np.linalg.norm(softmax(lq) @ v - out_ref) / np.linalg.norm(out_ref)
    print(f"{bits}-bit: 平均|Δlogit|={dlog:.4f} softmax TV={tv:.4f} | 只量化 V 输出误差 {out_err_v:.4f} | 只量化 K 输出误差 {out_err_k:.4f}")
```

```output
8-bit: 平均|Δlogit|=0.0168 softmax TV=0.0098 | 只量化 V 输出误差 0.0102 | 只量化 K 输出误差 0.0282
4-bit: 平均|Δlogit|=0.3076 softmax TV=0.1497 | 只量化 V 输出误差 0.2187 | 只量化 K 输出误差 0.2719
```

8-bit 下只量化 K 的输出误差是只量化 V 的约 2.8 倍（0.0282 对 0.0102）；4-bit 下两者的误差都上一个量级（0.27 / 0.22），且 softmax 的总变差已经有 0.15，意味着相当一部分注意力质量被重新分配。这解释了默认策略：**最先量化 V 或用 fp8，K 要校准；4-bit KV 只给已有评测兜底的负载用**。

## 压缩：低比特格式与「哪些 token 可以丢」

**低比特格式**是量化的延伸，只是步长换成了更聪明的码本或更细的尺度。用同一套 61 层、128 头、潜维 512、RoPE 64 的几何算笔字节账：

{{fig:kv-advanced-kv-bytes|每 token 每层 KV 字节：GQA-8 bf16 4096 B，MLA bf16 1152 B，MLA fp8 576 B，NVFP4 352 B；条形按 4096 B 线性缩放。}}

NVFP4 的 352 B 可以逐项复算：512 个潜维每个 4 bit 是 256 B，每 16 个值共享一个 e4m3 scale 是 $512/16=32$ B，64 个 RoPE 维保留 fp8 是 64 B，合计 352 B。与 fp8 的 576 B 相比容量多 63%（`quantized_kvcache.md`）。代价是硬件门槛：NVFP4 KV 要求 `FLASHINFER_MLA` 后端、SM100/103、FlashInfer 0.7.4+ 与 CUDA 13.4+ 工具链；而且它只对 dense MLA 模型成立。

vLLM main 里还有一组不走常见名字的 KV 格式 `turboquant_*` / `octave_*`（`vllm/config/cache.py` 的 `CacheDType`）。`turboquant` 包的自述写得很具体：对 key 先做 Hadamard 旋转，再做每坐标的 Lloyd-Max 标量量化（用确定性找重心，不训练），value 用均匀量化；可选 `norm_correction` 在反旋转前把重心向量归一化，注释称 4-bit 下困惑度改善约 0.8%。配置注释给出的四档预设与代价（`vllm/model_executor/layers/quantization/turboquant/config.py:72-75`）：

| 预设 `--kv-cache-dtype` | 格式 | 容量倍数 | 注释里的 PPL 变化 |
| --- | --- | --- | --- |
| `turboquant_k8v4` | FP8 key + 4-bit value | 2.6× | +1.17% |
| `turboquant_4bit_nc` | 4-bit MSE key + 4-bit value + NC | 3.8× | +2.71% |
| `turboquant_k3v4_nc` | 3-bit MSE key + 4-bit value + NC | 约 3.5× | +10.63% |
| `turboquant_3bit_nc` | 3-bit MSE key + 3-bit value + NC | 4.9× | +20.59% |

这些 PPL 数字来自源码注释，本页没有独立复现（标注为「源码注释口径」）。同一段注释还写明故意不做 QJL：社区多组独立结果发现它会放大方差、伤害注意力质量。3-bit key 的 PPL 已经 +10% 量级，说明低比特 KV 的收益衰减比权重快得多。

**稀疏与丢 token** 是另一条路：既然长上下文里大部分 token 对当前 query 不重要，能不能只存/只算一部分？这里有三种不同层级的做法，别混在一起：

- **滑窗与 attention sink**：模型结构自带（滑窗层只保留最近窗口），KV 容量有上界，精度由模型保证；vLLM 的后端能力声明里就有 sink / 滑窗开关（`vllm/v1/attention/backend.py` 的 `supports_*`）。
- **模型内建的选择**：DeepSeek-V3.2 的 DSA 用索引器给每个 query 选 2048 个 key。注意它让「读」稀疏，**没有让「存」稀疏**——MLA cache 仍按 576 维/token 增长。细节见 [MLA 与稀疏注意力]({{base}}/project/llm-inference/mla-dsa/)。
- **事后的 token 淘汰**（H2O、SnapKV、StreamingLLM 这类研究）：按注意力分数保留 sink、最近窗口与高分 token，丢掉其余。**本仓库 main 未内置这条路径**：在 `vllm/` 与 `llama.cpp/ggml/src/ggml-cuda/` 里检索不到对应实现（只命中无关的同名多模态模型 `h2ovl`）。想用就得自己在调度器/缓存层外挂，且要承担质量风险。

哪些 token 可以丢，本质上是一个任务问题，不是缓存问题：**重复的模板、已经被覆盖的旧轮次、与当前问题无关的远处材料**相对安全；**精确数字/命令/人名、系统指令、最近窗口、需要跨段对齐的材料**丢了就掉点。任何淘汰策略都要在长上下文检索与多跳任务上单独测，不能用短题代替。

llama.cpp 的 KV 量化走的是块量化类型：CUDA 的向量注意力内核模板支持 K/V 为 F16、BF16、Q4_0、Q4_1、Q5_0、Q5_1、Q8_0、F8_E4M3 等组合（`ggml/src/ggml-cuda/fattn.cu` 的 `FATTN_VEC_CASES_ALL_D` 系列）；块结构本身见 [llama.cpp 的块量化]({{base}}/project/llm-inference/quantization-families/)。

## 卸载到主机内存与磁盘

KV 量化和压缩都是在减少字节；卸载（offload）承认字节减不下去，改把它们搬到更便宜、更大的地方。vLLM V1 的实现在 `vllm/v1/kv_offload/`，文档把它包装成 `OffloadingConnector`：**GPU 前缀缓存 + 主机内存（+ 可选二级层）**，块算完就存，命中时整块升回 GPU，搬运与计算异步。

{{fig:kv-advanced-kv-tiers|三层结构：GPU HBM ↔ CPU 主层走 DMA；二级层（文件系统、对象存储、P2P）只能与 CPU 主层交换；FSOffloadingSpec 提供 GPU 直连文件的旁路。}}

先看分工，再决定要不要开：

- **谁碰字节**：只有 `OffloadingWorker` 读写显存；`OffloadingManager` 与调度器只处理 key、块号与容量（`vllm/v1/kv_offload/ARCHITECTURE.md`）。这让搬运在线程上异步，不阻塞引擎主循环。
- **三种 spec**：`CPUOffloadingSpec`（单层 pinned host memory）、`TieringOffloadingSpec`（CPU 主层 + 一或多个二级层，二级层不能直接读写 GPU）、`FSOffloadingSpec`（GPU 与文件直接搬，不经主机内存，路径在 `kv_offload/fs/` 下的 `gds`、`hipfile`）。
- **开关**：`--kv-offloading-size <GiB>` 才启用，`--kv-offloading-backend` 默认 `native`，也可 `lmcache`（`vllm/config/cache.py:447-456`，`vllm/engine/arg_utils.py:1506`）。
- **粒度与策略**：传输单位 chunk 默认是一个块（可用 `blocks_per_chunk` 合并）；二级层示例配置里有 `eviction_policy: "lru"`、读写线程数；`async_init` 允许引擎在 CPU 层就绪前先服务请求；单请求可用 `max_load_tokens` 限制从外部加载的 token 数（`docs/features/kv_offloading_usage.md`）。
- **限制**：`OffloadingConnector` 目前只支持 CUDA / ROCm / XPU；worker 跨多节点的引擎不支持二级层，启动即报错。

值不值，先算一笔账：一个 64-token 的 KV 块才 8 MiB，搬它要多久？重算这 64 个 token 又要多久？

```python
layers, kv_heads, head_dim, chunk = 32, 8, 128, 64
kv_bytes = chunk * layers * kv_heads * head_dim * 2 * 2     # K 和 V、fp16
weights = 8e9 * 2                                           # 8B fp16 权重
bw_hbm, bw_pcie = 3.35e12, 25e9                             # H100 级带宽；PCIe 5.0 x16 有效按 25 GB/s 保守取值
t_load = kv_bytes / bw_pcie * 1e3
t_w = weights / bw_hbm * 1e3
t_c = 2 * 8e9 * chunk / 300e12 * 1e3                        # 按 300 TFLOP/s 有效算力
t_re = max(t_w, t_c)
print(f"64-token KV 块: {kv_bytes / 1024**2:.0f} MiB")
print(f"搬运: {t_load:.2f} ms | 重算: max(权重读 {t_w:.1f}, 计算 {t_c:.1f}) = {t_re:.1f} ms")
ctx = 131072
kv_full = ctx * layers * kv_heads * head_dim * 2 * 2
print(f"整条 128K 请求的 KV: {kv_full / 1024**3:.1f} GiB")
print(f"整条搬一次（25 GB/s）: {kv_full / bw_pcie * 1e3:.0f} ms；每块搬: {t_load:.2f} ms，便宜 {t_re / t_load:.0f} 倍")
```

```output
64-token KV 块: 8 MiB
搬运: 0.34 ms | 重算: max(权重读 4.8, 计算 3.4) = 4.8 ms
整条 128K 请求的 KV: 16.0 GiB
整条搬一次（25 GB/s）: 687 ms；每块搬: 0.34 ms，便宜 14 倍
```

{{fig:kv-advanced-offload-budget|卸载值与不值：同一个 64-token 块，搬 8 MiB KV 约 0.34 ms，而重算要先把 16 GB 权重读一遍（约 4.8 ms）；但整条 128K 请求的 KV 有 16 GiB，整段搬要 687 ms。}}

结论清晰：**单块 8 MiB 的搬运算 0.34 ms，而重算 64 token 不论多短都要把 16 GB 权重读一遍（约 4.8 ms）**，便宜约 14 倍。但整条 128K 请求的 KV 有 16 GiB，整段搬要 687 ms，所以卸载必须块化、异步、按需加载，并配合前缀命中（`max_load_tokens` 就是给这件事设的闸）。

这里的 PCIe 带宽是**保守取值**：PCIe 5.0 x16 单向标称 63 GB/s，扣掉协议与拷贝开销后实测常见 25–40 GB/s，本页取下限 25 GB/s；[KV 卸载路径]({{base}}/project/ai-servers/kv-offload-path/) 按 40 GB/s 算，[PCIe 与 CXL]({{base}}/project/ai-servers/pcie-cxl/) 给的是标称值。换成 40 GB/s 时单块搬运降到约 0.21 ms、整段 128K 降到约 430 ms，结论方向不变。

什么时候不该卸载：前缀很短或命中率低（搬了没人复用）；主机内存带宽紧张、或同一台机器还要跑别的任务；PCIe 通道有限（数据在 CPU 与 GPU 间来回会挤掉别的请求）；真正的问题是「算力不够」而不是「存不下」时。卸载和 PD 分离的取舍见 [不分离的替代方案]({{base}}/project/llm-inference/pd-alternatives/)，硬件带宽账见 [加速卡]({{base}}/project/ai-servers/accelerator-card/) 与 [KV 卸载路径]({{base}}/project/ai-servers/kv-offload-path/)。

## CacheBlend：选择性重算

卸载与压缩解决「存不下」，但 RAG 场景还有一个质量问题：检索来的多段文档，**不是彼此的前缀**。朴素复用把各段的预计算 KV 拼在一起，每段都缺少与前面材料的交叉注意力，生成质量下降。

CacheBlend（arXiv 2405.16444）的做法是：所有块照旧复用，但**每层挑出少量「KV 偏离大」的 token，只重算它们的 KV 并更新复用值**。它解决的是「非前缀 KV 怎么融合到接近整段重算的质量」；代价是多算一小部分 token，论文把这点额外延迟与同一作业里的 KV 读取流水起来，因此可以把 KV 放在更慢但更大的设备上。

{{fig:kv-advanced-cacheblend|RAG 的多块输入：朴素复用会丢交叉注意力；CacheBlend 只重算少量 KV 偏离大的 token，并让重算与 KV 搬运重叠。}}

论文口径（摘要，3 个开源 LLM × 4 个不同任务数据集）：相对「整段重新 prefill」，首字延迟降低 2.2–3.3×、吞吐提升 2.8–5×，且生成质量不下降。比较对象是「full KV recompute」，不是「已经完美的复用」；选哪些 token、偏离度怎么算属于论文与实现的细节，本页不复述公式。

在 vLLM 里要分清边界：**核心仓不实现 CacheBlend**，集成点在 LMCache：`vllm/distributed/kv_transfer/kv_connector/v1/lmcache_integration/vllm_v1_adapter.py` 第 17 行引入 `LMCBlenderBuilder`，`enable_blending` 为真时在第 622-623 行创建 blender，第 868-872 行在层间前缀复用前调用 `blend`。

什么时候别用：输入本来就是严格前缀（普通前缀缓存更便宜）；任务要求逐字复现、不能接受「更新后近似」的 KV；或重算代价本来就小于读取加融合的代价（短文档、小模型）。

## 四件事放在一张表里

| 手段 | 解决什么 | 代价 | 什么时候不该用 |
| --- | --- | --- | --- |
| KV fp8（校准 + 跳过敏感层） | KV 容量 ×2；长上下文读流量减半 | K 侧误差进 exp；需校准或接受 scale=1 | 检索/数学等对 K 敏感，或后端不同步（FA3 会连 Q 一起量化） |
| NVFP4 / TurboQuant | 容量再 ×1.6–4.9 | 精度衰减快（3-bit key PPL +10% 量级）；硬件/内核门槛高 | 没有评测兜底；非目标架构（如 NVFP4 仅 SM100/103） |
| token 丢弃（研究外挂） | 直接用更少 KV | 任务相关掉点；vLLM main 未内置 | 精确检索、代码、多跳；要逐字复现时 |
| CPU/磁盘卸载 | 突破 HBM 容量 | PCIe 搬运、主机内存带宽、前缀命中率 | 前缀短、命中率低、总线争用 |
| CacheBlend | 非前缀多块复用的质量 | 少量 token 重算 + 融合逻辑（LMCache 集成） | 严格前缀场景；需要逐字精确 |

## 常见误区

1. **把 KV fp8 当成「免费翻倍」**。默认 scale=1.0 时只打 warning；K 的误差进 softmax，检索与数学任务最先掉点。先校准，或把敏感层用 `--kv-cache-dtype-skip-layers` 跳过。
2. **以为压缩到 3-bit 还能保持质量**。TurboQuant 注释的口径已经把代价写出来：4-bit 4/4 + NC 是 +2.7%，3-bit key 直接 +10.6%，3/3 是 +20.6%。容量倍数不是免费的。
3. **把卸载当「更多显存」**。卸载买到的是容量，不是速度；整段 128K KV 搬一次要几百毫秒，必须块化 + 异步 + 高命中率才划算。
4. **把 CacheBlend 当通用加速**。它只解决「非前缀多块融合」的质量，论文收益口径是「相对整段重算」；纯前缀命中用普通前缀缓存即可。
5. **混淆 DSA 与 KV 压缩**。DSA 让注意力读得稀疏，MLA cache 仍按 576 维/token 增长；想省容量得靠量化或压缩。

下一步：[注意力内核]({{base}}/project/llm-inference/attention-kernels/) 看这些 KV 格式在 FlashAttention/FlashInfer 里如何变成 tiling 与在线 softmax 的账；[MLA 与稀疏注意力]({{base}}/project/llm-inference/mla-dsa/) 看 576 维潜变量与 DSA 的索引器如何改变 KV 的形状。
