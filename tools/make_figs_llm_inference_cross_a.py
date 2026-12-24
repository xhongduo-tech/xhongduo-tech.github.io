#!/usr/bin/env python3
"""「横切关键技术（上）」四页插图：kv-advanced / attention-kernels / mla-dsa / quant-algos。

用法：python tools/make_figs_llm_inference_cross_a.py
输出：content/projects/topics/llm-inference/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (A, Fig, arrow, axes, badge, box, bracket, curve,  # noqa: E402
                           dot, elbow, frame, grid, legend, line, lines, polyline,
                           rect, text, wrap, wrapped)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "llm-inference" / "figs"
GIB = 1024 ** 3


def paras(x, y, items, px=684, lh=16, cls="ts td"):
    """多段左对齐文字（自动折行），返回 (svg, 下一段的基线 y)。"""
    out, cy = [], y
    for s in items:
        rows = wrap(s, px, 11.5)
        out.append(lines(x, cy, rows, cls, "", lh))
        cy += len(rows) * lh
    return "".join(out), cy


# ---------------------------------------------------------------- kv-advanced


def kv_advanced_quant_error():
    name = "kv-advanced-kv-quant-error"
    f = Fig(name, 720, 360, "K 的量化误差进指数，V 的误差只做线性加权")
    f.add(text(20, 26, "同样 1% 的量化噪声，落在 K 和落在 V 上不是一回事", "tb"), step=0)

    def row(y, items, title):
        out = [text(16, y - 6, title, "ts tb")]
        xs = (16, 186, 366, 536)
        ws = (150, 160, 150, 140)
        for (lab, cls), x, w in zip(items, xs, ws):
            out.append(box(x, y, w, 46, lab, cls, size=11.5))
        for x in (168, 348, 518):
            out.append(arrow(x, y + 23, x + 16, y + 23, name, "i"))
        return "".join(out)

    f.add(row(58, [("K 的量化误差\nσq / 每元素", "cb"), ("q·k 扰动\n≈ √d·σq = 11.3σq", "cw"),
                   ("softmax\n相对放大 e^Δ", "ca"), ("注意力权重漂移\n（尾部被改写）", "c0")],
              "K 路径"), step=1)
    f.add(row(136, [("V 的量化误差\nσv / 每元素", "cb"), ("输出 Σ p_i v_i\n线性加权", "cw"),
                    ("误差 ≈ Σ p_i ε_i\n被 p 摊平", "ca"), ("同等 ε 下更稳\n可承受更粗格式", "c0")],
              "V 路径"), step=2)
    body, _ = paras(16, 206, [
        "为什么不对称：K 的误差先经 q·k（d=128 求和，量级放大约 √d），再进 exp；Δ 进指数后，大 logit 与次大 logit 的相对差会被 e^Δ 改写，概率分布直接换形状。V 的误差不进指数，只按 p 加权平均。",
        "所以 K 的 scale 与格式要更小心（fp8 per-head / 校准尺度 / 动态尺度）；V 可以更粗。FA3 + FP8 KV 时 Q 也被量化（docs/features/quantization/quantized_kvcache.md）。",
        "校准陷阱：vLLM 在 checkpoint 没有 k/v scale 时把 k_scale=v_scale=1.0 只打一条 warning（vllm/model_executor/layers/quantization/kv_cache.py:157-159），不会替你检查精度。",
    ])
    f.add(body, step=3)
    f.save(OUT, anim=True)


def kv_advanced_kv_bytes():
    name = "kv-advanced-kv-bytes"
    rows = [
        ("GQA-8  bf16", 4096, "4096 B · 1.00×", "cb"),
        ("GQA-8  fp8", 2048, "2048 B · 0.50×", "cb"),
        ("MLA bf16（576 元素）", 1152, "1152 B · 0.28×", "ca"),
        ("MLA fp8", 576, "576 B · 0.14×", "ca"),
        ("MLA nvfp4 + RoPE fp8", 352, "352 B · 0.086×", "cp"),
    ]
    f = Fig(name, 720, 336, "每 token 每层 KV 字节：GQA、MLA、fp8、NVFP4")
    f.add(text(20, 26, "同一套 61 层、128 头几何下，每 token 每层的 KV 字节数", "tb"), step=0)
    f.add(text(20, 46, "条形按 4096 B 线性缩放；右侧倍数是相对 GQA-8 bf16 的比例", "ts td"), step=0)
    maxb, x0, maxw = 4096, 210, 280
    for i, (lab, b, val, cls) in enumerate(rows):
        y = 64 + i * 38
        f.add(text(16, y + 18, lab, "ts tb"), step=1 + i)
        w = max(14, b / maxb * maxw)
        f.add(rect(x0, y, w, 26, cls, 3), step=1 + i)
        f.add(text(x0 + w + 8, y + 18, val, "ts td"), step=1 + i)
    gi = 61 * 131072
    vals = [("GQA-8 bf16", 4096), ("MLA bf16", 1152), ("MLA fp8", 576), ("NVFP4", 352)]
    calc = "；".join(f"{n} {nbytes * gi / GIB:.1f} GiB" for n, nbytes in vals)
    body, _ = paras(16, 276, [
        f"128K token × 61 层（每条请求）：{calc}。",
        "NVFP4 的 352 B 可复算：512 潜维 × 4 bit = 256 B，每 16 值一个 e4m3 scale = 32 B，64 维 RoPE 存 fp8 = 64 B，合计 352 B（docs/features/quantization/quantized_kvcache.md），比 fp8 的 576 B 容量 ×1.64。",
    ])
    f.add(body, step=7)
    f.save(OUT, anim=True)


def kv_advanced_tiers():
    name = "kv-advanced-kv-tiers"
    f = Fig(name, 720, 400, "KV 卸载的三层：GPU、CPU 主层、二级层与直接存储")
    f.add(text(20, 26, "OffloadingConnector：GPU↔CPU 走 DMA；二级层必须经 CPU 主层中转", "tb"), step=0)
    f.add(box(16, 56, 140, 74, "GPU HBM", "cb", sub="活跃块，贵且小"), step=1)
    f.add(box(216, 56, 190, 74, "CPU primary tier", "cw", sub="pinned host memory"), step=1)
    f.add(box(470, 56, 232, 74, "二级层：fs / obj / p2p / kvcr", "cp", sub="只与 CPU 主层交换"), step=1)
    f.add(text(176, 48, "DMA 搬运", "ts td"), step=2)
    f.add(text(422, 48, "异步 I/O", "ts td"), step=2)
    f.add(arrow(160, 82, 212, 82, name, "i"), step=2)
    f.add(arrow(212, 106, 160, 106, name, "a"), step=2)
    f.add(arrow(410, 82, 466, 82, name, "i"), step=2)
    f.add(arrow(466, 106, 410, 106, name, "a"), step=2)
    f.add(frame(16, 148, 686, 86, "FSOffloadingSpec：直接存储（不经主机内存中转）"), step=3)
    f.add(box(34, 178, 130, 40, "GPU", "cb", size=12), step=3)
    f.add(arrow(168, 198, 300, 198, name, "i"), step=3)
    f.add(box(304, 178, 240, 40, "文件 / NVMe（GDS、hipFile）", "cw", size=12), step=3)
    f.add(text(560, 202, "fs/ 下 gds、hipfile", "ts td"), step=3)
    body, _ = paras(16, 260, [
        "谁碰字节：只有 OffloadingWorker 读写显存；manager 与 scheduler 只处理 key、块号与容量（vllm/v1/kv_offload/ARCHITECTURE.md）。",
        "开关：--kv-offloading-size <GiB> 才启用；--kv-offloading-backend 默认 native，也可 lmcache（vllm/config/cache.py:447-456，arg_utils.py:1506）。",
        "传输单位 chunk = 一个块（或 blocks_per_chunk 个块）；块在 GPU 算完才存，命中时整块升回 GPU，与计算异步重叠。",
        "限制：OffloadingConnector 目前只支持 CUDA / ROCm / XPU；worker 跨多节点的引擎不支持二级层，启动即报错（docs/features/kv_offloading_usage.md）。",
    ])
    f.add(body, step=4)
    f.save(OUT, anim=True)


def kv_advanced_offload_budget():
    name = "kv-advanced-offload-budget"
    layers, kvh, hd, chunk = 32, 8, 128, 64
    kv_bytes = chunk * layers * kvh * hd * 2 * 2
    weights = 8e9 * 2
    bw_hbm, bw_pcie = 3.35e12, 25e9
    t_load = kv_bytes / bw_pcie * 1e3
    t_w = weights / bw_hbm * 1e3
    t_c = 2 * 8e9 * chunk / 300e12 * 1e3
    t_re = max(t_w, t_c)
    ctx = 131072
    kv_full = ctx * layers * kvh * hd * 2 * 2
    t_full = kv_full / bw_pcie * 1e3
    f = Fig(name, 720, 360, "卸载值不值：64 token 的 KV 搬运 vs 重新预填充")
    f.add(text(20, 26, "示例：8B 稠密、32 层、8 KV 头、头维 128、fp16；HBM 3.35 TB/s，PCIe 有效 25 GB/s", "tb"), step=0)
    f.add(text(20, 46, f"一个 64-token 块 KV = {kv_bytes / 1024**2:.0f} MiB；重算要读 16 GB 权重（{weights / 1e9:.0f} GB）", "ts td"), step=0)
    scale, x0 = t_re, 230
    wmax = 360
    y1 = 86
    f.add(text(16, y1 + 20, "载入 8 MiB KV", "ts tb"), step=1)
    f.add(rect(x0, y1, t_load / scale * wmax, 28, "ca", 3), step=1)
    f.add(text(x0 + t_load / scale * wmax + 8, y1 + 20, f"{t_load:.2f} ms", "ts td"), step=1)
    y2 = 130
    f.add(text(16, y2 + 20, "重算 64 token", "ts tb"), step=2)
    f.add(rect(x0, y2, t_re / scale * wmax, 28, "cw", 3), step=2)
    f.add(text(x0 + wmax + 8, y2 + 20, f"{t_re:.1f} ms", "ts td"), step=2)
    body, _ = paras(16, 196, [
        f"为什么重算贵：64 个 token 的 prefill 不论多短，都要把 16 GB 权重从 HBM 读一遍（{t_w:.1f} ms）；计算只有 {t_c:.1f} ms（按 300 TFLOP/s 有效算力），所以重算时间由权重读带宽决定。",
        "搬运便宜的前提：这 8 MiB 是已经算好的 KV，读 8 MiB 比读 16 GB 权重少四个数量级的数据量；代价是主机内存容量、PCIe 争用与前缀命中率。",
        f"但长前缀不能整段搬：同模型一条 128K 请求的 KV 是 {kv_full / GIB:.1f} GiB，按 25 GB/s 要 {t_full:.0f} ms；只能按块流式载，与计算重叠并把命中长度当作上限控制（max_load_tokens）。",
        "数字为量级估算（有效算力 300 TFLOP/s、有效 PCIe 25 GB/s 是假设值），复算代码见本页正文。",
    ])
    f.add(body, step=3)
    f.save(OUT, anim=True)


def kv_advanced_cacheblend():
    name = "kv-advanced-cacheblend"
    f = Fig(name, 720, 384, "CacheBlend：复用全部块，只重算少量 KV 偏离大的 token")
    f.add(text(20, 26, "RAG 输入：预计算好各文档的 KV，但文档块之间需要交叉注意力", "tb"), step=0)
    blocks = [("系统提示 P", 80, 110, "c0"), ("文档 A", 200, 150, "cb"), ("文档 B", 360, 150, "cw"), ("问题 Q", 520, 100, "ca")]
    for lab, x, w, cls in blocks:
        f.add(rect(x, 46, w, 32, cls, 3) + text(x + w / 2, 67, lab, "ts", "m"), step=1)
    body, cy = paras(16, 108, [
        "① 朴素复用：把 A、B 的预计算 KV 直接拼起来，跳过 prefill；但 A、B 的 KV 没和前文做过交叉注意力，质量会掉。",
        "② CacheBlend：全部块都复用，逐层挑出少量「KV 偏离大」的 token 重算它们的 KV（下图高亮格），用重算值更新复用值。",
    ])
    f.add(body, step=2)
    y = 166
    f.add(text(16, y - 6, "重算位置示意（一格一个 token）", "ts td"), step=3)
    recomp = {2, 3, 9, 12, 13, 19, 20, 26, 31}
    for i in range(36):
        cls = "ca" if i in recomp else "cb"
        f.add(rect(40 + i * 17, y, 13, 18, cls, 2), step=3)
    f.add(legend(40, y + 36, [("cb", "复用预计算 KV"), ("ca", "本层重算这少量 token")], gap=180), step=3)
    yt = 232
    f.add(text(16, yt - 6, "流水：重算与 KV 读取重叠", "ts td"), step=4)
    f.add(rect(120, yt, 260, 20, "cw", 3) + text(250, yt + 14, "读取 / 搬运复用的 KV 块", "ts", "m"), step=4)
    f.add(rect(220, yt + 24, 120, 20, "ca", 3) + text(280, yt + 38, "重算少量 token", "ts", "m"), step=4)
    body, _ = paras(16, 304, [
        "论文口径：相对「整段重新 prefill」，TTFT 降 2.2–3.3×、吞吐升 2.8–5×，生成质量不下降（3 个开源 LLM × 4 个数据集，arXiv 2405.16444 摘要）。",
        "vLLM 侧：核心仓不实现 CacheBlend；LMCache 集成的 enable_blending 走 LMCBlenderBuilder（vllm/distributed/kv_transfer/kv_connector/v1/lmcache_integration/vllm_v1_adapter.py:17, 509, 620-623, 868-872）。",
        "什么时候别用：没有多块融合需求（纯前缀命中更便宜）、要求逐字精确复现、或重算本来就很便宜时。",
    ])
    f.add(body, step=5)
    f.save(OUT, anim=True)


# ------------------------------------------------------------ attention-kernels


def attention_kernels_hbm_traffic():
    name = "attention-kernels-hbm-traffic"
    N, d, H = 8192, 128, 32
    std_gb = 8 * N * N * H / 1e9
    br = 128
    fa_gb = 4 * N * N * d * H / br / 1e9
    flops = 2 * N * N * d * H / 1e12
    bw = 3.35e12
    f = Fig(name, 720, 396, "标准注意力把 S、P 写回 HBM；FlashAttention 只在 SRAM 里流动")
    f.add(text(20, 26, "N=8192、d=128、32 头、fp16：把 S/P 物化到 HBM 要多搬多少字节", "tb"), step=0)
    f.add(frame(14, 42, 692, 104, "标准实现：S、P 各写一次读一次"), step=1)
    labs = [("Q,K,V", "cb"), ("QKᵀ", "cb"), ("写 S", "cw"), ("softmax", "cw"), ("写 P", "cw"), ("P·V", "cb"), ("O", "ca")]
    for i, (lab, cls) in enumerate(labs):
        x = 40 + i * 92
        f.add(box(x, 72, 78, 38, lab, cls, size=12), step=1)
        if i:
            f.add(arrow(x - 14, 91, x - 1, 91, name, "i"), step=1)
    f.add(text(40, 130, "每层 HBM 往返：8·N²·H 字节（S 与 P 各 2 次 × 2 字节）", "ts td"), step=1)
    f.add(frame(14, 160, 692, 104, "FlashAttention：S、P 只在 SRAM 存活，O 只写回一次"), step=2)
    labs2 = [("Q 块驻留 SRAM", "cb"), ("K,V 块流式读入", "cw"), ("online softmax\n+ 累加 O", "ca"), ("O 写回一次", "ca")]
    for i, (lab, cls) in enumerate(labs2):
        x = 32 + i * 168
        f.add(box(x, 190, 150, 40, lab, cls, size=11.5), step=2)
        if i:
            f.add(arrow(x - 18, 210, x - 1, 210, name, "i"), step=2)
    f.add(text(32, 250, "每层只读 Q、K、V（K/V 按 Q 块重读 N/Br 次）与写 O", "ts td"), step=2)
    body, _ = paras(16, 288, [
        f"字节账：标准 {std_gb:.1f} GB/层；分块后 K/V 重读 {fa_gb:.1f} GB/层（Br=128），约 {std_gb / fa_gb:.1f}× 差距。",
        f"按 3.35 TB/s 折算：标准 {std_gb * 1e9 / bw * 1e3:.1f} ms、分块 {fa_gb * 1e9 / bw * 1e3:.1f} ms。",
        f"算力账：因果注意力约 2·N²·d·H = {flops:.2f} TFLOP；按 300 TFLOP/s 有效算力要 {flops / 0.3:.1f} ms。搬 8.6 GB 的 2.6 ms 与算的 1.8 ms 基本同量级，所以内核要能重叠。",
        f"算术强度 = {flops * 1e12 / (fa_gb * 1e9):.0f} FLOP/字节，远低于 H100 拐点（≈989 TFLOPS ÷ 3.35 TB/s ≈ 295）→ 注意力仍是带宽受限，这就是分块与 SRAM 复用的全部动机。",
        "Br 越大重读越少但 SRAM 放不下；Br=128 只是示例，实际值由内核按头维、架构与寄存器压力选定（fa3/fa4 各有一套）。",
    ])
    f.add(body, step=3)
    f.save(OUT, anim=True)


def attention_kernels_online_softmax():
    name = "attention-kernels-online-softmax"
    f = Fig(name, 720, 424, "在线 softmax：扫过 K/V 块，只维护 m、l、O 三个状态")
    f.add(text(20, 26, "一个 Q 块常驻 SRAM，依次读 KV 块；每块只更新 m、l、O 三个量", "tb"), step=0)
    for i in range(4):
        y = 58 + i * 50
        cls = "cw" if i == 0 else "cb"
        f.add(rect(24, y, 120, 38, cls, 3) + text(84, y + 24, f"KV 块 {i}", "ts", "m"), step=1)
    f.add(box(176, 158, 110, 46, "Q 块\n（SRAM）", "cb", size=12), step=1)
    f.add(arrow(232, 158, 232, 120, name, "i"), step=1)
    f.add(arrow(150, 98, 196, 170, name, "i"), step=1)
    f.add(frame(318, 48, 386, 216, "读入 KV 块 j 后的更新（对每行独立）"), step=2)
    f.add(lines(334, 82, [
        "S_j = Q·K_jᵀ × scale + mask",
        "m_new = max(m, rowmax(S_j))",
        "l_new = l·exp(m − m_new) + Σ exp(S_j − m_new)",
        "O_new = O·exp(m − m_new) + exp(S_j − m_new)·V_j",
        "",
        "初值：m = −∞，l = 0，O = 0（m_new 也用 rowmax 初始化）",
        "结束：输出 O / l；l 与 O 用的是同一个最大值基准",
    ], "ts td", "", 24), step=2)
    body, _ = paras(16, 292, [
        "为什么必须这样：整段 softmax 要先看到所有分数才能算分母，而 N×N 的分数矩阵在 HBM 里放不下；分块后每块只需要「当前最大值 m」和「配平后的和 l」。",
        "数学上完全等价（精确注意力，不是近似）：旧的 l、O 按旧最大值归一化，乘 exp(m_old − m_new) 就换算到新基准下，最后统一除以 l。",
        "数值更安全：全程用 m 做减法，避免 exp 溢出（fp32 下 exp(88) 就溢出）；反向传播只需存每行的 logsumexp，显存从 O(N²) 降到 O(N)。",
        "代价：每读一个 KV 块要对 O 乘一次 rescale；FA2 的改进之一就是把这次 rescale 做得更省（延迟到块边界/减少非 matmul 运算）。",
    ])
    f.add(body, step=3)
    f.save(OUT, anim=True)


def attention_kernels_generations():
    name = "attention-kernels-generations"
    f = Fig(name, 720, 432, "FlashAttention 1 → 2 → 3 的改进点与论文口径")
    f.add(text(20, 26, "四代内核的改动、指标口径与硬件前提（口径不同，不能横比）", "tb"), step=0)
    heads = [("版本", 16, 90), ("核心改动", 116, 250), ("论文口径（条件不同）", 376, 206), ("硬件前提", 588, 116)]
    for lab, x, w in heads:
        f.add(text(x, 56, lab, "ts tb"), step=0)
    rows = [
        ("FA1\n2022", "分块 + 在线 softmax，S/P 不物化；首次把 IO 复杂度写进分析", "GPT-2 1K 训练 3×；长程竞技场 1K–4K 2.4×；BERT-large 15%（相对 MLPerf 1.1 记录）", "任意 NVIDIA GPU", "cb"),
        ("FA2\n2023", "减少非 matmul FLOPs；单头内也切 Q 块提高占用；warp 间分工减少 shared memory 往返", "较 FA1 约 2×；A100 达理论峰值 50–73%；端到端训练 225 TFLOPs/s（72% MFU）", "Ampere 及以上", "cw"),
        ("FA3\n2024", "Hopper 异步：TMA + WGMMA、warp specialization、pingpong 交错 matmul 与 softmax；FP8 块量化 + 不相干处理", "H100 上较 FA2 1.5–2.0×；fp16 最高 740 TFLOPs/s（75%）；fp8 接近 1.2 PFLOPs/s；fp8 误差降 2.6×", "Hopper（SM90）", "ca"),
        ("FA4", "vLLM main 在 SM100 上的默认代际；论文未在本页核对", "—（未核实）", "Blackwell（SM100）", "cp"),
    ]
    y = 70
    for i, (ver, chg, num, hw, cls) in enumerate(rows):
        h = 76
        f.add(rect(16, y, 88, h, cls, 4) + lines(60, y + 30, ver.split("\n"), "ts tb", "m", 17), step=1 + i)
        cr = wrap(chg, 238, 11.5)
        f.add(lines(120, y + 18, cr, "ts td", "", 15), step=1 + i)
        nr = wrap(num, 196, 11.5)
        f.add(lines(380, y + 18, nr, "ts td", "", 15), step=1 + i)
        f.add(wrapped(592, y + 18, hw, 108, "ts td", "", 15), step=1 + i)
        y += h + 8
    f.add(text(16, 424, "选择逻辑（fa_utils.py:99-107）：SM90→FA3，SM100→FA4，其余→FA2；FA3 在 Blackwell 上被拒。", "ts td"), step=6)
    f.save(OUT, anim=True)


def attention_kernels_flashdecoding():
    name = "attention-kernels-flashdecoding"
    f = Fig(name, 720, 452, "FlashDecoding：解码时沿 KV 序列切段并行，再按 logsumexp 合并")
    f.add(text(20, 26, "解码一步只有 1 个 query：并行度 = batch × KV 头数，batch=1 时 GPU 大量空闲", "tb"), step=0)
    for i in range(8):
        x = 40 + i * 44
        f.add(rect(x, 46, 36, 26, "cb", 3) + text(x + 18, 64, f"h{i}", "ts", "m"), step=1)
    f.add(text(420, 64, "8 个 KV 头 → 8 个 CTA（H100 有 132 个 SM）", "ts td"), step=1)
    f.add(text(20, 104, "把 KV 按序列切成 S 段（视图，不搬数据）", "ts tb"), step=2)
    for i in range(4):
        x = 40 + i * 118
        cls = "cw" if i % 2 == 0 else "cb"
        f.add(rect(x, 116, 108, 30, cls, 3) + text(x + 54, 136, f"KV 段 {i}（8K）", "ts", "m"), step=2)
    f.add(text(514, 136, "… 直到 S=16 段", "ts td"), step=2)
    f.add(arrow(250, 150, 250, 178, name, "i"), step=3)
    f.add(box(112, 182, 296, 42, "每个 (头, 段) 算 partial：O_s 与 lse_s", "cw", size=12), step=3)
    f.add(arrow(260, 226, 260, 250, name, "i"), step=3)
    f.add(box(140, 254, 240, 42, "combine：按 lse 重缩放求和 → O", "ca", size=12), step=4)
    f.add(box(430, 182, 260, 114, "为什么还是精确的\n每个 partial 记录了该段的\n最大 logit 与归一化因子；\n合并就是在线 softmax 的外层\n（段间一次 rescale）", "cp", size=11.5), step=4)
    body, _ = paras(16, 320, [
        "并行度账：8 个 KV 头 × 16 段 = 128 个 CTA ≈ H100 的 132 个 SM。vLLM 的 Triton 统一注意力固定 NUM_PAR_SOFTMAX_SEGMENTS=16（triton_attn.py:59），SM120 上网格填不满时可切 64 段。",
        "llama.cpp 同类实现：flash_attn_ext_vec 用 blockIdx.y 沿 KV 切分（fattn-vec.cuh:285），再跑 flash_attn_combine_results（fattn.cu:93-167）。",
        "论文口径（FlashDecoding 博客）：对比 FlashAttention v2，注意力本身最高快 50×，端到端生成最高 8×（极长序列、小 batch；FlashAttention 2.2 起提供）。",
        "什么时候别用：大 batch × 多头已填满 GPU 时 split 只会多一次合并；段数 S 受 head 数与序列长度约束，短序列切不出足够工作量。",
    ])
    f.add(body, step=5)
    f.save(OUT, anim=True)


def attention_kernels_flashinfer_pos():
    name = "attention-kernels-flashinfer-pos"
    f = Fig(name, 720, 412, "FlashInfer 的定位：引擎与 GPU 之间的可定制注意力内核库")
    f.add(text(20, 26, "不同引擎需要同一套可配的内核：变长、分页、块稀疏、可进 CUDA Graph", "tb"), step=0)
    f.add(box(30, 46, 660, 38, "推理引擎：SGLang / vLLM / MLC-Engine", "cb", size=12.5), step=0)
    f.add(frame(14, 96, 692, 154, "FlashInfer（论文 2501.01005）"), step=1)
    cells = [
        ("可定制模板\n+ JIT 编译", "cb"),
        ("块稀疏 / 可组合\nKV 格式", "cw"),
        ("负载均衡调度\n兼容 CUDA Graph", "cp"),
        ("prefill / decode\nplan + wrapper", "ca"),
    ]
    for i, (lab, cls) in enumerate(cells):
        f.add(box(28 + i * 170, 128, 150, 62, lab, cls, size=11.5), step=1 + i)
    f.add(box(30, 266, 660, 38, "GPU：Hopper / Blackwell（含 trtllm-gen、XQA、NVFP4 路径）", "c0", size=12), step=5)
    f.add(arrow(360, 84, 360, 96, name, "i"), step=5)
    f.add(arrow(360, 250, 360, 266, name, "i"), step=5)
    body, _ = paras(16, 328, [
        "在 vLLM 里：flashinfer.py 接 wrapper、trtllm_batch_decode_with_kv_cache 与 XQA decode（flashinfer.py:17-27）；KV 布局与量化格式（含 NVFP4）由后端声明。",
        "论文口径：对比编译器后端 ITL 降 29–69%；长上下文延迟降 28–30%；并行生成提速 13–17%（2501.01005 摘要）。",
        "代价：多一层 JIT 编译与版本绑定（NVFP4 MLA 甚至要求 CUDA 13.4+ 与 FlashInfer 源码）；批不变性未声明（见 attention-backends 页）。",
    ])
    f.add(body, step=6)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- mla-dsa


def mla_dsa_structure():
    name = "mla-dsa-structure"
    f = Fig(name, 720, 448, "MLA：KV 压成潜变量 c_KV 与解耦 RoPE 键 k^R")
    f.add(text(20, 26, "MLA 的 cache = [c_KV(512) | k^R(64)] = 576 个数 / token / 层，与头数无关", "tb"), step=0)

    def chain(y, items):
        xs = (16, 150, 276, 432, 578)
        ws = (118, 110, 140, 130, 126)
        for (lab, cls), x, w in zip(items, xs, ws):
            f.add(box(x, y, w, 54, lab, cls, size=11.5), step=1)
        for i, x in enumerate((134, 260, 416, 562)):
            f.add(arrow(x, y + 27, x + 15, y + 27, name, "i"), step=1)

    f.add(text(16, 44, "压缩路径", "ts tb"), step=0)
    chain(52, [("隐藏状态 h_t\n(d=7168)", "cb"), ("W^DKV\n7168→512", "c0"),
               ("c_KV 512 维\n写入 cache", "ca"), ("W^UK / W^UV\n推理时不物化", "c0"),
               ("每头 K^C, V^C\n128 头 × 128", "cw")])
    f.add(text(16, 118, "解耦 RoPE", "ts tb"), step=0)
    chain(126, [("h_t", "cb"), ("W^KR\n7168→64", "c0"),
                ("k^R 64 维\n所有头共享", "cw"), ("拼到每头 QK\n的 64 维", "c0"),
                ("RoPE 只加这 64 维\n可被吸收", "cp")])
    f.add(box(16, 198, 64, 44, "h_t", "cb", size=12), step=2)
    f.add(arrow(80, 220, 90, 220, name, "i"), step=2)
    f.add(box(94, 198, 150, 44, "W^DQ → c_Q 1536", "cb", size=11.5), step=2)
    f.add(arrow(244, 220, 254, 220, name, "i"), step=2)
    f.add(box(258, 198, 200, 44, "W^UQ → 128 头 × (128+64)", "cb", size=11.5), step=2)
    f.add(text(474, 214, "Query 侧也压缩成 c_Q（1536 维）", "ts td"), step=2)
    f.add(text(474, 236, "查询不缓存，只影响算力", "ts td"), step=2)
    body, _ = paras(16, 262, [
        "缓存账：576 个数 ÷ (2 × 128) = 2.25 个 GQA 组。DeepSeek-V2 论文表 1 写成 (d_c + d_h^R)·l ≈ 9/2·d_h·l，并称它「只有 2.25 组 GQA 的 KV，却强于 MHA」；V2 摘要给出的 93.3% 降幅是相对 DeepSeek 67B 的整模型口径，这里不拿它复算。",
        "吸收（absorbed）形式：把 W^UK 折进 q 侧（q_nope 与 W^UK 相乘后变成对 512 维 latent 的点积），把 W^UV 折进输出投影 → 注意力直接以 MQA 方式读 512 维 latent，再补 64 维 RoPE 的得分。",
        "于是每个 token 每层只需读一份 (c_KV, k^R)，128 个头共用；省下的是 KV 读字节，代价是查询侧多一次展开（算力）与内核必须原生支持 576 维布局。",
    ])
    f.add(body, step=3)
    f.save(OUT, anim=True)


def mla_dsa_bytes():
    name = "mla-dsa-bytes"
    rows = [
        ("MHA 128 头 bf16", 65536, "65,536 B（截断 ×16）", "c0", True),
        ("GQA-8 bf16", 4096, "4096 B · 1.00×", "cb", False),
        ("MLA bf16（576 元素）", 1152, "1152 B · 0.28×", "ca", False),
        ("MLA fp8", 576, "576 B · 0.14×", "ca", False),
        ("MLA nvfp4 + RoPE fp8", 352, "352 B · 0.086×", "cp", False),
    ]
    f = Fig(name, 720, 356, "MLA 与 MHA/GQA 的每 token 每层 KV 字节对比")
    f.add(text(20, 26, "同一几何（128 头、头维 128、潜维 512、RoPE 64、bf16 除标注外）", "tb"), step=0)
    maxb, x0, maxw = 4096, 214, 280
    for i, (lab, b, val, cls, clipped) in enumerate(rows):
        y = 66 + i * 38
        f.add(text(16, y + 18, lab, "ts tb"), step=1 + i)
        w = maxw if clipped else max(14, b / maxb * maxw)
        f.add(rect(x0, y, w, 26, cls, 3), step=1 + i)
        tx = x0 + w + 8 if not clipped else x0 + w - 180
        f.add(text(tx, y + 18, val, "ts td"), step=1 + i)
    gi = 61 * 131072
    vals = [("GQA-8 bf16", 4096), ("MLA bf16", 1152), ("MLA fp8", 576), ("NVFP4", 352)]
    calc = "；".join(f"{n} {nb * gi / GIB:.1f} GiB" for n, nb in vals)
    body, _ = paras(16, 276, [
        f"128K token × 61 层（每条请求）：{calc}。MLA 把 KV 容量压到 GQA-8 的 28%；再叠 fp8 或 NVFP4 才是 14% / 8.6%。",
        "NVFP4 的 352 B 可复算：512 × 4 bit = 256 B，每 16 值一个 e4m3 scale = 32 B，64 维 RoPE 存 fp8 = 64 B → 352 B（docs/features/quantization/quantized_kvcache.md），比 fp8 的 576 B 容量再 ×1.64。",
    ])
    f.add(body, step=7)
    f.save(OUT, anim=True)


def mla_dsa_indexer():
    name = "mla-dsa-indexer"
    f = Fig(name, 720, 470, "DSA：闪电索引器给每个 query 选 top-2048 key，核心注意力只看选中项")
    f.add(text(20, 26, "DeepSeek-V3.2-Exp：MLA 不变，加一个 64 头 × 128 维的索引器（FP8）", "tb"), step=0)
    f.add(box(16, 48, 124, 46, "c_Q 1536\nquery 潜变量", "cb", size=11.5), step=1)
    f.add(arrow(140, 71, 152, 71, name, "i"), step=1)
    f.add(box(156, 48, 148, 46, "q^I：64 头 × 128", "cw", size=11.5), step=1)
    f.add(box(16, 106, 124, 46, "h_t", "cb", size=11.5), step=1)
    f.add(arrow(140, 129, 152, 129, name, "i"), step=1)
    f.add(box(156, 106, 220, 46, "k^I：1 个共享键 128 维\nLayerNorm + RoPE", "cw", size=11.5), step=1)
    f.add(arrow(304, 71, 392, 86, name, "w"), step=2)
    f.add(arrow(376, 129, 392, 116, name, "w"), step=2)
    f.add(box(394, 48, 166, 104, "Hadamard 旋转\n+ FP8 量化\nscore = Σ w·ReLU(q·k)", "cp", size=11.5), step=2)
    f.add(arrow(556, 100, 568, 100, name, "i"), step=2)
    f.add(box(570, 48, 134, 104, "加因果 mask\ntop-k 2048", "ca", size=11.5), step=2)
    f.add(arrow(637, 152, 637, 178, name, "a"), step=3)
    f.add(box(16, 180, 688, 40, "每个 query 选出 2048 个 key 的下标；128 个注意力头共用同一组下标（head-uniform）", "cw", size=11.5), step=3)
    f.add(arrow(360, 220, 360, 238, name, "i"), step=4)
    f.add(box(16, 240, 240, 50, "MLA cache：576 维 / token", "cb", size=11.5), step=4)
    f.add(arrow(256, 265, 276, 265, name, "i"), step=4)
    f.add(box(280, 240, 250, 50, "核心注意力只读选中的 2048 个 key", "ca", size=11.5), step=4)
    f.add(arrow(530, 265, 544, 265, name, "i"), step=4)
    f.add(box(548, 240, 156, 50, "输出", "c0", size=12), step=4)
    body, _ = paras(16, 316, [
        "索引器 cache：每 token 每层 128 个 FP8 值 + 1 个 fp32 scale（head_dim // 128）≈ 132 B，是 MLA bf16（1152 B）的 11%；MLA cache 仍按 576 维/token 增长 —— DSA 让「读」稀疏，没让「存」稀疏。",
        "选择 head-uniform 的原因：64 路打分在 top-k 前就求和，128 个头读同一组 2048 个 key，所以每个选中的 latent 只搬一次；若按头各选各的，读流量会放大上百倍。",
        "来源：DeepSeek-V3.2-Exp 的 inference/model.py（indexer.forward）、config_671B_v3.2.json；vLLM 的 indexer.py 与 sparse MMA 后端见 mla-dsa-kernels 图。",
    ])
    f.add(body, step=5)
    f.save(OUT, anim=True)


def mla_dsa_breakeven():
    name = "mla-dsa-breakeven"
    c_main = 128 * (128 + 64 + 128)
    c_idx = 64 * 128
    k = 2048
    Tmax = 131072

    def dense(T):
        return T * c_main

    def dsa(T):
        return T * c_idx + min(T, k) * c_main

    f = Fig(name, 720, 468, "DSA 的开销模型：索引器仍是 O(T)，交叉点约 2.6k token")
    f.add(text(20, 26, "每层每 query 的 MACs：密集 = T·c_main；DSA = T·c_idx + min(T,2048)·c_main", "tb"), step=0)
    x0, y0, w, h = 64, 66, 300, 180

    def xt(T):
        return x0 + math.log2(T / 2048) / 6 * w

    def yt(v):
        return y0 + h - v * h

    f.add(axes(x0, y0, w, h, xticks=[(0, "2k"), (2 / 6, "8k"), (4 / 6, "32k"), (1, "128k")],
               yticks=[(0.25, "0.25"), (0.5, "0.5"), (0.75, "0.75"), (1.0, "1")]), step=1)
    f.add(text(x0 + w / 2, y0 + h + 36, "上下文长度 T（log）", "ts td", "m"), step=1)
    f.add(text(x0 - 48, y0 - 10, "相对开销（密集 128K = 1）", "ts tb"), step=1)
    Ts = [2048 * (2 ** (i / 24)) for i in range(25)]
    pts_d = [(xt(T), yt(dense(T) / dense(Tmax))) for T in Ts]
    pts_s = [(xt(T), yt(dsa(T) / dense(Tmax))) for T in Ts]
    f.add(polyline(pts_d, "va"), step=2)
    f.add(polyline(pts_s, "vb"), step=3)
    Tcross = k * c_main / (c_main - c_idx)
    f.add(dot(xt(Tcross), yt(dense(Tcross) / dense(Tmax)), "dotc", 4), step=3)
    f.add(text(xt(Tcross) + 8, yt(dense(Tcross) / dense(Tmax)) - 10, f"交叉 ≈ {Tcross / 1000:.1f}k", "ts td"), step=3)
    f.add(legend(x0, y0 + h + 62, [("va", "密集 O(T)"), ("vb", "DSA：O(T) 索引 + O(k) 核心")], gap=156), step=4)
    lines_r = []
    for T in (8192, 32768, 131072):
        lines_r.append(f"T={T // 1024}k：密集 {dense(T) / dense(Tmax):.3f}，DSA {dsa(T) / dense(Tmax):.3f} → 省 {dense(T) / dsa(T):.1f}×")
    lines_r.append(f"渐近上限：c_main / c_idx = {c_main / c_idx:.0f}×")
    lines_r.append("（T 远大于 k 后，索引器的线性项主导）")
    f.add(lines(402, 84, lines_r, "ts td", "", 22), step=4)
    f.add(text(402, 206, f"c_main = 128×(128+64+128) = {c_main:,}", "ts td"), step=4)
    f.add(text(402, 228, f"c_idx = 64×128 = {c_idx:,}", "ts td"), step=4)
    body, _ = paras(16, 330, [
        f"交叉点：T ≈ k·c_main/(c_main − c_idx) ≈ 2048 × 1.25 = {Tcross:,.0f} token；短于它时 top-k 覆盖全部前文，索引器是纯开销。",
        "读清「省 64×」的口径：核心注意力对每个 query 只算 2048 个 key（128K 时比密集少 64×），但索引器仍要扫全部 T 个 key 的 128 维打分，所以总 FLOPs 只省 4.6×（128K）。",
        "访存更划算：索引器读 128 B/token（FP8），核心注意力读 2048×1152 B；128K 处 KV 读流量约为密集的 1/8（量级估计，未计 top-k 排序与页表开销）。",
        "结论：DSA 的收益随上下文变长而上升；中等长度（8–16K）只有 2–3×，要等 32K 以上才明显。",
    ])
    f.add(body, step=5)
    f.save(OUT, anim=True)


def mla_dsa_kernels():
    name = "mla-dsa-kernels"
    f = Fig(name, 720, 452, "MLA 的稠密与稀疏后端：内核要迁就 576 维布局与 index_topk")
    f.add(text(20, 26, "vLLM main 的 vllm/v1/attention/backends/mla/（26 个文件）分成两族", "tb"), step=0)
    f.add(frame(14, 44, 342, 264, "稠密 MLA 后端"), step=1)
    f.add(frame(368, 44, 338, 264, "稀疏 MLA / DSA 相关"), step=1)
    left = [
        ("FlashMLA（flashmla.py）", "块大小固定 64；KV dtype：auto / fp16 / bf16 / fp8"),
        ("FlashAttn MLA（flashattn_mla.py）", "块 = MultipleOf(16)；KV 只支持 fp16 / bf16"),
        ("FlashInfer MLA / Triton MLA / CUTLASS MLA", "各后端自行声明块大小与 KV 格式"),
        ("AITER MLA（ROCm）等平台分叉", "按硬件后端分别维护"),
    ]
    right = [
        ("FlashMLA Sparse（flashmla_sparse.py:181）", "稀疏 MLA：只读选中的 key"),
        ("FlashAttn MLA Sparse\n（flashattn_mla_sparse.py:41）", "FA4 路径要求 index_topk % 128 == 0"),
        ("FlashInfer MLA Sparse\n（flashinfer_mla_sparse.py）", "SM120 路径要求 index_topk=2048"),
        ("索引器：indexer.py:223 DeepseekV32IndexerBackend", "fused_mqa_topk；V4.1 走 sparse_indexer.py"),
    ]
    for col, rows in enumerate((left, right)):
        bx = 28 if col == 0 else 382
        for i, (nm, sub) in enumerate(rows):
            y = 76 + i * 56
            nm_lines = nm.split("\n")
            f.add(lines(bx, y, nm_lines, "ts tb", "", 15), step=2 + i)
            f.add(wrapped(bx, y + 18 + (len(nm_lines) - 1) * 15, sub, 312, "ts td", "", 15), step=2 + i)
    body, _ = paras(16, 332, [
        "MLA 内核与普通注意力内核不通用：cache 是 576 维（512 潜 + 64 RoPE），内核按 absorbed 形式做「对 latent 的 MQA」并单独加 RoPE 项；块大小与 KV 量化 dtype 由每个后端自己声明。",
        "DSA 把工作拆成两条链：索引器内核打分 + top-k，稀疏 MLA 内核只算选中的 key；模型配置的 index_topk / index_n_heads / index_head_dim 会直接变成后端的启动期约束。",
        "不匹配就启动失败：例如 FlashInfer MLA Sparse 的 SM120 路径要求 index_topk=2048（flashinfer_mla_sparse.py:271-274），FA4 稀疏要求 index_topk 是 128 的倍数（flashattn_mla_sparse.py:326）。",
    ])
    f.add(body, step=7)
    f.save(OUT, anim=True)


# ------------------------------------------------------------- quant-algos


def quant_algos_error_shape():
    name = "quant-algos-error-shape"
    f = Fig(name, 720, 416, "量化误差：步长、离群与分组")

    def cls_fn(r, c):
        return "cw" if c in (0, 7) else "c0"

    f.add(text(20, 26, "量化误差 = 步长 × 敏感度：离群通道既决定步长又最敏感", "tb"), step=0)
    f.add(grid(24, 62, 8, 16, 16, 16, cls_fn=cls_fn, gap=3), step=1)
    f.add(text(24, 216, "列 = 输入通道；高亮列激活幅度大", "ts td"), step=1)
    txt = [
        "对称 int 量化：step = amax / (2^(b−1) − 1)",
        "最大相对误差 = 1 / (2^(b−1) − 1)",
        "b=4 → 14.3%；b=8 → 0.79%",
        "FP8 E4M3：3 位尾数，相对步长 2^-3 → 6.25%",
        "离群：激活按输入通道集中（SmoothQuant）",
        "显著权重通道由激活幅度决定（AWQ）",
        "分组：group-128 每 128 权重一个 scale，",
        "  尺度开销 16 bit / 128 ≈ 0.125 bit/权重",
    ]
    f.add(lines(344, 78, txt, "ts td", "", 24), step=2)
    body, _ = paras(16, 256, [
        "一个 scale 决定一个步长：4-bit 时即便最理想分布，相对误差也有 14.3%；而 Transformer 的输出误差 ≈ 权重误差 × 该输入通道的激活幅度 × 输出通道数——所以「哪些权重错得起」由激活决定。",
        "三种方法处理同一个乘积：GPTQ 用二阶信息把每列误差摊给后面的列；AWQ 给显著通道乘 s>1 让它们的步长变小；SmoothQuant 先把激活的通道离群除到权重上，再让两者都能用 8-bit。",
        "什么时候没救：某层若存在 >100× 的极端离群，per-tensor 的 scale 怎么调都覆盖不了——只能换格式（FP8/分块）或把该层留高精度。",
    ])
    f.add(body, step=3)
    f.save(OUT, anim=True)


def quant_algos_gptq_loop():
    name = "quant-algos-gptq-loop"
    cq = 2

    def cols(r, c):
        if c < cq:
            return "c0"
        return "cw" if c == cq else "cb"

    f = Fig(name, 720, 432, "GPTQ：一列一列量化，用 Hessian 逆把误差摊给后面的列")
    f.add(text(20, 26, "逐层最小化 ‖W X − Ŵ X‖²：第 q 列量化完，立刻用还没量化的列抵消它的误差", "tb"), step=0)
    f.add(grid(24, 78, 4, 12, 24, 24, cls_fn=cols, gap=3), step=1)
    f.add(legend(24, 210, [("c0", "已量化"), ("cw", "当前列 q"), ("cb", "待更新")], gap=128), step=1)
    f.add(lines(24, 240, ["每量化一列，就把它的误差按 H⁻¹ 摊给后面所有列；", "越往后误差越小，最后几列几乎免费。"], "ts td", "", 18), step=2)
    formula = [
        "目标：min ‖W X − Ŵ X‖²",
        "H = 2 X Xᵀ（加 λI 阻尼，防奇异）",
        "δ_q = (w_q − quant(w_q)) / [H⁻¹]_qq",
        "W[:, q+1:] ← W[:, q+1:] − δ_q · H⁻¹[q, q+1:]",
        "块处理：每 128 列一块 + Cholesky 分解 H⁻¹，",
        "  避免每列重复求逆",
        "act-order：按激活方差从大到小排序列",
        "  （desc_act=True），推理时按同序还原",
    ]
    f.add(lines(352, 80, formula, "ts td", "", 24), step=3)
    body, _ = paras(16, 300, [
        "论文口径：175B 参数模型约 4 GPU 小时量化到 3 或 4 bit，相对未压缩基线「可忽略」的精度损失；极端 2-bit 下也能给出合理精度（arXiv 2210.17323 摘要）。",
        "代价：需要校准集收集每层输入 X 与 H；层与层之间有依赖（前一层的输出分布决定后一层的 X），必须逐层前向；act-order 让列顺序依赖校准数据，推理内核要按同样顺序重排。",
        "vLLM 侧：auto_gptq.py:104 的 AutoGPTQConfig 只接受 (4, sym) 与 (8, sym)，权重打包进 int32（pack_factor=32//bits）；加载期选 Marlin（kernels/linear/mixed_precision/marlin.py，最低算力 7.5）。",
    ])
    f.add(body, step=4)
    f.save(OUT, anim=True)


def quant_algos_awq_smoothquant():
    name = "quant-algos-awq-smoothquant"
    f = Fig(name, 720, 420, "AWQ 与 SmoothQuant：两种等价的尺度变换")
    f.add(text(20, 26, "都不训练、都不改模型函数：只是把「谁承担量化难度」重新分配", "tb"), step=0)
    f.add(frame(14, 44, 342, 220, "AWQ：保护约 1% 显著通道"), step=1)
    f.add(frame(368, 44, 338, 220, "SmoothQuant：把激活离群搬到权重"), step=1)
    lw = [
        "· 不是所有通道同等重要",
        "· 重要通道由激活幅度识别",
        "· 等价变换：W·diag(s) 与 diag(s)⁻¹·X",
        "  显著通道乘 s > 1，步长变小",
        "· 不做混合精度（硬件不友好）",
        "· 不做反向传播，不依赖重建",
        "· 论文：保护约 1% 即可大幅降误差",
        "· TinyChat：移动/桌面 >3× vs HF FP16",
        "· 70B Llama-2 可放上移动 GPU",
    ]
    rw = [
        "· 激活难量化：离群按输入通道集中",
        "· 权重好量化：分布平滑",
        "· s_j = max|X_j|^α / max|W_j|^(1−α)",
        "· Y = (X·diag(s)⁻¹)(diag(s)·W)",
        "· α≈0.5：把难度从激活移给权重",
        "· 免训练；W8A8 INT8 覆盖所有矩阵乘",
        "· 论文：最高 1.56× 加速、2× 显存降",
        "· 530B 可在单节点服务",
        "· 落地：llm-compressor SmoothQuant",
    ]
    f.add(lines(28, 76, lw, "ts td", "", 20), step=2)
    f.add(lines(382, 76, rw, "ts td", "", 20), step=2)
    body, _ = paras(16, 288, [
        "AWQ 移动的是通道尺度：s 由离线激活统计（每输入通道的平均幅度）确定，网格搜一个 α；权重乘 s、激活除 s，数学上等价，但显著通道的有效步长变小。",
        "SmoothQuant 移动的是「激活 vs 权重」之间的难度：s_j 由两者逐通道最大值一起定，α 在 0 与 1 之间取舍；目标是让激活与权重都能用 INT8，所以预填充算力才可能受益。",
        "什么时候别用：激活离群 >100× 时先考虑 FP8/分块格式；group-128 量化已经够准时 AWQ 的搜索收益有限；SmoothQuant 需要校准，对 MoE 专家层与 LayerNorm 折入要单独验证。",
    ])
    f.add(body, step=3)
    f.save(OUT, anim=True)


def quant_algos_fp8_grid():
    name = "quant-algos-fp8-grid"
    f = Fig(name, 720, 440, "FP8 两种格式与硬件前提")
    f.add(text(20, 26, "E4M3 精度高、范围小；E5M2 范围大、精度低；两者都要 scale", "tb"), step=0)

    def bits(y, layout):
        x = 24
        for kind in layout:
            cls = {"S": "c0", "E": "cw", "M": "cb"}[kind]
            f.add(rect(x, y, 26, 24, cls, 2) + text(x + 13, y + 17, kind, "ts", "m"), step=1)
            x += 28

    f.add(text(24, 58, "E4M3（1+4+3）", "ts tb"), step=1)
    bits(66, "SEEEMMMM")
    f.add(text(280, 76, "范围 ±448；相对步长 2⁻³ = 12.5%（最大舍入 6.25%）", "ts td"), step=2)
    f.add(text(24, 130, "E5M2（1+5+2）", "ts tb"), step=1)
    bits(138, "SEEEEEM")
    f.add(text(280, 148, "范围 ±57,344；相对步长 2⁻² = 25%（最大舍入 12.5%）", "ts td"), step=2)
    f.add(box(24, 188, 330, 48, "缩放：per-tensor / per-token\n128×128 分块 / MX 1×32（E8M0）", "cp", size=11), step=3)
    f.add(box(366, 188, 338, 48, "FP8 W8A8 张量核：SM ≥ 8.9\n（Ada、Hopper、Blackwell）", "ca", size=11.5), step=3)
    body, _ = paras(16, 262, [
        "NVIDIA：FP8 W8A8 需计算能力 ≥ 8.9（Ada、Hopper、Blackwell）；Ampere / Turing 没有 FP8 张量核（docs/features/quantization/llm_compressor/fp8.md:4,16）。",
        "AMD：MI300 系用 fp8_fnuz 格式，vLLM 把 KV scale 乘 2 换算（kv_cache.py:115）。",
        "Hopper + FA3 的 FP8 KV：Q 也被量化成 FP8，不止 K/V（docs/features/quantization/quantized_kvcache.md）。",
        "MXFP8：w8a8 仅 SM100+，其余 GPU 回退到 w8a16（docs/features/quantization/online.md:65）。",
        "NVFP4 KV：需 FLASHINFER_MLA + SM100/103 + FlashInfer 0.7.4+ 与 CUDA 13.4+（quantized_kvcache.md）。",
    ])
    f.add(body, step=4)
    f.save(OUT, anim=True)


def quant_algos_selection():
    name = "quant-algos-selection"
    f = Fig(name, 720, 436, "量化选型：先看瓶颈，再看硬件，最后用精度验证闭环")
    f.add(text(20, 26, "同一张卡没有「最好」的量化：瓶颈与精度预算一起决定", "tb"), step=0)
    f.add(box(16, 48, 150, 44, "瓶颈在哪？", "cw", size=12.5), step=0)
    rows = [
        ("解码带宽受限", "ca", "W4A16：GPTQ / AWQ", "cb", "Marlin（SM ≥ 7.5）", "c0", 108),
        ("预填充算力受限", "ca", "W8A8：INT8 / FP8", "cp", "INT8: Turing+\nFP8: SM≥8.9", "c0", 166),
        ("只有 CPU / 边缘", "cp", "W4A8 INT8（Arm）或 llama.cpp 块量化", "cw", None, "c0", 224),
    ]
    for lab, c1, mid, c2, right, c3, y in rows:
        f.add(arrow(166, 66, 184, y + 22, name, "w"), step=1)
        f.add(box(184, y, 150, 44, lab, c1, size=11.5), step=1)
        f.add(arrow(334, y + 22, 348, y + 22, name, "i"), step=1)
        if right:
            f.add(box(350, y, 150, 44, mid, c2, size=11.5), step=2)
            f.add(arrow(500, y + 22, 514, y + 22, name, "i"), step=2)
            f.add(box(516, y, 188, 44, right, c3, size=11) if False else box(516, y, 188, 44, right, c3, size=11.5), step=2)
        else:
            f.add(box(350, y, 354, 44, mid, c2, size=11.5), step=2)
    f.add(frame(16, 286, 688, 104, "精度验证闭环"), step=3)
    f.add(wrapped(28, 320, "固定 seed / 温度 0；同一套题（数学、代码、长上下文、领域数据）；权重→激活→KV 逐层消融；校准集与评测集分域；看任务准确率与尾延迟，不只看「能跑通」。", 660, "ts td", "", 16), step=3)
    f.add(wrapped(28, 370, "不过关就回退一层（W8→W4，FP8→BF16，或排除敏感层）；VLLM_STRICT_QUANT_SCHEME=1 禁止静默回退到 16-bit 激活。", 660, "ts td", "", 16), step=4)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    fns = (kv_advanced_quant_error, kv_advanced_kv_bytes, kv_advanced_tiers, kv_advanced_offload_budget,
           kv_advanced_cacheblend,
           attention_kernels_hbm_traffic, attention_kernels_online_softmax,
           attention_kernels_generations, attention_kernels_flashdecoding, attention_kernels_flashinfer_pos,
           mla_dsa_structure, mla_dsa_bytes, mla_dsa_indexer, mla_dsa_breakeven, mla_dsa_kernels,
           quant_algos_error_shape, quant_algos_gptq_loop, quant_algos_awq_smoothquant,
           quant_algos_fp8_grid, quant_algos_selection)
    for fn in fns:
        fn()
        print("✓", fn.__name__)
