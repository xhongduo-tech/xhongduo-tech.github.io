#!/usr/bin/env python3
"""「vLLM 深入」中段四页插图：sampling / attention-backends / parallelism / vllm-v1。

用法：python tools/make_figs_llm_inference_vllm2.py
输出：content/projects/topics/llm-inference/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (A, Fig, arrow, axes, badge, box, bracket, curve, dot,  # noqa: E402
                           elbow, frame, grid, legend, line, lines, polyline, rect, text, wrapped)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "llm-inference" / "figs"


# ---------------------------------------------------------------- sampling


def sampling_logits_pipeline():
    name = "sampling-logits-pipeline"
    f = Fig(name, 720, 344, "logits 加工流水线：顺序不可交换")
    f.add(text(20, 26, "一条 logits 向量的加工顺序（Sampler.apply_sampling_params）", "tb"), step=0)
    stages = [("logits", "cb"), ("bias", "cw"), ("惩罚", "cw"), ("禁词", "cw"), ("强制", "cw"),
              ("÷T", "ca"), ("min_p", "ca"), ("top-k/p", "ca"), ("采样", "ca")]
    for i, (lab, cls) in enumerate(stages):
        x = 9 + i * 78
        f.add(box(x, 46, 70, 40, lab, cls), step=1)
        if i:
            f.add(arrow(x - 8, 66, x - 1, 66, name, "i"), step=1)
    f.add(bracket(9, 79, 112, "raw 取分点", "lnd", up=False), step=2)
    f.add(bracket(555, 625, 112, "processed", "lnd", up=False), step=2)
    f.add(text(20, 146, "logprobs_mode 默认 raw_logprobs：在 top-k/top-p 之前取分；processed_* 在 top-k/top-p 之后取分。", "ts td"), step=2)
    f.add(text(20, 176, "① logit_bias 先加、惩罚项再缩放：加性和乘性不可交换（sampler.py 里有注释说明）。", "ts td"), step=3)
    f.add(text(20, 202, "② min_p 在 ÷T 之后算阈值；top-k / top-p 只把不保留的 logits 置 −inf，不改剩下的比例。", "ts td"), step=4)
    f.add(text(20, 228, "③ 强制（thinking 预算）放在最后：任何前序阶段都不能把强制出来的结束符改掉。", "ts td"), step=5)
    f.add(text(20, 254, "④ 采样本身是 argmax(z/T + Gumbel)，不需要排序；温度 0 时退化成普通 argmax。", "ts td"), step=6)
    f.add(text(20, 280, "⑤ 整条流水线只在批里有任何请求需要时启动：全 greedy 且无惩罚的批直接走 argmax。", "ts td"), step=7)
    f.add(text(20, 318, "来源：vllm/v1/worker/gpu/sample/sampler.py、states.py、penalties.py、min_p.py、topk_topp_sampler.py", "ts td"), step=8)
    f.save(OUT, anim=True)


def sampling_truncate_stages():
    name = "sampling-truncate-stages"
    z = np.array([3.0, 2.2, 1.5, 1.0, 0.2, -0.5, -1.2, -2.0])
    T, min_p, top_k, top_p = 0.8, 0.1, 4, 0.9

    def softmax(a):
        e = np.exp(a - a.max())
        return e / e.sum()

    zt = z / T
    p1 = softmax(zt)
    # min_p：阈值 = max + ln(min_p)
    thr = zt.max() + math.log(min_p)
    keep_mp = zt >= thr
    # top_k：保留第 k 大以上（并列全留）
    kth = np.sort(zt)[-top_k]
    keep_k = zt >= kth
    # top_p：按升序累积，掩掉 cumsum <= 1-p 的尾巴；至少留一个
    asc = np.sort(zt)
    probs_asc = softmax(asc)
    tail = np.cumsum(probs_asc) <= 1 - top_p
    tail[-1] = False
    cutoff = asc[tail][-1] if tail.any() else -math.inf
    keep_p = zt > cutoff

    stages = [
        ("logits z", z, ["cb"] * 8, "{:.2f}"),
        ("÷T 后 p", p1, ["cw"] * 8, "{:.3f}"),
    ]
    rows = []
    rows.append(("z / p", [f"{v:.2f}" for v in z], [f"{v:.3f}" for v in p1]))
    rows.append(("min_p", zt >= thr, p1))
    rows.append(("top_k", (zt >= thr) & keep_k, p1))
    rows.append(("top_p", (zt >= thr) & keep_k & keep_p, p1))

    f = Fig(name, 720, 380, "三层截断逐级筛掉哪些 token")
    f.add(text(20, 26, f"z = [3.0, 2.2, 1.5, 1.0, 0.2, −0.5, −1.2, −2.0]，T={T}，min_p={min_p}，top_k={top_k}，top_p={top_p}", "tb"), step=0)
    f.add(text(120, 52, "token 0      1      2      3      4      5      6      7", "ts td"), step=0)
    labels = ["z 原始", "÷T 后 p", "过 min_p", "过 top_k", "过 top_p"]
    for r in range(5):
        y = 60 + r * 44
        f.add(text(20, y + 20, labels[r], "ts tb"), step=1 + r)
        for c in range(8):
            x = 120 + c * 66
            if r == 0:
                val, kept, cls = f"{z[c]:.2f}", True, "cb"
            elif r == 1:
                val, kept, cls = f"{p1[c]:.3f}", True, "cw"
            else:
                kept = bool(rows[r - 1][1][c])
                val, cls = (f"{p1[c]:.3f}", "ca") if kept else ("×", "c0")
            f.add(rect(x, y, 60, 30, cls, 3) + text(x + 30, y + 20, val, "ts", "m"), step=1 + r)
    f.add(text(20, 342, "min_p 阈值 = max(z/T) + ln 0.1 = 3.75 − 2.303 = 1.447（min_p.py：max_val + log(min_p)）", "ts td"), step=7)
    f.add(text(20, 366, "top_k 保留第 4 大的值及以上（并列全留）；top_p 按升序掩掉 cumsum ≤ 1−p 的尾巴，等价留质量 ≥ p 的最短后缀", "ts td"), step=8)
    f.save(OUT, anim=True)


def sampling_gumbel_key():
    name = "sampling-gumbel-key"
    rng = np.random.default_rng(7)
    z = np.array([2.1, 1.4, 1.9, 0.3, 1.2, 0.8, -0.2, 1.6])
    u = rng.uniform(1e-6, 1 - 1e-6, size=8)
    g = -np.log(-np.log(u))
    tot = z + g
    win = int(np.argmax(tot))

    f = Fig(name, 720, 372, "Gumbel-max 采样：噪声由 (seed, pos, token) 决定")
    f.add(text(20, 26, "采样：对每个 token 加一份噪声再取 argmax —— 不用排序，也不需要多项式抽样", "tb"), step=0)
    boxes = [("seed\npos\nid", "cb"), ("murmur3\n哈希", "cw"), ("u ∈ (0,1)", "cw"),
             ("g=−ln(−ln u)", "cw"), ("z/T + g", "ca"), ("argmax", "ca")]
    for i, (lab, cls) in enumerate(boxes):
        x = 14 + i * 112
        f.add(box(x, 44, 96, 46, lab, cls), step=1)
        if i:
            f.add(arrow(x - 12, 67, x - 1, 67, name, "i"), step=1)
    f.add(text(20, 114, "噪声的三把钥匙：请求 seed、当前步位置 pos、token 下标（gumbel.py: murmur3_hash32）", "ts td"), step=2)

    rows = [("z", z, "cb"), ("g", g, "cw"), ("z+g", tot, "ca")]
    for r, (lab, vals, cls) in enumerate(rows):
        y = 140 + r * 36
        f.add(text(20, y + 18, lab, "ts tb"), step=3 + r)
        for c in range(8):
            x = 70 + c * 68
            is_win = (r == 2 and c == win)
            f.add(rect(x, y, 62, 26, "ca" if is_win else cls, 3), step=3 + r)
            f.add(text(x + 31, y + 17, f"{vals[c]:.2f}", "ts", "m"), step=3 + r)
    f.add(text(70 + win * 68 + 31, 248, f"argmax → token {win}", "ts ta", "m"), step=6)

    f.add(text(20, 286, "① 同一请求每步 pos 不同 → 噪声独立；不同请求 seed 不同 → 批里多了谁都改不了我的噪声。", "ts td"), step=7)
    f.add(text(20, 312, "② 贪心不是另一条采样器：同一条核里 temp=0 直接 argmax；但要确定性分布仍要显式 seed。", "ts td"), step=8)
    f.add(text(20, 338, "③ n>1 时每个子请求 seed = 父 seed + index（vllm/v1/engine/parallel_sampling.py）。", "ts td"), step=9)
    f.add(text(20, 364, "④ 显式 seed 或批里有 greedy 请求 → 不用 fused FlashInfer/XPU 采样器，退回通用路径。", "ts td"), step=10)
    f.save(OUT, anim=True)


def sampling_grammar_mask():
    name = "sampling-grammar-mask"
    f = Fig(name, 720, 316, "结构化输出：位掩码怎样进 logits")
    f.add(text(20, 26, "语法约束不改采样公式，只是在算完 logits 之后把不允许的 token 置 −inf", "tb"), step=0)
    steps = [("调度器", "__init__.py"), ("填位掩码", "⌈V/32⌉ × int32"), ("UVA → GPU", "copy_to_uva"),
             ("置 −inf", "triton kernel"), ("进采样流水线", "sampler.py")]
    for i, (lab, sub) in enumerate(steps):
        x = 15 + i * 138
        f.add(box(x, 46, 126, 52, lab, "ca" if i >= 3 else ("cw" if i else "cb"), sub=sub), step=1)
        if i:
            f.add(arrow(x - 12, 72, x - 1, 72, name, "i"), step=1)
    f.add(frame(15, 118, 690, 92, "位掩码的账（V = 128000 的模型）"), step=2)
    f.add(text(30, 152, "每行：128000 位 = 4000 个 int32 = 16 KB", "ts td"), step=2)
    f.add(text(30, 176, "批内 256 条语法请求 → 每步 256 行 = 4 MB 的掩码要填、要拷", "ts td"), step=3)
    f.add(text(30, 200, "投机解码或 diffusion 时，一个请求占 1 + 投机位 行（mask_stride）", "ts td"), step=3)
    f.add(text(20, 240, "代价一：CPU 推进语法状态并逐行 fill_bitmask；请求超过 128 条时并行填（fill_bitmask_parallel_threshold）。", "ts td"), step=4)
    f.add(text(20, 266, "代价二：每步一次 H2D 拷贝 + 一次 triton 扫描；每行只读 32 位字，所以走 UVA 而不是普通拷贝。", "ts td"), step=5)
    f.add(text(20, 292, "后端：xgrammar / guidance / outlines，默认 auto（vllm/config/structured_outputs.py）。", "ts td"), step=6)
    f.save(OUT, anim=True)


# ------------------------------------------------------- attention backends


def attention_backend_interface():
    name = "attention-backend-interface"
    f = Fig(name, 720, 390, "注意力后端的三件套：Backend、MetadataBuilder、Impl")
    f.add(text(20, 26, "一个算子接口，多种内核实现：选择发生在启动时，构造发生在每步", "tb"), step=0)
    f.add(frame(14, 42, 392, 88, "① AttentionBackend（类本身）"), step=0)
    f.add(lines(26, 74, ["静态能力：get_name / get_supported_kernel_block_sizes",
                         "supports_head_size / supports_kv_cache_dtype",
                         "validate_configuration：不兼容变成启动期报错"], "ts td", "", 19), step=0)
    f.add(frame(14, 144, 392, 88, "② AttentionMetadataBuilder（每步一次）"), step=1)
    f.add(lines(26, 176, ["把通用的 CommonAttentionMetadata 翻译成后端口径：",
                          "query_start_loc / seq_lens / block_table / slot_mapping",
                          "也可以返回（split-k 的方案、调度元数据）给内核"], "ts td", "", 19), step=1)
    f.add(frame(14, 246, 392, 88, "③ AttentionImpl（算子本体）"), step=2)
    f.add(lines(26, 278, ["forward(layer, query, key, value,",
                          "        kv_cache, attn_metadata, output)",
                          "写 KV 与读 KV 可分两个核；同一接口下换内核"], "ts td", "", 19), step=2)
    f.add(frame(424, 42, 280, 118, "KV cache 张量形状"), step=3)
    f.add(lines(438, 74, ["[num_blocks,", " num_kv_heads,", " block_size,", " 2 × head_size]"],
                "ts td", "", 19), step=3)
    f.add(frame(424, 178, 280, 118, "两级块大小"), step=4)
    f.add(lines(438, 210, ["框架层 block_size（默认 64）", "只须是内核要求块大小的 ", "整数倍（hybrid blocks）", "要求：FA 16 的倍数/FlashInfer 16·32·64"],
                "ts td", "", 19), step=4)
    f.add(text(20, 366, "选错后端的第一个症状不是慢，而是启动期 ValueError（附不兼容原因）。", "ts td"), step=5)
    f.add(text(20, 388, "来源：vllm/v1/attention/backend.py、backends/*.py", "ts td"), step=5)
    f.save(OUT, anim=True)


def attention_backend_family():
    name = "attention-backend-family"
    f = Fig(name, 720, 380, "V1 的注意力后大家族")
    f.add(text(20, 26, "同一个接口下的几条路线：定位、能力边界", "tb"), step=0)
    head = [("后端", 16, 150), ("定位", 174, 206), ("能力边界", 390, 314)]
    for lab, x, w in head:
        f.add(text(x, 56, lab, "ts tb"), step=0)
    rows = [
        ("FLASH_ATTN", "FA2/3/4，Hopper/Blackwell 首选", "SM ≥ 8.0；块 16 的倍数；FP8 KV 需 FA3/FA4", "ca"),
        ("FLASHINFER", "decode 用 XQA / trtllm-gen", "块 16/32/64；NVFP4 KV；大页需 trtllm", "cb"),
        ("TRITON_ATTN", "统一内核，无外部依赖", "prefill+decode 同核；滑窗/量化 KV；兜底", "cw"),
        ("TRITON_FLASH_ATTN", "多模态前缀双向注意力", "Hopper 上按需在 Triton 与 FA4 间切换", "cw"),
        ("MLA 家族", "576 维潜向量专用内核", "FLASHMLA 块固定 64；FlashInfer MLA 32/64", "cp"),
    ]
    for i, (nm, pos, lim, cls) in enumerate(rows):
        y = 68 + i * 54
        f.add(rect(16, y, 136, 42, cls, 4) + text(84, y + 26, nm, "ts tb", "m"), step=1 + i)
        f.add(wrapped(166, y + 18, pos, 204, "ts td", "", 15), step=1 + i)
        f.add(wrapped(390, y + 18, lim, 308, "ts td", "", 15), step=1 + i)
    f.add(text(20, 352, "V1 里已经没有 xformers 后端：本仓库 main 全仓搜不到 xformers 字样（V0 曾用 xformers 兜底）。", "ts td"), step=7)
    f.add(text(20, 376, "来源：vllm/v1/attention/backends/registry.py、各后端 supports_* 与 get_supported_kernel_block_sizes。", "ts td"), step=7)
    f.save(OUT, anim=True)


def attention_kv_layout():
    name = "attention-kv-layout"
    f = Fig(name, 720, 350, "分页 KV 的块表寻址与块内浪费")
    f.add(text(20, 26, "一个请求的块表：逻辑位置 → 物理块；块内以 token 为单位填满", "tb"), step=0)
    logical = [3, 1, 7, 0, -1]
    f.add(text(20, 62, "块表", "ts tb"), step=0)
    for i, b in enumerate(logical):
        x = 70 + i * 62
        if b < 0:
            f.add(rect(x, 46, 54, 28, "c0", 3) + text(x + 27, 65, "空", "ts", "m"), step=0)
        else:
            f.add(rect(x, 46, 54, 28, "ca" if i < 4 else "cw", 3) + text(x + 27, 65, f"→ {b}", "ts", "m"), step=0)
    f.add(text(70, 96, "最后一格不满 64 个 token：块已分配，槽位空着", "ts td"), step=1)
    # 物理块池：2 行 × 8 列
    used = {3: "ca", 1: "ca", 7: "ca", 0: "ca"}
    f.add(text(20, 140, "物理块池", "ts tb"), step=2)
    for r in range(2):
        for c in range(8):
            pid = r * 8 + c
            x = 100 + c * 44
            y = 122 + r * 38
            cls = used.get(pid, "c0")
            f.add(rect(x, y, 38, 30, cls, 3) + text(x + 19, y + 20, str(pid), "ts", "m"), step=2)
    f.add(frame(462, 112, 240, 132, "地址怎么算"), step=3)
    f.add(lines(474, 144, ["元素 = ((块号 × KV头数 + 头)", "        × 块大小 + 块内位置)", "        × 2 × 头维"], "ts td", "", 18), step=3)
    f.add(text(474, 214, "字节 = 元素 × 每元素字节", "ts td"), step=3)
    f.add(text(474, 236, "块号来自块表，不是连续区间", "ts td"), step=3)
    f.add(text(20, 208, "块大小 = 64：4096 token 用 64 块；", "ts td"), step=4)
    f.add(text(20, 232, "只用到 4000 token 时也是 63 块，", "ts td"), step=4)
    f.add(text(20, 256, "最后一块空 32 个槽（0.8%）。", "ts td"), step=4)
    f.add(text(20, 290, "块表本身也要占显存：块数 × 4 字节（int32）。", "ts td"), step=5)
    f.add(text(20, 316, "来源：flash_attn.py 的 kv_cache 形状注释、vllm/v1/worker/gpu/block_table.py。", "ts td"), step=5)
    f.add(text(20, 342, "块表改变后必须重做 slot_mapping 与元数据缓存，否则内核会读旧页。", "ts td"), step=6)
    f.save(OUT, anim=True)


def attention_select_flow():
    name = "attention-select-flow"
    f = Fig(name, 720, 350, "后端怎么被选中：显式校验 vs 自动优先级")
    f.add(text(20, 26, "启动期就定下来：选择结果会写进 KV cache 的规格与布局", "tb"), step=0)
    f.add(box(16, 44, 150, 44, "指定了后端?", "cw"), step=0)
    f.add(arrow(166, 52, 196, 52, name, "i"), step=1)
    f.add(text(170, 44, "是", "ts td"), step=1)
    f.add(box(200, 30, 160, 44, "validate_\nconfiguration", "cb"), step=1)
    f.add(arrow(360, 52, 392, 52, name, "b"), step=2)
    f.add(box(396, 30, 150, 44, "通过：就用它", "ca"), step=2)
    f.add(arrow(470, 76, 470, 100, name, "b"), step=2)
    f.add(box(392, 102, 158, 44, "不通过：报错附原因", "c0"), step=3)
    f.add(arrow(91, 88, 91, 148, name, "i"), step=4)
    f.add(text(96, 124, "否", "ts td"), step=4)
    f.add(box(16, 152, 150, 44, "平台优先级列表", "cb"), step=4)
    f.add(arrow(166, 174, 196, 174, name, "i"), step=5)
    f.add(box(200, 152, 160, 44, "逐个 validate", "cb"), step=5)
    f.add(arrow(360, 174, 392, 174, name, "i"), step=6)
    f.add(box(396, 152, 150, 44, "取第一个兼容的", "ca"), step=6)
    f.add(arrow(470, 196, 470, 220, name, "a"), step=6)
    f.add(box(392, 222, 158, 44, "全都不兼容：报错列出", "c0"), step=7)
    f.add(frame(16, 252, 356, 80, "validate 会看什么"), step=8)
    f.add(lines(28, 284, ["计算能力、头维、模型 dtype 与 KV dtype、", "块大小倍数、sink / sparse / 非因果、", "以及该后端能否接 CUDA Graph"], "ts td", "", 18), step=8)
    f.add(text(20, 344, "另有 --attention-config.backend_per_kind：按 KV 组（完整注意力 / 滑窗 / MLA）分别指定后端。", "ts td"), step=9)
    f.save(OUT, anim=True)


# ---------------------------------------------------------- parallelism


def parallelism_tp_two_gemms():
    name = "parallelism-tp-two-gemms"
    f = Fig(name, 720, 392, "TP 切在哪里：每层的两次 all-reduce")
    f.add(text(20, 26, "列切不改输入、只切输出；行切切输入、必须在末尾归约", "tb"), step=0)

    def panel(y, title, boxes):
        out = [frame(14, y, 692, 112, title)]
        for (lab, x, w, sub) in boxes:
            out.append(box(x, y + 32, w, 46, lab, "ca" if lab == "all-reduce" else "cb", sub=sub))
        return "".join(out)

    f.add(panel(40, "注意力块", [
        ("输入 x", 26, 66, None), ("QKV 投影", 108, 86, "列切：按 head"),
        ("本卡 head", 210, 86, "注意力"), ("o_proj", 312, 78, "行切"),
        ("all-reduce", 406, 92, "归约部分和"), ("残差", 514, 66, None), ("下一层", 596, 84, None)]), step=1)
    f.add(panel(168, "MLP 块", [
        ("输入 x", 26, 66, None), ("gate/up", 108, 86, "列切"),
        ("激活", 210, 86, "SiLU×up"), ("down", 312, 78, "行切"),
        ("all-reduce", 406, 92, "归约部分和"), ("残差", 514, 66, None), ("下一层", 596, 84, None)]), step=2)
    for y in (108, 236):
        for x in (96, 198, 300, 394, 502, 586):
            f.add(arrow(x - 4, y, x + 2, y, name, "i"), step=3)
    f.add(text(20, 308, "每层两次 all-reduce；每个 token 每层 2 × hidden × 2 B = 16 KB（hidden=4096，fp16）。", "ts td"), step=4)
    f.add(text(20, 334, "32 层 → 512 KB/token；批 256 token 一步就是 128 MB 的归约量，落在 NVLink 上才划算。", "ts td"), step=5)
    f.add(text(20, 360, "列切要求可切维度能被 tp 整除（head 数 / FFN 宽度）；行切后不归约就只剩部分和，数值全错。", "ts td"), step=6)
    f.add(text(20, 386, "来源：vllm/model_executor/layers/linear.py（QKVParallelLinear / RowParallelLinear）。", "ts td"), step=6)
    f.save(OUT, anim=True)


def parallelism_pp_bubble():
    name = "parallelism-pp-bubble"
    f = Fig(name, 720, 356, "流水线气泡：公式与 vLLM 的填法")
    x0, y0, w, h = 66, 60, 216, 160
    f.add(text(20, 26, "气泡率随在飞微批数下降", "tb"), step=0)
    f.add(text(20, 46, "气泡率 = (p−1)/(m+p−1)；p 为流水级数，m 为在飞微批数", "ts td"), step=0)
    f.add(axes(x0, y0, w, h, xticks=[(i / 7, str(i + 1)) for i in range(8)],
               yticks=[(0.25, "25%"), (0.5, "50%"), (0.75, "75%")]), step=1)
    f.add(text(x0 + w / 2, y0 + h + 38, "在飞微批数 m", "ts td", "m"), step=1)
    for k, (p, cls) in enumerate([(2, "va"), (4, "vb"), (8, "cp")]):
        pts = [(x0 + (m - 1) / 7 * w, y0 + h - ((p - 1) / (m + p - 1)) / 0.9 * h) for m in range(1, 9)]
        f.add(polyline(pts, cls), step=2 + k)
        f.add(text(pts[7][0] + 8, pts[7][1] + 4, f"p={p}", "ts td"), step=2 + k)
    # 右侧：GPipe 的 4 级 / 4 微批占位
    f.add(text(432, 26, "p=4、m=4：每格一个微批时间", "ts tb"), step=5)
    for s in range(4):
        y = 46 + s * 40
        f.add(text(396, y + 18, f"级 {s}", "ts td"), step=6)
        for t in range(7):
            busy = s <= t <= s + 3
            f.add(rect(432 + t * 38, y, 34, 28, "ca" if busy else "c0", 3), step=6)
            if busy:
                f.add(text(432 + t * 38 + 17, y + 18, str(t - s + 1), "ts", "m"), step=6)
    f.add(text(432 + 3.5 * 38, 240, "气泡 3/7 = 43%", "ts ta", "m"), step=7)
    f.add(text(20, 274, "vLLM V1 不把单个批再切微批：max_concurrent_batches = pp_size，让 pp_size 个不同的连续批同时在流水线上。", "ts td"), step=8)
    f.add(text(20, 300, "于是气泡只在启动与排空出现；代价是在飞的批数变多 → KV 预留、调度延迟与输出延迟一起上升。", "ts td"), step=9)
    f.add(text(20, 326, "异步调度会再多留 async_scheduling_depth−1 个批（默认深度 2），见 vllm/config/vllm.py。", "ts td"), step=10)
    f.add(text(20, 352, "层怎么分：get_pp_indices 把余数尽量给前面的级（vllm/distributed/utils.py）。", "ts td"), step=10)
    f.save(OUT, anim=True)


def parallelism_dp_ep():
    name = "parallelism-dp-ep"
    f = Fig(name, 720, 360, "DP 与 EP：谁切权重、谁切请求")
    f.add(text(20, 26, "4 张卡：DP=2 × TP=2；开 EP 后再多一个跨全部卡的专家组", "tb"), step=0)
    for i in range(4):
        x = 40 + i * 162
        f.add(box(x, 76, 132, 46, f"GPU {i}\nDP{i // 2}·TP{i % 2}", "cb" if i < 2 else "cw"), step=1)
    f.add(bracket(40, 172, 68, "DP 副本 0（TP 组）", "lnd"), step=2)
    f.add(bracket(202, 334, 68, "DP 副本 1（TP 组）", "lnd"), step=2)
    f.add(text(420, 50, "TP 组内：每层 2 次 all-reduce", "ts td"), step=2)
    f.add(text(420, 72, "DP 组间：不交换激活", "ts td"), step=2)
    f.add(bracket(40, 494, 138, "EP 组：专家切到 4 张卡，token 用 all-to-all 路由", "lnd", up=False), step=3)
    f.add(text(20, 180, "DP：每个副本一份完整权重，各自排队、各自调度；DP=n 就是 n 个 EngineCore 进程。", "ts td"), step=4)
    f.add(text(20, 206, "EP：--enable-expert-parallel 后专家权重按 EP 组切开，每步按路由结果交换 token（all-to-all）。", "ts td"), step=5)
    f.add(text(20, 232, "DP + EP：各 rank 的 token 数必须对齐（padding 到最大），否则专家 all-to-all 无法对齐。", "ts td"), step=6)
    f.add(text(20, 258, "对齐实现：dp_utils.py 的 sync_cudagraph_and_dp_padding；协调器 vllm/v1/engine/coordinator.py。", "ts td"), step=6)
    f.add(text(20, 286, "专家负载不均：EPLB 放冗余专家、按统计迁移（num_redundant_experts / rebalance，vllm/distributed/eplb）。", "ts td"), step=7)
    f.add(text(20, 312, "all2all 后端可选 deepep_low_latency / deepep_high_throughput 等，默认 auto 由配置推断。", "ts td"), step=8)
    f.add(text(20, 338, "何时不用 EP：专家数少、互联慢（PCIe）时，all-to-all 的代价可能盖过省下的算力。", "ts td"), step=8)
    f.save(OUT, anim=True)


def parallelism_dbo_overlap():
    name = "parallelism-dbo-overlap"
    f = Fig(name, 720, 340, "双批重叠：一个微批在算，另一个在通信")
    f.add(text(20, 26, "DBO 把一批切成两块，各开一个线程；在通信点交出控制权，两块交替前进", "tb"), step=0)
    x0, slot = 110, 96
    f.add(line(x0, 50, x0 + 5 * slot, 50, "axis"), step=0)
    for t in range(6):
        f.add(text(x0 + t * slot, 44, f"t{t}", "ts td", "m"), step=0)
    f.add(text(20, 82, "微批 A", "ts tb"), step=1)
    f.add(rect(x0, 66, 3 * slot, 28, "ca", 3) + text(x0 + 1.5 * slot, 84, "计算 A", "ts", "m"), step=1)
    f.add(rect(x0 + 3 * slot, 66, 2 * slot, 28, "c0", 3) + text(x0 + 4 * slot, 84, "等 A 的通信", "ts td", "m"), step=1)
    f.add(text(20, 124, "微批 B", "ts tb"), step=2)
    f.add(rect(x0, 108, 1.5 * slot, 28, "cw", 3) + text(x0 + 0.75 * slot, 126, "all-to-all", "ts", "m"), step=2)
    f.add(rect(x0 + 1.5 * slot, 108, 3.5 * slot, 28, "ca", 3) + text(x0 + 3.25 * slot, 126, "计算 B", "ts", "m"), step=2)
    f.add(bracket(x0, x0 + 1.5 * slot, 100, "重叠区间", "lnd"), step=3)
    f.add(text(20, 162, "切换点（yield）：dispatch-combine-overlap 在 FusedMoEModularKernel 里；", "ts td"), step=4)
    f.add(text(20, 188, "all-reduce-overlap 在每个 TP all-reduce 处（GroupCoordinator._all_reduce_out_place）。", "ts td"), step=4)
    f.add(text(20, 220, "开关：--enable-dbo；门槛 --dbo-decode-token-threshold 默认 32、--dbo-prefill-token-threshold 默认 512。", "ts td"), step=5)
    f.add(text(20, 246, "门槛由所有 DP rank 共同判定：只有最闲的 rank 也过线才切微批，并统一 padding 到最大 token 数。", "ts td"), step=6)
    f.add(text(20, 272, "限制：不能与 LoRA、流水线并行、PCP、多模态、encoder-decoder 混用；CUDA Graph 必须 Full 或关闭。", "ts td"), step=7)
    f.add(text(20, 298, "不支持时退回普通路径：不切微批、不做重叠，调度与组批逻辑完全不变。", "ts td"), step=7)
    f.add(text(20, 328, "来源：docs/design/dbo.md、vllm/config/parallel.py、vllm/v1/worker/gpu/ubatch_utils.py。", "ts td"), step=8)
    f.save(OUT, anim=True)


def parallelism_decision():
    name = "parallelism-decision"
    f = Fig(name, 720, 360, "加卡还是加副本：按症状选")
    f.add(text(20, 26, "先看卡在哪一本账上，再决定切什么 —— 每种切法都有固定代价", "tb"), step=0)
    cols = [("症状", 16, 200), ("动什么", 228, 252), ("代价 / 别做什么", 492, 212)]
    for lab, x, w in cols:
        f.add(text(x + 8, 58, lab, "ts tb"), step=0)
    rows = [
        ("权重装不进一张卡", "先 TP（同机 NVLink）；跨机再 PP/EP", "加 DP 副本无效：每个副本仍要完整权重"),
        ("单批每步太慢", "TP，但先量通信占每步的比例", "TP>8 跨机：每层 all-reduce 跨机"),
        ("吞吐不够、延迟有余量", "加 DP 副本 / 加 EngineCore 进程", "单请求每步不会更快"),
        ("首字延迟高", "分块预填充、PD 分离、缓存感知路由", "TP 修不了排队与长提示词"),
        ("MoE 专家装不下/不均", "EP + EPLB 冗余专家", "要求高速 all-to-all 互联"),
        ("解码带宽受限、SM 空转", "加批、KV 量化、投机解码", "加卡不解决单流带宽"),
        ("显存够、卡也够，但尾延迟高", "查抢占与 DP padding 浪费", "盲目加并发：排队只会更长"),
    ]
    for i, (a, b, c) in enumerate(rows):
        y = 70 + i * 40
        f.add(rect(16, y, 196, 32, "cb", 3) + text(24, y + 21, a, "ts"), step=1 + i)
        f.add(rect(228, y, 252, 32, "ca", 3) + text(236, y + 21, b, "ts"), step=1 + i)
        f.add(rect(492, y, 212, 32, "c0", 3) + text(500, y + 21, c, "ts"), step=1 + i)
    f.add(text(20, 356, "每一行都对应前文的一条机制：装不下是显存，太慢是算力/通信，排队是调度。", "ts td"), step=9)
    f.save(OUT, anim=True)


# ------------------------------------------------------------- vllm-v1


def vllm_v1_processes():
    name = "vllm-v1-processes"
    f = Fig(name, 720, 320, "V1 的进程拓扑：API、EngineCore、Worker")
    f.add(text(20, 26, "一个请求要跨三个进程：分词在前端，调度在核心，前向在 worker", "tb"), step=0)
    f.add(frame(14, 42, 210, 118, "API Server（A 个）"), step=0)
    f.add(lines(26, 74, ["AsyncLLM", "分词 / 模板渲染", "去分词 / SSE 流式"], "ts td", "", 18), step=0)
    f.add(frame(262, 42, 220, 118, "EngineCore（每 DP rank 1 个）"), step=1)
    f.add(lines(274, 74, ["Scheduler.schedule", "KVCacheManager", "step 循环 / 输出回传"], "ts td", "", 18), step=1)
    f.add(frame(520, 42, 186, 118, "GPU Workers（N 个）"), step=2)
    f.add(lines(532, 74, ["每卡一个进程", "ModelRunner 前向", "采样 / 内核执行"], "ts td", "", 18), step=2)
    f.add(arrow(226, 76, 260, 76, name, "b"), step=3)
    f.add(text(232, 68, "req", "ts td"), step=3)
    f.add(arrow(260, 118, 226, 118, name, "a"), step=3)
    f.add(text(228, 138, "out", "ts td"), step=3)
    f.add(arrow(484, 76, 518, 76, name, "b"), step=4)
    f.add(arrow(518, 118, 484, 118, name, "a"), step=4)
    f.add(box(262, 176, 224, 38, "DP Coordinator（DP>1 时 1 个）", "cp"), step=5)
    f.add(arrow(372, 162, 372, 174, name, "w"), step=5)
    f.add(frame(14, 176, 210, 70, "进程数"), step=6)
    f.add(lines(26, 208, ["A + DP + N", "（DP>1 再加 1 个协调器）"], "ts td", "", 18), step=6)
    f.add(text(20, 272, "例：vllm serve -tp=4 → 1 + 1 + 4 = 6 个进程；-tp=2 -dp=4 → 4 + 4 + 8 + 1 = 17 个。", "ts td"), step=7)
    f.add(text(20, 296, "A 默认等于 DP（每个 API 进程都连所有 EngineCore，多对多 ZMQ）；来源：docs/design/arch_overview.md。", "ts td"), step=7)
    f.save(OUT, anim=True)


def vllm_v1_step_queue():
    name = "vllm-v1-step-queue"
    f = Fig(name, 720, 340, "异步调度与批队列：CPU 领先 GPU 一步")
    f.add(text(20, 26, "batch_queue 里最多放 max_concurrent_batches 个批，调度与执行不必对齐", "tb"), step=0)
    x0, slot = 110, 104
    f.add(text(20, 68, "GPU 执行", "ts tb"), step=1)
    for i in range(4):
        f.add(rect(x0 + i * slot, 50, slot - 8, 30, "ca", 3) + text(x0 + i * slot + (slot - 8) / 2, 70, f"步 {i + 1}", "ts", "m"), step=1)
    f.add(text(20, 112, "CPU 调度", "ts tb"), step=2)
    for i in range(4):
        f.add(rect(x0 + i * slot + 40, 94, slot - 8, 30, "cw", 3) + text(x0 + i * slot + 40 + (slot - 8) / 2, 114, f"调度 {i + 1}", "ts", "m"), step=2)
    f.add(text(20, 162, "CPU 在 GPU 跑步 N 的时候调度步 N+1：这时候步 N 的 token 还没出来，只能用占位 token。", "ts td"), step=3)
    f.add(text(20, 188, "输出到达后才 update_from_output 写回；若期间请求被抢占或结束，迟到的输出要丢掉（async_scheduler.py）。", "ts td"), step=4)
    f.add(text(20, 220, "队列长度：max_concurrent_batches=pp_size+async_scheduling_depth−1（默认深度 2，vllm/config/vllm.py）", "ts td"), step=5)
    f.add(text(20, 246, "PP>1 时 batch_queue 的主要作用是把流水线填满；单机 PP=1 时它的作用是隐藏 host 往返。", "ts td"), step=5)
    f.add(text(20, 278, "代价：CPU 侧要维护两套逻辑（已知 token / 占位 token），抢占与投机解码的边界变多。", "ts td"), step=6)
    f.add(text(20, 304, "关闭方式：--no-async-scheduling；此时 step 与 batch_queue 退化为同步一对一。", "ts td"), step=6)
    f.add(text(20, 334, "来源：vllm/v1/engine/core.py 的 step / step_with_batch_queue，vllm/v1/core/sched/async_scheduler.py。", "ts td"), step=7)
    f.save(OUT, anim=True)


def vllm_v1_v0_diff():
    name = "vllm-v1-v0-diff"
    f = Fig(name, 720, 396, "V0 与 V1 的六个关键差别")
    f.add(text(20, 26, "重写不是换内核，是把「状态放哪里、接口在哪里」重新划了一遍", "tb"), step=0)
    cols = [("维度", 16, 96), ("V0", 118, 272), ("V1", 396, 308)]
    for lab, x, w in cols:
        f.add(text(x + 6, 56, lab, "ts tb"), step=0)
    rows = [
        ("调度循环", "prefill / decode 分阶段，分块预填充是另一条路径", "统一 token 预算，一个循环同时管三种情况"),
        ("KV 块表", "可变块表，重复块可换成已有块（COW / 去重）", "append-only：重复块留到请求结束再回收"),
        ("抢占", "重算或换出到 CPU（swap_space）", "只重算；main 里已无 swap_space 参数"),
        ("输出处理", "在引擎进程里做，靠异步输出队列", "搬到 API 进程；核心只交 token 与元数据"),
        ("前端/后端", "LLMEngine 与前端一体", "ZMQ 连 AsyncLLM 与 EngineCore，每 DP rank 一个"),
        ("扩展方式", "新功能要改调度器内部状态", "SchedulerOutput 是接口，调度器可替换"),
    ]
    for i, (a, b, c) in enumerate(rows):
        y = 68 + i * 46
        f.add(rect(16, y, 92, 36, "cp", 3) + text(62, y + 23, a, "ts tb", "m"), step=1 + i)
        f.add(wrapped(126, y + 16, b, 256, "ts td", "", 15), step=1 + i)
        f.add(wrapped(404, y + 16, c, 292, "ts td", "", 15), step=1 + i)
    f.add(text(20, 366, "V0 的两处影响最大：块表要回改（多一步）与抢占要换出（多一条数据通路）。", "ts td"), step=8)
    f.add(text(20, 392, "来源：docs/design/prefix_caching.md、docs/design/arch_overview.md、vllm/config/cache.py。", "ts td"), step=8)
    f.save(OUT, anim=True)


def vllm_v1_append_table():
    name = "vllm-v1-append-table"
    f = Fig(name, 720, 340, "append-only 块表：省一次回改，多一份重复")
    f.add(text(20, 26, "同一个前缀再次进来，块表怎么做决定要不要回改", "tb"), step=0)
    f.add(text(20, 58, "V0：发现块 3 与块 1 同哈希 → 释放 3，把块表改成 [0, 1]", "ts tb"), step=1)
    for i, (lab, cls) in enumerate([("0", "ca"), ("1", "ca"), ("3 已释放", "c0")]):
        x = 60 + i * 150
        f.add(rect(x, 76, 130, 34, cls, 3) + text(x + 65, 98, lab, "ts", "m"), step=1)
    f.add(text(20, 142, "V1：块表只追加，[0, 3] 保持；块 1 与块 3 两份内容相同，直到请求结束", "ts tb"), step=2)
    for i, (lab, cls) in enumerate([("0", "ca"), ("1", "ca"), ("3", "cw"), ("请求结束才释放", "c0")]):
        x = 60 + i * 150
        f.add(rect(x, 160, 130, 34, cls, 3) + text(x + 65, 182, lab, "ts", "m"), step=2)
    f.add(text(20, 224, "代价：重复块多占一份 KV（本例一块 = 64 token 的 KV），换来块表永不需要回改。", "ts td"), step=3)
    f.add(text(20, 250, "释放时按逆序把块放回 free queue 的尾部：靠后的块哈希覆盖更多 token、最难被复用，先被淘汰。", "ts td"), step=4)
    f.add(text(20, 276, "块默认大小在这个 main 上是 64（vllm/config/cache.py 的 DEFAULT_BLOCK_SIZE），不同版本会不同。", "ts td"), step=5)
    f.add(text(20, 302, "例子与顺序规则取自 docs/design/prefix_caching.md；实现在 vllm/v1/core/kv_cache_manager.py。", "ts td"), step=6)
    f.add(text(20, 328, "注意：这在「同前缀反复进出」的负载下会放大显存占用，也是它只做 append 的代价。", "ts td"), step=6)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    fns = (sampling_logits_pipeline, sampling_truncate_stages, sampling_gumbel_key, sampling_grammar_mask,
           attention_backend_interface, attention_backend_family, attention_kv_layout, attention_select_flow,
           parallelism_tp_two_gemms, parallelism_pp_bubble, parallelism_dp_ep, parallelism_dbo_overlap,
           parallelism_decision,
           vllm_v1_processes, vllm_v1_step_queue, vllm_v1_v0_diff, vllm_v1_append_table)
    for fn in fns:
        fn()
        print("✓", fn.__name__)
