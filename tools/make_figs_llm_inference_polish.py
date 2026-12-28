#!/usr/bin/env python3
"""「扩写 polish」批次的补充插图：map / memory-ledger / history / decision-tree /
deploy-checklist / troubleshooting / lab 七页。

用法：python tools/make_figs_llm_inference_polish.py
输出：content/projects/topics/llm-inference/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (Fig, A, arrow, axes, badge, box, curve, dot, frame,  # noqa: E402
                           legend, line, lines, polyline, rect, text)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "llm-inference" / "figs"


# ---------------------------------------------------------------- map

def map_groups_deps():
    f = Fig("map-groups-deps", 720, 602, "十五组内容与依赖关系")
    f.add(text(20, 26, "十五组内容与依赖关系：先算账 → 四个引擎 → 关键技术 → 实战与验证", "tb"), step=0)
    f.add(box(20, 42, 680, 40, "① 先把账算清楚：map · lifecycle · metrics · memory-ledger · roofline · history（6 页）", "cb"), step=1)
    f.add(arrow(360, 84, 360, 100, "map-groups-deps", "i"), step=1)
    row2 = [("② vLLM 深入\n12 页", "cb"), ("③ vLLM-Ascend\n7 页", "cw"),
            ("④ llama.cpp\n8 页", "ca"), ("⑤ DeepInfer\n6 页", "cp")]
    for i, (lab, cls) in enumerate(row2):
        f.add(box(20 + i * 172, 102, 160, 56, lab, cls), step=2 + i)
    f.add(arrow(360, 160, 360, 176, "map-groups-deps", "i"), step=6)
    row3 = [("⑥ 投机解码\n7 页", "cp"), ("⑦ PD 分离\n9 页", "cb"), ("⑧ 横切技术\n12 页", "cw")]
    for i, (lab, cls) in enumerate(row3):
        f.add(box(30 + i * 225, 178, 210, 56, lab, cls), step=6 + i)
    f.add(arrow(360, 236, 360, 252, "map-groups-deps", "i"), step=9)
    f.add(box(20, 254, 680, 44, "⑨ 实战与选型：decision-tree · deploy-checklist · troubleshooting · lab（4 页）", "ca"), step=10)
    f.add(arrow(360, 300, 360, 316, "map-groups-deps", "i"), step=11)
    f.add(box(20, 318, 680, 44, "⑩ 生成与缓存正确性：批量生成 · 旋转位置 · 束搜索 · 序列评分 · 混合缓存（5 页）", "cp"), step=11)
    f.add(arrow(360, 364, 360, 380, "map-groups-deps", "i"), step=12)
    f.add(box(20, 382, 680, 44, "⑪ 多模态流式推理：字幕积压 · 音视频采集时间与可见性（2 页）", "ca"), step=12)
    for x, label, cls in [(20, "⑫ 视频帧与视觉输入（4 页）", "cb"),
                          (368, "⑬ 流式语音识别（4 页）", "ca")]:
        f.add(arrow(x + 166, 428, x + 166, 444, f.name), step=13)
        f.add(box(x, 446, 332, 44, label, cls), step=13)
    f.add(line(20, 505, 700, 505, "lnd"), step=14)
    f.add(box(20, 520, 332, 44, "⑭ 注意力与缓存对照实验（4 页）", "cb"), step=14)
    f.add(box(368, 520, 332, 44, "⑮ 输出、检索与路由验收（4 页）", "ca"), step=15)
    f.add(text(20, 586, "第 14、15 组可独立实跑，按问题直接进入。", "ts td"), step=15)
    f.save(OUT, anim=True)


def map_question_index():
    f = Fig("map-question-index", 720, 756, "十五个问题到入口页的索引")
    f.add(text(20, 26, "十五个问题 → 对应入口与延伸阅读", "tb"), step=0)
    rows = [
        ("一次请求中间发生哪几步、卡在哪", ["lifecycle · metrics"]),
        ("显存里装了什么，KV 为何常比权重还大", ["memory-ledger · roofline"]),
        ("vLLM 凭什么快：PA / 连续批 / 分块预填充", ["paged-attention · scheduler", "prefix-caching"]),
        ("昇腾上的 vLLM 与 GPU 上有何不同", ["ascend-stack · vllm-ascend-arch"]),
        ("llama.cpp 为何能在笔记本上跑大模型", ["ggml · quantization-families", "cpu-path"]),
        ("MTP / DSpark / DFlash 差别在哪", ["spec-basics · mtp · dflash · dspark"]),
        ("PD 分离为何出现，三种做法有何不同", ["pd-why · splitwise · distserve", "mooncake"]),
        ("DeepInfer 与 vLLM 是什么关系", ["deepinfer-overview · deepinfer-vs-vllm"]),
        ("一堆卡一个模型：怎么选、怎么调、怎么验收", ["decision-tree · deploy-checklist", "troubleshooting · lab"]),
        ("开启批量、滑窗或前缀缓存后，为什么输出变了", ["padding-mask · rope-window · hybrid-kv", "beam-parents · sequence-scoring"]),
        ("实时字幕为什么越来越晚，模型看到的是哪一帧", ["streaming-chunks · modality-clock"]),
        ("画面变了，为什么视觉位置、缓存命中和叠框对不上", ["video-pts · vision-budget", "media-cache · spatial-backmap"]),
        ("按包处理音频时，字幕为什么多字、少字或反复改动", ["resample-state · stft-causality", "ctc-live · stream-edit"]),
        ("更换注意力后端或缓存策略，怎样验证每一行读到正确的历史", ["causal-corner · packed-boundaries", "gqa-map · cache-fork"]),
        ("流式终止、词表分片、向量池化与专家路由怎样独立验收", ["stop-window · vocab-shard", "embedding-pool · expert-capacity"]),
    ]
    for i, (q, pages) in enumerate(rows):
        y = 44 + i * 44
        f.add(box(20, y, 320, 34, q, "c0", size=11.5, label_cls="ts tb"), step=1 + i)
        f.add(arrow(344, y + 17, 358, y + 17, "map-question-index", "i"), step=1 + i)
        f.add(lines(366, y + 13, pages, "ts td", "", 15), step=1 + i)
    f.add(text(20, 727, "从入口页开始读，按需查看页尾的相关研究和正文链接。", "ts td"), step=15)
    f.save(OUT, anim=True)


def map_reading_route():
    f = Fig("map-reading-route", 720, 300, "30 分钟速读路线")
    f.add(text(20, 26, "30 分钟速读路线：每个台阶只读一篇里的一节", "tb"), step=0)
    cards = [
        ("1", "5 分钟", ["本页", "术语与符号", "约定"], "cb"),
        ("2", "8 分钟", ["memory-", "ledger 的", "「从账本反", "推并发上限」"], "ca"),
        ("3", "5 分钟", ["roofline", "的「拐点」", "一节"], "cw"),
        ("4", "7 分钟", ["decision-", "tree 的", "「五个引擎", "量化对照」"], "cp"),
        ("5", "5 分钟", ["deploy-", "checklist", "「参数速查」"], "ca"),
    ]
    for i, (n, mins, body, cls) in enumerate(cards):
        x = 24 + i * 136
        f.add(rect(x, 48, 128, 176, "c0", 5), step=1 + i)
        f.add(badge(x + 20, 68, n, cls), step=1 + i)
        f.add(lines(x + 12, 96, body, "ts td", "", 16), step=1 + i)
        f.add(text(x + 64, 210, mins, "ts tb", "m"), step=1 + i)
    f.add(text(20, 252, "合计 5 + 8 + 5 + 7 + 5 = 30 分钟；按 300–400 字/分钟（量级估计）约读 9000–12000 字。", "ts td"), step=7)
    f.add(text(20, 278, "读完要能回答三件事：KV 怎么涨、拐点在哪、批参数从哪一档起步。", "ts td"), step=7)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- memory-ledger

def memory_reserve_breakdown():
    f = Fig("memory-reserve-breakdown", 720, 330, "80 GiB 卡上显存预算的两种解析")
    f.add(text(20, 26, "80 GiB 卡：gpu_memory_utilization 的估算模式（0.92）与可扩展 KV（1.0）", "tb"), step=0)
    x0, px = 110, 590 / 80
    # 估算 0.92：预算 73.6 GiB = 权重 14.9 + 激活 ~6 + KV ~52.7；预算外 6.4
    segs_a = [(14.9, "cb", "权重 14.9"), (6.0, "cw", ""), (52.7, "ca", "KV ≈ 52.7"), (6.4, "c0", "")]
    f.add(text(20, 80, "估算 0.92", "ts tb"), step=1)
    x = x0
    for val, cls, lab in segs_a:
        w = val * px
        f.add(rect(x, 60, w, 32, cls, 2), step=1)
        if lab:
            f.add(text(x + w / 2, 80, lab, "ts", "m"), step=1)
        x += w
    f.add(text(20, 116, "80 × 0.92 = 73.6 GiB 进预算：权重 14.9 + 激活峰值 ~6 + KV ~52.7 GiB", "ts td"), step=2)
    f.add(text(20, 134, "剩下的 0.08 × 80 = 6.4 GiB 不进预算：留给其它进程、通信缓冲与分配器碎片。", "ts td"), step=2)
    # 可扩展 KV：预算 80，KV ≈ 80 − 14.9 − 6 = 59.1
    segs_b = [(14.9, "cb", "权重 14.9"), (6.0, "cw", ""), (59.1, "ca", "KV ≈ 59.1")]
    f.add(text(20, 178, "可扩展 1.0", "ts tb"), step=3)
    x = x0
    for val, cls, lab in segs_b:
        w = val * px
        f.add(rect(x, 158, w, 32, cls, 2), step=3)
        if lab:
            f.add(text(x + w / 2, 178, lab, "ts", "m"), step=3)
        x += w
    f.add(text(20, 214, "gpu_memory_utilization 默认 None → 可扩展 KV 时解析为 1.0（CUDA / ROCm 默认开启）", "ts td"), step=4)
    f.add(text(20, 232, "KV 池 ≈ 80 − 14.9 − 6 = 59.1 GiB，比 0.92 估算多 6.4 GiB ≈ 13 个 4096-token 请求。", "ts td"), step=4)
    f.add(text(20, 270, "来源：vllm/config/cache.py 第 555–561 行 resolved_gpu_memory_utilization；", "ts td"), step=5)
    f.add(text(20, 292, "第 201–202 行 DEFAULT_GPU_MEMORY_UTILIZATION = 0.92、DEFAULT_BLOCK_SIZE = 64。", "ts td"), step=5)
    f.add(text(20, 314, "0.92 是估算模式的兜底；KV 是「预算减去实测的权重与激活峰值」剩下的部分。", "ts td"), step=5)
    f.save(OUT, anim=True)


def memory_block_waste():
    f = Fig("memory-block-waste", 720, 340, "块粒度 64 token 带来的内部碎片")
    f.add(text(20, 26, "块粒度 64 token：序列越短，最后一块的空隙占比越高", "tb"), step=0)
    x0, y0, w, h = 70, 50, 420, 170
    lens = [64, 128, 256, 512, 1024, 2048, 4096, 8192]
    waste = [31.5 / (L + 31.5) for L in lens]
    ymax = 0.35
    f.add(axes(x0, y0, w, h, xticks=[(i / 7, str(L)) for i, L in enumerate(lens) if i in (0, 2, 4, 6, 7)],
               yticks=[(0.0, "0"), (0.5, "17%"), (1.0, "35%")]), step=1)
    f.add(text(x0 + w / 2, y0 + h + 42, "序列长度（token）", "ts td", "m"), step=1)
    f.add(text(20, 42, "平均浪费比例", "ts td"), step=1)
    pts = [(x0 + i / 7 * w, y0 + h - v / ymax * h) for i, v in enumerate(waste)]
    f.add(polyline(pts, "va"), step=2)
    for i in (0, 3, 6):
        px, py = pts[i]
        f.add(dot(px, py) + text(px + 8, py - 6, f"{waste[i]:.1%}", "ts tb"), step=3 + i)
    f.add(frame(510, 56, 190, 152, "块大小"), step=2)
    f.add(lines(522, 96, ["64 token（默认）", "vllm/config/cache.py", "第 201 行", "每块 8 MiB：32 层、", "8 KV 头、头维 128、fp16"], "ts td", "", 18), step=3)
    f.add(text(20, 290, "期望浪费 = (64 − 1) ÷ 2 = 31.5 token；浪费比例 = 31.5 ÷ (序列长度 + 31.5)。", "ts td"), step=6)
    f.add(text(20, 314, "128 token 的请求平均浪费 19.7%，4096 token 只浪费 0.76%——短请求多时块粒度本身就是开销。", "ts td"), step=6)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- history

def history_orca_select():
    f = Fig("history-orca-select", 720, 316, "迭代级组批后的变长批：选择性批处理")
    f.add(text(20, 26, "迭代级组批后批内长度各不相同：哪些算子能直接拼、哪些必须分开算", "tb"), step=0)
    f.add(text(20, 48, "同一批：A 是解码（1 token），B 是预填充 chunk（3 token），C 是 chunk（2 token）", "ts td"), step=1)
    toks = [("A", "cb"), ("B", "cw"), ("B", "cw"), ("B", "cw"), ("C", "cp"), ("C", "cp")]
    for i, (lab, cls) in enumerate(toks):
        f.add(box(30 + i * 44, 60, 38, 30, lab, cls), step=2)
    f.add(frame(20, 116, 330, 152, "可拼批：线性层 / MLP / 逐元素"), step=3)
    f.add(box(40, 146, 120, 40, "6 个 token", "cb"), step=3)
    f.add(arrow(166, 166, 196, 166, "history-orca-select", "i"), step=3)
    f.add(box(202, 146, 132, 40, "一次 GEMM", "ca"), step=3)
    f.add(lines(40, 214, ["形状由总 token 数决定（6×H）", "token 之间没有依赖"], "ts td", "", 18), step=4)
    f.add(frame(370, 116, 330, 152, "不可直接拼：注意力"), step=5)
    f.add(box(384, 144, 94, 36, "A : 1×L_A", "cb"), step=5)
    f.add(box(488, 144, 94, 36, "B : 3×L_B", "cw"), step=5)
    f.add(box(592, 144, 94, 36, "C : 2×L_C", "cp"), step=5)
    f.add(lines(384, 208, ["每个请求的 KV 长度与 causal mask 不同，", "注意力只能按请求单独调用——这就是 Orca", "「选择性批处理」必须改内核的原因。"], "ts td", "", 17), step=6)
    f.add(text(20, 298, "代价：批越大，单独调用的次数越多；收益：解码 token 不再等批里最长的序列。", "ts td"), step=7)
    f.save(OUT, anim=True)


def history_mixed_vs_split():
    f = Fig("history-mixed-vs-split", 720, 330, "混批与分离：同一场冲突的两种解")
    f.add(text(20, 26, "同一场冲突的两种解：混批在时间上摊平，分离在空间上拆开", "tb"), step=0)
    f.add(frame(20, 44, 330, 182, "混批：分块预填充（Sarathi-Serve）"), step=1)
    for i in range(3):
        y = 88 + i * 26
        f.add(text(30, y + 14, f"步 {i + 1}", "ts td"), step=2 + i)
        f.add(rect(76, y, 52, 18, "ca", 2), step=2 + i)
        f.add(rect(130, y, 206, 18, "cb", 2), step=2 + i)
    f.add(text(30, 80, "4 个解码 token + 预填充 chunk（同一张卡、同一次前向）", "ts td"), step=3)
    f.add(lines(30, 186, ["解码优先吃预算，剩下的都给预填充 chunk；", "不需要两个资源池，但要支持混批的注意力内核。"], "ts td", "", 18), step=5)
    f.add(frame(370, 44, 330, 182, "分离：PD（预填充池 + 解码池）"), step=6)
    f.add(box(384, 80, 110, 48, "预填充池\n(A100×N)", "cb"), step=6)
    f.add(arrow(498, 104, 556, 104, "history-mixed-vs-split", "a"), step=6)
    f.add(text(527, 84, "KV 走网络", "ts td", "m"), step=7)
    f.add(box(560, 80, 110, 48, "解码池\n(A100×M)", "ca"), step=6)
    f.add(lines(384, 164, ["两池可以各自配并行度与副本数；", "代价：KV 传输、容量配比、故障域变大。"], "ts td", "", 18), step=7)
    f.add(text(20, 250, "演进线上的位置", "ts tb"), step=8)
    nodes = [("2022\nOrca 迭代级", "cb"), ("2023\nPagedAttention", "cb"),
             ("2024\nSarathi 混批", "ca"), ("2025\nV1 重写", "cp"), ("2025–26\nPD + 投机解码", "cp")]
    for i, (lab, cls) in enumerate(nodes):
        f.add(box(20 + i * 136, 260, 128, 38, lab, cls, size=11.5, label_cls="ts tb"), step=8 + i)
    f.add(text(20, 320, "混批让每步时长可控；分离让两阶段各配各的并行度——小规模用混批，规模上去才摊得薄分离的代价。", "ts td"), step=13)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- decision-tree

def _levels(f, x, y, n, name):
    for k in range(5):
        f.add(rect(x + k * 17, y + 8, 14, 14, "ca" if k < n else "c0", 2), step=1)


def decision_tree_engine_quant():
    f = Fig("decision-tree-engine-quant", 720, 348, "五个引擎的量化对照")
    f.add(text(20, 26, "五个引擎的量化对照（1–5 级是量级判断，不是实测）", "tb"), step=0)
    cols = [(20, "引擎"), (150, "并发能力"), (280, "显存占用"), (420, "延迟特性"), (560, "功能覆盖")]
    for x, lab in cols:
        f.add(text(x, 50, lab, "ts tb"), step=0)
    rows = [("vLLM", 5, 4, 4, 5, "cb"), ("vLLM-Ascend", 5, 4, 3, 4, "cw"),
            ("llama.cpp", 2, 3, 3, 3, "ca"), ("DeepInfer", 4, 4, 4, 3, "cp"),
            ("SGLang", 4, 4, 4, 4, "c0")]
    for i, (name, c1, c2, c3, c4, cls) in enumerate(rows):
        y = 60 + i * 42
        f.add(box(20, y, 118, 30, name, cls, size=11.5, label_cls="ts tb"), step=1 + i)
        for x, n in zip((150, 280, 420, 560), (c1, c2, c3, c4)):
            _levels(f, x, y, n, name)
    f.add(text(20, 286, "并发能力：默认批参数与调度手段；显存占用：权重量化档与 KV 管理；", "ts td"), step=7)
    f.add(text(20, 308, "延迟特性：TTFT 与 ITL 的形状；功能覆盖：分块预填充、抢占、投机解码、量化、LoRA。", "ts td"), step=7)
    f.add(text(20, 332, "依据见正文两张对照表；来源是源码默认值与官方 README，不是压测。", "ts td"), step=7)
    f.save(OUT, anim=True)


def decision_tree_misjudge():
    f = Fig("decision-tree-misjudge", 720, 322, "三个典型误判与它们的代价")
    f.add(text(20, 26, "三个典型误判：错在哪、代价是什么", "tb"), step=0)
    rows = [
        ("「llama.cpp\n只能单并发」", ["-np 默认 auto：n_parallel < 0 → 4 个 slot 且 kv_unified",
                                "（tools/server/server.cpp 第 156–159 行）"]),
        ("「A100 上 token\n预算越大越好」", ["get_batch_defaults 把 A100 排除在 ≥70 GiB 档外（注释：PR #17885）",
                                     "在线只给 2048；照搬 H100 的 8192 会掉吞吐"]),
        ("「DeepInfer 是\n完整服务栈」", ["README：不含 KV 缓存系统、Prefill/Decode 分离、跨 DP 负载均衡",
                                    "代价：上线前要自己补三个部件（见 pd-why、serving）"]),
    ]
    for i, (bad, facts) in enumerate(rows):
        y = 46 + i * 84
        f.add(box(20, y, 200, 52, bad, "cw", size=11.5, label_cls="ts tb"), step=1 + i)
        f.add(arrow(224, y + 26, 260, y + 26, "decision-tree-misjudge", "i"), step=1 + i)
        f.add(lines(268, y + 20, facts, "ts td", "", 18), step=2 + i)
    f.add(text(20, 308, "误判的代价不在当下：结论一旦写进方案，后面所有调参都在给错误的前提打补丁。", "ts td"), step=5)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- deploy-checklist

def deploy_checklist_tiers():
    f = Fig("deploy-checklist-tiers", 720, 310, "批参数默认值的分档")
    f.add(text(20, 26, "vLLM v0.35.0 普通 GPU 路径的初值，按设备总内存与卡型分档", "tb"), step=0)
    cards = [
        (15, "≥ 160 GiB（B200 / B300）", ["新增的大显存档", "在线：", "  batched_tokens 16384", "  seqs 1024",
                                     "离线：", "  batched_tokens 16384", "  seqs 1024"], "cb"),
        (245, "70 至不足 160 GiB *", ["例如 H100、H200", "在线：", "  batched_tokens 8192", "  seqs 1024",
                                   "离线：", "  batched_tokens 16384", "  seqs 1024"], "cw"),
        (475, "其余设备", ["A100、GB10、RTX 4090 等", "在线：", "  batched_tokens 2048", "  seqs 256",
                                            "离线：", "  batched_tokens 8192", "  seqs 256"], "ca"),
    ]
    for i, (x, title, body, cls) in enumerate(cards):
        f.add(rect(x, 46, 220, 178, "c0", 5), step=1 + i)
        f.add(text(x + 12, 68, title, "ts tb"), step=1 + i)
        f.add(lines(x + 12, 92, body, "ts td", "", 16), step=1 + i)
    f.add(text(20, 248, "离线 = LLM_CLASS（离线批处理），在线 = OPENAI_API_SERVER（OpenAI 兼容服务端）。", "ts td"), step=5)
    f.add(text(20, 272, "* 第二档排除设备名称含 A100 或计算能力为 12.1 的设备，落入最右档。", "ts td"), step=5)
    f.add(text(20, 296, "推荐起点 = 这一档默认 + 按 SLO 微调；不是承诺值，也不是越大越好。", "ts td"), step=5)
    f.save(OUT, anim=True)


def deploy_checklist_regression():
    f = Fig("deploy-checklist-regression", 720, 300, "回归验证环")
    f.add(text(20, 26, "回归验证环：一次只改一类参数，同一口径比四个数", "tb"), step=0)
    steps = [("① 固定口径", ["数据集、长度分布、", "并发、到达率、SLO"]),
             ("② 跑压测", ["vllm bench serve", "--goodput 带上 SLO"]),
             ("③ 记数", ["goodput", "P99 TTFT / P99 ITL", "显存水位"]),
             ("④ 对比", ["与上一次基线比", "一次只动一类参数"]),
             ("⑤ 决策", ["留下 → 写回清单", "回退 → 记下原因"])]
    for i, (title, body) in enumerate(steps):
        x = 20 + i * 136
        f.add(box(x, 60, 128, 50, title, "cb" if i < 4 else "ca", size=11.5, label_cls="ts tb"), step=1 + i)
        f.add(lines(x + 4, 132, body, "ts td", "", 16), step=1 + i)
        if i:
            f.add(arrow(x - 12, 85, x - 2, 85, "deploy-checklist-regression", "i"), step=1 + i)
    f.add(curve("M 628 176 C 628 212, 84 212, 84 180", "ln", "deploy-checklist-regression", "i"), step=6)
    f.add(text(20, 244, "达标吞吐用每秒请求数。ITL 没有内置 goodput 门槛，须单独核对。", "ts td"), step=6)
    f.add(text(20, 266, "一次只动一类参数，至少跑两个到达率（低负载看延迟，高负载看排队与抢占）。", "ts td"), step=6)
    f.add(text(20, 288, "再看失败率、累计积压与分组达标比例。异常时回退并记录。", "ts td"), step=6)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- troubleshooting

def troubleshooting_first_look():
    f = Fig("troubleshooting-first-look", 720, 330, "排查顺序：启动日志到系统态")
    f.add(text(20, 26, "先看什么、再看什么：启动日志 → bench 输出 → 系统态", "tb"), step=0)
    panels = [
        (20, "① 启动配置与容量", ["Available KV cache", "  memory: X GiB", "GPU KV cache size: N tok", "  Maximum concurrency", "  for M tokens: Kx",
                                      "Chunked prefill is enabled", "Using X attention backend"], "cb"),
        (244, "② vllm bench serve 输出", ["Request throughput (req/s)", "Request goodput (req/s)", "Output token throughput", "  (tok/s)",
                                          "峰值桶计数（1 秒）", "TTFT：Mean / Median / P99", "TPOT：Time per Output", "ITL：均值与 P99（找尖峰）"], "ca"),
        (468, "③ 系统态", ["nvidia-smi / dmon：", "  显存是否贴顶", "  SM 频率是否掉落", "  利用率低 ≠ 没干活", "npu-smi info：",
                            "  芯片利用率与显存", "  先确认工具版本", "  再核对可用采样项"], "cw"),
    ]
    for i, (x, title, body, cls) in enumerate(panels):
        f.add(rect(x, 44, 216, 204, "c0", 5), step=1 + i)
        f.add(text(x + 10, 64, title, "ts tb"), step=1 + i)
        f.add(lines(x + 10, 88, body, "ts td", "", 15), step=1 + i)
    f.add(text(20, 276, "启动日志读「能不能起来、能开多少并发」；bench 输出读「慢在哪一段」；系统态读「是否卡在硬件外」。", "ts td"), step=5)
    f.add(text(20, 298, "判读顺序固定：先确认 KV 容量与调度上限，再看 TTFT 的 P99/均值，最后看 ITL 尖峰与系统态。", "ts td"), step=5)
    f.add(text(20, 320, "启动日志的满长容量、工具的一秒桶计数与瞬时并发是三个量，不能互换。", "ts td"), step=5)
    f.save(OUT, anim=True)


def troubleshooting_bench_readout():
    f = Fig("troubleshooting-bench-readout", 720, 368, "逐秒桶峰值与瞬时在途峰值")
    f.add(text(20, 26, "同一秒内出现三条请求，它们可能完全没有重叠", "tb"), step=0)
    x0, scale = 90, 0.38
    for ms in (0, 250, 500, 750, 1000, 1250):
        x = x0 + scale * ms
        f.add(line(x, 61, x, 306, "ln" if ms == 1000 else "lnd"), step=0)
        f.add(text(x, 52, str(ms), "ts td", "m"), step=0)
    f.add(text(20, 52, "毫秒", "ts td"), step=0)
    f.add(text(594, 52, "秒桶", "ts tb") + text(655, 52, "瞬时", "ts tb"), step=0)
    rows = [
        ("串行", [(0, 150), (200, 350), (400, 550)], 3, 1, "cb"),
        ("重叠", [(0, 150), (50, 200), (100, 250)], 3, 3, "ca"),
        ("相邻", [(0, 1000), (1000, 1100)], 2, 1, "cw"),
    ]
    for i, (label, windows, bucket, instant, cls) in enumerate(rows):
        y = 72 + 84 * i
        f.add(text(20, y + 32, label, "tb"), step=1 + i)
        for j, (a, b) in enumerate(windows):
            f.add(rect(x0 + scale * a, y + 20 * j, scale * (b - a), 14, cls, 3), step=1 + i)
        f.add(text(606, y + 32, str(bucket), "tb", "m") +
              text(667, y + 32, str(instant), "tb", "m"), step=1 + i)
    f.add(text(20, 330, "每条横线表示一个成功请求。瞬时峰值按左闭右开区间统计，前一条结束时释放名额。", "ts td"), step=4)
    f.add(text(20, 352, "vLLM v0.35.0 的秒桶计数包含结束所在桶，因此第三组在 1000 ms 处同桶计入两条。", "ts td"), step=4)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- lab

# 与 lab 页实验三同一次实跑（120 请求、8 槽位、4 req/s、每步 30 ms、种子 20261224）
LAB_STATIC = (161.4, 13.27, 24.92, 0.599)
LAB_CONT = (249.8, 4.10, 6.86, 0.921)


def lab_batch_throughput():
    f = Fig("lab-batch-throughput", 720, 318, "实验三结果：连续批与静态批的吞吐与延迟")
    f.add(text(20, 26, "实验三：120 请求、8 槽位、4 req/s、每步 30 ms（种子 20261224）", "tb"), step=0)
    f.add(text(20, 56, "输出吞吐（tok/s，越高越好）", "ts tb"), step=1)
    s, c = LAB_STATIC, LAB_CONT
    scale = 2.0
    for i, (name, val, cls) in enumerate([("静态批", s[0], "cw"), ("连续批", c[0], "ca")]):
        y = 66 + i * 24
        f.add(text(104, y + 13, name, "ts tb", "e"), step=2 + i)
        f.add(rect(110, y, val * scale, 16, cls, 2), step=2 + i)
        f.add(text(118 + val * scale, y + 13, f"{val:.1f} tok/s", "ts td"), step=2 + i)
    f.add(text(20, 140, "每个请求的延迟（s，越低越好）", "ts tb"), step=4)
    scale2 = 18.0
    for i, (name, val, cls) in enumerate([("静态 平均", s[1], "cw"), ("连续 平均", c[1], "ca"),
                                          ("静态 P95", s[2], "cw"), ("连续 P95", c[2], "ca")]):
        y = 148 + i * 24
        f.add(text(124, y + 13, name, "ts td", "e"), step=5 + i)
        f.add(rect(130, y, val * scale2, 16, cls, 2), step=5 + i)
        f.add(text(138 + val * scale2, y + 13, f"{val:.2f} s", "ts td"), step=5 + i)
    f.add(text(20, 262, "吞吐 = 输出 token 总数 ÷（最后完成时刻 − 首个到达时刻）；利用率 = 忙的 token·槽位 ÷（槽位 × 步数）。", "ts td"), step=10)
    f.add(text(20, 284, f"静态批 {s[0]} tok/s、利用率 {s[3]:.1%}；连续批 {c[0]} tok/s、利用率 {c[3]:.1%}。", "ts td"), step=10)
    f.add(text(20, 306, f"同一份到达序列只换组批规则：吞吐 +{c[0] / s[0] - 1:.0%}，平均延迟 ÷{s[1] / c[1]:.1f}；忽略预填充耗时。", "ts td"), step=10)
    f.save(OUT, anim=True)


def lab_to_engine():
    f = Fig("lab-to-engine", 720, 314, "从实验到源码的映射")
    f.add(text(20, 26, "从实验到源码：每个玩具组件在 vLLM 里对应的真实文件", "tb"), step=0)
    rows = [
        ("实验一 块表", "vllm/v1/core/block_pool.py · kv_cache_manager.py", "多了哈希链、LRU 淘汰、块表只追加", "cb"),
        ("实验一 按块寻址", "注意力后端的 block_table 寻址", "多了分页内核与块表解码", "ca"),
        ("实验二 调度器", "vllm/v1/core/sched/scheduler.py", "多了抢占、准入、watermark、draft 槽位", "cw"),
        ("实验三 数字复算", "vllm/config/cache.py · engine/arg_utils.py", "多了按卡分档的默认值与启动实测", "cp"),
    ]
    for i, (left, right, sub, cls) in enumerate(rows):
        y = 46 + i * 62
        f.add(box(20, y, 170, 46, left, "c0", size=11.5, label_cls="ts tb"), step=1 + i)
        f.add(arrow(194, y + 23, 222, y + 23, "lab-to-engine", "i"), step=1 + i)
        f.add(box(228, y, 472, 46, right, cls, sub=sub, size=11.5, label_cls="ts tb"), step=1 + i)
    f.add(text(20, 300, "改完参数用同一口径的 vllm bench serve 验证；逐位回归要开 VLLM_BATCH_INVARIANT=1（见排障页）。", "ts td"), step=6)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (map_groups_deps, map_question_index, map_reading_route,
               memory_reserve_breakdown, memory_block_waste,
               history_orca_select, history_mixed_vs_split,
               decision_tree_engine_quant, decision_tree_misjudge,
               deploy_checklist_tiers, deploy_checklist_regression,
               troubleshooting_first_look, troubleshooting_bench_readout,
               lab_batch_throughput, lab_to_engine):
        fn()
        print("✓", fn.__name__)
