#!/usr/bin/env python3
"""「先把账算清楚」组补充插图：lifecycle / metrics / roofline / history。

用法：python tools/make_figs_llm_inference_map.py
输出：content/projects/topics/llm-inference/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (A, Fig, arrow, axes, box, curve, dot, frame, legend,  # noqa: E402
                           line, lines, polyline, rect, text)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "llm-inference" / "figs"

# 与 history 页代码块同一份数据：8 个请求的输出长度、4 个并发槽位
REQS = [120, 40, 200, 30, 90, 60, 150, 45]
SLOTS = 4
COLORS = ["ca", "cb", "cw", "cp"]


def lifecycle_stream():
    f = Fig("lifecycle-stream", 720, 320, "增量去分词与停止串缓冲")
    f.add(text(20, 26, "每一步：新 token 进来 → 拼进文本 → 查停止串 → 把能确定的部分发给客户端", "tb"), step=0)
    for i, lab in enumerate(["t1", "t2", "t3", "t4", "t5", "t6"]):
        f.add(box(20 + i * 50, 44, 44, 26, lab, "cb"), step=1)
    f.add(arrow(326, 57, 352, 57, "lifecycle-stream", "i"), step=2)
    f.add(box(358, 44, 150, 26, "文本缓冲", "cw"), step=2)
    f.add(arrow(514, 57, 540, 57, "lifecycle-stream", "i"), step=3)
    f.add(box(546, 44, 154, 26, "客户端（流式）", "ca"), step=3)
    f.add(text(433, 90, "憋住最后 len(stop) - 1 个字符", "ts td", "m"), step=4)
    f.add(frame(20, 108, 680, 118, "例：stop = 「###」（3 个字符）"), step=5)
    f.add(text(40, 148, "stop_buffer_length = max(len(s)) - 1 = 2", "ts tb"), step=5)
    f.add(text(40, 172, "已发给客户端：……今天天气真      憋在缓冲里：好#", "ts td"), step=6)
    f.add(text(40, 196, "代价：流式输出最多晚 2 个字符；好处：停止串不会漏进输出", "ts td"), step=6)
    f.add(text(20, 252, "min_tokens 之前的 token 不参与停止串匹配；include_stop_str_in_output 决定停止串是否进输出。", "ts td"), step=7)
    f.add(text(20, 276, "实现：vllm/v1/engine/detokenizer.py 的 IncrementalDetokenizer.update()", "ts td"), step=7)
    f.save(OUT, anim=True)


def lifecycle_loop():
    f = Fig("lifecycle-loop", 720, 350, "引擎主循环：调度、执行、采样、回传")
    f.add(frame(20, 36, 200, 132, "API 进程"), step=0)
    f.add(lines(32, 70, ["AsyncLLM", "分词 / 模板渲染", "去分词 + SSE 流式"], "ts td", ""), step=0)
    f.add(frame(250, 36, 210, 132, "引擎核心进程"), step=1)
    f.add(lines(262, 70, ["EngineCore.step()", "调度器 + KV 管理", "run_busy_loop()"], "ts td", ""), step=1)
    f.add(frame(490, 36, 210, 132, "Worker 进程"), step=2)
    f.add(lines(502, 70, ["ModelRunner 前向", "采样 sample_tokens", "自定义内核"], "ts td", ""), step=2)
    f.add(arrow(222, 70, 248, 70, "lifecycle-loop", "i"), step=3)
    f.add(arrow(462, 70, 488, 70, "lifecycle-loop", "i"), step=3)
    steps = [("① schedule()", "组批、算预算"), ("② execute_model()", "非阻塞 future"),
             ("③ update_from_output", "写回 token、判停"), ("④ 输出回传", "ZMQ → API → SSE")]
    for i, (t, s) in enumerate(steps):
        x = 14 + i * 176
        f.add(box(x, 200, 164, 46, t, "ca" if i == 2 else "cb", sub=s), step=4 + i)
        if i:
            f.add(arrow(x - 12, 223, x - 2, 223, "lifecycle-loop", "i"), step=4 + i)
    f.add(curve("M 706 246 C 706 306, 96 306, 96 250", "ln", "lifecycle-loop", "i"), step=8)
    f.add(text(360, 332, "每一步重复，直到所有请求结束", "ts td", "m"), step=8)
    f.save(OUT, anim=True)


def metrics_percentiles():
    f = Fig("metrics-percentiles", 720, 340, "P50 与 P99 请求的时间构成")
    f.add(text(20, 28, "同一个模型、同一批请求：P99 到底慢在哪里", "tb"), step=0)
    scale = 560 / 3300
    cats = [("排队", "c0"), ("预填充", "cb"), ("解码", "ca"), ("抢占等待", "cw")]
    p50 = [20, 180, 1100, 0]
    p99 = [800, 420, 1400, 600]
    for k, (name, vals) in enumerate([("P50", p50), ("P99", p99)]):
        y = 60 + k * 62
        f.add(text(20, y + 22, name, "ts tb"), step=1 + k)
        x = 60.0
        for i, (cat, cls) in enumerate(cats):
            w = vals[i] * scale
            if w > 0.5:
                f.add(rect(x, y, w, 34, cls, 3), step=2 + k)
                if w > 70:
                    f.add(text(x + w / 2, y + 22, f"{cat} {vals[i]}", "ts", "m"), step=2 + k)
            x += w
        f.add(text(x + 8, y + 22, f"合计 {sum(vals)} ms", "ts td"), step=3 + k)
    f.add(legend(60, 200, [("c0", "排队"), ("cb", "预填充"), ("ca", "解码"), ("cw", "抢占等待")], gap=110), step=5)
    f.add(text(20, 236, "P99 比 P50 多出的 1920 ms：排队 +780、预填充 +240、解码 +300、抢占 +600。", "ts td"), step=6)
    f.add(text(20, 262, "尾延迟的来源：突发流量带来排队，长提示词阻塞预填充，显存不够时抢占。", "ts td"), step=6)
    f.add(text(20, 288, "TPOT 是均值，会把抢占造成的尖峰抹平——看尾延迟要看 ITL 的 P99。", "ts td"), step=7)
    f.save(OUT, anim=True)


def metrics_throughput_latency():
    f = Fig("metrics-throughput-latency", 720, 340, "并发、吞吐与延迟的取舍")
    conc = [1, 2, 4, 8, 16, 32, 64]
    tput = [3200 * (1 - math.exp(-b / 12)) for b in conc]
    tpot = [5 * (1 + (b / 24) ** 2) for b in conc]
    x0, y0, w, h = 70, 46, 560, 210
    f.add(text(20, 26, "并发加大：吞吐先涨后平，TPOT 先平后陡", "tb"), step=0)
    f.add(axes(x0, y0, w, h, xticks=[(i / 6, str(b)) for i, b in enumerate(conc)],
               yticks=[(0.1, "低"), (0.5, "中"), (0.9, "高")]), step=0)
    f.add(text(x0 + w / 2, y0 + h + 40, "并发请求数", "ts td", "m"), step=0)
    pts_t = [(x0 + i / 6 * w, y0 + h - t / 3400 * h) for i, t in enumerate(tput)]
    pts_p = [(x0 + i / 6 * w, y0 + h - p / 45 * h) for i, p in enumerate(tpot)]
    f.add(polyline(pts_t, "va"), step=1)
    f.add(polyline(pts_p, "vb"), step=2)
    f.add(line(x0 + 16, y0 + 20, x0 + 44, y0 + 20, "va") + text(x0 + 50, y0 + 24, "吞吐（token/s）", "ts td"), step=1)
    f.add(line(x0 + 16, y0 + 42, x0 + 44, y0 + 42, "vb") + text(x0 + 50, y0 + 46, "TPOT（ms）", "ts td"), step=2)
    y_slo = y0 + h - 10 / 45 * h
    x_cross = x0 + (4 + (24 - 16) / (32 - 16)) / 6 * w
    f.add(line(x0, y_slo, x0 + w, y_slo, "lnd") + text(x0 + w - 4, y_slo - 6, "TPOT SLO 10 ms", "ts td", "e"), step=3)
    f.add(dot(x_cross, y_slo) + text(x_cross, y_slo + 24, "SLO 边界 ≈ 并发 24", "ts ta", "m"), step=4)
    f.add(text(20, 312, "吞吐还能继续涨，但越过 SLO 的部分不计入 goodput——成本要按 goodput 算。", "ts td"), step=5)
    f.save(OUT, anim=True)


def roofline_batch():
    P, WB = 8e9, 2
    BW, FLOPS = 3.35e12, 989e12
    KV_TOKEN = 2 * 32 * 8 * 128 * 2

    def step_ms(b: int, s: int) -> float:
        return ((P * WB + b * s * KV_TOKEN) / BW + 2 * P * b / FLOPS) * 1000

    bs = [1, 2, 4, 8, 16, 32, 64]
    f = Fig("roofline-batch", 720, 350, "每步时间随批大小与上下文长度的变化")
    x0, y0, w, h = 70, 46, 560, 200
    f.add(text(20, 26, "每步时间（ms）= (权重 + KV) ÷ 带宽 + 2·P·B ÷ 算力（8B fp16，H100 SXM）", "tb"), step=0)
    f.add(axes(x0, y0, w, h, xticks=[(i / 6, str(b)) for i, b in enumerate(bs)],
               yticks=[(0.0, "0"), (0.25, "4.5"), (0.5, "9"), (0.75, "13.5"), (1.0, "18")]), step=0)
    f.add(text(x0 + w / 2, y0 + h + 40, "批大小 B", "ts td", "m"), step=0)
    for k, (s, cls, lab) in enumerate([(512, "va", "上下文 512"), (4096, "vb", "上下文 4096")]):
        pts = [(x0 + i / 6 * w, y0 + h - step_ms(b, s) / 18 * h) for i, b in enumerate(bs)]
        f.add(polyline(pts, cls), step=1 + k)
        dy = -8 if k == 1 else 18
        f.add(text(pts[6][0] - 10, pts[6][1] + dy, lab, "ts td", "e"), step=1 + k)
    f.add(text(20, 306, "批 32、4096 上下文：每步要读 16 GiB 的 KV，比 14.9 GiB 的权重还多。", "ts td"), step=3)
    f.add(text(20, 330, "算力项到批 64 也只有约 1 ms——解码阶段始终是带宽说了算。", "ts td"), step=4)
    f.save(OUT, anim=True)


def roofline_levers():
    f = Fig("roofline-levers", 720, 320, "四个杠杆各自移动 Roofline 的哪个量")
    rows = [
        ("批大小 ×B", "强度 ×B", "权重只读一遍，算 B 个 token", "ca"),
        ("权重量化 fp16→fp8", "字节 ÷2，强度 ×2", "带宽受限时最多快 2×", "cb"),
        ("投机解码 γ+1", "有效 token ×(γ+1)", "代价：草稿模型也要前向", "cw"),
        ("MoE 稀疏激活", "读字节 ÷k", "代价：路由与 all-to-all", "cp"),
    ]
    for i, (name, effect, cost, cls) in enumerate(rows):
        y = 40 + i * 62
        f.add(box(20, y, 190, 44, name, cls), step=i)
        f.add(arrow(214, y + 22, 244, y + 22, "roofline-levers", "i"), step=i)
        f.add(box(250, y, 200, 44, effect, "c0"), step=i)
        f.add(text(466, y + 26, cost, "ts td"), step=i)
    f.add(text(20, 300, "解码在斜段：先减少要读的字节，再考虑换更快的算力。", "ts td"), step=5)
    f.save(OUT, anim=True)


def static_schedule():
    segs, t = [], 0
    for j in range(0, len(REQS), SLOTS):
        batch = REQS[j:j + SLOTS]
        for k, length in enumerate(batch):
            segs.append((k, t, t + length, j + k))
            segs.append((k, t + length, t + max(batch), None))
        t += max(batch)
    return segs, t


def continuous_schedule():
    free = [0] * SLOTS
    segs = []
    for idx, length in enumerate(REQS):
        k = min(range(SLOTS), key=lambda i: free[i])
        segs.append((k, free[k], free[k] + length, idx))
        free[k] += length
    return segs, max(free)


def history_static_vs_continuous():
    stat, t_stat = static_schedule()
    cont, t_cont = continuous_schedule()
    f = Fig("history-static-vs-continuous", 720, 360, "同样 8 个请求、4 个槽位：静态批与连续批")
    scale = 560 / t_stat
    f.add(text(20, 26, "8 个请求（输出长度 120/40/200/30/90/60/150/45），4 个并发槽位", "tb"), step=0)
    blocks = [("静态批：拼满 4 个才开工，整批一起结束", stat, t_stat, 50),
              ("连续批：每一步重新组批，槽位空出来就补", cont, t_cont, 190)]
    for k, (title, segs, total, y0) in enumerate(blocks):
        f.add(text(20, y0, title, "ts tb"), step=1 + k)
        for track in range(SLOTS):
            y = y0 + 14 + track * 20
            f.add(text(20, y + 13, f"槽位 {track + 1}", "ts td"), step=2 + k)
            for (tk, s, e, idx) in segs:
                if tk != track or e <= s:
                    continue
                cls = "c0" if idx is None else COLORS[idx % 4]
                f.add(rect(80 + s * scale, y, (e - s) * scale, 16, cls, 2), step=3 + k)
        f.add(text(80 + total * scale + 8, y0 + 27, f"{total} 步", "ts tb"), step=4 + k)
    f.add(legend(80, 310, [("ca", "在算"), ("c0", "空转等待")], gap=120), step=6)
    f.add(text(20, 336, "静态批 350 步、利用率 52.5%；连续批 250 步、利用率 73.5%（利用率 = 有效步数 ÷ 槽位数 × 总步数）。", "ts td"), step=7)
    f.save(OUT, anim=True)


def history_wastes():
    f = Fig("history-wastes", 720, 340, "每一代引擎补的是哪块短板")
    f.add(text(95, 26, "时代", "ts td", "m") + text(291, 26, "浪费", "ts td", "m") + text(569, 26, "办法", "ts td", "m"), step=0)
    rows = [
        ("逐 token 循环", "GPU 大半时间在等", "批处理"),
        ("静态批处理", "短请求等长请求", "连续批处理（Orca）"),
        ("连续批处理", "KV 预留与碎片", "PagedAttention（vLLM）"),
        ("混合部署", "预填充阻塞解码", "分块预填充 / PD 分离"),
        ("解码带宽受限", "每步只出 1 个 token", "投机解码 / MTP"),
    ]
    for i, (era, waste, fix) in enumerate(rows):
        y = 40 + i * 52
        f.add(box(20, y, 150, 40, era, "c0"), step=1 + i)
        f.add(box(186, y, 210, 40, waste, "cb"), step=1 + i)
        f.add(arrow(402, y + 20, 432, y + 20, "history-wastes", "a"), step=1 + i)
        f.add(box(438, y, 262, 40, fix, "ca"), step=1 + i)
    f.add(text(20, 318, "每一代都在补前一版的短板；代价是引擎越来越复杂，参数越来越多。", "ts td"), step=7)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (lifecycle_stream, lifecycle_loop, metrics_percentiles, metrics_throughput_latency,
               roofline_batch, roofline_levers, history_static_vs_continuous, history_wastes):
        fn()
        print("✓", fn.__name__)
