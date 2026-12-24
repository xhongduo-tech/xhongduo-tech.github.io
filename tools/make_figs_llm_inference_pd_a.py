#!/usr/bin/env python3
"""「PD 分离（上）」五页插图：pd-why / splitwise / distserve / mooncake / pd-variants。

用法：python tools/make_figs_llm_inference_pd_a.py
输出：content/projects/topics/llm-inference/figs/<页面 id>-*.svg

图中的数字全部来自本脚本内的复算或论文原文（注明比较口径），量级估计已在图注标明。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (A, Fig, arrow, axes, badge, box, bracket, curve, dot,  # noqa: E402
                           elbow, frame, grid, legend, line, lines, polyline, rect,
                           text, tw, wrap, wrapped)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "llm-inference" / "figs"

# ---- 复算用常量：70B 级模型（80 层 / 8 KV 头 / 128 维 / bf16），8 卡 H100 SXM
P70 = 70e9
KV_TOK = 2 * 80 * 8 * 128 * 2          # 327680 B = 320 KiB / token
F_GPU = 989e12 / 8                      # 每卡 bf16 稠密算力
BW_GPU = 3.35e12                        # 每卡 HBM 带宽
W_GPU = 2 * P70 / 8                     # 每卡权重字节
KV_GPU = KV_TOK / 8                     # 每卡每 token 的 KV 字节（TP=8）


def note_rows(f, y0, rows, gap=26, step0=1, max_px=676):
    """左侧对齐的注释行；按像素折行，返回下一行可用 y。"""
    y = y0
    for i, s in enumerate(rows):
        rs = wrap(s, max_px, 11.5)
        f.add(wrapped(20, y, s, max_px, "ts td", "", 16), step=step0 + i)
        y += gap + (len(rs) - 1) * 16
    return y


def cell(x, y, w, h, txt, cls="c0", head=False):
    """图里的表格单元：圆角框 + 左上对齐的两行内文字。"""
    ls = wrap(txt, w - 12, 11.5)[:2]
    body = "".join(text(x + 6, y + 17 + i * 15, r, "ts tb" if head else "ts td") for i, r in enumerate(ls))
    return rect(x, y, w, h, cls, 3) + body


# ================================================================ pd-why

def pd_why_roofline():
    name = "pd-why-roofline-two-phase"
    f = Fig(name, 720, 330, "预填充与解码在 A100 / H100 roofline 上的位置")
    x0, y0, w, h = 60, 58, 620, 96
    fx = lambda v: math.log10(v) / 4.0
    f.add(text(20, 24, "两个阶段各站 roofline 一边（横轴对数：每读 1 字节做多少次浮点运算）", "tb"), step=0)
    f.add(axes(x0, y0, w, h, xticks=[(0, "1"), (0.25, "10"), (0.5, "100"), (0.75, "1k"), (1, "10k")], yticks=[]), step=0)
    xa, xh = x0 + fx(153) * w, x0 + fx(295) * w
    f.add(rect(x0, y0 + 12, xa - x0, 50, "cb ghost", 3), step=1)
    f.add(rect(xh, y0 + 12, x0 + w - xh, 50, "ca ghost", 3), step=1)
    f.add(text(x0 + (xa - x0) / 2, y0 + 42, "带宽受限：解码落在这一侧", "ts td", "m"), step=1)
    f.add(text(xh + (x0 + w - xh) / 2, y0 + 42, "算力受限：长提示词预填充", "ts td", "m"), step=1)
    f.add(line(xa, y0 + 12, xa, y0 + 62, "lnd") + text(xa - 6, y0 + 8, "A100 拐点 153", "ts td", "e"), step=2)
    f.add(line(xh, y0 + 12, xh, y0 + 62, "lnd") + text(xh + 6, y0 + 8, "H100 拐点 295", "ts td"), step=2)
    pts = [(24.5, 270, "解码 25", "m"), (128.0, 398, "短提示 L=128：128", "m"), (4057.0, 700, "长提示 L=4096：4057", "e")]
    for ai, lx, lab, anc in pts:
        px = x0 + fx(ai) * w
        f.add(dot(px, 134) + text(lx, 150, lab, "ts td", anc), step=3)
    f.add(line(x0, 134, x0 + w, 134, "ln"), step=3)
    note_rows(f, 196, [
        "① 拐点 = 峰值算力 ÷ 峰值带宽：H100 989 TFLOPS / 3.35 TB/s = 295；A100 312 TFLOPS / 2.04 TB/s ≈ 153（FLOP/byte）。",
        "② 解码（B=32、S=4096、70B、bf16）：每 token 做 2P 次浮点、读 2P 字节权重 + 全部 KV，算术强度约 25。",
        "③ 预填充（L=4096）：读一遍权重做 L 份运算，约 4057；但 L=128 时只有 128 —— 短提示词并不算力受限。",
        "④ 两条曲线的形状也不同：预填充的注意力项随 L² 长，解码的 KV 读随 S 线性长；伸缩方向相反。",
    ], gap=26, step0=4)
    f.save(OUT, anim=True)


def pd_why_interference():
    name = "pd-why-interference"
    f = Fig(name, 720, 406, "分块预填充把长停顿切短，但没有消掉")
    x0, y0, w, h = 68, 56, 600, 196
    ymax, xmax = 320.0, 2048.0

    def step_ms(c):
        comp = 2 * (P70 / 8) * (c + 32) / F_GPU
        mem = (W_GPU + 32 * 4096 * KV_GPU + c * KV_GPU) / BW_GPU
        return max(comp, mem) * 1e3

    f.add(axes(x0, y0, w, h, xticks=[(0, "0"), (0.25, "512"), (0.5, "1024"), (0.75, "1536"), (1, "2048")],
               yticks=[(0, "0"), (0.25, "80"), (0.5, "160"), (0.75, "240"), (1, "320")]), step=0)
    pts = [(x0 + c / xmax * w, y0 + h - step_ms(c) / ymax * h) for c in range(0, 2049, 32)]
    f.add(polyline(pts, "va"), step=1)
    ys = y0 + h - 50 / ymax * h
    yp = y0 + h - step_ms(0) / ymax * h
    f.add(line(x0, ys, x0 + w, ys, "lnd") + text(x0 + 8, ys - 6, "TPOT 预算 50 ms", "ts td"), step=1)
    f.add(line(x0, yp, x0 + w, yp, "lnd") + text(x0 + 8, yp - 6, "纯解码一步 6.8 ms（B=32, S=4096）", "ts td"), step=1)
    cx = x0 + 304 / xmax * w
    f.add(dot(cx, y0 + h - step_ms(304) / ymax * h, "dotc"), step=2)
    f.add(text(cx + 10, 196, "约 300 token/块", "ts ta"), step=2)
    f.add(text(x0 + w / 2, y0 + h + 38, "每步混入批里的预填充块大小 C（token）", "ts td", "m"), step=2)
    note_rows(f, 312, [
        "① 条件：70B、bf16、8×H100（TP=8），解码批 B=32、上下文 S=4096；不混预填充时这一步 6.8 ms。",
        "② 混入 C 个预填充 token 后算力项 ≈ 0.142 ms × (C+32)：C=256 → 40.8 ms，C=2048 → 294 ms，整段 8192 → 1164 ms。",
        "③ 所以分块预填充是用 TTFT 换 ITL：块切小，停顿变密；块切大，每个解码 token 都被拖住。",
    ], gap=26, step0=3)
    f.save(OUT, anim=True)


def pd_why_split_arch():
    name = "pd-why-split-architecture"
    f = Fig(name, 720, 372, "混跑与分离：拆开之后多了调度、传输、故障三件事")
    f.add(text(20, 24, "混跑 vs 分离：拆开之后多了什么", "tb"), step=0)
    f.add(frame(20, 40, 320, 180, "混合池：一份连续的批"), step=0)
    f.add(box(36, 74, 130, 44, "预填充块 C\n算力受限", "cw"), step=1)
    f.add(box(186, 74, 130, 44, "解码 token\n带宽受限", "cb"), step=1)
    f.add(text(36, 148, "· 预填充块把 ITL 撑大", "ts td"), step=2)
    f.add(text(36, 170, "· 长上下文的 KV 占住显存", "ts td"), step=2)
    f.add(text(36, 192, "· 两阶段共用一套并行度", "ts td"), step=2)
    f.add(frame(360, 40, 340, 180, "P / D 分离：两套资源池"), step=3)
    f.add(box(376, 74, 130, 52, "P 池\nTTFT 目标", "cw", sub="大 TP / SP 并行"), step=4)
    f.add(box(550, 74, 134, 52, "D 池\nTPOT 目标", "cb", sub="大 batch / 长驻 KV"), step=4)
    f.add(arrow(510, 100, 546, 100, name, "i"), step=4)
    f.add(text(528, 92, "KV", "ts tb", "m"), step=4)
    f.add(text(376, 148, "· P 池不长期持有生成的 KV", "ts td"), step=5)
    f.add(text(376, 170, "· D 池不做预填充，ITL 稳定", "ts td"), step=5)
    f.add(text(376, 192, "· 两侧并行度、机器类型可不同", "ts td"), step=5)
    f.add(text(20, 246, "拆开之后多出来的三件事", "tb"), step=6)
    f.add(box(20, 258, 214, 76, "调度", "cw", sub="配对、路由、扩缩容"), step=7)
    f.add(box(253, 258, 214, 76, "传输", "cp", sub="KV 复制、带宽、首 token"), step=7)
    f.add(box(486, 258, 214, 76, "故障", "cb", sub="一侧故障，另一侧 KV 无主"), step=7)
    f.add(text(20, 356, "每拆一类，都要在「谁做决策、数据怎么到、坏了怎么办」上补一笔工程债。", "ts td"), step=8)
    f.save(OUT, anim=True)


def pd_why_when():
    name = "pd-why-when"
    f = Fig(name, 720, 424, "传输时间与预填充时间：什么规模才划算")
    x0, y0, w, h, ymax = 64, 54, 600, 180, 1200.0
    f.add(text(20, 24, "KV 传输 vs 预填充算力时间（70B、bf16、8×H100、KV 按 TP=8 分片）", "tb"), step=0)
    f.add(axes(x0, y0, w, h, xticks=[(0.105, "L=512"), (0.355, "L=1k"), (0.605, "L=4k"), (0.855, "L=8k")],
               yticks=[(0, "0"), (0.25, "300"), (0.5, "600"), (0.75, "900"), (1, "1200")]), step=0)
    ls = [512, 1024, 4096, 8192]
    for g, lp in enumerate(ls):
        pf = 2 * P70 * lp / 989e12 * 1e3
        kv_b = lp * KV_TOK
        tr = kv_b / 50e9 * 1e3
        gx = 80 + g * 150
        for k, (val, cls) in enumerate([(pf, "cw"), (tr, "ca")]):
            bx = gx + k * 50
            bh = val / ymax * h
            f.add(bar_rect(bx, y0 + h - bh, 44, bh, cls), step=1 + g)
            f.add(text(bx + 22, y0 + h - bh - 5, f"{val:.0f}" if val >= 10 else f"{val:.1f}", "ts td", "m"), step=1 + g)
    note_rows(f, 300, [
        "横轴：提示词长度 L；黄 = 预填充算力时间（ms，100% MFU 理想值）；绿 = KV 传输（ms，50 GB/s 单向）。",
        "① 每 token KV = 320 KiB（80 层 / 8 KV 头 / 128 维 / bf16）；L=4096 的 KV 1.25 GiB，L=8192 是 2.5 GiB。",
        "② A100 上 4096 token 的预填充理想值是 1838 ms；H100 是 580 ms（真实 MFU 更低，只会更大）。",
        "③ 25 GB/s 的单卡 IB 传 1.25 GiB 要 54 ms；换 25 GbE（约 3.1 GB/s）要 430 ms —— 比不算还慢。",
        "④ 结论：有 RDMA 网络、提示词偏长、集群够大（P、D 都能成池），才值得拆；否则先做分块预填充与缓存感知路由。",
    ], gap=25, step0=3)
    f.save(OUT, anim=True)


def bar_rect(x, y, w, h, cls):
    """高度可以为 0 的竖条（bar() 不能吃 0 高度）。"""
    hh = max(h, 1.0)
    return rect(x, y, w, hh, cls, 3)

# ================================================================ splitwise

def splitwise_arch():
    name = "splitwise-arch"
    f = Fig(name, 720, 420, "Splitwise：三个机器池与两级调度")
    f.add(text(20, 24, "Splitwise：三个机器池 + 两级调度", "tb"), step=0)
    f.add(box(180, 36, 360, 40, "CLS（集群级调度）：为新请求配对 prompt / token 机器", "ca"), step=1)
    f.add(frame(20, 92, 300, 110, "Prompt 池"), step=2)
    f.add(box(40, 120, 120, 40, "Prompt 机", "cw"), step=2)
    f.add(box(170, 120, 120, 40, "Prompt 机", "cw"), step=2)
    f.add(text(34, 186, "算完 prompt，把 KV 发出去", "ts td"), step=3)
    f.add(frame(400, 92, 300, 110, "Token 池"), step=2)
    f.add(box(420, 120, 120, 40, "Token 机", "cb"), step=2)
    f.add(box(550, 120, 120, 40, "Token 机", "cb"), step=2)
    f.add(text(414, 186, "只做解码，连续批处理", "ts td"), step=3)
    f.add(arrow(322, 142, 396, 142, name, "i"), step=3)
    f.add(text(360, 132, "KV", "ts tb", "m"), step=3)
    f.add(text(360, 170, "单边 put", "ts td", "m"), step=3)
    f.add(arrow(240, 76, 240, 90, name, "b"), step=1)
    f.add(arrow(500, 76, 500, 90, name, "b"), step=1)
    f.add(frame(180, 226, 360, 100, "混合池：空闲机器临时换身份"), step=4)
    f.add(box(200, 256, 110, 40, "P 身份", "cw"), step=5)
    f.add(box(330, 256, 110, 40, "T 身份", "cb"), step=5)
    f.add(text(200, 314, "另一半队列空着就借出去，长期失衡才重新划池", "ts td"), step=5)
    f.add(arrow(140, 204, 214, 246, name, "i", "lnd"), step=6)
    f.add(arrow(600, 204, 506, 246, name, "i", "lnd"), step=6)
    note_rows(f, 344, [
        "两级调度：CLS 管机器池与配对（决定谁在哪个池），MLS 在每台机器上维持待处理队列与连续批。",
        "配对时同时选定 prompt 机与 token 机 —— 这样 KV 传输能和 prompt 计算重叠，而不是算完再找地方。",
        "池比例按预期负载与输入/输出长度分布预先划好；负载变了先在混合池里借调，偏差大了才粗粒度重新划池。",
    ], gap=25, step0=7)
    f.save(OUT, anim=True)


def splitwise_kv_transfer():
    name = "splitwise-kv-transfer"
    f = Fig(name, 720, 380, "KV 传输与预填充计算重叠，只留一条尾巴")
    f.add(text(20, 24, "Prompt 机算一段、发一段；Token 机等首 token", "tb"), step=0)
    f.add(text(660, 48, "时间 →", "ts td", "e"), step=0)
    f.add(text(20, 92, "预填充计算", "ts td"), step=1)
    f.add(text(20, 128, "KV 传输", "ts td"), step=1)
    for i in range(5):
        x = 80 + i * 62
        f.add(rect(x, 74, 58, 30, "cw", 3), step=1)
        f.add(rect(x + 38, 112, 58, 24, "cp", 3), step=1 + (i % 2))
    f.add(text(20, 196, "Token 机", "ts td"), step=3)
    f.add(rect(390, 176, 46, 30, "ca", 3) + text(413, 196, "首", "ts", "m"), step=3)
    for i in range(4):
        x = 440 + i * 44
        f.add(rect(x, 176, 40, 30, "ca", 3), step=4)
    f.add(text(450, 128, "尾巴 5–8 ms", "ts td"), step=4)
    f.add(bracket(80, 390, 168, "预填充时间", "lnd", up=False), step=5)
    f.add(text(424, 62, "MSCCL++ 单边 put：接收端不发接收指令", "ts td"), step=5)
    note_rows(f, 240, [
        "① KV 在预填充过程中逐段产生：每层/每块算完就能发，不必等整段 prompt 结束。",
        "② 论文实测：非重叠的传输尾巴在 A100 集群约 8 ms、H100 集群约 5 ms；用 IB 上的单边 put。",
        "③ 对用户可见的唯一影响是第二个 token 的到达时间（第一个 token 在 prompt 算完就出）。",
        "④ 前提是 IB 带宽够：论文时代每对 GPU 25–50 GB/s；带宽不够时尾巴会占到 TBT 的可观比例。",
    ], gap=28, step0=6)
    f.save(OUT, anim=True)


def splitwise_workload_ratio():
    name = "splitwise-workload-ratio"
    f = Fig(name, 720, 356, "两类负载里预填充占 E2E 的比例完全不同")
    f.add(text(20, 24, "同一套机器配比不可能同时适配 coding 与 conversation", "tb"), step=0)
    rows = [("A100 coding", 185, 856), ("A100 conversation", 155, 4957),
            ("H100 coding", 95, 493), ("H100 conversation", 84, 3387)]
    x0, bw = 170, 380
    for i, (lab, ttft, e2e) in enumerate(rows):
        y = 54 + i * 44
        frac = ttft / e2e
        f.add(text(160, y + 19, lab, "ts tb", "e"), step=1)
        f.add(rect(x0, y, bw * frac, 28, "cw", 3), step=1)
        f.add(rect(x0 + bw * frac, y, bw * (1 - frac), 28, "cb", 3), step=1)
        f.add(text(x0 + bw + 8, y + 19, f"{frac * 100:.1f}% / {(1 - frac) * 100:.1f}%", "ts td"), step=2)
    f.add(text(x0, 248, "黄 = TTFT（预填充到首 token）；蓝 = E2E − TTFT（后续解码）；右侧是占比", "ts td"), step=3)
    f.add(text(x0, 272, f"TTFT / E2E（ms）：" + "；".join(f"{lab} {t}/{e}" for lab, t, e in rows[:2]), "ts td"), step=3)
    note_rows(f, 302, [
        "① 数据：Splitwise Table IV，P50 单请求指标，BLOOM-176B 与 Llama-70B 用 vLLM 跑在 8 卡机上。",
        "② coding 类负载输出极短：预填充占 E2E 的 22%（A100）；conversation 输出长，只占 3%。",
        "③ 负载形态变了，P 池与 T 池的最佳配比就变了 —— 这是 Splitwise 需要一个可伸缩混合池的直接原因。",
    ], gap=22, step0=4)
    f.save(OUT, anim=True)


def splitwise_results():
    name = "splitwise-results"
    f = Fig(name, 720, 356, "Splitwise 论文报告的两组收益")
    f.add(text(20, 24, "Splitwise 的收益（论文摘要口径：均为与现行混跑集群相比的上界）", "tb"), step=0)
    x0, y0, w, h, unit = 290, 56, 360, 168, 150.0
    f.add(axes(x0, y0, w + 10, h, xticks=[(0, "0"), (0.4167, "1.0"), (0.8333, "2.0")], yticks=[]), step=0)
    f.add(line(x0 + unit, y0, x0 + unit, y0 + h, "lnd"), step=0)
    f.add(text(x0 + unit, 46, "基线", "ts td", "m"), step=0)
    rows = [("现行混跑集群（基线）", 1.00, "c0", "1.00"),
            ("Splitwise：吞吐 +40%、成本 −20%", 1.40, "ca", "1.40"),
            ("Splitwise：同成本、同功耗预算", 2.35, "cp", "2.35")]
    for i, (lab, val, cls, v) in enumerate(rows):
        y = 62 + i * 52
        f.add(text(x0 - 8, y + 22, lab, "ts tb", "e"), step=1)
        f.add(rect(x0, y, unit * val, 32, cls, 3), step=1)
        f.add(text(x0 + unit * val / 2, y + 21, v, "ts", "m"), step=2)
    note_rows(f, 270, [
        "① 口径：相对吞吐（基线 = 1.0），来源是事件驱动模拟器 + 生产 trace（BLOOM-176B / Llama-70B、vLLM、DGX-A100/H100）。",
        "② 论文还给出两种异构/限功耗形态：H100 做 prompt + A100 做 token；或 token 机降到 70% 额定功耗。",
        "③ 成本-吞吐曲线上的最优点例子：coding 负载 70 RPS → 27 台 prompt + 3 台 token（比例 9:1，不是对半分）。",
    ], gap=25, step0=3)
    f.save(OUT, anim=True)


# ================================================================ distserve

def distserve_placement():
    name = "distserve-placement"
    f = Fig(name, 720, 372, "DistServe 放置：给两阶段各自找并行方案，再按到达率复制")
    f.add(text(20, 24, "DistServe 的放置：两阶段各自选并行方案，再按目标速率复制", "tb"), step=0)
    f.add(frame(20, 40, 200, 160, "输入"), step=0)
    f.add(lines(32, 68, ["TTFT / TPOT 目标", "输入 / 输出长度分布", "到达率 R", "GPU 显存 C", "节点内 / 跨节点带宽"], "ts td", "", 22), step=1)
    f.add(box(240, 46, 220, 66, "Prefill 实例方案", "cw", sub="并行度 + 实例数 n=⌈R/goodput_p⌉"), step=2)
    f.add(box(240, 130, 220, 66, "Decoding 实例方案", "cb", sub="并行度 + 实例数 m=⌈R/goodput_d⌉"), step=2)
    f.add(arrow(222, 120, 236, 120, name, "i"), step=2)
    f.add(frame(480, 40, 220, 160, "放置约束（按集群带宽）"), step=3)
    f.add(lines(492, 72, ["高节点亲和（IB）：", "两阶段可放任意两节点", "低亲和（25 Gb/s）：", "尽量同节点、少跨机", "枚举 + 二分 + 模拟", "复杂度 O(N · M²)"], "ts td", "", 20), step=3)
    f.add(arrow(462, 96, 476, 96, name, "i"), step=3)
    f.add(frame(20, 214, 680, 124, "运行时与重规划"), step=4)
    f.add(lines(32, 242, [
        "· 服务器：4 节点 × 8×A100-80GB，节点内 NVLink，跨节点 25 Gb/s（论文实测环境）。",
        "· 目标函数：SLO 达成率（如 90%）约束下的最大每卡 goodput —— 比「最大吞吐」更贴近成本。",
        "· 调度：FCFS 下发；prefill 批按 token 数凑到 L_m；解码端「拉」KV，prefill 端显存当队列缓冲。",
        "· 重规划：负载画像（平均输入/输出长度、到达率）明显偏移时重跑放置；论文未做抢占与容错。",
    ], "ts td", "", 22), step=4)
    f.save(OUT, anim=True)


def distserve_goodput():
    name = "distserve-goodput"
    f = Fig(name, 720, 420, "拆开后的每卡 goodput：1.6 → 3.3 rps")
    f.add(text(20, 24, "论文 Figure 1 的例子：13B、单 A100、90% SLO 达成", "tb"), step=0)
    x0, y0, w, h, unit = 250, 52, 420, 216, 35.0
    f.add(axes(x0, y0, w, h, xticks=[(0, "0"), (0.25, "3"), (0.5, "6"), (0.75, "9"), (1, "12")], yticks=[]), step=0)
    rows = [("混跑：单卡总 goodput", 1.6, "c0", "1.6"),
            ("分离后：单卡只做 prefill", 5.6, "cw", "5.6"),
            ("分离后：单卡只做 decoding", 10.0, "cb", "10.0"),
            ("2P + 1D 摊到每张卡（10/3）", 3.3, "ca", "3.3")]
    for i, (lab, val, cls, v) in enumerate(rows):
        y = 60 + i * 52
        f.add(text(x0 - 8, y + 22, lab, "ts tb", "e"), step=1)
        f.add(rect(x0, y, unit * val, 32, cls, 3), step=1 + (i // 2))
        f.add(text(x0 + unit * val / 2, y + 21, v, "ts", "m"), step=1 + (i // 2))
    f.add(text(x0 + unit * 3.3 + 8, 226, "= 2.1 ×", "ts ta"), step=3)
    f.add(text(x0 + w / 2, y0 + h + 38, "每卡 goodput（rps）", "ts td", "m"), step=3)
    note_rows(f, 328, [
        "① 条件：OPT-13B、FP16、A100-80GB；SLO 达成率 90%；负载模拟「给文章写短摘要」（TTFT 与 TPOT 都有约束）。",
        "② 混跑时由更紧的那个 SLO 决定每卡 goodput（1.6 rps）；独立服务时 P 是 5.6 rps、D 是 10 rps。",
        "③ 配 2 卡 P + 1 卡 D：整组 10 rps，摊到每卡 3.3 rps，是混跑的 2.1 倍 —— 这就是「拆开能降成本」的算法。",
        "④ 注意：分离换来的不是「单卡延迟更低」，而是「同样 SLO 下每卡能服务更多请求」。",
    ], gap=24, step0=4)
    f.save(OUT, anim=True)


def distserve_sched():
    name = "distserve-sched"
    f = Fig(name, 720, 400, "DistServe 的在线调度：FCFS + token 预算批 + 拉式 KV")
    f.add(text(20, 24, "DistServe 运行时：一个中央控制器，两池各自凑批，KV 由解码端来拉", "tb"), step=0)
    f.add(box(20, 44, 104, 46, "请求到达", "cb"), step=0)
    f.add(box(150, 44, 140, 46, "中央控制器\nFCFS", "c0"), step=0)
    f.add(box(320, 44, 180, 46, "Prefill 实例池\n（挑最短队列）", "cw"), step=0)
    f.add(box(534, 44, 166, 46, "Decode 实例池\n（挑最低负载）", "cb"), step=0)
    f.add(arrow(126, 67, 148, 67, name, "i"), step=1)
    f.add(arrow(292, 67, 318, 67, name, "i"), step=1)
    f.add(arrow(502, 67, 532, 67, name, "i", "lnd"), step=1)
    f.add(text(516, 40, "拉 KV", "ts td", "m"), step=1)
    f.add(box(320, 130, 180, 60, "Prefill 批\n凑到 L_m 个 token", "cw", sub="短于 L_m 打包，长于 L_m 单条"), step=2)
    f.add(box(534, 130, 166, 60, "Decode 批\nL_m = 最大批大", "cb"), step=2)
    f.add(arrow(410, 92, 410, 128, name, "i"), step=2)
    f.add(arrow(617, 92, 617, 128, name, "i"), step=2)
    f.add(box(320, 214, 180, 56, "Prefill 端显存\n当队列缓冲", "cw", sub="保留 KV，等解码端来拉"), step=3)
    f.add(arrow(410, 192, 410, 212, name, "i"), step=3)
    f.add(arrow(548, 246, 612, 220, name, "i", "lnd"), step=3)
    f.add(frame(20, 130, 280, 140, "为什么按 token 数凑批"), step=4)
    f.add(lines(32, 160, [
        "L_m：单条序列就能打满 GPU 的长度",
        "（OPT-13B / A100 上约 512 token）",
        "批内总 token 接近 L_m，执行时间稳，",
        "流水线不因长短不齐冒气泡。",
        "不可抢占：长请求会堵住短请求。",
    ], "ts td", "", 21), step=4)
    f.add(box(20, 286, 680, 42, "论文自述：未做抢占与容错 —— 两池互相依赖，单点故障可能扩散", "cw"), step=5)
    f.add(text(20, 356, "重规划：负载画像明显偏移时重跑放置（秒级），重载权重分钟级；突发流量下解码端「拉」KV 而不是 prefill「推」。", "ts td"), step=6)
    f.save(OUT, anim=True)


def distserve_vs_splitwise():
    name = "distserve-vs-splitwise"
    f = Fig(name, 720, 380, "Splitwise 与 DistServe 的差别一张表")
    f.add(text(20, 24, "Splitwise vs DistServe：都在拆，但拆的单位和优化目标不同", "tb"), step=0)
    cols = [(20, 112, "维度"), (132, 268, "Splitwise（2023-11）"), (400, 300, "DistServe（2024-01）")]
    f.add("".join(cell(x, 40, w, 30, t, "c0", head=True) for x, w, t in cols), step=0)
    rows = [
        ("拆分单位", "机器池：prompt / token / 混合", "实例组：prefill / decoding 实例（可跨节点）"),
        ("优化目标", "吞吐、成本、功耗三选一或同时", "SLO 达成率约束下的每卡 goodput"),
        ("并行度", "同构池内同一套并行配置", "两阶段各自选 intra-op / inter-op 与并行度"),
        ("调度", "CLS 配对 + MLS 批处理 + 混合池借调", "中央控制器 FCFS + token 预算批 + 重规划"),
        ("KV 传输", "IB 单边 put，与 prompt 计算重叠", "prefill 端保留，decoding 端按需 pull"),
        ("评价", "事件驱动模拟器 + 生产 trace", "32×A100 实测 + 模拟（高/低节点亲和）"),
    ]
    for i, r in enumerate(rows):
        y = 72 + i * 46
        f.add(cell(20, y, 112, 42, r[0], "c0", head=True), step=1 + i)
        f.add(cell(132, y, 268, 42, r[1], "cw"), step=1 + i)
        f.add(cell(400, y, 300, 42, r[2], "cb"), step=1 + i)
    f.add(text(20, 364, "两篇互引为同期工作；DistServe 进一步把「并行度」也从池的约束里解耦，并用 SLO 达成率定义目标。", "ts td"), step=8)
    f.save(OUT, anim=True)


# ================================================================ mooncake

def mooncake_arch():
    name = "mooncake-arch"
    f = Fig(name, 720, 392, "Mooncake：P 池、D 池、中心化 KVCache 池与 Conductor")
    f.add(text(20, 24, "Mooncake：预填充池、解码池、KVCache 池与 Conductor", "tb"), step=0)
    f.add(box(250, 36, 220, 44, "Conductor 全局调度\n选 (P, D) 对", "ca"), step=1)
    f.add(frame(20, 100, 300, 120, "Prefill 池（可多机、可按层预填充）"), step=1)
    f.add(box(36, 132, 124, 44, "P 实例", "cw"), step=2)
    f.add(box(170, 132, 124, 44, "P 实例", "cw"), step=2)
    f.add(text(34, 202, "从前缀缓存起步，边算边把 KV 吐出去", "ts td"), step=2)
    f.add(frame(400, 100, 300, 120, "Decode 池（连续批处理）"), step=1)
    f.add(box(416, 132, 124, 44, "D 实例", "cb"), step=2)
    f.add(box(550, 132, 124, 44, "D 实例", "cb"), step=2)
    f.add(text(414, 202, "收齐 KV 后进入连续批，长驻显存", "ts td"), step=2)
    f.add(frame(20, 240, 300, 108, "KVCache 池：CPU DRAM / SSD"), step=3)
    f.add(lines(32, 280, ["· 分页块，每块带前缀哈希去重", "· 热点块由调度侧触发迁移/复制", "· 可对相外提供 context caching"], "ts td", "", 20), step=3)
    f.add(frame(400, 240, 300, 108, "传输：Messenger / Transfer Engine"), step=3)
    f.add(lines(412, 280, ["· GPUDirect RDMA，跨 CPU / GPU / SSD", "· 拓扑感知选路 + 多网卡分片", "· 按层异步 load / store，与计算重叠"], "ts td", "", 20), step=3)
    f.add(arrow(300, 80, 190, 98, name, "i", "lnd"), step=4)
    f.add(arrow(420, 80, 530, 98, name, "i", "lnd"), step=4)
    f.add(arrow(322, 160, 396, 160, name, "i", "lnd"), step=4)
    f.add(text(360, 150, "KV", "ts tb", "m"), step=4)
    f.add(text(360, 186, "经 Messenger", "ts td", "m"), step=4)
    f.add(arrow(170, 222, 170, 238, name, "w"), step=5)
    f.add(arrow(110, 238, 110, 222, name, "b"), step=5)
    f.add(arrow(550, 222, 550, 238, name, "i"), step=5)
    f.add(text(20, 374, "关键取舍：KV 放在整簇的 CPU DRAM/SSD 里，前缀命中与搬运时机由全局元数据决定，而不是只靠本机显存。", "ts td"), step=6)
    f.save(OUT, anim=True)


def mooncake_scheduler():
    name = "mooncake-scheduler"
    f = Fig(name, 720, 388, "Conductor 的缓存感知调度：按预计 TTFT 选 P 实例")
    f.add(text(20, 24, "Conductor 的缓存感知调度（论文 Algorithm 1 的骨架）", "tb"), step=0)
    f.add(box(20, 40, 110, 44, "请求 R", "cb"), step=1)
    f.add(box(150, 40, 150, 44, "PrefixHash(R, B)", "cw"), step=1)
    f.add(box(320, 40, 170, 44, "FindBestPrefixMatch\n(P, block_keys)", "cw"), step=1)
    f.add(box(510, 40, 190, 44, "逐实例估算\nT_queue + T_prefill", "c0"), step=1)
    f.add(arrow(132, 62, 148, 62, name, "i"), step=2)
    f.add(arrow(302, 62, 318, 62, name, "i"), step=2)
    f.add(arrow(492, 62, 508, 62, name, "i"), step=2)
    f.add(box(20, 118, 220, 62, "命中量 / 本实例前缀 ≥ 阈值", "cw", sub="T_queue + T_prefill，选 TTFT 最小"), step=3)
    f.add(box(250, 118, 220, 62, "命中量 < 平衡阈值", "cp", sub="把最好的前缀搬过来，再算"), step=3)
    f.add(box(484, 118, 216, 62, "三个候选都不满足 SLO", "cw", sub="不进队，返回 HTTP 429"), step=3)
    f.add(text(128, 108, "①", "ts tb", "m"), step=3)
    f.add(text(360, 108, "②", "ts tb", "m"), step=3)
    f.add(text(592, 108, "③", "ts tb", "m"), step=3)
    f.add(box(20, 210, 680, 40, "取候选里 TTFT 最小的 (P, D)，立刻更新该实例的缓存与队列视图", "ca"), step=4)
    note_rows(f, 284, [
        "① 打分不用「已分配请求数」，而用预计 TTFT：前缀命中越长 T_prefill 越小；但排队久，TTFT 就大。",
        "② 搬运也算进 TTFT：命中在别的机器上时，按链路与要搬的块数估 T_transfer，再与命中少的实例比。",
        "③ 选完即更新实例的缓存表与队列时间；SLO 不可达时直接 429，而不是让请求在队列里超时。",
        "④ 缓存分布本身也要均衡：热点块（系统提示词）用启发式自动迁移复制，避免所有请求挤同一台。",
    ], gap=23, step0=5)
    f.save(OUT, anim=True)


def mooncake_overload():
    name = "mooncake-overload"
    f = Fig(name, 720, 400, "Early Rejection 与反相振荡（示意图，非实测曲线）")
    f.add(text(20, 24, "把负载判断提前到预填充之前：先看懂反相振荡与预测", "tb"), step=0)
    f.add(frame(20, 40, 330, 196, "按「当前 D 负载」提前判：滞后 → 反相"), step=0)
    f.add(frame(370, 40, 330, 196, "预测「预填充之后」的 D 负载：同向"), step=0)
    for px in (30, 380):
        f.add(line(px + 6, 92 + 100, px + 318, 92 + 100, "lnd"), step=1)
        f.add(text(px + 310, 100 + 96, "阈值", "ts td", "e"), step=1)
    def wave(px, phase, cls):
        pts = []
        for k in range(0, 101):
            t = k / 100
            v = 0.5 + 0.32 * math.sin(2 * math.pi * t * 1.5 + phase)
            pts.append((px + t * 300, 84 + (1 - v) * 118))
        return polyline(pts, cls)

    f.add(wave(36, 0.0, "vb2"), step=1)            # 左：P 与 D 反相
    f.add(wave(36, math.pi, "vb"), step=1)
    f.add(wave(388, 0.0, "vb2"), step=2)           # 右：预测后同向、小幅相位差
    f.add(wave(388, 0.6, "vb"), step=2)
    f.add(text(40, 224, "黄 = P 池负载；蓝 = D 池负载", "ts td"), step=3)
    f.add(text(390, 224, "黄 = P 池负载；蓝 = D 池负载", "ts td"), step=3)
    f.add(text(20, 254, "⚠ 示意图：按论文 §7.3 的定性描述画，不是实测曲线。", "ts ta"), step=4)
    note_rows(f, 280, [
        "① 预填充完才判断解码会不会满载 → 被拒的请求白算了预填充；于是把负载判断提前到预填充之前（Early Rejection）。",
        "② 但拿「此刻的 D 负载」提前判断，相当于用滞后一个预填充时长的旧信息：P 与 D 负载开始反相摆动（实测 20 台、20 分钟）。",
        "③ 改成系统级预测：假设每个请求解码耗时 t_d，把在服务的请求推到「现在 + 预填充耗时」再看 D 的批量与 TBT。",
        "④ 论文没做逐请求输出长度预测（代价高、过载时更不可行），选的是便宜的系统级预测。",
    ], gap=24, step0=5)
    f.save(OUT, anim=True)


def mooncake_transfer():
    name = "mooncake-transfer"
    f = Fig(name, 720, 400, "传输引擎：拓扑感知选路与多网卡分片")
    f.add(text(20, 24, "传输引擎：拓扑感知选路 + 多网卡分片（Messenger / Transfer Engine）", "tb"), step=0)
    f.add(frame(20, 40, 330, 200, "节点 A：内存位置 → 首选 / 备选 NIC"), step=0)
    f.add(text(30, 84, "内存位置", "ts tb"), step=1)
    f.add(text(140, 84, "NIC 0", "ts tb"), step=1)
    f.add(text(190, 84, "NIC 1", "ts tb"), step=1)
    f.add(text(240, 84, "NIC 2", "ts tb"), step=1)
    f.add(text(290, 84, "NIC 3", "ts tb"), step=1)
    mems = ["cpu:0", "cpu:1", "cuda:0", "cuda:1"]
    prefer = {(0, 0): "ca", (0, 1): "c0", (0, 2): "c0", (0, 3): "c0",
              (1, 0): "c0", (1, 1): "ca", (1, 2): "c0", (1, 3): "c0",
              (2, 2): "ca", (2, 3): "c0", (2, 0): "c0", (2, 1): "c0",
              (3, 2): "c0", (3, 3): "ca", (3, 0): "c0", (3, 1): "c0"}
    for r, m in enumerate(mems):
        y = 96 + r * 30
        f.add(text(110, y + 17, m, "ts td", "e"), step=1)
        for c in range(4):
            f.add(rect(124 + c * 50, y, 44, 22, prefer[(r, c)], 2), step=1)
    f.add(text(30, 232, "绿 = 首选（本地 NUMA / 同 PCIe 交换机），灰 = 备选", "ts td"), step=2)
    f.add(frame(370, 40, 330, 200, "节点 B：一次 BatchTransfer 怎么走"), step=0)
    f.add(lines(382, 82, [
        "1. 按本地地址查首选本地 NIC",
        "2. 按远端地址查远端 NIC",
        "3. 建立 RDMA 连接（按需，有连接池）",
        "4. 单请求 > 64 KB 就切片，",
        "   每片可走不同网卡，多卡并行",
        "5. 失败时启用备选 NIC 重试",
    ], "ts td", "", 22), step=2)
    f.add(box(20, 262, 330, 62, "Segment：可被远端读写的地址段", "cb", sub="DRAM / VRAM / NVMe-oF"), step=3)
    f.add(box(370, 262, 330, 62, "BatchTransfer：批量异步读/写", "cw", sub="getTransferStatus 轮询完成"), step=3)
    f.add(wrapped(20, 356, "开源 0.3.12（2026-12-23）的 Transport 实现：rdma / tcp / nvlink / intranode_nvlink / shm / nvmeof / hip / ascend / efa / cxi / ub / musa 等（mooncake-transfer-engine/src/transport/）；元数据经 etcd / Redis / HTTP 或 P2P 握手交换。", 676, "ts td", "", 16), step=4)
    f.save(OUT, anim=True)


def mooncake_results():
    name = "mooncake-results"
    f = Fig(name, 720, 346, "Mooncake 论文报告的四类结果与各自条件")
    f.add(text(20, 24, "Mooncake 的结果要连着条件读：四类实验的基线不同", "tb"), step=0)
    cards = [
        (20, 40, "公开数据集（ArXiv / L-Eval）", [
            "配置：3P+1D vs vLLM-4M（同样 4 台）",
            "模型：dummy LLaMA2-70B 结构，SLO 内",
            "结果显示：吞吐 +20% / +40%",
            "L-Eval 的增益主要来自前缀缓存命中",
        ], "cb"),
        (366, 40, "模拟长上下文", [
            "配置：3P+1D、2P+2D vs vLLM-4M",
            "条件：长请求让 vLLM 只能逐条处理",
            "结果显示：吞吐 +50%～525%（同 SLO）",
            "Mooncake 的 TBT 不破 SLO",
        ], "cw"),
        (20, 180, "真实 trace 回放", [
            "配置：10P+10D vs vLLM-20M（各 20 台）",
            "条件：TTFT ≤ 30 s、TBT ≤ 0.1 s",
            "Mooncake TBT 约 100% 达标，vLLM 仅 57%",
            "可多处理约 75% 的请求",
        ], "ca"),
        (366, 180, "过载场景（§7 / §8.2）", [
            "手段：Early Rejection + 预测式提前拒绝",
            "问题：只看当前 D 负载 → 滞后、反相",
            "做法：预测「预填充之后」的 D 负载",
            "收益：少做被拒请求的预填充",
        ], "cp"),
    ]
    for x, y, title, rows, cls in cards:
        f.add(frame(x, y, 334, 126, title, cls), step=1)
        f.add(lines(x + 12, y + 44, rows, "ts td", "", 22), step=2)
    f.save(OUT, anim=True)


# ================================================================ pd-variants

def pd_variants_tetris():
    name = "pd-variants-tetris"
    f = Fig(name, 720, 424, "Tetris：一条长提示词按块分配不同大小的 SP 组")
    f.add(text(20, 24, "Tetris（CDSP）：同一条长提示词的块，SP 度逐块变大", "tb"), step=0)
    chunks = [("块 1", "SP=1", "cw"), ("块 2", "SP=2", "cp"), ("块 3", "SP=4", "cb"), ("块 4", "SP=8", "ca")]
    for i, (lab, sub, cls) in enumerate(chunks):
        f.add(box(40 + i * 122, 44, 112, 44, lab, cls, sub=sub), step=1)
    f.add(frame(20, 104, 440, 168, "P 池：8 个实例（Ring Attention，块内共享）"), step=2)
    unit, x0 = 40, 100
    spans = [(0, 0, 3, "cw"), (0, 1, 2, "cp"), (0, 3, 2, "cb"), (0, 7, 2, "ca")]
    t = 0
    starts = [0, 3, 5, 7]
    for k, (r0, r1, dur, cls) in enumerate(spans):
        x = x0 + starts[k] * unit
        for r in range(r0, r1 + 1):
            f.add(rect(x, 132 + r * 16, dur * unit - 4, 12, cls, 2), step=3)
    for r in range(8):
        f.add(text(x0 - 6, 132 + r * 16 + 10, f"实例 {r}", "ts td", "e"), step=3)
    f.add(text(32, 266, "同一时刻不同块可以并行在不同数量的实例上；空出来的实例被后面的块接着用", "ts td"), step=4)
    f.add(frame(476, 104, 224, 168, "D 池：只做解码"), step=2)
    f.add(box(492, 136, 192, 46, "D 实例（TP=8）", "cb"), step=3)
    f.add(lines(492, 206, ["· TP 与 P 池不同（如 8 vs 1）", "· KV 按块就绪就传过去", "· 不参与预填充的 SP 同步"], "ts td", "", 20), step=4)
    note_rows(f, 300, [
        "① 拆什么：一条长 prompt 切成多块，每块分到不同数量的实例（CDSP）；P 池偏「小 TP + 大 SP」，D 池偏「大 TP」。",
        "② KV 怎么传：块与块之间是 Ring Attention 的 P2P KV 交换；P 到 D 走分离式 KV 传输，按块就绪传。",
        "③ 调度：按实时负载决定 SP 扩张幅度与块计划，用碎片资源而不过度扩张；看全局 TTFT 而不是单个请求。",
        "④ 收益（真实长上下文线上 trace，论文口径）：最大可持续负载下 TTFT 最多降 4.35×，TBT 中位最多降 40.1%，容量最多 +45%。",
        "⑤ 代价：只在长上下文且实例能弹性组合的集群划算；同步空泡与调度复杂度都上升。",
    ], gap=24, step0=5)
    f.save(OUT, anim=True)


def pd_variants_dynamo():
    name = "pd-variants-dynamo"
    f = Fig(name, 720, 432, "Dynamo：前端路由、角色化 worker、传输库与规划器")
    f.add(text(20, 24, "NVIDIA Dynamo：不是引擎，是编排在引擎外面的那一层", "tb"), step=0)
    f.add(box(240, 38, 240, 44, "Frontend / Router", "ca", sub="发现成对角色后自动启用 prefill router"), step=1)
    f.add(box(40, 126, 190, 50, "Prefill Worker\nWorkerType.Prefill", "cw"), step=1)
    f.add(box(490, 126, 190, 50, "Decode Worker\nWorkerType.Decode", "cb"), step=1)
    f.add(arrow(280, 82, 160, 124, name, "i", "lnd"), step=2)
    f.add(arrow(440, 82, 560, 124, name, "i", "lnd"), step=2)
    f.add(arrow(232, 152, 486, 152, name, "i"), step=2)
    f.add(text(360, 142, "KV blocks（经 NIXL）", "ts tb", "m"), step=2)
    f.add(text(360, 190, "GPU→GPU / 主机内存 / 存储，自动挑最快路径", "ts td", "m"), step=2)
    f.add(box(250, 206, 220, 42, "NIXL（传输库）", "cb"), step=3)
    f.add(box(40, 262, 300, 64, "Planner：扩缩 P / D 副本", "ca", sub="性能模型 + 流量预测，对齐 TTFT / ITL SLA"), step=3)
    f.add(frame(370, 262, 330, 88, "部署形态"), step=3)
    f.add(lines(382, 298, ["· worker 按角色拆开独立扩缩", "· KV 感知路由：先算「搬 vs 重算」", "· 跨 zone/机柜时约束 decode 的传输域"], "ts td", "", 20), step=4)
    note_rows(f, 368, [
        "① 拆什么：把引擎「角色化」，prefill 与 decode 是两类 worker，各自注册与扩缩；前端发现成对角色后启用 prefill router。",
        "② 调度：路由器按 KV 命中与负载选 worker；Planner 用性能模型 + 预测决定副本数；传输交给 NIXL。",
    ], gap=24, step0=5)
    f.save(OUT, anim=True)


def pd_variants_spectrum():
    name = "pd-variants-spectrum"
    f = Fig(name, 720, 336, "PD 分离的形态谱：从共享 GPU 到共享网络域")
    f.add(text(20, 24, "分离程度谱：越往右，共享的硬件越少、多出来的工程越多", "tb"), step=0)
    f.add(line(40, 102, 680, 102, "ln"), step=0)
    nodes = [(86, "不分离", "cw", "分块预填充 + 缓存感知路由；ITL 被块拖"),
             (226, "部分分离", "cp", "只拆 encoder（EPD）或只拆长请求"),
             (366, "完全分离", "ca", "P 池 + D 池，KV 走 RDMA"),
             (506, "弹性分离", "cb", "混合池 / 动态比例 / 自动扩缩"),
             (640, "跨集群分离", "c5", "P 与 D 跨机柜、跨 zone、跨地域")]
    for i, (x, lab, cls, desc) in enumerate(nodes):
        f.add(box(x - 58, 46, 116, 36, lab, "c0" if cls == "c5" else cls), step=1)
        f.add(dot(x, 102, "dotc", 6), step=1)
        f.add(wrapped(x, 132, desc, 112, "ts td", "m", 15), step=2)
    note_rows(f, 218, [
        "① 从左往右，共享的东西越来越少：共享 GPU → 共享节点 → 共享集群 → 共享网络域。",
        "② 部分分离的常见例子：多模态 Encoder 独立成池（EPD），语言模型侧仍混跑；或只把长提示词分流到专用 P 池。",
        "③ 弹性分离要解决比例固定后的碎片：Splitwise 的混合池、Dynamo 的 Planner、Mooncake 的预设比例与转换。",
        "④ 跨集群把 KV 传输变成广域问题：Dynamo 用拓扑感知 KV 路由把 decode 约束在 prefill 的传输域内；广域链路通常不划算。",
    ], gap=24, step0=3)
    f.save(OUT, anim=True)


def pd_variants_kv_tiers():
    name = "pd-variants-kv-tier"
    f = Fig(name, 720, 372, "混合形态多半在混合 KV 的存放层")
    f.add(text(20, 24, "KV 放在哪一层：容量、延迟与代表实现（延迟/带宽为量级估计）", "tb"), step=0)
    rows = [
        ("GPU HBM 里的 KV", "TB/s 级带宽、微秒级；容量被显存账本封住（并发 × 上下文）", "cb"),
        ("本机 CPU DRAM（Mooncake KVCache 池第一层）", "百 GB/s 级、几十微秒；TB 级容量，前缀哈希分页管理", "cw"),
        ("本机 / 分布式 NVMe SSD", "GB/s 级、百微秒到毫秒；容量到 PB 级，放冷块与长保留", "cp"),
        ("跨节点 KVCache 池（Mooncake Store / LMCache 分层）", "受网络约束：RDMA 下 10 GB/s 级、毫秒级；买复用率与容量", "ca"),
    ]
    for i, (title, desc, cls) in enumerate(rows):
        y = 44 + i * 60
        f.add(rect(20, y, 680, 50, cls, 4), step=1)
        f.add(text(32, y + 20, title, "ts tb"), step=1 + i)
        f.add(text(32, y + 40, desc, "ts td"), step=1 + i)
    note_rows(f, 306, [
        "① 混合形态很多时候是在混 KV 的存放层：GPU 放热块、CPU DRAM 放温块、SSD 放冷块、远端池放共享前缀。",
        "② 延迟与带宽是量级估计，随代际、拓扑与并发变化；该不该分层要看自己的前缀命中率与搬运量。",
        "③ 相关背景：CacheBlend 处理非前缀块复用（只重算少量 token），与「把块搬到哪一层」正交，可叠加。",
    ], gap=22, step0=5)
    f.save(OUT, anim=True)


def main():
    made = [
        pd_why_roofline, pd_why_interference, pd_why_split_arch, pd_why_when,
        splitwise_arch, splitwise_kv_transfer, splitwise_workload_ratio, splitwise_results,
        distserve_placement, distserve_goodput, distserve_sched, distserve_vs_splitwise,
        mooncake_arch, mooncake_scheduler, mooncake_overload, mooncake_transfer, mooncake_results,
        pd_variants_tetris, pd_variants_dynamo, pd_variants_spectrum, pd_variants_kv_tiers,
    ]
    for fn in made:
        fn()
    print(f"生成 {len(made)} 张图 → {OUT}")


if __name__ == "__main__":
    main()
