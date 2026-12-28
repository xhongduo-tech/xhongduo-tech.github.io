#!/usr/bin/env python3
"""「投机解码与多 token 预测」组插图：spec-basics / mtp / medusa-eagle / dflash / dspark / ngram-lookahead / spec-engineering。

用法：python tools/make_figs_llm_inference_spec.py
输出：content/projects/topics/llm-inference/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (A, Fig, arrow, axes, badge, bar, box, bracket, curve, dot, elbow, frame,  # noqa: E402
                           grid, legend, line, lines, polyline, rect, text, tw, wrap, wrapped)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "llm-inference" / "figs"

_FNS = []


def fig(fn):
    """登记一张图：main() 按登记顺序生成。"""
    _FNS.append(fn)
    return fn


def card(x, y, w, h, title, rows, cls="c0", lh=18, size=13, rcls="ts td"):
    """小卡片：底色框 + 左上角标题 + 若干行小字。"""
    out = [rect(x, y, w, h, cls, 5), text(x + 10, y + 20, title, "tb")]
    for i, r in enumerate(rows):
        out.append(text(x + 10, y + 20 + (i + 1) * lh + 4, r, rcls))
    return "".join(out)


# ---------------------------------------------------------------- spec-basics

@fig
def spec_basics_cycle():
    n = "spec-basics-cycle"
    f = Fig(n, 720, 340, "一轮投机解码：一次验证最多换回 γ+1 个 token")
    f.add(text(20, 26, "一轮投机解码：草稿逐 token 生成，目标一次前向并行验证", "tb"), step=0)
    f.add(box(16, 46, 128, 46, "上一轮", "cb", sub="确认锚点 x0", size=12), step=1)
    f.add(box(168, 46, 150, 46, "草稿 γ 步", "cw", sub="逐 token，慢", size=12), step=2)
    f.add(box(344, 46, 200, 46, "目标验证 1 次", "ca", sub="γ+1 个查询一起过", size=12), step=3)
    f.add(box(568, 46, 136, 46, "提交已确认输出", "ca", sub="回滚多余缓存", size=12), step=4)
    for x1, x2 in ((148, 164), (322, 340), (548, 564)):
        f.add(arrow(x1, 69, x2, 69, n, "i"), step=3)
    toks = [("x0", "cb"), ("d1", "ca"), ("d2", "ca"), ("d3", "cw"), ("d4", "c0"), ("c*", "ca")]
    xs = [40, 132, 176, 220, 264, 308]
    for i, ((lab, cls), x) in enumerate(zip(toks, xs)):
        f.add(rect(x, 118, 40, 34, cls, 3) + text(x + 20, 140, lab, "tb", "m"), step=5)
    f.add(text(60, 112, "锚点", "ts td", "m"), step=5)
    f.add(text(172, 112, "草稿块", "ts td", "m"), step=5)
    f.add(text(328, 112, "纠正", "ts td", "m"), step=5)
    f.add(text(152, 170, "✓", "ts ta", "m") + text(196, 170, "✓", "ts ta", "m") + text(240, 170, "✗", "ts tb", "m"), step=6)
    f.add(text(284, 170, "作废", "ts td", "m") + text(328, 170, "重采样", "ts td", "m"), step=6)
    f.add(text(20, 212, "本轮产出 3 个 token：d1、d2，以及位置 3 上从残差分布重抽的 c*。d3 与 d4 均作废。", "ts td"), step=7)
    f.add(text(20, 238, "若草稿全部通过，才从最后一行目标分布再采一个奖励词元。", "ts td"), step=7)
    f.add(text(20, 274, "每轮耗时 ≈ 1 次目标前向（γ+1 个查询）+ γ 次草稿前向；第 k 个位置只有前 k−1 个都被接受时才会被检查。", "ts td"), step=8)
    f.save(OUT, anim=True)


@fig
def spec_basics_reject():
    n = "spec-basics-reject"
    p = [0.50, 0.30, 0.15, 0.05]
    q = [0.25, 0.25, 0.25, 0.25]
    acc = [min(1.0, a / b) for a, b in zip(p, q)]
    res = [max(0.0, a - b) for a, b in zip(p, q)]
    z = sum(res)
    alpha = sum(min(a, b) for a, b in zip(p, q))
    resn = [r / z for r in res]
    f = Fig(n, 720, 340, "逐位置接受规则：接受概率 min(1, p/q)，被拒后按残差重采样")
    f.add(text(20, 26, "一个 4 词词表上的接受规则（p 为目标分布，q 为草稿分布）", "tb"), step=0)
    cols = [190, 320, 450, 580]
    for j, lab in enumerate(["a", "b", "c", "d"]):
        f.add(text(cols[j], 58, lab, "ts tb", "m"), step=0)
    rows = [("目标 p", p, "{:.2f}", "c0"), ("草稿 q", q, "{:.2f}", "c0"),
            ("接受概率", acc, "{:.2f}", "ca"), ("残差占比", resn, "{:.2f}", "cw")]
    for i, (name, vals, fmt, cls) in enumerate(rows):
        y = 84 + i * 44
        f.add(text(140, y + 20, name, "ts td", "e"), step=1 + i)
        for j, v in enumerate(vals):
            f.add(rect(cols[j] - 46, y, 92, 30, cls, 3) + text(cols[j], y + 20, fmt.format(v), "ts tb", "m"), step=1 + i)
    f.add(text(20, 282, f"接受概率 = min(1, p/q)；残差占比 = max(0, p−q) 归一化。总接受率 α = Σ min(p,q) = {alpha:.2f}", "ts td"), step=5)
    f.add(text(20, 306, f"只有 {1 - alpha:.2f} 的质量走到「拒绝后重采样」：q(x)·min(1,p/q)+max(0,p−q) 恰好拼回 p(x)。", "ts td"), step=6)
    f.save(OUT, anim=True)


@fig
def spec_basics_speedup():
    n = "spec-basics-speedup"
    f = Fig(n, 720, 345, "加速比 S = τ/(1+γc) 随草稿长度 γ 的变化")
    x0, y0, w, h = 70, 46, 600, 200

    def tau(g, p):
        return (1 - p ** (g + 1)) / (1 - p)

    f.add(text(20, 26, "每轮交付 τ = 1 + p + … + p^γ，加速比 S = τ / (1 + γ·c)。圆点是图示范围内的最优 γ。", "tb"), step=0)
    f.add(axes(x0, y0, w, h, xticks=[(i / 11, str(i + 1)) for i in range(0, 12, 2)],
               yticks=[(0.0, "0"), (0.25, "1"), (0.5, "2"), (0.75, "3"), (1.0, "4")]), step=0)
    f.add(text(x0 + w / 2, y0 + h + 40, "草稿长度 γ", "ts td", "m"), step=0)
    place = [(0.9, 0.10, "va", "e", -8, -8), (0.8, 0.15, "vb", "e", -8, 16), (0.6, 0.15, "vb2", "", 8, 16)]
    for k, (p, c, cls, anc, dx, dy) in enumerate(place):
        pts = [(x0 + (g - 1) / 11 * w, y0 + h - tau(g, p) / (1 + g * c) / 4 * h) for g in range(1, 13)]
        f.add(polyline(pts, cls), step=1 + k)
        gb = max(range(1, 13), key=lambda g: tau(g, p) / (1 + g * c))
        sb = tau(gb, p) / (1 + gb * c)
        bx = x0 + (gb - 1) / 11 * w
        by = y0 + h - sb / 4 * h
        lab = f"p={p}, c={c}：γ*={gb}，{sb:.2f}×"
        f.add(dot(bx, by, "dotc", 4) + text(bx + dx, by + dy, lab, "ts td", anc), step=1 + k)
    f.add(text(20, 300, "p 是每位置接受率，c 是草稿一步相对目标一步的耗时。p 越高、c 越小，最优 γ 越长。", "ts td"), step=5)
    f.add(text(20, 324, "p=0.6 时 γ*=2：再往后每多一个位置，接受概率掉得比耗时涨得快，纯属浪费。", "ts td"), step=6)
    f.save(OUT, anim=True)


@fig
def spec_basics_region():
    n = "spec-basics-region"
    f = Fig(n, 720, 364, "(p, c) 平面上最优草稿长度的加速比：哪里值得投机")
    ps = [round(0.10 * i, 2) for i in range(1, 10)]
    cs = [round(0.45 - 0.05 * i, 2) for i in range(9)]

    def tau(g, p):
        return (1 - p ** (g + 1)) / (1 - p)

    x0, y0, cw, ch, gap = 150, 56, 44, 22, 2
    f.add(text(20, 26, "给定接受率 p 与相对草稿耗时 c，比较 γ = 0 至 12。每格标记最优长度，0 表示关闭投机。", "tb"), step=0)
    for i, c in enumerate(cs):
        for j, p in enumerate(ps):
            gb, sb = 0, 1.0
            for g in range(1, 13):
                s = tau(g, p) / (1 + g * c)
                if s > sb + 1e-12:
                    gb, sb = g, s
            cls = "ca" if sb >= 1.5 else "cb" if sb >= 1.15 else "cw" if sb > 1.0 else "c0"
            x = x0 + j * (cw + gap)
            y = y0 + i * (ch + gap)
            f.add(rect(x, y, cw, ch, cls, 2) + text(x + cw / 2, y + 15, str(gb), "ts tb", "m"), step=1)
    for j, p in enumerate(ps):
        f.add(text(x0 + j * (cw + gap) + cw / 2, y0 - 8, f"{p:.2f}", "ts td", "m"), step=0)
    for i, c in enumerate(cs):
        f.add(text(x0 - 8, y0 + i * (ch + gap) + 15, f"{c:.3f}", "ts td", "e"), step=0)
    f.add(text(x0 + 9 * (cw + gap) / 2, 282, "每位置接受率 p →", "ts td", "m"), step=0)
    f.add(text(20, 56 + 4 * (ch + gap), "耗时 c", "ts td"), step=0)
    f.add(legend(150, 320, [("ca", "S≥1.5"), ("cb", "1.15≤S<1.5"), ("cw", "1<S<1.15"), ("c0", "S≤1：不划算")], gap=120), step=2)
    f.add(text(20, 348, "公式：S = τ/(1+γc)，τ=(1−p^(γ+1))/(1−p)，γ 取 0 至 12 里最优的那个", "ts td"), step=2)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- mtp

@fig
def mtp_module():
    n = "mtp-module"
    f = Fig(n, 720, 330, "DeepSeek-V3 的第 k 个 MTP 模块：拼接上一层表示与超前 k 步的 token 嵌入")
    f.add(text(20, 26, "第 k 个 MTP 模块：把「上一层表示」和「超前 k 步的 token 嵌入」拼起来，过一个 Transformer 块", "tb"), step=0)
    f.add(box(16, 54, 140, 44, "h^{k−1}_i", "cb", sub="第 k−1 层表示", size=12), step=1)
    f.add(box(176, 54, 86, 44, "RMSNorm", "c0", size=12), step=1)
    f.add(box(16, 126, 140, 44, "Emb(t_{i+k})", "cw", sub="超前 k 步的 token", size=12), step=2)
    f.add(box(176, 126, 86, 44, "RMSNorm", "c0", size=12), step=2)
    f.add(arrow(156, 76, 172, 76, n, "i"), step=1)
    f.add(arrow(156, 148, 172, 148, n, "i"), step=2)
    f.add(box(284, 88, 74, 52, "拼接", "c0", sub="[· ; ·]", size=12), step=3)
    f.add(elbow(262, 76, 280, 100, n, "i", "ln", "h"), step=3)
    f.add(elbow(262, 148, 280, 128, n, "i", "ln", "h"), step=3)
    f.add(box(378, 88, 92, 52, "M_k", "cp", sub="d × 2d", size=12), step=4)
    f.add(arrow(358, 114, 374, 114, n, "i"), step=4)
    f.add(box(490, 88, 92, 52, "TRM_k\n1 个\nTransformer块", "c0", size=12, label_cls="ts tb"), step=5)
    f.add(arrow(470, 114, 486, 114, n, "i"), step=5)
    f.add(box(602, 88, 100, 52, "OutHead", "ca", sub="与主模型共享", size=12), step=6)
    f.add(arrow(582, 114, 598, 114, n, "i"), step=6)
    f.add(text(20, 210, "输出：P^{k}_{i+k+1} = OutHead(h^{k}_i)，预测第 k 个额外 token；Emb 与 OutHead 都与主模型共享参数。", "ts td"), step=7)
    f.add(text(20, 236, "每个额外深度主要增加 M_k（d×2d 投影）与一个 TRM_k；D=1 时只多一个这样的模块（DeepSeek-V3 论文 2 节）。", "ts td"), step=7)
    f.add(text(20, 270, "k=1 时 h^{0}_i 就是主模型的表示：所以「主模型 h + 已采样 token 的嵌入」就能起第一个草稿头。", "ts td"), step=8)
    f.add(text(20, 296, "关键点：第 k 层吃的是第 k−1 层的输出，预测链是因果的——这一点与 EAGLE 的做法同源（论文原话）。", "ts td"), step=8)
    f.save(OUT, anim=True)


@fig
def mtp_lineage():
    n = "mtp-lineage"
    f = Fig(n, 720, 330, "两种多 token 目标：独立并行头 vs 串联因果链")
    f.add(text(20, 26, "同样是「一次监督 k 个未来 token」，两种做法的差别在有没有因果链", "tb"), step=0)
    f.add(frame(16, 40, 336, 190, "并行独立头（Gloeckle 等，2024）"), step=1)
    f.add(box(30, 74, 96, 36, "h_i", "cb", size=12), step=1)
    for i, lab in enumerate(["头 1 → t_{i+1}", "头 2 → t_{i+2}", "头 3 → t_{i+3}"]):
        y = 74 + i * 46
        f.add(box(150, y, 186, 36, lab, "cw", size=12), step=1 + i)
        f.add(arrow(128, 92, 146, y + 18, n, "i"), step=1 + i)
    f.add(frame(368, 40, 336, 190, "串联模块（DeepSeek-V3）"), step=2)
    f.add(box(382, 74, 70, 36, "h^0_i", "cb", size=12), step=2)
    f.add(box(468, 74, 100, 36, "M1 + TRM1", "cw", size=12), step=2)
    f.add(box(582, 74, 66, 36, "h^1_i", "c0", size=12), step=2)
    f.add(arrow(454, 92, 464, 92, n, "i"), step=2)
    f.add(arrow(570, 92, 578, 92, n, "i"), step=2)
    f.add(box(468, 134, 100, 36, "M2 + TRM2", "cw", size=12), step=3)
    f.add(box(382, 134, 70, 36, "OutHead", "ca", size=12), step=3)
    f.add(elbow(615, 112, 572, 152, n, "i", "ln", "v") + arrow(464, 152, 456, 152, n, "i"), step=3)
    f.add(text(540, 122, "上一深度的表示", "ts td", "m"), step=3)
    f.add(text(20, 258, "并行头：各头只看同一个 h_i，互相不知道对方预测了什么；串联的后续模块还看到此前的表示和对应词元。", "ts td"), step=4)
    f.add(text(20, 284, "V3 的做法保留了完整因果链，同时仍然是「在每个位置监督 k 个未来 token」；D=1、λ 从 0.3 退火到 0.1。", "ts td"), step=4)
    f.add(text(20, 310, "右图为两层示意，省略额外词元的嵌入输入和第一层输出分支。V3 报告使用 D=1。", "ts td"), step=5)
    f.save(OUT, anim=True)


@fig
def mtp_cost():
    n = "mtp-cost"
    f = Fig(n, 720, 345, "单步 MTP 在简化串行模型下的成本敏感性")
    x0, y0, w, h = 70, 46, 600, 200
    f.add(text(20, 26, "γ=1 时 S = (1+p)/(1+c)：把 V3 报告的 1.8× 与 85%–90% 接受率代入，反推 c", "tb"), step=0)
    f.add(axes(x0, y0, w, h, xticks=[(i / 5, f"{0.05 * i:.2f}") for i in range(6)],
               yticks=[(0.0, "1.0"), (0.25, "1.3"), (0.5, "1.6"), (0.75, "1.9"), (1.0, "2.2")]), step=0)
    f.add(text(x0 + w / 2, y0 + h + 40, "草稿一步相对目标一步的耗时 c", "ts td", "m"), step=0)
    for k, (p, cls, c_at) in enumerate([(0.90, "vw", 0.02), (0.875, "va", 0.10), (0.85, "vb", 0.19)]):
        pts = [(x0 + i / 50 * w, y0 + h - ((1 + p) / (1 + i / 200) - 1.0) / 1.2 * h) for i in range(0, 51)]
        pts = [(px, py) for px, py in pts if py >= y0]
        f.add(polyline(pts, cls), step=1 + k)
        lx = x0 + c_at / 0.25 * w
        ly = y0 + h - ((1 + p) / (1 + c_at) - 1.0) / 1.2 * h
        f.add(text(lx + 10, ly - 8, f"p={p}", "ts tb"), step=1 + k)
    y18 = y0 + h - (1.8 - 1.0) / 1.2 * h
    f.add(line(x0, y18, x0 + w, y18, "lnd") + text(x0 + w - 4, y18 - 6, "1.8×（V3 报告）", "ts tb", "e"), step=4)
    cx = x0 + 0.0417 / 0.25 * w
    f.add(line(cx, y18, cx, y0 + h, "lnd") + dot(cx, y18, "dotc", 4), step=5)
    f.add(text(cx + 8, y18 + 22, "p=0.875 → c≈0.042", "ts ta"), step=5)
    f.add(text(20, 300, "横轴以普通解码一步耗时为分母。验证也恰好花一步，忽略调度与其他成本。", "ts td"), step=6)
    f.add(text(20, 324, "p=0.85 和 0.90 时，示意曲线分别在 c 约 0.028 和 0.056 处达到 1.8 倍。这不是分项计时。", "ts td"), step=6)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- medusa-eagle

def _levels(shape):
    parent = {0: None}
    levels = [[0]]
    nid = 1
    for b in shape:
        lv = []
        for u in levels[-1]:
            for _ in range(b):
                parent[nid] = u
                lv.append(nid)
                nid += 1
        levels.append(lv)
    return levels, parent


def _tree_expect(shape, p):
    """简化模型：每个候选节点独立以概率 p 被接受，验证取「最深的全接受路径」的深度。"""
    levels, parent = _levels(shape)
    children = {v: [] for v in parent}
    for v, u in parent.items():
        if u is not None:
            children[u].append(v)
    H = {}
    for d in range(len(levels) - 1, 0, -1):
        for v in levels[d]:
            if not children[v]:
                H[v] = np.array([1.0 - p, p])
            else:
                width = max(len(H[c]) for c in children[v])
                cdf = np.ones(width + 1)
                for c in children[v]:
                    hc = H[c]
                    pad = np.zeros(width + 1 - len(hc))
                    hc = np.concatenate([hc, pad])
                    hc = hc / hc.sum()
                    cdf *= np.cumsum(hc)
                pmf = np.diff(np.concatenate([[0.0], cdf]))
                dist = np.zeros(width + 2)
                dist[0] = 1.0 - p
                dist[1:] = p * pmf
                H[v] = dist
    width = max(len(H[c]) for c in children[0])
    cdf = np.ones(width + 1)
    for c in children[0]:
        hc = H[c]
        hc = np.concatenate([hc, np.zeros(width + 1 - len(hc))])
        cdf *= np.cumsum(hc / hc.sum())
    pmf = np.diff(np.concatenate([[0.0], cdf]))
    return float((np.arange(len(pmf)) * pmf).sum())


@fig
def medusa_eagle_heads():
    n = "medusa-eagle-heads"
    f = Fig(n, 720, 340, "Medusa：冻结主干上挂多个解码头，树状候选一次验证")
    f.add(text(20, 26, "Medusa-1 冻结主干。左图为三个附加头，右图为一棵独立的验证树示意。", "tb"), step=0)
    f.add(box(16, 54, 118, 52, "冻结主干", "cb", sub="末层隐状态 h", size=12), step=1)
    for i in range(3):
        y = 54 + i * 56
        f.add(arrow(134, 80, 156, y + 22, n, "i"), step=2 + i)
        f.add(box(160, y, 132, 44, f"附加头 {i + 1} → +{i + 2}", "cw", size=12), step=2 + i)
    f.add(badge(420, 52, "0", "cb") + badge(360, 104, "1", "cw") + badge(480, 104, "2", "cw"), step=5)
    f.add(badge(325, 156, "3", "c0") + badge(395, 156, "4", "c0") + badge(445, 156, "5", "c0") + badge(515, 156, "6", "c0"), step=5)
    for x1, y1, x2, y2 in ((413, 60, 368, 96), (427, 60, 472, 96), (354, 112, 332, 148), (366, 112, 388, 148),
                           (474, 112, 452, 148), (486, 112, 508, 148)):
        f.add(line(x1, y1, x2, y2, "ln"), step=5)
    f.add(text(501, 190, "可见公共前缀、祖先与自身。位置偏移按深度算。", "ts td", "m"), step=6)
    f.add(text(20, 222, "原始模型头预测位置 t+1。第 k 个附加头从位置 t 的隐状态预测 t+k+1。", "ts td"), step=6)
    f.add(text(20, 248, "Medusa-1 只训练附加头，Medusa-2 则联合微调主干与附加头。", "ts td"), step=7)
    f.add(text(20, 274, "typical acceptance 可以用阈值放宽接受条件，需要另验输出分布与质量。", "ts td"), step=7)
    f.add(text(20, 302, "代价：多个头要各自过 LM Head（或共享头的投影），树里有大量验证位在高并发下会挤占批容量。", "ts td"), step=8)
    f.save(OUT, anim=True)


@fig
def medusa_eagle_feature():
    n = "medusa-eagle-feature"
    f = Fig(n, 720, 340, "EAGLE：特征级自回归草稿，输入比特征超前一个 token")
    f.add(text(20, 26, "EAGLE：不在 token 上自回归，而在目标的「倒数第二层特征」上自回归", "tb"), step=0)
    f.add(box(16, 50, 132, 44, "目标第 L−1 层", "cb", sub="特征 f_i", size=12), step=1)
    f.add(box(172, 50, 96, 44, "拼接", "c0", sub="[f ; Emb]", size=12), step=2)
    f.add(box(292, 50, 148, 44, "草稿1层Transformer", "cw", sub="f̂_{i+1}", size=12), step=2)
    f.add(box(464, 50, 110, 44, "LM Head", "ca", sub="与目标共享", size=12), step=3)
    f.add(box(598, 50, 106, 44, "采样 token", "ca", sub="t_{i+2}", size=12), step=3)
    f.add(arrow(148, 72, 168, 72, n, "i"), step=1)
    f.add(arrow(268, 72, 288, 72, n, "i"), step=2)
    f.add(arrow(440, 72, 460, 72, n, "i"), step=2)
    f.add(arrow(574, 72, 594, 72, n, "i"), step=3)
    f.add(box(16, 122, 132, 44, "Emb(t_{i+1})", "cw", sub="超前一步的 token", size=12), step=4)
    f.add(elbow(148, 144, 196, 98, n, "i", "ln", "h"), step=4)
    f.add(curve("M 651 94 C 651 152, 200 168, 200 100", "lnd", n, "i"), step=5)
    f.add(text(420, 148, "自回归：f̂ 与下一个 token 的嵌入再拼回去，重复 γ 次", "ts td", "m"), step=5)
    f.add(text(20, 196, "核心观察（论文）：特征层的自回归比 token 层「更简单」，但特征本身有不确定性；把输入 token 序列超前一步正好消掉它。", "ts td"), step=6)
    f.add(text(20, 222, "所以 EAGLE 的输入是 (f_i, Emb(t_{i+1}))，输出 f̂_{i+1} 再预测 t_{i+2}——token 比特征领先一步。", "ts td"), step=6)
    f.add(text(20, 248, "草稿只有 1 层 Transformer（DeepSpec 里 draft_num_hidden_layers=1），而 T_draft ∝ γ。", "ts td"), step=7)
    f.add(text(20, 274, "验证时只提交一条有效路径。每个位置都要依据这条路径的历史计算目标分布。", "ts td"), step=7)
    f.add(text(20, 302, "代价：草稿要拿目标中间层特征，换结构就得重训；γ 越大，前缀一旦错就整块作废。", "ts td"), step=8)
    f.save(OUT, anim=True)


@fig
def medusa_eagle_versions():
    n = "medusa-eagle-versions"
    f = Fig(n, 720, 340, "EAGLE → EAGLE-2 → EAGLE-3：每一版改了哪一件事")
    f.add(text(20, 26, "三代 EAGLE：草稿方式没变（特征级自回归），变的是「候选怎么铺」和「拿什么特征训练」", "tb"), step=0)
    cards = [
        (16, "EAGLE（2024-01）", "cb", ["特征级自回归，复用目标特征", "静态候选（链/固定树）", "LLaMA2-Chat 70B：2.7–3.5×", "吞吐翻倍，输出分布不变", "弱点：数据变多收益有限"]),
        (252, "EAGLE-2（2024-06）", "cw", ["草稿模型校准良好 → 用它给候选打分", "按上下文动态构造草稿树", "3.05–4.26×，比 EAGLE-1 快 20–40%", "按上下文换树形，仍无损", "代价：树形动态、内核更复杂"]),
        (488, "EAGLE-3（2025-03）", "ca", ["放弃特征预测，直接预测 token", "多层特征融合（低/中/高）", "training-time test 对齐训练与推理", "最高 6.5×，约 1.4× 于 EAGLE-2", "SGLang batch 64：吞吐 1.38×"]),
    ]
    for i, (x, title, cls, rows) in enumerate(cards):
        f.add(card(x, 46, 210, 150, title, rows, cls, lh=18), step=1 + i)
    f.add(text(20, 226, "EAGLE-3 两个关键改动：特征预测改直接预测 token；训练时就把多步串起来（TTT），让训练与推理的输入分布对齐。", "ts td"), step=4)
    f.add(text(20, 252, "DeepSpec eagle3 配置：target_layer_ids=[1,9,17,25,33]、ttt_length=7、step_loss_decay=0.8。", "ts td"), step=4)
    f.add(text(20, 278, "多步自回归提议有顺序依赖。增加深度时应合计每步的前向、特征读取和投影时间。", "ts td"), step=5)
    f.add(text(20, 304, "数字口径：论文自报，模型/任务/硬件/批量不同，不能横向当成普适倍数。", "ts td"), step=5)
    f.save(OUT, anim=True)


@fig
def medusa_eagle_tree():
    n = "medusa-eagle-tree"
    f = Fig(n, 720, 350, "同预算下链式与树状验证的期望接受长度（简化模型）")
    f.add(text(20, 26, "节点预算 1..16：链 vs 满二叉树 vs 满三叉树，每节点独立以概率 p 被接受", "tb"), step=0)
    shapes = [[2] * d for d in range(1, 4)] + [[3] * d for d in range(1, 3)]
    for k, (p, x0) in enumerate([(0.70, 66), (0.90, 400)]):
        y0, w, h = 56, 270, 180
        f.add(axes(x0, y0, w, h, xticks=[(0 / 15, "1"), (5 / 15, "6"), (9 / 15, "10"), (14 / 15, "15")],
                   yticks=[(i/4, str(2*i)) for i in range(5)]), step=1 + k)
        f.add(text(x0 + w / 2, y0 + h + 38, f"每位置接受率 p = {p:.2f}，横轴：验证位预算", "ts td", "m"), step=1 + k)
        pts = [(x0 + (b - 1) / 15 * w, y0 + h - p * (1 - p ** b) / (1 - p) / 8.0 * h) for b in range(1, 17)]
        f.add(polyline(pts, "va"), step=2 + k)
        for shape in shapes:
            levels, parent = _levels(shape)
            nodes = len(parent) - 1
            e = _tree_expect(shape, p)
            px = x0 + (nodes - 1) / 15 * w
            py = y0 + h - e / 8.0 * h
            f.add(dot(px, py, "dotc", 4), step=3 + k)
        f.add(text(x0 + 8, y0 + 18, "— 链式（γ=预算）", "ts td"), step=2 + k)
        f.add(text(x0 + 8, y0 + 36, "● 树状（不同层数/分支）", "ts td"), step=3 + k)
    f.add(text(20, 308, "预算同为 14 个非根节点时，左图满二叉树的期望深度更高，右图则是链更高。", "ts td"), step=5)
    f.add(text(20, 332, "纵轴只计最深通过路径的深度。独立节点模型允许同一层多个候选同时通过，不能直接代替真实词元抽样。", "ts td"), step=5)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- dflash

@fig
def dflash_arch():
    n = "dflash-arch"
    f = Fig(n, 720, 380, "DFlash：块扩散并行草稿，目标特征注入每一层 KV")
    f.add(text(20, 26, "DFlash：5 层块扩散草稿模型，一次前向把整块草稿全出；条件是目标模型的中间层特征", "tb"), step=0)
    f.add(box(16, 48, 150, 44, "目标模型 prefill", "cb", sub="顺便取 L 层隐状态", size=12), step=1)
    f.add(box(186, 48, 226, 44, "拼接 → W_c → RMSNorm", "cw", sub="H_ctx = RMSNorm(W_c·[H^(l1); …])", size=12), step=1)
    f.add(box(432, 48, 196, 44, "注入每层 K/V", "cp", sub="持久上下文，跨轮复用", size=12), step=2)
    f.add(arrow(166, 70, 182, 70, n, "i"), step=1)
    f.add(arrow(412, 70, 428, 70, n, "i"), step=2)
    f.add(box(16, 138, 190, 44, "anchor + 6 个 mask", "cb", sub="block_size = 7，一次前向", size=12), step=3)
    f.add(box(232, 138, 196, 44, "草稿 5 层", "ca", sub="块内双向注意力", size=13), step=3)
    f.add(box(454, 138, 174, 44, "7 个位置 logits", "ca", sub="并行采样整块", size=12), step=4)
    f.add(arrow(206, 160, 228, 160, n, "i"), step=3)
    f.add(arrow(428, 160, 450, 160, n, "i"), step=4)
    f.add(elbow(530, 92, 330, 134, n, "i", "ln", "v"), step=5)
    f.add(text(20, 208, "图示按 DeepSpec 的具体配置绘制。原论文训练布局只把掩码位置当作预测目标。", "ts td"), step=6)
    f.add(text(20, 232, "一次前向可同时产生多个位置的分数。块长增大时，单次投影和注意力的成本仍可能增长。", "ts td"), step=6)
    f.add(text(20, 258, "配置（config/dflash/dflash_qwen3_8b.py）：block_size=7、num_draft_layers=5、num_anchors=512。", "ts td"), step=7)
    f.add(text(20, 282, "目标特征取自 target_layer_ids=[1,9,17,25,33] 五个层；训练只留 CE 项（ce_loss_alpha=1.0）。", "ts td"), step=7)
    f.add(text(20, 306, "它和 DSpark 共用同一个 trainer：把 markov_rank 与 confidence_head_alpha 置 0 就是 DFlash。", "ts td"), step=7)
    f.add(text(20, 332, "代价：草稿要在目标模型的层间取特征（引擎要支持 aux hidden states），块内双向注意力需要非因果后端。", "ts td"), step=8)
    f.save(OUT, anim=True)


@fig
def dflash_training_mask():
    n = "dflash-training-mask"
    f = Fig(n, 720, 356, "DFlash 训练：随机 anchor 切块 + 块对角注意力掩码")
    f.add(text(20, 26, "训练时把随机 anchor 起的块拼进一条序列，用块对角掩码保证块间互不可见", "tb"), step=0)
    for b in range(2):
        for j in range(7):
            x = 80 + (b * 7 + j) * 22
            cls = "ca" if j == 0 else "cb"
            lab = "A" if j == 0 else "m"
            f.add(rect(x, 44, 20, 20, cls, 2) + text(x + 10, 58, lab, "ts tb", "m"), step=1)
    f.add(text(60, 58, "输入", "ts td", "e"), step=1)
    for r in range(14):
        for c in range(14):
            same = (r // 7) == (c // 7)
            f.add(rect(80 + c * 10, 84 + r * 10, 9, 9, "cp" if same else "c0", 1), step=2)
    f.add(text(60, 150, "attn", "ts td", "e"), step=2)
    f.add(rect(432, 96, 14, 14, "ca", 2) + text(454, 108, "A = anchor（目标产出的干净 token）", "ts td"), step=3)
    f.add(rect(432, 122, 14, 14, "cb", 2) + text(454, 134, "m = mask token，待并行预测", "ts td"), step=3)
    f.add(rect(432, 148, 14, 14, "cp", 2) + text(454, 160, "块内可见（双向）；块间全屏蔽", "ts td"), step=3)
    f.add(text(20, 250, "每个块还 attend 注入的 H_ctx（省略）。", "ts td"), step=4)
    f.add(text(20, 274, "anchor 由目标模型新生成的干净 token 充当，与推理时「bonus token 做 anchor」形态一致。", "ts td"), step=4)
    f.add(text(20, 300, "损失按位置衰减 w_k = exp(−k/γ)：靠前的位对前缀存活贡献最大（代码里 loss_decay_gamma=4.0）。", "ts td"), step=5)
    f.add(text(20, 326, "效率：多个块拼成一条序列，一次前反向训很多 anchor；不用 padding，也不受目标上下文长度影响。", "ts td"), step=6)
    f.save(OUT, anim=True)


@fig
def dflash_suffix():
    n = "dflash-suffix"
    f = Fig(n, 720, 368, "后缀衰减：并行草稿位置越靠后越不准")
    f.add(text(20, 26, "位置条件接受率（Qwen3-4B，只统计前缀已被接受的样本）：论文正文给出的锚点", "tb"), step=0)
    rows = [
        ("Eagle3 · Math", 0.81, None, "cb"),
        ("DFlash · Math", 0.88, None, "ca"),
        ("DSpark · Math", 0.93, None, "cp"),
        ("DFlash · Code", 0.87, 0.78, "ca"),
        ("DFlash · Chat", 0.72, 0.63, "ca"),
        ("Eagle3 · Chat", 0.53, 0.74, "cb"),
    ]
    x0, bw = 168, 420
    for i, (name, p1, p7, cls) in enumerate(rows):
        y = 54 + i * 42
        f.add(text(x0 - 12, y + 14, name, "ts tb", "e"), step=1)
        f.add(bar(x0, y + 2, p1 * bw, 12) + text(x0 + p1 * bw + 6, y + 13, f"{p1:.2f}", "ts td"), step=1)
        if p7 is not None:
            f.add(bar(x0, y + 18, p7 * bw, 12, "", "cw") + text(x0 + p7 * bw + 6, y + 29, f"{p7:.2f}", "ts td"), step=2)
        else:
            f.add(text(x0, y + 29, "位置 7 附近：论文正文未给出该数值", "ts td"), step=2)
    f.add(text(20, 320, "上条 = 位置 1，下条 = 位置 7 附近。Eagle3 在 Chat 上从 0.53 到 0.74。前缀已经通过是后续位置的统计条件。", "ts td"), step=3)
    f.add(text(20, 342, "DFlash 反过来（Chat 0.72→0.63、Code 0.87→0.78）：位置各自独立，容易拼出跨模式组合。", "ts td"), step=3)
    f.add(text(20, 364, "例：of course 与 no problem 是两个模式，并行草稿会拼出 of problem；NAT 的老问题在块内重现。", "ts td"), step=3)
    f.save(OUT, anim=True)


@fig
def dflash_vs_ar():
    n = "dflash-vs-ar"
    f = Fig(n, 720, 344, "草稿耗时随块长的变化：自回归线性涨，并行几乎不变")
    x0, y0, w, h = 70, 50, 590, 190
    f.add(text(20, 26, "以「目标模型一步」为 1 个单位：T_draft 决定 γ 能拉到多长（示意模型，非实测）", "tb"), step=0)
    f.add(axes(x0, y0, w, h, xticks=[((g-1)/15, str(g)) for g in (1,4,8,12,16)],
               yticks=[(0.0, "0"), (0.25, "2"), (0.5, "4"), (0.75, "6"), (1.0, "8")]), step=0)
    f.add(text(x0 + w / 2, y0 + h + 30, "草稿块长 γ（token 数）", "ts td", "m"), step=0)
    f.add(text(x0 - 46, y0 - 8, "草稿耗时", "ts td"), step=0)
    for k, (step, cls, lab) in enumerate([(0.25, "vb", "自回归草稿（每步 0.25）"), (0.15, "vb2", "浅草稿（每步 0.15）")]):
        pts = [(x0 + (g - 1) / 15 * w, y0 + h - min(g * step, 8) / 8 * h) for g in range(1, 17)]
        f.add(polyline(pts, cls), step=1 + k)
        f.add(text(pts[-1][0] - 6, pts[-1][1] - 8 + 16 * k, lab, "ts td", "e"), step=1 + k)
    f.add(polyline([(x0, y0 + h - 0.5 / 8 * h), (x0 + w, y0 + h - 0.5 / 8 * h)], "va"), step=3)
    f.add(text(x0 + w - 6, y0 + h - 0.5 / 8 * h - 8, "并行草稿（5 层，恒定 0.5）", "ts ta", "e"), step=3)
    f.add(text(20, 296, "示意图中自回归草稿按每步计时，并行草稿按整块计时。实际整块耗时应按输入形状分别测量。", "ts td"), step=4)
    f.add(text(20, 320, "论文 Figure 3 口径：5 层 DFlash 出 16 个 token，延迟低于 EAGLE-3 出 8 个——代价是后缀衰减。", "ts td"), step=4)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- dspark

@fig
def dspark_arch():
    n = "dspark-arch"
    f = Fig(n, 720, 380, "DSpark：并行主干 + 顺序 Markov 头 + 置信度调度验证")
    f.add(text(20, 26, "DSpark 的一轮：并行主干出整块与置信度，调度器裁掉低置信后缀，目标只验证剩下的前缀", "tb"), step=0)
    f.add(box(16, 46, 152, 46, "目标 1 步", "cb", sub="产出 anchor x0", size=12), step=1)
    f.add(box(182, 46, 152, 46, "并行主干（5 层）", "cw", sub="一次前向出整块", size=12), step=1)
    f.add(box(348, 46, 152, 46, "base logits + h_k", "cw", sub="每个位置一份", size=12), step=1)
    f.add(box(514, 46, 152, 46, "Markov 头", "cp", sub="顺序加偏置 B_k", size=12), step=2)
    f.add(arrow(168, 69, 178, 69, n, "i") + arrow(334, 69, 344, 69, n, "i") + arrow(500, 69, 510, 69, n, "i"), step=2)
    f.add(box(514, 136, 152, 46, "置信度头", "cp", sub="c_k = σ(w·[h_k; e])", size=12), step=3)
    f.add(box(348, 136, 152, 46, "前缀存活", "ca", sub="a_j = ∏ c_i，单调不增", size=12), step=3)
    f.add(box(182, 136, 152, 46, "调度器", "ca", sub="按 SPS(B) 取前缀 ℓ*", size=12), step=4)
    f.add(box(16, 136, 152, 46, "目标验证 ℓ* 位", "cb", sub="接受前缀 + bonus", size=12), step=4)
    f.add(arrow(590, 92, 590, 132, n, "i"), step=3)
    f.add(arrow(512, 159, 502, 159, n, "i") + arrow(346, 159, 336, 159, n, "i") + arrow(180, 159, 170, 159, n, "i"), step=4)
    f.add(text(20, 212, "→ 接受的前缀写回 KV；下一轮从新的 anchor 重新开始。", "ts td"), step=5)
    f.add(text(20, 242, "两步走：贵的那部分（并行主干）保持 T_draft 与 γ 无关；轻量顺序头只做查表加低秩投影，把块内依赖补回来。", "ts td"), step=6)
    f.add(text(20, 266, "实现：markov_head.py 的 VanillaMarkov.sample_block_tokens 从左到右采样并逐位加偏置。", "ts td"), step=6)
    f.add(text(20, 290, "同文件还有 GatedMarkovHead（加门控）与 RNNHead（GRU 式状态）；论文说 RNN 头只在长块上略好，默认用 Markov。", "ts td"), step=7)
    f.add(text(20, 314, "vLLM 的 DSpark speculator 把 anchor 当第一个预测位：N 个查询（anchor + N−1 noise）。", "ts td"), step=7)
    f.add(text(20, 338, "DeepSpec：block_size=7、num_draft_layers=5、markov_rank=256、num_anchors=512、mask_token_id=151669", "ts td"), step=8)
    f.add(text(20, 362, "论文式 (4)：块内分布按自回归分解 P(X|x0)=∏ p_k(x_k|x0,x_{<k})，p_k ∝ exp(U_k + B_k)，不是全局归一化的能量模型。", "ts td"), step=8)
    f.save(OUT, anim=True)


@fig
def dspark_scheduler():
    n = "dspark-scheduler"
    f = Fig(n, 720, 372, "置信度调度：按前缀存活概率贪心取验证长度")
    conf = [[0.95, 0.92, 0.88, 0.70, 0.50], [0.90, 0.85, 0.80, 0.60, 0.45],
            [0.85, 0.78, 0.60, 0.40, 0.30], [0.70, 0.60, 0.45, 0.30, 0.20]]
    R = len(conf)
    a = []
    for cs in conf:
        acc = 1.0
        for c in cs:
            acc *= c
            a.append(acc)
    a_sorted = sorted(a, reverse=True)

    def sps(B):
        base = 100.0 / (1.0 + (B / 10.0) ** 1.5)
        return base * (0.55 if B > 14 else 1.0)

    taus, thetas = [R], [R * sps(R)]
    run = 0.0
    for k, v in enumerate(a_sorted, start=1):
        run += v
        B = R + k
        tau = R + run
        taus.append(tau)
        thetas.append(tau * sps(B))
    best_k = max(range(len(thetas)), key=thetas.__getitem__)

    x0, y0, w, h = 56, 56, 300, 186
    f.add(text(20, 26, "左：4 个请求各提 5 个位置，按 a_{r,j}=∏c 降序排；右：Θ = τ·SPS(B) 在哪个 B 取最大", "tb"), step=0)
    f.add(axes(x0, y0, w, h, xticks=[], yticks=[(0.0, "0"), (0.5, "0.5"), (1.0, "1.0")]), step=1)
    bw2 = 13
    for i, v in enumerate(a_sorted):
        f.add(rect(x0 + i * 15, y0 + h - v * h, bw2, v * h, "cb" if i < best_k else "c0", 2), step=1)
    cut = x0 + best_k * 15 - 1
    f.add(line(cut, y0 - 4, cut, y0 + h, "lnd"), step=2)
    f.add(text(cut + 6, y0 + 14, f"截断 k={best_k}", "ts ta"), step=2)
    f.add(text(x0 + w / 2, y0 + h + 22, "排序后的候选位（共 20 个）", "ts td", "m"), step=2)
    xs2, y0b, w2, h2 = 430, 56, 270, 186
    f.add(axes(xs2, y0b, w2, h2, xticks=[(0.0, "4"), (6 / 20, "10"), (12 / 20, "16"), (18 / 20, "22")],
               yticks=[(0.0, "0"), (1.0, "最大")]), step=3)
    mx = max(thetas)
    pts = [(xs2 + k / 20 * w2, y0b + h2 - t / mx * h2) for k, t in enumerate(thetas)]
    f.add(polyline(pts, "va"), step=3)
    bx = xs2 + best_k / 20 * w2
    by = y0b + h2 - thetas[best_k] / mx * h2
    f.add(dot(bx, by, "dotc", 4) + text(bx + 8, by - 8, f"B*={R + best_k}", "ts ta"), step=4)
    f.add(text(xs2 + w2 / 2, y0b + h2 + 40, "验证批大小 B = Σ(1+ℓ_r)", "ts td", "m"), step=4)
    f.add(text(20, 300, "每多验证一个位置：τ 加 a_{r,j}、B 加 1，Θ 可能涨也可能跌——取 Θ 最大的那个 B 作验证长度。", "ts td"), step=5)
    f.add(text(20, 324, "右图为构造成本表，B 超过 14 后人为调低每秒步数。实际部署需重新测量硬件。", "ts td"), step=5)
    f.add(text(20, 348, "生产修正（论文 5.2）：去掉早停做全局搜索，用两拍前的预测定容量 K、最新 c 定排序，借此保持无损。", "ts td"), step=6)
    f.save(OUT, anim=True)


@fig
def dspark_table():
    n = "dspark-table"
    f = Fig(n, 720, 356, "Qwen3-8B 上三种草稿器的接受长度（DSpark 论文表 1）")
    names = ["GSM8K", "MATH", "AIME25", "MBPP", "HumanEval", "LCB", "MT-Bench", "Alpaca", "Arena-H"]
    series = [("Eagle3", [5.30, 4.77, 3.91, 3.96, 4.33, 4.17, 2.66, 2.54, 2.54], "cb"),
              ("DFlash", [5.33, 4.91, 4.07, 4.36, 4.64, 4.39, 3.11, 2.98, 2.81], "cw"),
              ("DSpark", [6.17, 5.78, 5.01, 5.16, 5.52, 5.17, 3.72, 3.58, 3.21], "ca")]
    x0, y0, w, h = 66, 50, 620, 190
    f.add(text(20, 26, "同一训练框架、同一份数据、同一 target 重训后的接受长度 τ（越高越好，含 bonus token）", "tb"), step=0)
    f.add(axes(x0, y0, w, h, xticks=[], yticks=[(0.0, "0"), (1 / 7, "1"), (2 / 7, "2"), (3 / 7, "3"),
                                       (4 / 7, "4"), (5 / 7, "5"), (6 / 7, "6"), (1.0, "7")]), step=0)
    gw = w / 9
    for gi, nm in enumerate(names):
        f.add(text(x0 + gi * gw + gw / 2, y0 + h + 18, nm, "ts td", "m"), step=1)
        for si, (sname, vals, cls) in enumerate(series):
            bx = x0 + gi * gw + gw / 2 - 29 + si * 20
            bh = vals[gi] / 7 * h
            f.add(rect(bx, y0 + h - bh, 18, bh, cls, 2), step=2 + si)
    f.add(legend(66, 300, [("cb", "Eagle3（自回归，TTT=7）"), ("cw", "DFlash（并行块，块长 7）"),
                            ("ca", "DSpark（Markov 头，块长 7）")], gap=200), step=5)
    f.add(text(20, 330, "9 项均值：Eagle3 3.80、DFlash 4.07、DSpark 4.81（宏平均复算见本页代码块，与论文的 +26.7% / +18.4% 一致）。", "ts td"), step=5)
    f.add(text(20, 352, "口径：temperature=1.0、non-thinking、chain 草稿、离线评测且关掉置信度调度——不是线上数字。", "ts td"), step=5)
    f.save(OUT, anim=True)


@fig
def dspark_evolution():
    n = "dspark-evolution"
    f = Fig(n, 720, 386, "MTP → Medusa → EAGLE → DFlash → DSpark：草稿怎么产生、验证怎么做、代价在哪")
    f.add(text(20, 26, "一条演进线：草稿越并行（降 T_draft），被并行丢掉的块内依赖再由轻量顺序头补回", "tb"), step=0)
    cols = [("MTP（V3, 2024-12）", "cb"), ("Medusa（2024-01）", "cw"), ("EAGLE→EAGLE-3", "cp"), ("DFlash（2026-02）", "cw"), ("DSpark（2026-07）", "ca")]
    x0, lw, cw = 16, 94, 120
    for j, (title, cls) in enumerate(cols):
        f.add(rect(x0 + lw + j * (cw + 2), 40, cw, 30, cls, 4) + text(x0 + lw + j * (cw + 2) + cw / 2, 60, title, "ts tb", "m"), step=1)
    rows = [
        ("草稿来源", ["主模型自带 MTP 头", "挂在冻结主干上的解码头", "复用目标特征 + 1 层草稿", "5 层块扩散 + KV 注入", "DFlash 主干 + Markov 头"]),
        ("草稿方式", ["串行，γ=1（生产 MTP-1）", "并行多头 + 树候选", "特征级自回归，γ 步", "一次前向出整块", "并行 + 轻量顺序头"]),
        ("验证", ["标准拒绝采样", "树注意力；可放宽接受", "静态树 → 动态草稿树", "标准拒绝采样", "置信度调度前缀长度"]),
        ("主要代价", ["多一个 Transformer 块", "头参数 + 树验证位", "T_draft ∝ γ", "后缀衰减；需非因果后端", "固定草稿开销；要校准"]),
    ]
    for i, (lab, cells) in enumerate(rows):
        y = 74 + i * 48
        f.add(rect(x0, y, lw - 2, 44, "c0", 4) + text(x0 + (lw - 2) / 2, y + 26, lab, "ts tb", "m"), step=2 + i)
        for j, c in enumerate(cells):
            cx = x0 + lw + j * (cw + 2)
            f.add(rect(cx, y, cw, 44, "c0", 4) + wrapped(cx + cw / 2, y + 17, c, 110, "ts td", "m", 14), step=2 + i)
    f.add(text(20, 296, "读法：横着看一行是「同一件事各家怎么做」；竖着看一列是「一家在这四件事上的全部取舍」。", "ts td"), step=6)
    f.add(text(20, 322, "三档 Qwen3 复算均为 DSpark > DFlash > Eagle3，Gemma4-12B 上后两者次序反转。", "ts td"), step=6)
    f.add(text(20, 348, "MTP 的 85%–90% 与 1.8× 是 V3 报告自报口径（D=1）；DSpark 线上 +60–85% 对的是 MTP-1。", "ts td"), step=7)
    f.add(text(40, 374, "时间轴：Medusa/EAGLE 2024-01、EAGLE-2 2024-06、EAGLE-3 2025-03、DFlash 2026-02、DSpark 2026-07。", "ts td"), step=7)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- ngram-lookahead

@fig
def ngram_lookup():
    n = "ngram-lookup"
    f = Fig(n, 720, 344, "prompt lookup / n-gram：从历史里抄草稿")
    f.add(text(20, 26, "零训练草稿：在当前文本里找最长后缀匹配，把命中点之后的那几个 token 直接抄过来", "tb"), step=0)
    toks = ["A", "B", "C", "D", "E", "F", "A", "B", "C"]
    cls = ["cw"] * 3 + ["ca"] * 3 + ["cb"] * 3
    for i, (t, c) in enumerate(zip(toks, cls)):
        x = 40 + i * 36
        f.add(rect(x, 50, 34, 32, c, 3) + text(x + 17, 71, t, "tb", "m"), step=1)
    f.add(text(40, 42, "上下文（prompt + 已生成）", "ts td"), step=1)
    f.add(bracket(40, 142, 96, "早先出现过的 3-gram", "lnd", up=True), step=2)
    f.add(text(40, 120, "匹配窗口 n…m 内取最长匹配；这里 n=3", "ts td"), step=2)
    f.add(box(40, 140, 150, 40, "当前后缀 A B C", "cb", size=12), step=3)
    f.add(box(230, 140, 160, 40, "草稿 = D E F", "ca", size=12), step=3)
    f.add(box(430, 140, 150, 40, "目标一次验证", "ca", size=12), step=4)
    f.add(arrow(194, 160, 226, 160, n, "i"), step=3)
    f.add(arrow(394, 160, 426, 160, n, "i"), step=4)
    f.add(text(20, 212, "先按允许的键长查找最长匹配，复制命中之后的已有片段。草稿上限与键长分别设置。", "ts td"), step=5)
    f.add(text(20, 238, "查找后验收候选，精确性取决于最终交付规则。未命中仍然需要花费查找时间。", "ts td"), step=5)
    f.add(text(20, 264, "按实际交付步长推进。跳过的位置没有独立的查找与验证机会。", "ts td"), step=6)
    f.add(text(20, 290, "SuffixDecoding 图 4 在 AgenticSQL 上报告的倍率，普通解码作基线为 5.3，EAGLE-2/3 作基线为 2.8。", "ts td"), step=6)
    f.add(text(20, 316, "llama.cpp 把这类做法分成 ngram-simple / map-k / map-k4v / mod / cache（common.h 里的 speculative 枚举）。", "ts td"), step=7)
    f.save(OUT, anim=True)


@fig
def ngram_engines():
    n = "ngram-engines"
    f = Fig(n, 720, 344, "两个引擎里的零训练草稿实现与默认参数")
    f.add(text(20, 26, "同一个思想，两个引擎的实现与默认值（以各自 main 分支代码为准）", "tb"), step=0)
    f.add(card(16, 46, 336, 170, "vLLM（main @ 2bf3418）", [
        "method=ngram：定长窗口 n-gram 匹配",
        "prompt_lookup_min / max：默认 5",
        "method=ngram_gpu：匹配放到 GPU 上",
        "method=suffix：变长后缀 + 跨请求语料",
        "speculator：spec_decode/ngram/speculator.py",
    ], "cb", lh=20), step=1)
    f.add(card(368, 46, 336, 170, "llama.cpp（main @ 962e7fd）", [
        "--spec-type ngram-simple：size_n=12、size_m=48",
        "ngram-mod：n_match=24、n_max=64、n_min=48",
        "ngram-map-k4v：一个键可记多份后续片段",
        "ngram-cache：缓存候选",
        "examples/lookup：离线建、并、查缓存",
    ], "cw", lh=20), step=2)
    f.add(text(20, 244, "两组都可以从历史词元检索候选。提议、目标验证和最终提交应分别核查。", "ts td"), step=3)
    f.add(text(20, 270, "匹配长度、草稿上限、验证批大小和实际采用长度需要分别记录。", "ts td"), step=4)
    f.add(text(20, 296, "SGLang 的 NGRAM 默认每轮验证 12 个节点，含根节点。", "ts td"), step=4)
    f.add(text(20, 322, "评估时按真实轮次重放。已跳过的前缀不能再次计入收益。", "ts td"), step=5)
    f.save(OUT, anim=True)


@fig
def ngram_lookahead():
    n = "ngram-lookahead"
    f = Fig(n, 720, 348, "Lookahead decoding：窗口 Jacobi 迭代 + n-gram 池 + 并行验证")
    f.add(text(20, 26, "Lookahead decoding 同步产生新候选和验证旧候选。以 W=5、N=3、G=2 为例。", "tb"), step=0)
    f.add(box(16, 48, 170, 42, "已确定的 token", "cb", size=12), step=1)
    f.add(box(206, 48, 220, 42, "lookahead 窗口（W 个位）", "cw", sub="每轮更新五个位置", size=12), step=1)
    f.add(box(446, 48, 258, 42, "n-gram 池", "cp", sub="例如 ABC、ADE、AFG", size=12), step=2)
    f.add(arrow(190, 69, 202, 69, n, "i"), step=2)
    f.add(box(16, 126, 240, 42, "生成分支：并行更新", "cw", sub="将新的三元组送入池中", size=12), step=3)
    f.add(box(286, 126, 418, 42, "验证分支：当前词元是 A，取两条检验，如 BC 和 DE", "ca", size=12), step=4)
    f.add(arrow(246, 94, 165, 122, n, "i"), step=3)
    f.add(arrow(570, 94, 570, 122, n, "i"), step=4)
    f.add(text(20, 204, "G 是同时验证的候选条数上限。两条各含两个待查词元，占用四个待查位置。", "ts td"), step=5)
    f.add(text(20, 230, "N 是元组长度。每条以已知的 A 开头，单条最多接收 N−1 个草稿词元。", "ts td"), step=5)
    f.add(text(20, 256, "例如正确后续为 DF，第一条首位就不匹配，第二条只有 D 这一位通过。", "ts td"), step=6)
    f.add(text(20, 282, "新产生的候选在后续轮次供检索，不会出现在本轮已发出的验证请求中。", "ts td"), step=6)
    f.add(text(20, 308, "增加候选条数可能减少迭代轮次，也会增加当前一轮的计算。应对照完整解码耗时。", "ts td"), step=7)
    f.save(OUT, anim=True)


@fig
def ngram_when():
    n = "ngram-when"
    f = Fig(n, 720, 344, "零训练草稿：什么时候值得开")
    f.add(text(20, 26, "先问「文本里有多少可抄的片段」：这决定 n-gram 草稿的接受长度，也决定它值不值得占验证预算", "tb"), step=0)
    f.add(text(36, 58, "场景", "ts tb"), step=0)
    f.add(text(256, 58, "文本里可抄的部分", "ts tb"), step=0)
    f.add(text(566, 58, "对照条件", "ts tb"), step=0)
    rows = [
        ("代码补全 / 跨文件改写", "大量重复的标识符、调用、模板", "改写与从零生成", "ca"),
        ("RAG 摘抄式摘要", "原文片段会被逐字引用", "摘抄与改述", "ca"),
        ("多轮对话（重复模板）", "结构重复，答案内容不重复", "模板与自由文本", "cw"),
        ("开放问答 / 创作", "几乎没有可抄的长片段", "固定与变化前缀", "c0"),
        ("长链数学推理", "公式和中间步骤有时重复", "复述与新步骤", "c0"),
    ]
    for i, (sc, src, gain, cls) in enumerate(rows):
        y = 72 + i * 40
        f.add(rect(20, y, 680, 34, "c0", 4), step=1 + i)
        f.add(text(36, y + 22, sc, "ts tb"), step=1 + i)
        f.add(text(256, y + 22, src, "ts td"), step=1 + i)
        f.add(rect(558, y + 10, 12, 12, cls, 2) + text(578, y + 22, gain, "ts td"), step=1 + i)
    f.add(text(20, 302, "先测每类请求真实到达的起点、有效候选长度和整轮耗时。匹配率没有通用的开关阈值。", "ts td"), step=6)
    f.add(text(20, 328, "保留没有任何重复片段的请求作负例，计入查找失败时额外付出的时间。", "ts td"), step=6)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- spec-engineering

@fig
def spec_eng_pipeline():
    n = "spec-eng-pipeline"
    f = Fig(n, 720, 326, "vLLM 的投机解码路径：调度、出草稿、目标验证、拒绝采样、回滚")
    f.add(text(20, 26, "vLLM（main @ 2bf3418）里一轮投机解码经过的部件", "tb"), step=0)
    labels = [("① 调度器", "定本步预算"), ("② speculator", "按 method 出草稿"), ("③ 目标前向", "1+γ 个查询"), ("④ 拒绝采样", "接受最长前缀")]
    for i, (t, sub) in enumerate(labels):
        x = 16 + i * 172
        f.add(box(x, 46, 160, 46, t, "cb" if i < 2 else "ca", sub=sub, size=12), step=1 + i)
        if i:
            f.add(arrow(x - 10, 69, x - 4, 69, n, "i"), step=1 + i)
    labels2 = [("⑤ 回滚未接受的 KV", "块表 / 槽位回收"), ("⑥ 写回 token、判停", "更新请求状态"), ("⑦ SpecDecodingStats", "逐位置接受数")]
    for i, (t, sub) in enumerate(labels2):
        x = 16 + i * 230
        f.add(box(x, 136, 214, 46, t, "c0" if i != 1 else "cb", sub=sub, size=12), step=5 + i)
        if i:
            f.add(arrow(x - 14, 159, x - 4, 159, n, "i"), step=5 + i)
    f.add(arrow(612, 92, 560, 132, n, "i"), step=6)
    f.add(text(20, 214, "speculator 按 method 注册（speculator_config.py）；拒绝采样在 rejection_sampler.py，支持四种采样方式。", "ts td"), step=7)
    f.add(text(20, 240, "并行草稿（DFlash、DSpark）整块一次前向，顺序草稿（EAGLE、MTP）逐 token；两者共用同一套验证与回滚路径。", "ts td"), step=7)
    f.add(text(20, 266, "统计口径在 v1/metrics/spec_decode.py：num_drafts、num_accepted_tokens 与逐位置接受数——排障先看逐位置曲线。", "ts td"), step=8)
    f.add(text(20, 292, "DSpark 的置信度调度在 adaptive_verification.py；llama.cpp 的草稿器开关是 --spec-type draft-dspark。", "ts td"), step=8)
    f.save(OUT, anim=True)


@fig
def spec_eng_batch():
    n = "spec-eng-batch"
    P, WB, BW, FLOPS = 8e9, 2, 3.35e12, 989e12
    KV = 2 * 32 * 8 * 128 * 2
    SEQ, p = 1024, 0.8

    def step_s(B, g):
        return (P * WB + B * SEQ * KV) / BW + 2 * P * B * (1 + g) / FLOPS

    def tau(g):
        return (1 - p ** (g + 1)) / (1 - p)

    def tput(B, g):
        return B * tau(g) / step_s(B, g)

    bs = [1, 2, 4, 8, 16, 32, 64, 128, 256]
    gs = [1, 4, 8, 16]
    best = [max(range(0, 17), key=lambda g: tput(B, g)) for B in bs]
    peak = max(tput(B, g) for B in bs for g in range(0, 17))
    f = Fig(n, 720, 362, "简化的验证时间模型与每个批大小下的最优草稿长度")
    f.add(text(20, 26, "示意模型：8B fp16、H100 SXM、seq 1024、每位置接受率 p=0.8，时间 ≈ (权重+KV)/带宽 + 2P·B(1+γ)/算力", "tb"), step=0)
    x0, y0, w, h = 62, 52, 300, 180
    f.add(axes(x0, y0, w, h, xticks=[(i / 8, str(B)) for i, B in enumerate(bs)],
               yticks=[(0.0, "0"), (0.5, "50%"), (1.0, "100%")]), step=1)
    f.add(text(x0 + w / 2, y0 + h + 40, "批大小 B（2 的幂）", "ts td", "m"), step=1)
    for k, g in enumerate(gs):
        pts = [(x0 + i / 8 * w, y0 + h - tput(B, g) / peak * h) for i, B in enumerate(bs)]
        f.add(polyline(pts, ["vb2", "vb", "vw", "va"][k]), step=2 + k)
    f.add(text(x0 + 8, y0 + 16, "γ=1", "ts td") + text(x0 + 8, y0 + 38, "γ=4", "ts td")
          + text(x0 + 8, y0 + 60, "γ=8", "ts td") + text(x0 + 8, y0 + 82, "γ=16", "ts td"), step=6)
    bx0, by0 = 430, 52
    f.add(text(bx0, 44, "最优 γ*（每个 B 上重算）", "ts tb"), step=6)
    for i, (B, g) in enumerate(zip(bs, best)):
        x = bx0 + i * 30
        bh = g * 8
        f.add(rect(x, by0 + 150 - bh, 24, bh, "ca", 2) + text(x + 12, by0 + 150 - bh - 6, str(g), "ts tb", "m"), step=6)
        f.add(text(x + 12, by0 + 168, str(B), "ts td", "m"), step=6)
    f.add(line(bx0 - 6, by0 + 150, bx0 + 276, by0 + 150, "axis"), step=6)
    f.add(text(20, 316, "这里未计草稿生成成本。B 为 64 时最优长度为 5，B 为 128 或 256 时为 4。", "ts td"), step=7)
    f.add(text(20, 342, "左图按全图吞吐峰值归一化。右图的搜索范围为 0 到 16，最优值在上界时仍需继续验证。", "ts td"), step=7)
    f.save(OUT, anim=True)


def main():
    for fn in _FNS:
        fn()
    print(f"wrote {len(_FNS)} figures to {OUT}")


if __name__ == "__main__":
    main()
