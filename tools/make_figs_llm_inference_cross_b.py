#!/usr/bin/env python3
"""「横切关键技术（下）」四页插图：moe-inference / parallel-comm / serving / benchmarking。

用法：python tools/make_figs_llm_inference_cross_b.py
输出：content/projects/topics/llm-inference/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import math
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (Fig, arrow, axes, bar, box, bracket, dot, elbow, frame,  # noqa: E402
                           line, lines, polyline, rect, text, wrap, wrapped)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "llm-inference" / "figs"


def note_block(x, y, s, max_px, lh=17, cls="ts td"):
    """折行文字块：返回 (svg, 下一块的起始 y)。"""
    rows = wrap(s, max_px, 11.5)
    return lines(x, y, rows, cls, "", lh), y + len(rows) * lh + 3


def add_notes(f, x, y, items, max_px=688, lh=17, step=None):
    for s in items:
        svg, y = note_block(x, y, s, max_px, lh)
        f.add(svg, step=step)
    return y


# =====================================================================  MoE


def moe_inference_intensity():
    name = "moe-inference-intensity"
    f = Fig(name, 720, 396, "MoE 的算术强度：同一批大小只有稠密模型的 5.5%")
    x0, x1, ytop, ybase = 82, 694, 62, 286
    xlog = 4.25

    def px(b):
        return x0 + (math.log10(b) / xlog) * (x1 - x0)

    def py(ai):
        return ybase - (math.log10(ai) / 3.0) * (ybase - ytop)

    f.add(text(20, 22, "解码每步的算术强度 = FLOPs ÷ 读入字节（bf16 权重与算力，H100 SXM）", "tb"))
    f.add(line(88, 42, 112, 42, "va") + text(118, 46, "MoE 671B（37B 激活）", "ts td"))
    f.add(line(288, 42, 312, 42, "vb") + text(318, 46, "稠密 37B", "ts td"))
    ticks = [(1, "1"), (4, "4"), (16, "16"), (64, "64"), (256, "256"), (1024, "1k"), (4096, "4k"), (16384, "16k")]
    f.add(axes(x0, ytop, x1 - x0, ybase - ytop,
               xticks=[(math.log10(b) / xlog, lab) for b, lab in ticks],
               yticks=[(0, "1"), (1 / 3, "10"), (2 / 3, "100"), (1, "1000")]))
    f.add(text(14, 44, "FLOP/byte", "ts td"))
    y_ridge = py(295)
    f.add(line(x0, y_ridge, x1, y_ridge, "lnd"))
    f.add(text(86, 94, "H100 bf16 拐点 295 FLOP/byte", "ts td"))
    dense = [(px(b), py(b)) for b in [10 ** (i * 0.08) for i in range(0, 40)] if b <= 1000]
    f.add(polyline(dense, "vb"), step=1)
    moe = [(px(b), py(37 / 671 * b)) for b in [10 ** (1.25 + i * 0.09) for i in range(0, 36)]
           if 37 / 671 * b <= 1000]
    f.add(polyline(moe, "va"), step=2)
    f.add(dot(px(295), y_ridge) + text(446, 120, "稠密：B≈295", "ts td"), step=3)
    f.add(dot(px(5354), y_ridge) + text(694, 232, "MoE：跨拐点要 B≈5,400（约 18×）", "ts td", "e"), step=4)
    f.add(text(388, 330, "每步 token 数（对数）", "ts td", "m"), step=5)
    y = add_notes(f, 20, 360, [
        "稠密：AI = 2B/b = B（bf16，b=2）。MoE：权重按总参数读、FLOPs 只按激活参数算 → AI = B × 37/671 ≈ 0.055B。",
        "671B 权重按 FP8 存是 671 GB；EP=320 时每卡只分到约 2.1 GB（671 ÷ 320），这是 Wide-EP 换来的带宽。",
    ], step=5)
    f.h = int(y + 10)
    f.save(OUT, anim=True)


def moe_inference_layer():
    name = "moe-inference-layer"
    f = Fig(name, 720, 388, "一个 MoE 层：路由、两次 all-to-all 与共享专家")
    f.add(text(20, 22, "每个 token 只走 top-k 个专家；通信在 dispatch 与 combine 两处", "tb"), step=0)
    f.add(box(14, 42, 94, 46, "隐藏向量\n[N, 7168]", "cb", size=12), step=0)
    f.add(arrow(108, 65, 120, 65, name, "i"), step=1)
    f.add(box(122, 42, 144, 46, "router\n选 8/256 专家", "cw", size=12), step=1)
    f.add(arrow(266, 65, 278, 65, name, "i"), step=2)
    f.add(box(280, 42, 140, 46, "dispatch\nall-to-all（EP）", "cw", size=12), step=2)
    f.add(arrow(420, 65, 432, 65, name, "i"), step=3)
    f.add(box(434, 42, 106, 46, "本卡专家\nE_i(x)", "cb", size=12), step=3)
    f.add(arrow(540, 65, 552, 65, name, "i"), step=4)
    f.add(box(554, 42, 150, 46, "combine\nall-to-all → ΣpᵢEᵢ", "cw", size=12), step=4)
    f.add(box(122, 112, 150, 44, "共享专家 E_s(x)\n（每层都算）", "ca", size=12), step=5)
    f.add(elbow(61, 88, 120, 134, name, "i", first="v"), step=5)
    f.add(box(380, 112, 150, 44, "加权和\nΣpᵢEᵢ + 共享", "ca", size=12), step=6)
    f.add(arrow(272, 134, 378, 134, name, "i"), step=6)
    f.add(elbow(629, 88, 532, 134, name, "b", first="v"), step=6)
    f.add(box(554, 112, 150, 44, "下一层\n（残差相加）", "cb", size=12), step=7)
    f.add(arrow(530, 134, 552, 134, name, "i"), step=7)
    y = add_notes(f, 20, 184, [
        "每 token 每 MoE 层通信：dispatch 8 × 7168 × 2 B = 112 KiB，combine 同量；58 层往返约 13 MB/token。",
        "DeepSeek-V3 预填充单元：4 节点 32 GPU，EP32（256 ÷ 32 = 8 个专家/卡），注意力 TP4+SP、DP8，另设 32 个冗余专家（每卡 8+1）。",
        "解码单元：40 节点 320 GPU，EP320（每卡 1 个专家，另 64 卡放冗余 + 共享专家），注意力 TP4+SP、DP80；dispatch/combine 走 IB 点对点（IBGDA）。",
        "路由打分：sigmoid 亲和度 → top-8；前向只用原始亲和度加权，偏置 b 只参与选择（无辅助损失负载均衡，γ=0.001 调前 14.3T token）。",
        "topk_ids 是逻辑专家号；开 EPLB 后由 router 的 _apply_eplb_mapping 查表映射到物理槽位，再交给 all-to-all（router/base_router.py）。",
        "all2all 后端（vllm/config/parallel.py 的 All2AllBackend）：auto 默认 allgather_reducescatter 或 flashinfer_nvlink_one_sided；也可显式指定 deepep_high_throughput / deepep_low_latency / alltoall_batched / nixl_ep / moonep / mori 等。",
    ], max_px=650, step=8)
    f.h = int(y + 10)
    f.save(OUT, anim=True)


def moe_inference_imbalance():
    name = "moe-inference-imbalance"
    f = Fig(name, 720, 372, "负载不均：一步的时间由最忙的那张卡决定")
    f.add(text(20, 22, "EP 每层两次 all-to-all 都要等最齐：最忙槽位决定这一步的时间", "tb"), step=0)
    ybase, ytop = 240, 76

    def yv(v):
        return ybase - (v / 10.0) * (ybase - ytop)

    def panel(x_start, vals, title, cls_map):
        out = [text(x_start + 4, 52, title, "ts tb")]
        for i, v in enumerate(vals):
            x = x_start + i * 52
            out.append(bar(x, yv(v), 36, ybase - yv(v), "", cls_map(i, v)))
            out.append(text(x + 18, yv(v) - 6, str(v), "ts td", "m"))
        out.append(line(x_start, yv(6.75), x_start + 214, yv(6.75), "lnd"))
        return "".join(out)

    f.add(panel(40, [10, 9, 5, 3], "复制前：4 张卡的负载", lambda i, v: "cw" if v == 10 else "cb"), step=1)
    f.add(text(262, 133, "平均 6.75", "ts td"), step=1)
    f.add(arrow(300, 152, 358, 152, name, "a"), step=2)
    f.add(text(330, 138, "复制 + 重排", "ts td", "m"), step=2)
    f.add(panel(382, [7, 7, 7, 6], "重排后：热点被摊到多个槽位", lambda i, v: "ca"), step=3)
    f.add(text(604, 133, "平均 6.75", "ts td"), step=3)
    y = add_notes(f, 20, 276, [
        "两个来源：路由本身长尾（少数专家命中多），以及静态放置时某张卡分到的专家整体偏热。",
        "物理槽位 = 逻辑专家 + 冗余专家；phy2log 记每个物理槽放哪个逻辑专家，多份副本分摊同一专家的 token，步长仍由最忙槽位决定。",
        "代价：副本占显存（DeepSeek-V3 每个专家约 44M 参数 ≈ 44 MB/FP8）；路由分布若短时抖动，重排搬运的收益会被吃掉。",
        "示意账：4 张卡负载 10/9/5/3，步长看 10，平均只用到 68%；重排到 7/7/7/6 后，平均用到 96%。",
    ], step=4)
    f.h = int(y + 10)
    f.save(OUT, anim=True)


def moe_inference_eplb():
    name = "moe-inference-eplb"
    f = Fig(name, 720, 362, "EPLB：从统计到迁移，再到路由时查表")
    f.add(text(20, 22, "离线周期重排：统计在 GPU 上，策略可在独立 CPU 进程里跑", "tb"), step=0)
    boxes = [
        (14, "① 记录负载\n每步统计专家命中", "cb"),
        (182, "② 算新映射\n窗口统计 → 策略", "cw"),
        (350, "③ 迁移权重\n搬完再切换映射", "cb"),
        (518, "④ 路由时查表\n逻辑 id → 物理槽", "ca"),
    ]
    for i, (x, lab, cls) in enumerate(boxes):
        f.add(box(x, 44, 152, 62, lab, cls, size=12), step=i)
        if i:
            f.add(arrow(x - 15, 75, x - 3, 75, name, "i"), step=i)
    f.add(bar(20, 130, 300, 22, "记录窗口 window_size = 1000 步", "cb", size=11), step=4)
    f.add(bar(320, 130, 380, 22, "继续记录，直到 step_interval = 3000 步触发重排", "c0", size=11), step=4)
    f.add(line(680, 122, 680, 160, "va") + text(676, 118, "重排点", "ts td", "e"), step=4)
    y = add_notes(f, 20, 184, [
        "EPLBConfig 默认（vllm/config/parallel.py:178）：window_size=1000 步、step_interval=3000 步、num_redundant_experts 自动（向上取整到 EP 的倍数）、use_async=True。",
        "policy=default：replicate_experts 按 weight/logcnt 复制热点 → balanced_packing 装箱 → rebalance_experts_hierarchical 按节点/GPU 分层重排。",
        "policy=lpt_2d：把 decode 步与带 prefill 的步当两个目标分别平衡，接近平衡时每次只挪少量副本。",
        "迁移：先把新副本搬到空闲空间，再切换映射与路由表；只有被移动的专家才做权重搬运（eplb_state.py 的 rearrange / _move_to_workspace）。",
        "路由侧：topk_ids 在 router 里查表并顺带记负载（eplb_map_to_physical_and_record），不改模型权重的语义。",
        "什么时候不该开：路由本身很均匀（只多出搬运）；显存很紧（冗余专家要额外权重）；负载抖动比 3000 步更快（周期重排追不上）。",
    ], max_px=650, step=5)
    f.h = int(y + 10)
    f.save(OUT, anim=True)


# ============================================================ parallel-comm


def parallel_comm_ring():
    name = "parallel-comm-ring"
    f = Fig(name, 720, 392, "Ring all-reduce：N−1 步归约散射 + N−1 步全收集")
    f.add(text(20, 22, "N=4 的环：每步每个 rank 把 1 个分片推给右邻，3 步绕完一圈", "tb"), step=0)
    cx, cy, R = 140, 140, 62
    pos = [(cx + R * math.cos(math.radians(a)), cy + R * math.sin(math.radians(a))) for a in (-90, 0, 90, 180)]
    for i, (x, y) in enumerate(pos):
        f.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="18" class="cb"/>' + text(x, y + 4, f"R{i}", "ts tb", "m"), step=0)
    for i in range(4):
        a1 = -90 + i * 90 + 22
        a2 = -90 + (i + 1) * 90 - 22
        p1 = (cx + R * math.cos(math.radians(a1)), cy + R * math.sin(math.radians(a1)))
        p2 = (cx + R * math.cos(math.radians(a2)), cy + R * math.sin(math.radians(a2)))
        f.add(arrow(p1[0], p1[1], p2[0], p2[1], name, "i"), step=1)
    f.add(text(cx, cy - 2, "每步发", "ts td", "m") + text(cx, cy + 15, "S / N", "ts td", "m"), step=1)
    f.add(text(30, 244, "N=4：6 步，每卡发 1.5S", "ts td"), step=1)
    f.add(text(30, 266, "分片标号 c0…c3；", "ts td"), step=1)
    f.add(text(30, 288, "c_k 是分片 k 的局部和", "ts td"), step=1)
    col_x = [304, 400, 496, 592]
    f.add(bracket(304, 684, 56, "每步每卡发 S/N = 1 个分片", "lnd", up=True), step=2)
    for c, lab in enumerate(["R0", "R1", "R2", "R3"]):
        f.add(text(col_x[c] + 46, 76, lab, "ts tb", "m"), step=2)
    rows = [(0, "rs"), (1, "rs"), (2, "rs"), (0, "ag"), (1, "ag"), (2, "ag")]
    for r, (s, phase) in enumerate(rows):
        y = 86 + r * 32 + (16 if phase == "ag" else 0)
        f.add(text(262, y + 18, f"{phase.upper()} s{s}", "ts td"), step=3)
        for c, x in enumerate(col_x):
            chunk = (c - s) % 4 if phase == "rs" else (c + 1 - s) % 4
            f.add(rect(x, y, 92, 26, "cb" if phase == "rs" else "cp", 3)
                  + text(x + 46, y + 17, f"R{c}→R{(c + 1) % 4} c{chunk}", "ts", "m"), step=3)
    y = add_notes(f, 20, 304, [
        "每卡发送量 = RS 的 (N−1)/N·S + AG 的 (N−1)/N·S = 2(N−1)/N·S（N=4 为 1.5S，N=8 为 1.75S）；全网流量合计 2(N−1)·S。",
        "为什么是 2(N−1) 步：每步只把 1 个分片推进一格，N−1 步后每个分片才绕完一圈；步数决定延迟项，消息大小决定带宽项。",
        "另一种做法 allgather + reducescatter（vLLM 的 allgather_reducescatter 后端）：每卡同为 2(N−1)/N·S，分两个独立集合操作完成。",
        "all-to-all（每个目标发不同分片）在环上同样是 N−1 步、每卡发 (N−1)/N·S；MoE 的 dispatch + combine 就是这类两段式交换。",
    ], step=4)
    f.h = int(y + 10)
    f.save(OUT, anim=True)


def parallel_comm_cost():
    name = "parallel-comm-cost"
    f = Fig(name, 720, 380, "集合通信时间 = 延迟项 + 带宽项")
    x0, x1, ytop, ybase = 84, 696, 70, 282

    def px(s):
        return x0 + (math.log2(s) - 12) / 18.0 * (x1 - x0)

    def py(t):
        return ybase - (math.log10(t) - 1) / 3.0 * (ybase - ytop)

    f.add(text(20, 22, "Ring all-reduce：T = 2(N−1)·α + 2(N−1)/N · S/β（N=8，α=5 µs 量级估计）", "tb"))
    f.add(text(14, 48, "时间（对数）", "ts td"))
    f.add(axes(x0, ytop, x1 - x0, ybase - ytop,
               xticks=[(0, "4 KiB"), (4 / 18, "64 KiB"), (8 / 18, "1 MiB"), (12 / 18, "16 MiB"),
                       (16 / 18, "256 MiB"), (1, "1 GiB")],
               yticks=[(0, "10 µs"), (1 / 3, "100 µs"), (2 / 3, "1 ms"), (1, "10 ms")]))
    lat = 2 * 7 * 5.0
    f.add(line(x0, py(lat), x1, py(lat), "lnd"))
    f.add(text(90, py(lat) - 7, "延迟项 2(N−1)·α = 70 µs", "ts td"))
    sizes = [2 ** (12 + i * 0.5) for i in range(0, 37)]
    nv = [(px(s), py(lat + 1.75 * s / 450e9 * 1e6)) for s in sizes if lat + 1.75 * s / 450e9 * 1e6 <= 10000]
    ib = [(px(s), py(lat + 1.75 * s / 50e9 * 1e6)) for s in sizes if lat + 1.75 * s / 50e9 * 1e6 <= 10000]
    f.add(polyline(nv, "va"), step=1)
    f.add(polyline(ib, "vb"), step=2)
    for s, lab in ((16384, "16 KiB"), (4 * 1024 * 1024, "4 MiB")):
        f.add(line(px(s), ytop, px(s), ybase, "lnd") + text(px(s), 64, lab, "ts td", "m"), step=3)
    f.add(dot(px(16384), py(lat + 1.75 * 16384 / 450e9 * 1e6))
          + dot(px(4 * 1024 * 1024), py(lat + 1.75 * 4 * 2 ** 20 / 450e9 * 1e6))
          + dot(px(4 * 1024 * 1024), py(lat + 1.75 * 4 * 2 ** 20 / 50e9 * 1e6)), step=3)
    f.add(line(96, 232, 122, 232, "va") + text(128, 236, "NVLink：450 GB/s 单向（H100 双向 900 的一半）", "ts td"), step=4)
    f.add(line(96, 256, 122, 256, "vb") + text(128, 260, "IB：50 GB/s 单向（单端口 NDR 400 Gb/s）", "ts td"), step=4)
    f.add(text(390, 312, "消息大小（对数刻度）", "ts td", "m"), step=4)
    y = add_notes(f, 20, 338, [
        "交叉点 ≈ N·α·β：N=8、α=5 µs 时 NVLink ≈ 18 MB、IB ≈ 2 MB；比它小的消息加带宽没用，只能减步数或换内联内核。",
        "4 MiB 时（TP 每层消息 × 批 256）NVLink 86 µs、IB 217 µs；16 KiB（批 1）两边都约 70 µs，几乎全是延迟项。",
    ], step=5)
    f.h = int(y + 10)
    f.save(OUT, anim=True)


def parallel_comm_overlap():
    name = "parallel-comm-overlap"
    f = Fig(name, 720, 352, "两个微批的重叠：省下的最多是 K/2")
    f.add(text(20, 22, "把一步的批切成两个微批：一个在算的时候，另一个在通信", "tb"), step=0)
    f.add(text(20, 60, "算 = 注意力 + 专家 FFN；通 = dispatch/combine 或 all-reduce；示意：C=400 px，K=160 px", "ts td"), step=0)
    f.add(text(20, 84, "串行", "ts tb"), step=0)
    f.add(text(20, 144, "重叠", "ts tb"), step=1)
    f.add(bar(80, 64, 200, 32, "算 mb1", "cb"), step=0)
    f.add(bar(280, 64, 80, 32, "通 mb1", "cw"), step=0)
    f.add(bar(360, 64, 200, 32, "算 mb2", "cb"), step=0)
    f.add(bar(560, 64, 80, 32, "通 mb2", "cw"), step=0)
    f.add(bar(80, 124, 200, 32, "算 mb1", "cb"), step=1)
    f.add(bar(280, 124, 200, 32, "算 mb2", "cb"), step=1)
    f.add(bar(280, 170, 80, 32, "通 mb1", "cw"), step=2)
    f.add(bar(480, 170, 80, 32, "通 mb2", "cw"), step=2)
    f.add(line(560, 120, 560, 206, "lnd"), step=3)
    f.add(bracket(560, 640, 216, "省 K/2", "lnd", up=False), step=3)
    y = add_notes(f, 20, 266, [
        "T_串行 = C + K；T_重叠 = C/2 + max(C/2, K/2) + K/2 → 当 K ≤ C 时为 C + K/2；K > C 时为 C/2 + K。",
        "能重叠的前提：切出两个微批，本微批的通信正好落在另一个微批的计算里；两段的算通比越接近（K ≈ C）越吃得到收益。",
        "代价：微批变小 → 每步发射与元数据开销翻倍、padding 与调度更碎。vLLM DBO 的门槛：decode ≥ 32 token、prefill ≥ 512 token（config/parallel.py）。",
        "两级重叠：dispatch-combine（MoE 的 all-to-all）与 all-reduce（TP）；DBO 与 LoRA、PP、PCP、多模态等互斥。",
    ], step=3)
    f.h = int(y + 10)
    f.save(OUT, anim=True)


def parallel_comm_topology():
    name = "parallel-comm-topology"
    f = Fig(name, 720, 392, "机内 NVLink 域 vs 机间 IB：带宽差一个量级")
    f.add(text(20, 22, "一个节点是一个 NVLink 域；跨节点只能走网卡", "tb"), step=0)
    for k, (fx, cx) in enumerate(((14, 174), (386, 546))):
        f.add(frame(fx, 40, 320, 112, f"节点 {k}：NVLink 域"), step=0)
        for i in range(8):
            gx = fx + 12 + i * 39
            f.add(rect(gx, 72, 32, 30, "cb", 3) + text(gx + 16, 92, str(i), "ts", "m"), step=1)
        f.add(text(cx, 140, "NVLink 全互联 900 GB/s（H100，双向）", "ts td", "m"), step=1)
    f.add(arrow(338, 92, 382, 92, name, "w"), step=2)
    f.add(text(360, 82, "IB", "ts td", "m"), step=2)
    f.add(text(246, 170, "带宽（GB/s，对数刻度 10 → 1000）", "ts td"), step=3)
    rows = [
        ("NVLink 4（H100，每 GPU，双向）", 900, "ca"),
        ("PCIe Gen5 ×16（双向）", 128, "cw"),
        ("IB NDR 400 Gb/s（单端口，单向）", 50, "cp"),
        ("100 GbE（单向）", 12.5, "c0"),
    ]
    for i, (lab, val, cls) in enumerate(rows):
        y = 180 + i * 26
        w = (math.log10(val) - 1) / 2.0 * 380
        f.add(text(16, y + 12, lab, "ts td"), step=3)
        f.add(bar(246, y, w, 16, "", cls), step=3)
        f.add(text(246 + w + 8, y + 12, f"{val:g} GB/s", "ts td"), step=3)
    y = add_notes(f, 20, 300, [
        "口径先对齐：NVLink 与 PCIe 规格常标双向，IB 标单向/端口。单向口径：NVLink 4 ≈ 450 GB/s、PCIe Gen5 ≈ 64 GB/s、NDR ≈ 50 GB/s。",
        "所以集合通信按拓扑分层：机内走 NVLink，跨机走 IB；跨节点的 all-to-all 先经 IB 到目标节点同号 GPU，再在节点内经 NVLink 转发（DeepSeek-V3）。",
        "DeepSeek-V3 报告在该集群实测：NVLink 160 GB/s vs IB 50 GB/s（约 3.2×）；节点受限路由（每 token 最多 4 个节点）就是为压住 IB 流量。",
        "同一笔账：跨机带宽小一个量级还多一次转发，所以 TP 通常留在机内；跨机用 EP/PP/DP 这类每步通信量小或频率低的方式。",
    ], step=4)
    f.h = int(y + 10)
    f.save(OUT, anim=True)


# ================================================================  serving


def _routing_sim(hot_share, seed=7, reps=4, n=4000, k=64, slots=8):
    """仿真：zipf 前缀池 + 每副本 slots 个前缀槽（LRU）。返回 (轮询命中率, 缓存感知命中率)。"""
    rng = random.Random(seed)
    w = [1 / (i + 1) ** 1.1 for i in range(k)]
    tot = sum(w)
    cw, acc = [], 0.0
    for x in w:
        acc += x / tot
        cw.append(acc)

    def pick():
        r = rng.random()
        for i, a in enumerate(cw):
            if r <= a:
                return i
        return k - 1

    def lru_add(cache, pid):
        if pid in cache:
            cache.remove(pid)
        cache.append(pid)
        if len(cache) > slots:
            cache.pop(0)

    hits = {"rr": 0, "ca": 0}
    caches = {"rr": [[] for _ in range(reps)], "ca": [[] for _ in range(reps)]}
    for i in range(n):
        pid = pick() if rng.random() < hot_share else -1
        c = caches["rr"][i % reps]
        if pid >= 0 and pid in c:
            hits["rr"] += 1
        if pid >= 0:
            lru_add(c, pid)
        owner = [j for j in range(reps) if pid >= 0 and pid in caches["ca"][j]]
        if owner:
            hits["ca"] += 1
            j = owner[0]
        else:
            j = min(range(reps), key=lambda t: (len(caches["ca"][t]), (t - i) % reps))
        if pid >= 0:
            lru_add(caches["ca"][j], pid)
    return hits["rr"] / n, hits["ca"] / n


def serving_routing():
    name = "serving-routing"
    f = Fig(name, 720, 384, "三种路由策略看到的状态不同，选择也不同")
    f.add(text(20, 22, "三个副本依次问：谁在轮到我？谁最闲？谁的缓存最对口？", "tb"), step=0)
    workers = [
        (16, "Worker 1", "已缓存 2 块 · 活跃解码 10 块", "prefill 8 块 → cost 18", "cb"),
        (250, "Worker 2", "已缓存 5 块 · 活跃解码 5 块", "prefill 5 块 → cost 10", "ca"),
        (484, "Worker 3", "已缓存 8 块 · 活跃解码 9 块", "prefill 2 块 → cost 11", "cb"),
    ]
    for x, name_, l1, l2, cls in workers:
        f.add(rect(x, 44, 214, 86, cls, 4), step=0)
        f.add(text(x + 12, 68, name_, "ts tb") + text(x + 12, 92, l1, "ts td") + text(x + 12, 114, l2, "ts td"), step=0)
    f.add(frame(16, 150, 690, 70, ""), step=1)
    f.add(text(28, 170, "cost = w × prefill_blocks + decode_blocks（Dynamo KV Router 的代价函数）", "ts td"), step=1)
    f.add(text(28, 190, "prefill_blocks = 待新算 token ÷ 块大小（命中越多越小）；decode_blocks ≈ 该副本的活跃序列/块", "ts td"), step=1)
    f.add(text(28, 210, "w = --router-kv-overlap-score-weight，默认 1：越大越偏缓存（利 TTFT），取 0 = 纯负载均衡", "ts td"), step=1)
    rows = [
        ("轮询 rr", "c0", "不看状态：轮到谁给谁 → W1（轮到的是它）"),
        ("最少负载", "cw", "只看队列 / 活跃解码 → W2（10、5、9 里 5 最小）"),
        ("缓存感知", "ca", "cost 最小 → W2（10）；W3 命中最多（8 块）但解码更忙（9），cost 11 排第二"),
    ]
    for i, (nm, cls, why) in enumerate(rows):
        y = 236 + i * 32
        f.add(rect(16, y, 100, 26, cls, 4) + text(66, y + 18, nm, "ts tb", "m"), step=2 + i)
        f.add(text(128, y + 18, why, "ts td"), step=2 + i)
    y = add_notes(f, 20, 344, [
        "轮询在副本少、流量大时问题不大；但有共享前缀（系统提示、RAG 文档、多轮对话）时，它把同一前缀打散到所有副本，各算一遍。",
        "llm-d 官方口径：prefix-aware routing 相对 round-robin，在 Llama 3.1 70B（MI300X）上输出吞吐 3×、TTFT 快 2×——省下的 prefill 直接变成 TTFT。",
    ], max_px=650, step=5)
    f.h = int(y + 10)
    f.save(OUT, anim=True)


def serving_admission():
    name = "serving-admission"
    f = Fig(name, 720, 372, "把 SLO 写成闸门：超限就 503，让别的实例去接")
    f.add(text(20, 22, "准入在 API 进程做，不靠队列无限膨胀", "tb"), step=0)
    x0, x1, ytop, ybase = 62, 396, 84, 258

    def yv(v):
        return ybase - (v / 30.0) * (ybase - ytop)

    f.add(text(62, 72, "柱高 = 预填充积压；橙色柱超过闸门 → 该到达被 503 拒绝", "ts td"), step=0)
    f.add(line(x0, ybase, x1, ybase, "axis") + line(x0, ytop, x0, ybase, "axis"), step=0)
    vals = [3, 3, 4, 6, 9, 13, 18, 22, 26, 30, 28, 24, 19, 15, 11, 8, 5, 3, 2, 1]
    for i, v in enumerate(vals):
        x = x0 + 4 + i * 16.4
        f.add(bar(x, yv(v), 13, ybase - yv(v), "", "cw" if v > 20 else "ca"), step=0)
    f.add(line(x0, yv(20), x1, yv(20), "lnd"), step=1)
    f.add(text(66, 136, "闸门 20k token", "ts td"), step=1)
    for v in (0, 10, 20, 30):
        f.add(text(54, yv(v) + 4, f"{v}k", "ts td", "e"), step=0)
    for x, lab in ((62, "0"), (173, "20"), (285, "40"), (396, "60 s")):
        f.add(text(x, 274, lab, "ts td", "m"), step=0)
    f.add(text(229, 296, "到达时间（s）", "ts td", "m"), step=0)
    f.add(box(420, 84, 286, 58, "max_num_queued_tokens\n≈ 目标 TTFT × 聚合 prefill 吞吐", "cb", size=12), step=2)
    f.add(box(420, 152, 286, 58, "max_num_queued_reqs\n≈ DP × max_num_seqs + 队列深度", "cw", size=12), step=3)
    rn = [
        "• API 进程判定，覆盖它路由的所有 DP rank",
        "• 超限返回 HTTP 503，客户端换实例重试",
        "• 默认都不设（None）= 不拒绝，队列无界",
        "• 预填中按完整 prompt_len 计，偏保守",
        "• 源码 scheduler.py、async_llm.py",
    ]
    for i, s in enumerate(rn):
        f.add(text(430, 234 + i * 24, s, "ts td"), step=4 + (i >= 3))
    f.save(OUT, anim=True)


def serving_routing_sim():
    name = "serving-routing-sim"
    f = Fig(name, 720, 372, "共享前缀越多，缓存感知路由越占优")
    x0, x1, ytop, ybase = 82, 694, 70, 270

    def px(h):
        return x0 + h * (x1 - x0)

    def py(v):
        return ybase - v * (ybase - ytop)

    f.add(text(20, 22, "仿真：4 副本、每副本 8 个前缀槽；前缀分布 Zipf 长尾（64 个）", "tb"))
    hs_list = [i / 10 for i in range(11)]
    pts = [_routing_sim(h) for h in hs_list]
    rr = [(px(h), py(a)) for h, (a, _b) in zip(hs_list, pts)]
    ca = [(px(h), py(b)) for h, (_a, b) in zip(hs_list, pts)]
    f.add(text(14, 48, "缓存命中率", "ts td"))
    f.add(axes(x0, ytop, x1 - x0, ybase - ytop,
               xticks=[(0, "0"), (0.25, "0.25"), (0.5, "0.5"), (0.75, "0.75"), (1, "1.0")],
               yticks=[(0, "0"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1, "100%")]), step=1)
    f.add(line(100, 44, 124, 44, "va") + text(130, 48, "缓存感知（命中优先）", "ts td"), step=1)
    f.add(line(300, 44, 324, 44, "vb") + text(330, 48, "轮询 rr", "ts td"), step=1)
    f.add(polyline(rr, "vb"), step=2)
    f.add(polyline(ca, "va"), step=3)
    mid = hs_list.index(0.5)
    f.add(dot(px(0.5), py(pts[mid][0])) + dot(px(0.5), py(pts[mid][1]))
          + text(px(0.5) + 8, py(pts[mid][1]) - 10, f"0.5 时：{pts[mid][1]:.3f} vs {pts[mid][0]:.3f}", "ts td"), step=4)
    f.add(text(388, 306, "前缀共享占比（hot_share）", "ts td", "m"), step=4)
    y = add_notes(f, 20, 332, [
        "设置：每副本 8 个槽（LRU）；请求以 hot_share 概率抽 Zipf 前缀池（64 个），否则是冷前缀（永不命中）→ 曲线到不了 100%。",
        f"hot_share=0.5：轮询 {pts[mid][0]:.3f} vs 缓存感知 {pts[mid][1]:.3f}；命中一次省掉的是整段前缀的 prefill。",
    ], step=5)
    f.h = int(y + 10)
    f.save(OUT, anim=True)


def serving_coldstart():
    name = "serving-coldstart"
    f = Fig(name, 720, 374, "冷启动的时间花在哪（量级示意）")
    f.add(text(20, 22, "冷启动 ≈ 镜像 + 权重字节 ÷ 读带宽 + 编译/调优/图捕获 + 首字", "tb"), step=0)
    segs = [("镜像与容器拉起", 20, "cb"), ("权重加载", 90, "cw"), ("torch.compile", 40, "cp"),
            ("JIT / 内核调优", 15, "ca"), ("CUDA graph 捕获", 10, "cb"), ("首个 token", 2, "c0")]
    scale = 3.0
    x = 90
    for lab, sec, cls in segs:
        w = sec * scale
        f.add(bar(x, 60, w, 34, "", cls), step=0)
        x += w
    f.add(text(90, 116, "冷启动（示意 180 s）", "ts td"), step=0)
    for i, (lab, sec, cls) in enumerate(segs):
        col, row = i % 2, i // 2
        lx, ly = 40 + col * 330, 140 + row * 28
        f.add(rect(lx, ly - 10, 13, 13, cls, 2) + text(lx + 20, ly, f"{lab}  {sec} s", "ts td"), step=1)
    f.add(bar(90, 222, 9, 26, "", "ca"), step=2)
    f.add(text(110, 240, "sleep(level=1) 保活：权重卸到 CPU，唤醒时拷回 GPU + 重建 KV 池，约 3 s（不重走磁盘与编译）", "ts td"), step=2)
    y = add_notes(f, 20, 274, [
        "权重加载下限 = 权重字节 ÷ 读带宽：DeepSeek-V3 FP8 671 GB ÷ 5 GB/s ≈ 134 s（示例读带宽）；本地 NVMe 与网络存储差一个量级。",
        "MoE + EP 时用 --enable-ep-weight-filter：每个 rank 只读自己那片的专家权重（config/parallel.py），存储 I/O 按 EP 摊薄。",
        "vllm bench startup --serve-cmd 会逐阶段拆分：device init、weight loading、torch.compile、JIT warmup、FlashInfer 调优、图捕获。",
        "冷启动迭代用空的 VLLM_CACHE_ROOT 与 Inductor/Triton 缓存；热启动复用调用方缓存 —— 两种数字差好几倍，不能混着报。",
    ], max_px=650, step=3)
    f.h = int(y + 10)
    f.save(OUT, anim=True)


# ============================================================  benchmarking


def benchmarking_tools():
    name = "benchmarking-tools"
    f = Fig(name, 720, 470, "几个基准工具，各自测的是不同的问题")
    f.add(text(20, 22, "先问「我要回答什么问题」，再选工具", "tb"), step=0)
    cols = [(16, "工具"), (170, "测什么"), (352, "发压口径"), (520, "适合回答的问题 / 注意点")]
    for x, lab in cols:
        f.add(text(x + 4, 52, lab, "ts tb"), step=0)
    rows = [
        ("vllm bench\nserve", "cb", "在线：TTFT、TPOT、ITL、E2EL、吞吐、goodput",
         "开环泊松/爬坡，或 --max-concurrency 限并发；--seed 默认 0",
         "这批负载与 SLO 下达标吞吐是多少；--save-result / --save-detailed 存明细"),
        ("vllm bench\nlatency", "cb", "单批端到端延迟（不起服务，直接 LLM 类）",
         "固定 --batch-size（默认 8）",
         "一步有多快，不含排队与网络"),
        ("vllm bench\nthroughput", "cb", "离线吞吐（LLM.generate 循环）",
         "请求一次给完",
         "一张卡离线能跑多少 token/s"),
        ("vllm bench\nstartup", "cb", "启动到 /health 与首个 token 的时间",
         "--serve-cmd 起一个新 server",
         "冷启动多久、花在哪一阶段"),
        ("LLMPerf", "cw", "API 的 ITL 与生成吞吐（跨供应商）",
         "固定并发 --num-concurrent-requests + 长度均值/方差",
         "横向对比 API；统一用 LlamaTokenizer 计数"),
        ("genai-perf", "cp", "TTFT、time to second token、ITL、吞吐",
         "--concurrency 或 --request-rate；--measurement-interval",
         "在线压测 + CSV/JSON；官方已标注正被 AIPerf 取代"),
    ]
    y = 62
    for i, (nm, cls, what, load, use) in enumerate(rows):
        parts = [wrap(what, 168), wrap(load, 156), wrap(use, 190)]
        nl = max(len(p) for p in parts)
        rh = max(48, nl * 15 + 14)
        f.add(rect(16, y, 132, rh, cls, 4), step=1 + i)
        nlines = nm.split("\n")
        for k, ln in enumerate(nlines):
            f.add(text(82, y + (rh / 2 - 2 if len(nlines) == 1 else rh / 2 - 10 + k * 16), ln, "ts tb", "m"), step=1 + i)
        f.add(wrapped(170, y + 18, what, 168, "ts td", "", 15), step=1 + i)
        f.add(wrapped(352, y + 18, load, 156, "ts td", "", 15), step=1 + i)
        f.add(wrapped(520, y + 18, use, 190, "ts td", "", 15), step=1 + i)
        y += rh + 6
    y += 8
    y = add_notes(f, 20, y, [
        "多配置扫描用 vllm bench sweep serve（每个配置重启 server，不带着上一轮的前缀缓存）；vLLM 文档另推荐 GuideLLM。",
        "顶层 benchmarks/benchmark_serving.py 已废弃：同一功能改走 vllm bench serve（vllm/benchmarks/serve.py）。",
    ], step=8)
    f.h = int(y + 10)
    f.save(OUT, anim=True)


def benchmarking_length_dist():
    name = "benchmarking-length-dist"
    f = Fig(name, 720, 364, "同样的平均输出长度，长度分布决定尾延迟与 KV 占用")
    f.add(text(20, 22, "输出长度的 CDF：固定长度是一条阶跃，长尾分布把尾巴拉得很长", "tb"))
    x0, x1, ytop, ybase = 70, 380, 76, 260
    cv, mean = 0.8, 128
    sigma2 = math.log(1 + cv ** 2)
    sigma = math.sqrt(sigma2)
    mu = math.log(mean) - sigma2 / 2
    nd = statistics.NormalDist()

    def px(L):
        return x0 + L / 640.0 * (x1 - x0)

    def py(c):
        return ybase - c * (ybase - ytop)

    f.add(axes(x0, ytop, x1 - x0, ybase - ytop,
               xticks=[(0, "0"), (160 / 640, "160"), (320 / 640, "320"), (480 / 640, "480"), (1, "640")],
               yticks=[(0, "0"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%"), (1, "100%")]), step=0)
    f.add(line(84, 58, 104, 58, "vb") + text(110, 62, "固定 128", "ts td")
          + line(188, 58, 208, 58, "va") + text(214, 62, "对数正态 CV=0.8", "ts td"), step=0)
    f.add(polyline([(px(128), ybase), (px(128), ytop), (px(640), ytop)], "vb"), step=1)
    pts = [(px(1 + i * 8), py(nd.cdf((math.log(1 + i * 8) - mu) / sigma))) for i in range(0, 80)]
    f.add(polyline([(x0, py(0.0))] + pts, "va"), step=2)
    p99 = math.exp(mu + 2.326 * sigma)
    f.add(dot(px(p99), py(0.99)) + text(px(p99), 102, f"P99≈{p99:.0f}", "ts td", "m"), step=3)
    f.add(text(225, 292, "输出长度（token）", "ts td", "m"), step=3)
    y = 80
    for s in [
        "固定 128：第 99 百分位仍是 128。",
        "对数正态（均值 128、CV 0.8）：P99 ≈ 513，是均值的 4 倍；这一批的解码步数由最长的请求决定。",
        "KV 占用 ∝ L·(L+1)/2：同均值下被放大 1+CV² = 1.64×；长请求还把 KV 池占得更久。",
        "random 数据集默认 --random-range-ratio 0.0 → 每个请求长度相同；要分布就设 0.5，或换 ShareGPT / hf。",
        "ShareGPT 取每条对话的前两轮当 prompt/completion；--sharegpt-output-len 可覆盖输出长度。",
    ]:
        svg, y = note_block(402, y, s, 296)
        f.add(svg)
    f.save(OUT)


def benchmarking_triangle():
    name = "benchmarking-triangle"
    f = Fig(name, 720, 412, "三个口径必须对得上：到达率 × 延迟 = 在途请求数")
    f.add(text(20, 22, "客户端少了并发就压不出速率；服务端少了容量就只剩排队", "tb"), step=0)
    f.add(box(268, 44, 184, 50, "客户端并发上限\n--max-concurrency", "cw", size=12), step=0)
    f.add(box(30, 220, 240, 56, "服务端容量\nmax_num_seqs / KV 池", "cb", size=12), step=0)
    f.add(box(440, 220, 260, 56, "到达率 λ\n--request-rate", "cp", size=12), step=0)
    f.add(arrow(470, 96, 566, 214, name, "i"), step=1)
    f.add(text(530, 150, "N = λ × L", "ts tb"), step=1)
    f.add(arrow(306, 98, 214, 214, name, "i"), step=2)
    f.add(text(214, 152, "客户端背压", "ts td") + text(214, 170, "服务端排队被遮住", "ts td"), step=2)
    f.add(arrow(272, 248, 438, 248, name, "i"), step=3)
    f.add(text(355, 240, "N 上限", "ts td", "m"), step=3)
    y = add_notes(f, 20, 294, [
        "例：λ=20 req/s、平均端到端 L=2 s → Little 定律给 N=40 个在途。客户端若只放 16 个（--max-concurrency 16），实际最多约 8 req/s —— serve.py 的帮助原文就说「实际速率可能低于 --request-rate」。",
        "默认 --request-rate inf（0 时刻全部发出）且 --max-concurrency None：测的是突发，不是稳态；两者同时设，才是在「网关限流」口径下压测。",
        "服务端 max_num_seqs 是每个 DP rank 的上限；KV 更紧时，实际并发上限 = kv_cache_size ÷ max_model_len（vllm 启动日志会打印这两个数）。",
    ], max_px=680, lh=18)
    f.h = int(y + 10)
    f.save(OUT)


def benchmarking_warmup():
    name = "benchmarking-warmup"
    f = Fig(name, 720, 336, "四层「热」：预热到哪一层，结论就变到哪一层")
    f.add(text(20, 22, "同一个模型、同一组参数，四次运行可以给出四个吞吐", "tb"), step=0)
    boxes = [
        ("① 冷进程\n无图 / 无编译", "c0", "首次请求要付：torch.compile、JIT、CUDA graph 捕获、内核 autotune"),
        ("② 引擎就绪\n图与内核已就绪", "cb", "先发 --num-warmups 个请求，让图与分配器进入稳态（默认 0）"),
        ("③ 复用前缀缓存\n（会抬高吞吐）", "cw", "预热请求带唯一 cache_salt：故意不预热前缀缓存（serve.py 注释）"),
        ("④ 干净基线\n重启 / 换 seed", "ca", "换 --seed、重启 server，或 vllm bench sweep serve 自动清缓存"),
    ]
    for i, (lab, cls, note) in enumerate(boxes):
        x = 14 + i * 170
        f.add(box(x, 44, 160, 64, lab, cls, size=12), step=i)
        f.add(wrapped(x, 132, note, 160, "ts td", "", 15), step=i)
    y = add_notes(f, 20, 226, [
        "官方警告（docs/benchmarking/cli.md）：对同一 server 重复跑 vllm bench serve 会复用上一轮的前缀缓存，吞吐被抬高；--seed 默认 0 也挡不住。",
        "冷启动计时用 vllm bench startup：默认只量 engine construction；加 --serve-cmd 才量到首个流式 token、逐阶段拆分。",
        "同理：首轮请求还会触发 KV 池分配与调度器冷启动；把「第一轮」与「稳态轮」分开报，是压测报告最低限度的诚实。",
        "对照实验的纪律：同一份 seed、同一份数据集、同一份服务端参数；缓存相关实验开 --num-warmups 并重启服务端。",
    ], max_px=650, step=5)
    f.h = int(y + 10)
    f.save(OUT, anim=True)


def main():
    funcs = [
        moe_inference_intensity, moe_inference_layer, moe_inference_imbalance, moe_inference_eplb,
        parallel_comm_ring, parallel_comm_cost, parallel_comm_overlap, parallel_comm_topology,
        serving_routing, serving_admission, serving_routing_sim, serving_coldstart,
        benchmarking_tools, benchmarking_length_dist, benchmarking_triangle, benchmarking_warmup,
    ]
    for fn in funcs:
        fn()
    print(f"wrote {len(funcs)} figures to {OUT}")


if __name__ == "__main__":
    main()
