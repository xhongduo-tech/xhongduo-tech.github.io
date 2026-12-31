#!/usr/bin/env python3
"""生成「算力服务器」与「推理部署算法」之外，推理专题第一组（先把账算清楚）的插图。

用法：python tools/make_figs_llm_inference.py  →  content/projects/topics/llm-inference/figs/*.svg
插图名统一加页面 id 前缀，避免和其他脚本冲突。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (A, Fig, arrow, axes, badge, bar, box, bracket, curve, dot, frame,  # noqa: E402
                           grid, legend, line, lines, polyline, rect, text, tw, wrap)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "llm-inference" / "figs"


def map_hero():
    f = Fig("map-hero", 720, 420, "一条请求的旅程与本专题的三层结构")
    f.add(text(20, 24, "一条请求的旅程", "tb"), step=0)
    steps = [("文本", "提示词"), ("分词", "token id"), ("预填充", "一次前向"), ("解码循环", "每步一个"), ("响应", "流式输出")]
    for i, (t, s) in enumerate(steps):
        x = 20 + i * 140
        f.add(box(x, 40, 112, 48, t, "cb" if i < 2 else "ca" if i < 4 else "c0", sub=s), step=i)
        if i:
            f.add(arrow(x - 24, 64, x - 6, 64, "map-hero", "i"), step=i)
    f.add(text(20, 122, "同一个旅程，三个层次的问题", "tb"), step=5)
    frames = [
        ("引擎怎么实现", ["vLLM · vLLM-Ascend", "llama.cpp · DeepInfer", "调度、显存、内核、并行"]),
        ("关键技术", ["PagedAttention · 连续批处理", "量化 · 投机解码 · MTP / DSpark", "PD 分离 · KV cache"]),
        ("跑在什么机器上", ["GPU / NPU · 显存 · 互联", "供电散热 · 存储 · 集群", "→ 前置专题：算力服务器"]),
    ]
    for i, (title, rows) in enumerate(frames):
        x = 20 + i * 235
        f.add(frame(x, 136, 215, 110, title), step=6 + i)
        f.add(lines(x + 12, 172, rows, "ts td", ""), step=6 + i)
    f.add(text(20, 276, "两本账贯穿全专题", "tb"), step=9)
    f.add(box(20, 288, 330, 60, "显存 = 权重 + KV cache + 激活 + 预留", "cw"), step=9)
    f.add(box(370, 288, 330, 60, "时间 = 排队 + 预填充 + 解码步数 × 每步", "cp"), step=10)
    f.add(text(20, 380, "读法：先把两本账算清楚（第 1 组），再钻进引擎（第 2–5 组），最后看关键技术（第 6–8 组）。", "ts td"), step=11)
    f.save(OUT, anim=True)


def lifecycle_phases():
    f = Fig("lifecycle-phases", 720, 360, "一次请求的四个阶段")
    phases = [
        ("① 排队", "等调度器", ["等待准入与组批", "计入首包等待"]),
        ("② 预填充", "处理提示词", ["写入提示词 KV", "采出首个 token"]),
        ("③ 解码", "逐步推进", ["追加一个位置", "采下一个 token"]),
        ("④ 收尾", "释放请求", ["归还 KV 引用", "返回用量统计"]),
    ]
    for i, (t, s, rows) in enumerate(phases):
        x = 20 + i * 176
        f.add(box(x, 40, 160, 56, t, "ca" if i == 1 else "cb" if i == 2 else "c0", sub=s), step=i)
        f.add(lines(x + 8, 126, rows, "ts td", ""), step=i)
        if i:
            f.add(arrow(x - 16, 68, x - 4, 68, "lifecycle-phases", "i"), step=i)
    f.add(curve("M 548 110 C 600 176, 420 176, 372 110", "ln", "lifecycle-phases", "i"), step=4)
    f.add(text(460, 178, "输出 N 个 token，额外解码 N−1 步", "ts td", "m"), step=4)
    f.add(rect(20, 190, 680, 66, "c0", 6) + text(36, 216, "普通自回归，从引擎入队到末次采样", "tb")
          + text(36, 240, "= 排队 + 预填充与首次采样 + 随后 N−1 个间隔之和", "ts td"), step=5)
    f.add(text(20, 290, "假设未使用投机解码。去分词、停止串缓冲与网络还会影响用户看到文字的时间。", "ts td"), step=6)
    f.save(OUT, anim=True)


def lifecycle_prefill_decode():
    f = Fig("lifecycle-prefill-decode", 720, 330, "预填充与解码：一次算完，还是一次一个")
    f.add(box(20, 40, 150, 96, "预填充\n一次前向", "ca", sub="Q 的行数 = 提示词长度 N"), step=0)
    f.add(text(190, 58, "查询 Q", "ts tb") + grid(190, 66, 6, 1, 30, 12, lambda r, c: "cb", gap=2), step=1)
    f.add(arrow(240, 96, 300, 96, "lifecycle-prefill-decode", "i"), step=2)
    f.add(text(310, 58, "KV cache：一次写 N 行", "ts tb")
          + grid(310, 66, 6, 4, 30, 12, lambda r, c: "ca", gap=2), step=2)
    f.add(text(470, 96, "长提示词时\n矩阵乘规模大，\n权重可复用", "ts td"), step=3)
    f.add(box(20, 190, 150, 96, "解码\n每步一次前向", "cb", sub="Q 的行数 = 1"), step=4)
    f.add(text(190, 208, "查询 Q", "ts tb") + grid(190, 216, 1, 1, 30, 12, lambda r, c: "cb", gap=2), step=5)
    f.add(arrow(240, 222, 300, 222, "lifecycle-prefill-decode", "i"), step=6)
    f.add(text(310, 208, "KV cache：每步多一行", "ts tb")
          + grid(310, 216, 7, 4, 30, 12, lambda r, c: "cw" if r == 6 else "ca", gap=2), step=6)
    f.add(text(470, 226, "小批量时\n权重与 KV 读取\n可能限制速度", "ts td"), step=7)
    f.add(text(20, 312, "提示词越长，预填充越久；输出越长，解码越久。优化要分开做。", "ts td"), step=8)
    f.save(OUT, anim=True)


def metrics_timeline():
    f = Fig("metrics-timeline", 720, 280, "TTFT、ITL、TPOT 与端到端延迟在同一条时间线上")
    f.add(line(40, 130, 690, 130, "axis"), step=0)
    f.add(dot(40, 130, "dotc") + text(40, 158, "请求到达", "ts td", "m"), step=1)
    xs = [230 + i * 78 for i in range(6)]
    for i, x in enumerate(xs):
        f.add(box(x - 22, 112, 44, 36, f"t{i + 1}", "ca" if i == 0 else "cb"), step=2 + i)
    f.add(dot(690, 130, "dotc") + text(690, 158, "结束", "ts td", "m"), step=8)
    f.add(bracket(40, 230, 108, "TTFT 首字延迟", up=True), step=9)
    f.add(bracket(230, 308, 108, "ITL 间隔", up=False), step=10)
    f.add(bracket(230, 620, 176, "从首个到末个 token，五个间隔", up=False), step=11)
    f.add(bracket(40, 690, 84, "端到端延迟", up=True), step=12)
    f.add(text(20, 250, "示例按 token 逐个到达。若用结束事件计算 TPOT，末个 token 之后的等待也会计入。", "ts td"), step=13)
    f.save(OUT, anim=True)


def memory_ledger_bar():
    f = Fig("memory-ledger-bar", 720, 320, "同一模型在并发 1 与并发 32 时的显存账本")
    f.add(text(40, 34, "80 GiB 显存，8B 模型（fp16 权重约 15 GiB），每请求 4096 token", "tb"), step=0)
    scale = 640 / 80
    rows = [
        (60, "并发 1", [("权重 15", 15, "cb"), ("KV 0.5", 0.5, "ca"), ("激活 6", 6, "cw"), ("预留 8", 8, "c0")]),
        (170, "并发 32", [("权重 15", 15, "cb"), ("KV 16", 16, "ca"), ("激活 6", 6, "cw"), ("预留 8", 8, "c0")]),
    ]
    for k, (y, name, segs) in enumerate(rows):
        f.add(text(40, y - 8, name, "ts tb"), step=1 + k)
        x = 40
        for i, (lab, gb, cls) in enumerate(segs):
            w = gb * scale
            f.add(rect(x, y, w, 40, cls, 3) + (text(x + w / 2, y + 25, lab, "ts", "m") if w > 46 else ""), step=1 + k + i)
            x += w
        f.add(text(40 + 640, y + 25, f"用掉 {sum(s[1] for s in segs):.1f} GiB", "ts td", "e"), step=3 + k)
    f.add(legend(40, 250, [("cb", "权重"), ("ca", "KV cache"), ("cw", "激活与临时"), ("c0", "预留与碎片")], gap=140), step=6)
    f.add(text(40, 286, "权重不随并发变化，KV cache 随并发线性增长——并发上限往往由 KV 决定。", "ts td"), step=7)
    f.save(OUT, anim=True)


def memory_kv_shape():
    f = Fig("memory-kv-shape", 720, 348, "一层 KV cache 的形状，以及 MHA、GQA、MLA 的差别")
    f.add(text(20, 30, "一层的 KV cache：2（K 和 V）× KV 头数 × 序列长度 × 头维", "tb"), step=0)
    f.add(text(20, 58, "K", "ts tb") + grid(40, 66, 4, 4, 40, 16, lambda r, c: "ca", gap=2, label_fn=lambda r, c: None), step=1)
    f.add(text(20, 148, "V", "ts tb") + grid(40, 156, 4, 4, 40, 16, lambda r, c: "cb", gap=2), step=2)
    f.add(text(220, 96, "每一行 = 一个 token 的 K（4 个头）", "ts td"), step=2)
    f.add(text(220, 116, "每加一个 token，就多一行", "ts td"), step=2)
    f.add(text(20, 252, "同样是 32 层、头维 128、fp16，每 token 每层要存多少？", "tb"), step=3)
    rows = [("MHA 32 头", 16.0, "cb"), ("GQA 8 头", 4.0, "ca"), ("MLA 512+64 维", 1.13, "cp")]
    for i, (name, kb, cls) in enumerate(rows):
        y = 266 + i * 24
        f.add(text(150, y + 13, name, "ts", "e") + rect(160, y, kb * 18, 16, cls, 3)
              + text(160 + kb * 18 + 8, y + 13, f"{kb} KiB / 层 / token", "ts td"), step=4 + i)
    f.save(OUT, anim=True)


def roofline_curve():
    f = Fig("roofline-curve", 720, 330, "Roofline：预填充落在平段，解码落在斜段")
    x0, y0, w, h = 60, 60, 620, 200
    f.add(axes(x0, y0, w, h, xticks=[(0.05, "0.1"), (0.35, "1"), (0.65, "10"), (0.95, "100")],
               yticks=[(0.15, "低"), (0.55, "中"), (0.92, "峰值")]), step=0)
    f.add(text(x0 + w / 2, y0 + h + 40, "算术强度：每读一个字节做多少次运算（对数）", "ts td", "m"), step=0)
    f.add(text(20, 30, "性能（对数）", "ts td"), step=0)
    ridge = 0.52
    f.add(polyline([(x0, y0 + h - 10), (x0 + ridge * w, y0 + 12), (x0 + w, y0 + 12)], "va"), step=1)
    f.add(line(x0 + ridge * w, y0 + 12, x0 + ridge * w, y0 + h, "lnd")
          + text(x0 + ridge * w + 6, y0 + h - 12, "拐点 = 算力 ÷ 带宽", "ts td"), step=2)
    px, py = x0 + 0.16 * w, y0 + h - 10 - 0.16 * w * (h - 22) / (ridge * w)
    f.add(dot(px, py) + text(px + 10, py + 16, "解码：批大小 1", "ts ta"), step=3)
    f.add(arrow(px + 60, py - 6, px + 130, py - 6, "roofline-curve", "a", "va"), step=4)
    f.add(text(px + 64, py - 14, "增大批大小", "ts td"), step=4)
    qx, qy = x0 + 0.82 * w, y0 + 12
    f.add(dot(qx, qy) + text(qx - 8, qy + 22, "预填充：算力受限", "ts ta", "e"), step=5)
    f.add(text(20, 312, "斜段：读得多算得少，等带宽；平段：算得多读得少，等算力。解码的救兵是批大小。", "ts td"), step=6)
    f.save(OUT, anim=True)


def history_timeline():
    f = Fig("history-timeline", 720, 340, "推理引擎的六个里程碑")
    f.add(line(40, 170, 690, 170, "axis"), step=0)
    items = [
        ("逐 token 循环", "一次请求一个循环", "GPU 大半时间在等"),
        ("静态批处理", "把请求拼成批", "长短不齐，短的等长的"),
        ("连续批处理", "每一步重新组批", "Orca：迭代级调度"),
        ("PagedAttention", "KV 分页管理", "vLLM：显存不再碎片化"),
        ("分块预填充 + 前缀缓存", "长提示词切开、共享前缀", "TTFT 与吞吐开始兼得"),
        ("PD 分离 + 投机解码", "两阶段分开、一次多出几个 token", "规模化之后的两条主线"),
    ]
    for i, (name, what, why) in enumerate(items):
        x = 60 + i * 118
        up = i % 2 == 0
        f.add(dot(x, 170, "dotc"), step=1 + i)
        rows = [name] + wrap(what, 108) + wrap(why, 108)
        top = 150 - (len(rows) - 1) * 15 if up else 206
        f.add(lines(x, top, rows[:1], "ts tb", "m", 15) + lines(x, top + 15, rows[1:], "ts td", "m", 15), step=1 + i)
        f.add(line(x, 170, x, 158 if up else 190, "lnd"), step=1 + i)
    f.add(text(20, 320, "每一步都在补前一版的短板：先解决等待，再解决显存，再解决两阶段的冲突。", "ts td"), step=8)
    f.save(OUT, anim=True)


def topic_landscape():
    f = Fig("topic-landscape", 720, 340, "服务器、推理引擎与部署验收")
    f.add(text(20, 26, "从服务器到推理服务", "tb"), step=0)
    cards = [
        ("算力服务器", "前置", ["GPU / NPU · 显存 · 互联", "供电散热 · 存储 · 集群", "容量规划"], "cb"),
        ("推理算法与引擎", "第 1–15 组", ["vLLM · vLLM-Ascend", "llama.cpp · DeepInfer", "MTP / DSpark / PD 分离"], "ca"),
        ("部署与验收", "第 16–29 组", ["NVIDIA · 昇腾 · 端侧", "云与 K8s", "验收与运维"], "cp"),
    ]
    for i, (name, tag, rows, cls) in enumerate(cards):
        x = 20 + i * 235
        f.add(box(x, 40, 210, 46, name, cls, sub=tag), step=1 + i)
        f.add(lines(x + 10, 112, rows, "ts td", ""), step=1 + i)
        if i:
            f.add(arrow(x - 22, 63, x - 4, 63, "topic-landscape", "i"), step=1 + i)
    f.add(text(20, 190, "核算四项指标", "tb"), step=4)
    ledgers = [("显存", "权重 + KV cache + 激活 + 预留", "cb"), ("时间", "排队 + 预填充 + 解码步数 × 每步", "cw"),
               ("互联", "机内 NVLink / HCCS · 机间 IB / RoCE", "cp"), ("成本", "每次达标请求成本 = 总卡时 × 每卡时单价 ÷ 达标请求数", "ca")]
    for i, (name, body, cls) in enumerate(ledgers):
        y = 206 + i * 30
        f.add(box(20, y, 62, 24, name, cls), step=5 + i)
        f.add(text(94, y + 17, body, "ts td"), step=5 + i)
    f.add(text(20, 332, "同一个模型、同一个硬件、同一个负载，换一个数字结论就可能反转——每页都给出可复算的算式。", "ts td"), step=9)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (map_hero, lifecycle_phases, lifecycle_prefill_decode, metrics_timeline,
               memory_ledger_bar, memory_kv_shape, roofline_curve, history_timeline,
               topic_landscape):
        fn()
        print("✓", fn.__name__)
