#!/usr/bin/env python3
"""生成「算力服务器」专题第三组（主流机型与形态）与第四组（存储与数据通路）的插图。

用法：python tools/make_figs_ai_servers_platforms.py
   → content/projects/topics/ai-servers/figs/<页面 id>-*.svg
插图名统一加页面 id 前缀；只生成这 7 个页面的图，不改公共库。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (Fig, arrow, badge, box, bracket, dot, frame,  # noqa: E402
                           grid, legend, line, lines, rect, text, tw)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "ai-servers" / "figs"


def row_bar(f, y, label, val, maxv, valtxt, cls, x0=200, w=360, h=22, lab_cls="ts"):
    """一条水平条形：左侧标签（右对齐），右侧数值。"""
    f.add(text(x0 - 10, y + 16, label, lab_cls, "e"))
    bw = max(2.0, w * val / maxv)
    f.add(rect(x0, y, bw, h, cls, 3) + text(x0 + bw + 6, y + 16, valtxt, "ts td"))


def table_rows(f, x, y, w, header, rows, colx, rh=30, fs=13):
    """简单表格：表头粗体，行交替底色。colx 是每列相对 x 的偏移。"""
    for cx, htxt in zip(colx, header):
        f.add(text(x + cx, y, htxt, "ts tb"))
    for i, r in enumerate(rows):
        ry = y + 12 + i * rh
        if i % 2 == 0:
            f.add(rect(x, ry, w, rh - 3, "c0", 4))
        for cx, cell in zip(colx, r):
            f.add(text(x + cx, ry + 18, cell, f"ts" if cx == 0 else "ts"))


# ───────────────────────── 1. nvidia-servers ─────────────────────────

def nvidia_servers_form_factors():
    n = "nvidia-servers-form-factors"
    f = Fig(n, 720, 340, "NVIDIA 三种交付形态：HGX 基板、DGX 整机与 NVL72 整机柜")
    cols = [
        (20, "HGX 基板", "8 × SXM GPU", "cb",
         ["NVLink 全互联 8 卡", "CPU/内存/网卡/机箱", "由 OEM 选型与组装", "卖给服务器厂商"]),
        (250, "DGX 整机", "8 × GPU 一体机", "ca",
         ["NVIDIA 整机 + 软件栈", "8 × 400/800G 网卡", "预装驱动与容器", "SuperPOD 的基本单元"]),
        (480, "整机柜 NVL72", "GB300 NVL72", "cp",
         ["72 × Blackwell Ultra", "36 × Grace，全液冷", "一柜一个 NVLink 域", "机柜级供电与散热"]),
    ]
    for i, (x, title, sub, cls, rows) in enumerate(cols):
        f.add(box(x, 34, 215, 60, title, cls, sub=sub))
        f.add(frame(x, 108, 215, 104, "怎么定、怎么连"), step=None)
        f.add(lines(x + 12, 142, rows, "ts td", "", 20))
    f.add(arrow(236, 64, 249, 64, n, "i") + arrow(466, 64, 479, 64, n, "i"))
    f.add(rect(20, 228, 680, 82, "c0", 6))
    f.add(text(36, 254, "选型的关键不是「谁家整机」，而是「互联域有多大」", "tb"))
    f.add(text(36, 278, "8 卡域：集合通信最多 8 卡；72 卡域：一柜内 72 卡可直接走 NVLink，", "ts td"))
    f.add(text(36, 298, "出了这个域才落到 400/800G 的 scale-out 网络。", "ts td"))
    f.save(OUT)


def nvidia_servers_hgx_dgx():
    n = "nvidia-servers-hgx-dgx"
    f = Fig(n, 720, 300, "HGX 与 DGX：同一种 8 卡基板，两种交付边界")
    rows = [
        ("GPU 与基板", "HGX：NVIDIA 提供 8 卡基板", "DGX：同一代基板，整机集成"),
        ("CPU / 内存", "OEM 自选（x86 或 Vera）", "NVIDIA 指定配置"),
        ("网卡 / 本地盘", "OEM 自选 400/800G、盘位", "NVIDIA 预配置并验证"),
        ("机箱 / 供电散热", "OEM 自选风冷或液冷", "NVIDIA 整机（如 DGX B200）"),
        ("软件栈", "用户自己装", "驱动、容器、Mission Control"),
        ("交付路径", "基板 → 服务器厂商 → 客户", "NVIDIA 整机 → 客户"),
    ]
    f.add(text(20, 30, "维度", "ts tb") + text(150, 30, "HGX（给 OEM 的基板）", "ts tb")
          + text(420, 30, "DGX（NVIDIA 整机）", "ts tb"))
    for i, (a, b, c) in enumerate(rows):
        y = 42 + i * 36
        if i % 2 == 0:
            f.add(rect(20, y, 680, 30, "c0", 4))
        f.add(text(30, y + 20, a, "ts td") + text(150, y + 20, b, "ts") + text(420, y + 20, c, "ts"))
    f.add(text(20, 282, "读法：HGX 卖「8 卡 NVLink 域 + 参考设计」，DGX 卖「验证过的整机 + 软件栈」。", "ts td"))
    f.save(OUT)


def nvidia_servers_bandwidth_ladder():
    n = "nvidia-servers-bandwidth-ladder"
    f = Fig(n, 720, 330, "每 GPU 看到的带宽阶梯：HBM、NVLink 与网卡差多远")
    rows = [
        ("HBM3e（B200 单卡）", 8000, "8 TB/s", "ca"),
        ("NVLink 5（单 GPU 双向）", 1800, "1.8 TB/s", "ca"),
        ("800G 网卡（单口）", 100, "100 GB/s", "cb"),
        ("PCIe Gen5 x16（单向）", 64, "64 GB/s", "cw"),
        ("400G 网卡（单口）", 50, "50 GB/s", "cb"),
    ]
    x0, w = 200, 380

    def sx(v):
        return x0 + w * (math.log10(v) - 1) / 3

    f.add(text(20, 30, "横轴为对数刻度，从 10 GB/s 到 10 TB/s", "ts td"))
    for i, (lab, v, txt, cls) in enumerate(rows):
        y = 50 + i * 46
        f.add(text(x0 - 10, y + 16, lab, "ts", "e"))
        f.add(rect(x0, y, sx(v) - x0, 22, cls, 3) + text(sx(v) + 6, y + 16, txt, "ts td"))
    f.add(text(20, 300, "NVLink 5 是 400G 网卡的 36 倍、是 HBM 的 1/4.4：跨机通信贵，贵在这道台阶上。", "ts td"))
    f.save(OUT)


def nvidia_servers_generations():
    n = "nvidia-servers-generations"
    f = Fig(n, 720, 320, "容量与带宽同比例放大：8 卡域到 72 卡域")
    rows = [
        ("DGX B200（8 卡域）", 1.44, 14.4, "1.44 TB HBM / 14.4 TB/s NVLink"),
        ("HGX Rubin NVL8（8 卡域）", 2.0, 24.0, "≈2 TB（1.4×） / ≈24 TB/s（1.7×）"),
        ("GB300 NVL72（72 卡域）", 20.0, 130.0, "20 TB HBM / 130 TB/s NVLink"),
    ]
    f.add(text(200, 30, "HBM 总容量（TB）", "ts tb"))
    for i, (lab, hbm, nl, note) in enumerate(rows):
        y = 46 + i * 34
        row_bar(f, y, lab, hbm, 20.0, f"{hbm:g} TB", "cb", x0=200, w=340)
    f.add(text(200, 160, "NVLink 聚合带宽（TB/s）", "ts tb"))
    for i, (lab, hbm, nl, note) in enumerate(rows):
        y = 176 + i * 34
        row_bar(f, y, lab, nl, 130.0, f"{nl:g} TB/s", "ca", x0=200, w=340)
    f.add(text(20, 286, "NVL72 把域从 8 卡扩大到 72 卡：HBM 20 TB、NVLink 130 TB/s，代价是整柜液冷。", "ts td"))
    f.add(text(20, 304, "HGX Rubin NVL8 的 2 TB / 24 TB/s 来自 NVIDIA 对 B200 的「1.4× / 1.7×」倍数说明，属推算值。", "ts td"))
    f.save(OUT)


def nvidia_servers_scenario():
    n = "nvidia-servers-scenario"
    f = Fig(n, 720, 300, "按场景选形态：先在 8 卡域里放得下吗")
    f.add(box(20, 26, 680, 44, "模型 + KV 能不能放进一个 8 卡域（约 1–2 TB HBM）？", "cb"))
    f.add(arrow(170, 72, 150, 100, n, "a") + arrow(550, 72, 570, 100, n, "i"))
    f.add(box(20, 102, 300, 74, "能：8 卡 HGX 或 DGX", "ca",
              sub="推理/微调，风冷 10 kW 级，标准机房"))
    f.add(box(400, 102, 300, 74, "不能：整机柜或 SuperPOD", "cp",
              sub="GB300 NVL72（20 TB/柜）或多机 400/800G IB"))
    f.add(text(20, 214, "桌面与端侧另走一条线", "tb"))
    f.add(box(20, 226, 330, 50, "DGX Station：748 GB 一致性内存", "cw", sub="GB300 桌面超级芯片，模型上限 1T 参数"))
    f.add(box(370, 226, 330, 50, "DGX Spark：128 GB 统一内存", "cw", sub="GB10，1 PFLOPS FP4，4 台可组小集群"))
    f.save(OUT)


# ───────────────────────── 2. ascend-servers ─────────────────────────

def ascend_servers_lineup():
    n = "ascend-servers-lineup"
    f = Fig(n, 720, 360, "昇腾产品线：两颗芯片撑起整机、加速卡与超节点")
    f.add(box(20, 20, 680, 40, "昇腾 NPU：910 系列（在售主力）与 950 系列（2026 年起）", "cb"))
    trees = [
        (20, "Atlas 150 加速卡", "cp", ["昇腾 950PR", "84 GB HBM / 1.4 TB/s", "PCIe 5.0 x16，≤600 W", "卡间灵衢 424 GB/s"]),
        (250, "Atlas 300I A2 加速卡", "cp", ["昇腾 910", "32/64 GB HBM", "280 TFLOPS FP16", "PCIe 5.0 x16，单/双宽"]),
        (480, "整机：风冷主力", "cb", ["800I A2：4U 8×910", "800T A2：4U 8×910", "800I A3：10U 8×910", "650E：8×950DT，风冷"]),
    ]
    for x, title, cls, rows in trees:
        f.add(box(x, 82, 215, 46, title, cls))
        f.add(frame(x, 140, 215, 110, "规格要点"))
        f.add(lines(x + 12, 174, rows, "ts td", "", 20))
    f.add(arrow(127, 60, 127, 80, n, "i") + arrow(357, 60, 357, 80, n, "i") + arrow(587, 60, 587, 80, n, "i"))
    f.add(box(20, 268, 675, 70, "超节点：把 8 卡域拉大成 384 / 1024 卡", "ca",
              sub="900 A3（384×910，48 TB 片上内存） · 950 SuperPoD（1024×950DT，96 TB） · 850E（风冷，768 卡）"))
    f.add(text(20, 356, "分工：卡片给单机少卡推理；整机是 8 卡域；超节点用灵衢总线把多柜连成一个域。", "ts td"))
    f.save(OUT)


def ascend_servers_forms():
    n = "ascend-servers-forms"
    f = Fig(n, 720, 330, "四种整机形态的规格对照（官方产品页）")
    rows = [
        ("800I A2（推理）", "4U / 8×910", "2.24 PFLOPS", "8×64 GB · 1.6 TB/s", "8×200G · 风冷"),
        ("800T A2（训练）", "4U / 8×910", "3.0 PFLOPS", "8×64 GB · 1.6 TB/s", "8×200G · 5.8 kW"),
        ("800I A3（推理）", "10U / 8×910", "4.48 PFLOPS", "8×128 GB · 3.2 TB/s", "8×400G · 14.6 kW"),
        ("650E（950DT）", "风冷 / 8×950DT", "3.40 PFLOPS", "8×96 GB · 4.0 TB/s", "每卡 400G · 30 风扇"),
    ]
    table_rows(f, 20, 30, 680, ["型号", "形态 / NPU", "FP16 算力", "片上内存", "网络 / 散热"],
               rows, [0, 110, 250, 360, 520], rh=40, fs=13)
    f.add(rect(20, 212, 680, 96, "c0", 6))
    f.add(text(36, 238, "同一颗 910，为什么 800I A3 的 FP16 是 800I A2 的两倍？", "tb"))
    f.add(text(36, 262, "答案在频率与封装功耗：800I A3 是 10U、14.6 kW，8×128 GB HBM 的版本单卡 3.2 TB/s；", "ts td"))
    f.add(text(36, 282, "800I A2 是 4U、风冷 2+2 冗余 2.6 kW 电源。选型先问功耗与机柜能不能吃下。", "ts td"))
    f.save(OUT)


def ascend_servers_superpod():
    n = "ascend-servers-superpod"
    f = Fig(n, 720, 340, "超节点把 scale-up 域从 8 卡扩到 384 / 1024 卡")
    rows = [
        ("单机 8 卡（800I A3）", 8, "8 卡 · 784 GB/s D2D"),
        ("Atlas 900 A3 SuperPoD", 384, "384 卡 · 48 TB 片上内存 · 307 PFLOPS FP16"),
        ("Atlas 950 SuperPoD", 1024, "1024 卡 · 96 TB 片上内存 · 1 EFLOPS FP8"),
    ]
    f.add(text(190, 32, "一个 scale-up 域内的 NPU 数（对数刻度）", "ts tb"))
    x0, w = 190, 380

    def sx(v):
        return x0 + w * math.log10(v) / math.log10(1024)

    for i, (lab, v, note) in enumerate(rows):
        y = 50 + i * 64
        f.add(text(x0 - 10, y + 16, lab, "ts", "e"))
        f.add(rect(x0, y, sx(v) - x0, 22, "ca" if i else "cb", 3))
        f.add(text(min(sx(v) + 6, 700), y + 16, f"{v} 卡", "ts tb"))
        f.add(text(x0, y + 40, note, "ts td"))
    f.add(rect(20, 252, 680, 76, "c0", 6))
    f.add(text(36, 278, "代价写在同一张规格表里", "tb"))
    f.add(text(36, 302, "900 A3：12 计算柜 + 4 总线柜，液冷；950 SuperPoD：16 计算柜 + 4 灵衢柜，整柜 100 kW 供电。", "ts td"))
    f.save(OUT)


def ascend_servers_vs_nvidia():
    n = "ascend-servers-vs-nvidia"
    f = Fig(n, 720, 320, "两条路线：单卡弱一点，用 scale-up 域规模补回来")
    f.add(text(20, 28, "维度", "ts tb") + text(170, 28, "NVIDIA（Blackwell 代）", "ts tb") + text(450, 28, "昇腾（910 / 950）", "ts tb"))
    rows = [
        ("单卡片上内存", "B200 180 GB · 8 TB/s", "910：64/128 GB · 1.6/3.2 TB/s"),
        ("单卡算力（FP16）", "约 2.25 PFLOPS（B200）", "910 单卡约 280 TFLOPS"),
        ("scale-up 域", "NVL72：72 卡 · 20 TB HBM", "900 A3：384 卡；950：1024 卡"),
        ("域内带宽", "NVLink 5：1.8 TB/s 每卡", "D2D 784 GB/s → 灵衢 1.68 TB/s 每卡"),
        ("scale-out 网络", "每 GPU 800G ConnectX-8", "每 NPU 400G（RoCE / UBoE）"),
    ]
    for i, (a, b, c) in enumerate(rows):
        y = 40 + i * 40
        if i % 2 == 0:
            f.add(rect(20, y, 680, 34, "c0", 4))
        f.add(text(30, y + 22, a, "ts td") + text(170, y + 22, b, "ts") + text(450, y + 22, c, "ts"))
    f.add(text(20, 262, "读法：单芯片指标差 2–3 倍，但昇腾把 384/1024 卡放进一个总线域，", "ts td"))
    f.add(text(20, 282, "适合「单卡慢一点、但要多卡像一台机器」的大模型推理与训练。", "ts td"))
    f.add(text(20, 306, "注：B200 单卡 FP16 算力与 910 单卡算力为官方整机值除以卡数或量级估计，采购前请核对规格书。", "ts td"))
    f.save(OUT)


# ───────────────────────── 3. other-accelerators ─────────────────────────

def other_accelerators_capacity():
    n = "other-accelerators-capacity"
    f = Fig(n, 720, 350, "单卡片上内存容量：NVIDIA 不是唯一的大显存玩家")
    rows = [
        ("NVIDIA B300（Blackwell Ultra）", 288, "288 GB HBM3e", "ca"),
        ("NVIDIA B200", 180, "180 GB HBM3e", "ca"),
        ("AMD MI355X", 288, "288 GB HBM3E", "cb"),
        ("AMD MI455X（Helios 整柜）", 432, "约 432 GB HBM4", "cb"),
        ("Google TPU v7（Ironwood）", 192, "192 GiB HBM3e", "cw"),
        ("昇腾 950DT", 96, "96 GB", "cp"),
        ("昇腾 910（800I A3 配置）", 128, "128 GB", "cp"),
        ("昇腾 950PR（Atlas 150 卡）", 84, "84 GB", "cp"),
    ]
    for i, (lab, v, txt, cls) in enumerate(rows):
        y = 30 + i * 36
        row_bar(f, y, lab, v, 432, txt, cls, x0=270, w=320)
    f.add(text(20, 322, "注：MI455X 的 432 GB 由 Helios 整柜 31 TB ÷ 72 卡推算。容量不等于可用显存，带宽与互联才决定速度。", "ts td"))
    f.save(OUT)


def other_accelerators_stack():
    n = "other-accelerators-stack"
    f = Fig(n, 720, 330, "软件栈兼容的代价：每一层都要有人再写一遍")
    layers = [
        ("模型与框架", "PyTorch / JAX / 推理引擎", "cb"),
        ("引擎适配层", "vLLM 插件：vllm-ascend / ROCm / TPU 后端", "ca"),
        ("运行时与工具链", "CUDA · ROCm · CANN · XLA · 各家 SDK", "cw"),
        ("算子库与内核", "cuBLAS/cuDNN vs 自研算子与算子迁移", "cp"),
        ("硬件", "GPU / NPU / TPU / ASIC", "c0"),
    ]
    for i, (title, sub, cls) in enumerate(layers):
        y = 30 + i * 54
        f.add(box(20, y, 300, 44, title, cls, sub=sub))
        if i:
            f.add(arrow(170, y - 8, 170, y - 2, n, "i"))
    f.add(text(350, 56, "谁的生态厚，谁改得少", "tb"))
    f.add(lines(350, 84, [
        "· NVIDIA：CUDA 是事实标准，新模型/新算子先上这里；",
        "· AMD：ROCm + PyTorch，主流引擎可用，但新算子和",
        "  量化格式常要等适配；",
        "· 昇腾：CANN + vllm-ascend，需按官方版本对齐；",
        "· 专用芯片（TPU / Trainium / Gaudi）：由云厂商或",
        "  框架后端封装，迁移成本最高，但单价与能效有优势。",
    ], "ts td", "", 22))
    f.add(text(350, 240, "迁移时先问三件事", "tb"))
    f.add(lines(350, 266, [
        "1. 我的模型在目标栈上有没有现成算子？",
        "2. 我的量化格式（FP8 / MXFP4 / INT4）支持吗？",
        "3. 出问题时，源码和文档能查到哪一层？",
    ], "ts td", "", 22))
    f.save(OUT)


def other_accelerators_decision():
    n = "other-accelerators-decision"
    f = Fig(n, 720, 300, "什么场景值得考虑非 NVIDIA 加速卡")
    items = [
        (20, "显存容量优先", "单卡 288 GB 级可放下更大模型或更长 KV，", "适合先做容量评估的推理场景", "cb"),
        (250, "供应与合规", "信创、供应连续性要求下，昇腾/国产卡是", "唯一可选路径，软件栈要提前投入", "cp"),
        (480, "超大规模固定负载", "TPU 等专用芯片对单一模型可优化到底，", "但需要接受云绑定与编程范式", "cw"),
    ]
    for x, t, a, b, cls in items:
        f.add(box(x, 30, 215, 44, t, cls))
        f.add(text(x + 4, 98, a, "ts td"))
        f.add(text(x + 4, 118, b, "ts td"))
    f.add(rect(20, 150, 680, 130, "c0", 6))
    f.add(text(36, 176, "判断顺序（先易后难）", "tb"))
    f.add(text(36, 202, "1. 先看显存账本：模型 + KV 放得下吗？——容量是硬门槛，没有就是没有。", "ts td"))
    f.add(text(36, 226, "2. 再看推理引擎支持：目标卡有没有 vLLM / 官方推理栈的可用版本？", "ts td"))
    f.add(text(36, 250, "3. 最后算总账：卡价只是分子，迁移、调优、排障和备件周期都在分母里。", "ts td"))
    f.save(OUT)


# ───────────────────────── 4. edge-workstations ─────────────────────────

def edge_workstations_spectrum():
    n = "edge-workstations-spectrum"
    f = Fig(n, 720, 360, "从迷你主机到单卡工作站：内存容量与带宽的二维地图")
    # log scale
    x0, y0, w, h = 70, 40, 590, 230

    def px(gb):
        return x0 + w * (math.log10(gb) - math.log10(64)) / (math.log10(1024) - math.log10(64))

    def py(gbs):
        return y0 + h - h * (math.log10(gbs) - math.log10(200)) / (math.log10(2000) - math.log10(200))

    f.add(line(x0, y0 + h, x0 + w, y0 + h, "axis") + line(x0, y0, x0, y0 + h, "axis"))
    for gb in (64, 128, 256, 512, 1024):
        f.add(line(px(gb), y0 + h, px(gb), y0 + h + 4, "axis") + text(px(gb), y0 + h + 18, f"{gb} GB", "ts td", "m"))
    for gbs in (200, 400, 800, 1600):
        f.add(line(x0 - 4, py(gbs), x0, py(gbs), "axis") + text(x0 - 8, py(gbs) + 4, f"{gbs}", "ts td", "e"))
    f.add(text(x0 + w / 2, y0 + h + 38, "统一内存 / 显存容量（GB，对数）", "ts td", "m"))
    f.add(text(20, 24, "带宽 GB/s（对数）", "ts td"))
    pts = [
        (128, 256, "迷你主机\nRyzen AI Max+ 395", "cb", -10, -16, "e"),
        (128, 273, "DGX Spark", "cb", 10, 16, ""),
        (128, 614, "Mac Studio M5 Max", "ca", 12, -6, ""),
        (512, 1200, "Mac Studio M5 Ultra", "ca", 12, -6, ""),
        (96, 1800, "RTX PRO 6000（单卡）", "cp", 12, 16, ""),
    ]
    for gb, bw, lab, cls, dx, dy, anc in pts:
        f.add(dot(px(gb), py(bw), "dotc", 6))
        if anc == "e":
            f.add(text(px(gb) - 12, py(bw) - 12, "迷你主机", "ts tb", "e"))
            f.add(text(px(gb) - 12, py(bw) + 6, "Ryzen AI Max+ 395", "ts td", "e"))
        else:
            f.add(text(px(gb) + dx, py(bw) + dy, lab, "ts tb"))
    f.add(text(20, 344, "越小越靠左上、越大越靠右下：统一内存卖容量，独显卖带宽，两者不能同时拉满。", "ts td"))
    f.save(OUT)


def edge_workstations_unified_discrete():
    n = "edge-workstations-unified-discrete"
    f = Fig(n, 720, 300, "统一内存与独显：容量和带宽的两种取舍")
    f.add(box(20, 30, 320, 46, "统一内存（Mac / DGX Spark / 迷你主机）", "cb"))
    f.add(box(380, 30, 320, 46, "独立显存（RTX PRO / RTX 5090）", "cp"))
    left = ["CPU 与 GPU 共用同一块 LPDDR5X", "容量大：128–512 GB 甚至 748 GB", "带宽受内存位宽限制：256–1200 GB/s", "模型不用在两块内存间搬来搬去"]
    right = ["显存独立：96 GB / 32 GB GDDR7", "带宽高：约 1.8 TB/s（量级估计）", "跨卡只能走 PCIe / NVLink 桥", "CUDA 生态与算子覆盖最全"]
    for i, s in enumerate(left):
        f.add(text(36, 112 + i * 26, "· " + s, "ts td"))
    for i, s in enumerate(right):
        f.add(text(396, 112 + i * 26, "· " + s, "ts td"))
    f.add(line(360, 96, 360, 216, "lnd"))
    f.add(rect(20, 220, 680, 62, "c0", 6))
    f.add(text(36, 244, "经验法则：能放进统一内存但放不进单卡显存的模型，选统一内存；", "ts td"))
    f.add(text(36, 264, "放得进单卡、并且要快，选独显。两列都不满足，就该上多卡服务器。", "ts td"))
    f.save(OUT)


def edge_workstations_fit():
    n = "edge-workstations-fit"
    f = Fig(n, 720, 345, "什么模型能在端侧跑：先算权重要多少字节")
    models = [
        ("7B · Q4", 3.9, "约 3.9 GB"),
        ("32B · Q4", 17.6, "约 17.6 GB"),
        ("70B · Q4", 38.5, "约 38.5 GB"),
        ("70B · FP16", 140.0, "约 140 GB"),
        ("200B · Q4", 110.0, "约 110 GB"),
    ]
    f.add(text(190, 30, "模型权重（GB）", "ts tb"))
    y = 46
    for lab, v, txt in models:
        row_bar(f, y, lab, v, 150.0, txt, "cb", x0=190, w=300)
        y += 34
    f.add(text(190, 230, "设备可用内存（GB）", "ts tb"))
    devs = [("RTX PRO 6000", 96, "cp"), ("Mac Studio M5 Ultra", 512, "ca"), ("DGX Station", 748, "ca")]
    y = 242
    for lab, v, cls in devs:
        row_bar(f, y, lab, v, 800.0, f"{v} GB", cls, x0=190, w=300)
        y += 26
    f.add(text(20, 332, "Q4 按约 0.55 字节/参数 + 少量开销估算；真实值看量化方案与元数据。", "ts td"))
    f.save(OUT)


def edge_workstations_decode():
    n = "edge-workstations-decode"
    f = Fig(n, 720, 310, "解码速度的天花板：带宽 ÷ 每个 token 要读的字节")
    # 32B Q4 ~ 17.6 GB weights; tok/s = bw / 17.6
    devs = [
        ("迷你主机 256 GB/s", 256, "cb"),
        ("DGX Spark 273 GB/s", 273, "cb"),
        ("Mac Studio M5 Max 614 GB/s", 614, "ca"),
        ("Mac Studio M5 Ultra 1200 GB/s", 1200, "ca"),
        ("RTX PRO 6000 ~1800 GB/s", 1800, "cp"),
        ("8×B200 64 TB/s（参考）", 64000, "c0"),
    ]
    W = 17.6
    f.add(text(250, 30, "32B · Q4（权重约 17.6 GB，按 0.55 字节/参数），批大小 1 时的理论解码速度", "ts tb"))
    for i, (lab, bw, cls) in enumerate(devs):
        y = 46 + i * 36
        tps = bw / W
        txt = f"{tps:.0f} tok/s" if tps < 1000 else f"≈{tps / 1000:.1f}k tok/s（截断）"
        row_bar(f, y, lab, min(tps, 210), 210, txt, cls, x0=250, w=300)
    f.add(text(20, 282, "8×B200 一行只是把「带宽上限」摆出来：实际会被算力、通信与调度淹没。", "ts td"))
    f.save(OUT)


# ───────────────────────── 5. storage-io ─────────────────────────

def storage_io_tiers():
    n = "storage-io-tiers"
    f = Fig(n, 720, 322, "测三类存储时，先固定输入与缓存状态")
    cols = [
        (20, "本地 NVMe 盘", "cb", [
            "同一分片清单，换新进程。",
            "先读冷文件，再读热文件。",
            "记录盘读取与进程读取。",
            "另计首次分发与校验成本。",
        ]),
        (250, "并行文件系统", "ca", [
            "固定每个客户端的读量。",
            "增加同时启动的客户端。",
            "看出口总量与最晚完成者。",
            "聚合吞吐不能当单机带宽。",
        ]),
        (480, "对象存储", "cp", [
            "同一区域，同一个对象。",
            "整对象与分段并发作对照。",
            "记录各段的首字节与重试。",
            "核对接收量和有效字节。",
        ]),
    ]
    for x, title, cls, rows in cols:
        f.add(box(x, 30, 215, 44, title, cls))
        f.add(frame(x, 86, 215, 132, "第一组对照"))
        f.add(lines(x + 12, 127, rows, "ts td", "", 22))
    f.add(rect(20, 236, 680, 66, "c0", 6))
    f.add(text(36, 262, "例如 3FS 公布的约 6.6 TiB/s 来自数百个客户端共同读取。", "ts tb"))
    f.add(text(36, 284, "单台只用一张 200 Gbit/s 网卡时，即使跑满线速，读取 140 GB 也至少要 5.6 秒。", "ts td"))
    f.save(OUT)


def storage_io_amplification():
    n = "storage-io-amplification"
    f = Fig(n, 720, 310, "每台冷读一整份时，共享存储出口的交付量")
    f.add(text(200, 30, "每份 140 GB，节点之间不共享本地缓存", "ts tb"))
    for i, count in enumerate((1, 8, 64)):
        size = count * 140 / 1000
        row_bar(f, 46 + i * 40, f"{count} 个完整副本", size, 9.0, f"{size:.2f} TB",
                "ca" if i < 2 else "cw", x0=200, w=360)
    f.add(text(200, 176, "图中只统计权重数据，不含重试、协议和元数据。", "ts td"))
    f.add(rect(20, 200, 680, 94, "c0", 6))
    f.add(text(36, 226, "换一种分工，机器数不变，字节数会变", "tb"))
    f.add(text(36, 252, "八台机器各自装载一整份，存储共交付 1120 GB。错峰可以降低并发，不能消掉这些字节。", "ts td"))
    f.add(text(36, 274, "八台机器分担一份，每台只读取 17.5 GB，存储共交付 140 GB，与图中第一行相同。", "ts td"))
    f.save(OUT)


def storage_io_path():
    n = "storage-io-path"
    f = Fig(n, 720, 344, "普通文件读取与不同策略的作用范围")
    f.add(box(20, 30, 150, 56, "存储", "cb", sub="共享或本地文件"))
    f.add(arrow(172, 58, 207, 58, n, "i"))
    f.add(box(210, 30, 190, 56, "节点页缓存", "ca", sub="同机同文件有机会复用"))
    f.add(arrow(402, 58, 437, 58, n, "i"))
    f.add(box(440, 30, 120, 56, "进程", "cw", sub="按需取张量"))
    f.add(arrow(562, 58, 597, 58, n, "i"))
    f.add(box(600, 30, 100, 56, "设备", "cp", sub="GPU 显存"))
    knobs = [
        (20, "prefetch", ["提前把文件读入页缓存。", "核对预取范围和有效范围。"]),
        (250, "eager", ["在主机内存中读完整个文件。", "核对最大分片和进程并发。"]),
        (480, "sharded_state", ["按预先准备的分片读取。", "核对分片与目标并行布局。"]),
    ]
    for x, title, rows in knobs:
        f.add(box(x, 120, 215, 36, title, "cb"))
        f.add(lines(x + 8, 180, rows, "ts td", "", 20))
    f.add(rect(20, 226, 680, 98, "c0", 6))
    f.add(text(36, 252, "两台各读半份，合计需要 8 块。每台先预取一整份，就要交付 16 块。", "tb"))
    f.add(text(36, 278, "预取有时通过顺序读取减少等待，却可能让更多字节经过网络。两项都要测。", "ts td"))
    f.add(text(36, 302, "上图不涵盖直接 I/O、独立流式加载器或常驻设备权重映射。", "ts td"))
    f.save(OUT)


def storage_io_read_time():
    n = "storage-io-read-time"
    f = Fig(n, 720, 310, "不同有效带宽下，单机接收 140 GB 需要多久")
    x0, span = 170, 382
    f.add(text(20, 30, "假设有效速率不变。时间轴为对数刻度，从 1 秒起。", "ts td"))
    for i, bw in enumerate((80, 50, 25, 10, 2)):
        y = 50 + i * 42
        t = 140 / bw
        w = span * math.log10(t) / 2
        f.add(text(x0 - 10, y + 16, f"{bw} GB/s", "ts tb", "e"))
        f.add(rect(x0, y, w, 22, "ca" if i < 3 else "cw", 3))
        f.add(text(x0 + w + 8, y + 16, f"{t:g} 秒", "ts td"))
    for val in (1, 10, 100):
        x = x0 + span * math.log10(val) / 2
        f.add(text(x, 264, f"{val} 秒", "ts td", "m"))
    f.add(text(20, 294, "客户端接收下界还要与共享出口的交付下界比较，取其中较长的一个。", "ts td"))
    f.save(OUT)


# ───────────────────────── 6. checkpoint-loading ─────────────────────────

def checkpoint_loading_stages():
    n = "checkpoint-loading-stages"
    f = Fig(n, 720, 316, "把启动分为六类工作，检查哪些时间互相包含")
    stages = [
        ("解析", "文件清单与张量索引", "cb"),
        ("读分片", "磁盘或网络到主机", "cb"),
        ("拷入显存", "主机到目标设备", "ca"),
        ("权重后处理", "重排、量化或融合", "ca"),
        ("编译与图捕获", "检查缓存和捕获规格", "cw"),
        ("显存剖析与分配", "测峰值，核对 KV 块数", "c0"),
    ]
    for i, (title, subtitle, cls) in enumerate(stages):
        x, y = 20 + (i % 3) * 240, 28 + (i // 3) * 76
        f.add(box(x, y, 200, 58, title, cls, sub=subtitle))
    f.add(rect(20, 184, 680, 108, "c0", 6))
    f.add(text(36, 210, "两种容易重复计算的时间", "tb"))
    f.add(text(36, 240, "并行执行时，读取下一片与拷贝上一片可以同时发生。重叠的区间只能算一次。", "ts td"))
    f.add(text(36, 268, "若剖析阶段触发首次编译，外层计时已经包含该次编译。先核对两个计时器的起止点。", "ts td"))
    f.save(OUT)


def checkpoint_loading_formats():
    n = "checkpoint-loading-formats"
    f = Fig(n, 720, 316, "两种文件格式的偏移基准")
    f.add(text(20, 28, "safetensors，本文的 136 字节小文件", "tb"))
    for x, w, name, cls in [(20, 108, "头长度 8 B", "cb"), (132, 264, "JSON 头 112 B", "cw"),
                            (400, 148, "张量 a，8 B", "ca"), (552, 148, "张量 b，8 B", "cp")]:
        f.add(box(x, 42, w, 38, name, cls))
    f.add(text(20, 104, "数据区起点是 120。张量 b 的相对区间为 [8, 16)，文件区间为 [128, 136)。", "ts td"))
    f.add(text(20, 146, "GGUF，每个文件都要先定位自己的数据区", "tb"))
    for x, w, name, cls in [(20, 108, "文件头", "cb"), (132, 150, "键值元数据", "cw"),
                            (286, 148, "张量信息", "cw"), (438, 110, "对齐填充", "c0"),
                            (552, 148, "张量数据区", "ca")]:
        f.add(box(x, 160, w, 38, name, cls))
    f.add(text(20, 222, "张量偏移相对于对齐后的数据区。填充可能为零，拆分模型还要核对分片编号。", "ts td"))
    f.add(rect(20, 246, 680, 54, "c0", 6))
    f.add(text(36, 268, "分区框宽仅作示意。文件数据对齐与操作系统的映射粒度是两个约束。", "ts td"))
    f.add(text(36, 288, "映射成功只能说明可以访问相应地址，不能用来判断文件是否已全部读入。", "ts td"))
    f.save(OUT)


def checkpoint_loading_strategies():
    n = "checkpoint-loading-strategies"
    f = Fig(n, 720, 326, "vLLM v0.35.0 的读取方式和复核要点")
    rows = [
        ("默认策略", "映射，可自动预取", "检测到 NFS 时检查容量阈值与日志"),
        ("lazy", "按需映射读取", "显式指定后关闭上述自动预取"),
        ("eager", "主机读入整份文件", "逐文件估算峰值，还要计入并发"),
        ("prefetch", "提前读入页缓存", "核对多读的字节与减少的等待"),
        ("sharded_state", "读取预分片文件", "检查分片布局与张量并行度是否匹配"),
        ("runai_streamer", "流式读 safetensors", "测首段到达、重试和实际交付量"),
        ("ipc_cache", "映射常驻设备权重", "另计缓存进程的启动时间和显存"),
    ]
    table_rows(f, 20, 28, 680, ["配置", "路径", "需要复核的条件"], rows, [0, 162, 350], rh=34)
    f.add(text(20, 304, "前四行是普通 safetensors 的读取策略。后三行是不同的加载器。", "ts td"))
    f.save(OUT)


def checkpoint_loading_coldstart():
    n = "checkpoint-loading-coldstart"
    f = Fig(n, 720, 312, "等分十片，读和拷重叠后服务多久就绪")
    f.add(text(20, 28, "每片 14 GB，合计拷卡带宽 50 GB/s。右侧是总时间。", "tb"))
    for i, rate in enumerate((14, 80, 100)):
        y = 54 + i * 54
        r, c = 14/rate, 14/50
        move = r + c + 9 * max(r, c)
        f.add(text(104, y + 20, f"{rate} GB/s", "ts tb", "e"))
        x = 116
        for val, cls in [(move, "cb"), (2, "ca"), (20, "cp"), (3, "cw")]:
            f.add(rect(x, y, val * 13, 30, cls, 0))
            x += val * 13
        f.add(text(x + 10, y + 20, f"{move + 25:.3f} 秒", "ts tb"))
    f.add(legend(20, 224, [("cb", "读与拷合计"), ("ca", "后处理 2 秒"), ("cp", "编译与捕获 20 秒"), ("cw", "显存剖析 3 秒")], gap=164))
    f.add(text(20, 264, "把读带宽从 80 提到 100 GB/s，搬运从 2.975 秒降至 2.940 秒。", "ts td"))
    f.add(text(20, 288, "此时拷卡工位持续忙碌，只有等第一片的时间缩短。这里没有计入下载、初始化或排队。", "ts td"))
    f.save(OUT)


# ───────────────────────── 7. kv-offload-path ─────────────────────────

def kv_offload_path_ladder():
    n = "kv-offload-path-ladder"
    f = Fig(n, 720, 330, "KV 卸载走哪条路：每一级的带宽差一个数量级")
    rows = [
        ("HBM（GPU 内）", 8000, "8 TB/s", "ca", "纳秒级"),
        ("NVLink-C2C（GB200）", 900, "900 GB/s", "ca", "百纳秒级"),
        ("PCIe Gen5 x16（单向）", 64, "64 GB/s", "cb", "微秒级"),
        ("800G RDMA 网卡", 100, "100 GB/s", "cb", "十微秒–毫秒级"),
        ("400G RDMA 网卡", 50, "50 GB/s", "cb", "十微秒–毫秒级"),
        ("NVMe Gen5（单盘）", 14, "14 GB/s", "cw", "几十–几百微秒"),
        ("25G 以太网", 3.1, "3.1 GB/s", "cw", "毫秒级"),
        ("对象存储（单流）", 0.1, "~0.1 GB/s", "cp", "10–100 ms 首个字节"),
    ]
    x0, w = 210, 360

    def sx(v):
        return x0 + w * (math.log10(v) - math.log10(0.1)) / (math.log10(10000) - math.log10(0.1))

    f.add(text(20, 30, "横轴对数刻度，GB/s（PCIe 为单向，其余按标注）", "ts td"))
    for i, (lab, v, txt, cls, lat) in enumerate(rows):
        y = 44 + i * 32
        f.add(text(x0 - 10, y + 16, lab, "ts", "e"))
        f.add(rect(x0, y, sx(v) - x0, 18, cls, 3))
        f.add(text(sx(v) + 6, y + 15, f"{txt} · {lat}", "ts td"))
    f.add(text(20, 312, "注意：从 HBM 到主机内存要跨 PCIe（约慢 125 倍）；从主机内存到远端再跨一次网卡。", "ts td"))
    f.save(OUT)


def kv_offload_path_arch():
    n = "kv-offload-path-arch"
    f = Fig(n, 720, 380, "vLLM 的 KV 卸载分层：连接器、规格、管理器、worker 与各级介质")
    f.add(rect(20, 20, 680, 40, "c0", 5))
    f.add(text(360, 46, "vLLM core：Scheduler → KVCacheManager → BlockPool", "ts tb", "m"))
    f.add(arrow(360, 60, 360, 74, n, "i"))
    f.add(rect(20, 76, 680, 32, "cb", 5) + text(360, 98, "KVConnectorBase_V1：scheduler / worker 两侧钩子", "ts tb", "m"))
    f.add(arrow(360, 108, 360, 122, n, "i"))
    f.add(rect(20, 124, 680, 32, "ca", 5) + text(360, 146, "OffloadingConnector（adapter）：连接器层，管调度与事件", "ts tb", "m"))
    f.add(arrow(360, 156, 360, 170, n, "i"))
    f.add(rect(20, 172, 320, 34, "cw", 5) + text(180, 194, "OffloadingSpec（工厂）", "ts tb", "m"))
    f.add(rect(380, 172, 320, 34, "cw", 5) + text(540, 194, "OffloadingManager / OffloadingWorker", "ts tb", "m"))
    f.add(arrow(260, 206, 300, 220, n, "i") + arrow(540, 206, 500, 220, n, "i"))
    f.add(rect(20, 222, 300, 46, "cb", 5))
    f.add(text(32, 242, "CPU 主层（primary tier）", "ts tb"))
    f.add(text(32, 260, "LRU / ARC 淘汰，所有 GPU 读写的入口", "ts td"))
    f.add(rect(340, 222, 360, 46, "cp", 5))
    f.add(text(352, 242, "二级层（secondary tiers）", "ts tb"))
    f.add(text(352, 260, "fs · obj · p2p · nixl · kvcr，都经 CPU 主层中转", "ts td"))
    f.add(arrow(170, 268, 170, 286, n, "i") + arrow(520, 268, 520, 286, n, "i"))
    f.add(rect(20, 288, 320, 40, "ca", 5))
    f.add(text(32, 308, "FSOffloadingSpec 直通：GPU ↔ 文件", "ts tb"))
    f.add(text(32, 324, "GDS（cuFile）/ hipFile，无 CPU 暂存", "ts td"))
    f.add(rect(360, 288, 340, 40, "c0", 5))
    f.add(text(372, 308, "另一条简单路径：SimpleCPUOffloadConnector", "ts tb"))
    f.add(text(372, 324, "host_buffer + disk_backend，只在需要时启用", "ts td"))
    f.add(text(20, 350, "配置入口：kv_offloading_size（GiB）+ kv_offloading_backend（native / lmcache）", "ts td"))
    f.add(text(20, 370, "源码：vllm/distributed/kv_transfer/kv_connector/v1/offloading_connector.py · vllm/v1/kv_offload/", "ts td"))
    f.save(OUT)


def kv_offload_path_request():
    n = "kv-offload-path-request"
    f = Fig(n, 720, 320, "一次请求经过卸载连接器的六个动作")
    steps = [
        ("① add_request", "on_new_request 建状态", "cb"),
        ("② lookup", "命中长度交给调度器", "ca"),
        ("③ allocate_slots", "prepare_load 建回填 job", "ca"),
        ("④ build_connector_meta", "打包 load/store 任务", "cw"),
        ("⑤ pre_forward", "start_load_kv（同步/异步）", "ca"),
        ("⑥ 完成后", "update_connector_output", "cp"),
    ]
    for i, (t, s, cls) in enumerate(steps):
        x = 20 + (i % 3) * 230
        y = 40 + (i // 3) * 84
        f.add(box(x, y, 220, 54, t, cls, sub=s))
        if i % 3 < 2:
            f.add(arrow(x + 222, y + 27, x + 229, y + 27, n, "i"))
    f.add(arrow(660, 94, 660, 112, n, "i", "lnd"))
    f.add(arrow(120, 180, 120, 158, n, "i", "lnd"))
    f.add(rect(20, 214, 680, 96, "c0", 6))
    f.add(text(36, 240, "什么时候存？由 store trigger 决定", "tb"))
    f.add(text(36, 264, "· ON_COMPUTE：算完的块进入 store 队列；ON_HANDOFF：交接给别的实例；", "ts td"))
    f.add(text(36, 284, "· ON_PREEMPTION：被抢占、块要复用前必须落盘，先 fence 计算再启动 store。", "ts td"))
    f.add(text(36, 300, "异步 load 会让请求等 finished_recving；同步 load 与当前步一起完成。", "ts td"))
    f.save(OUT)


def kv_offload_path_when():
    n = "kv-offload-path-when"
    f = Fig(n, 720, 310, "卸载值不值：回填 0.5 GiB KV 与重算 4096 token 预填充")
    rows = [
        ("重算预填充（10k tok/s，假设）", 410, "410 ms", "cw"),
        ("25G 以太网回填（有效 2.5 GB/s）", 200, "200 ms", "cp"),
        ("NVMe Gen5 回填（有效 10 GB/s）", 50, "50 ms", "cb"),
        ("400G RDMA 回填（有效 35 GB/s）", 14, "14 ms", "ca"),
        ("PCIe Gen5 回填主机内存（有效 40 GB/s）", 13, "13 ms", "ca"),
    ]
    for i, (lab, v, txt, cls) in enumerate(rows):
        y = 36 + i * 42
        row_bar(f, y, lab, v, 450, txt, cls, x0=280, w=340)
    f.add(rect(20, 254, 680, 48, "c0", 6))
    f.add(text(36, 276, "0.5 GiB = 8B 模型（GQA 8 头、32 层）4096 token 的 KV。", "ts td"))
    f.add(text(36, 294, "结论：回填比 25G/对象存储快、但比内存慢；其收益来自「避免重算」和「跨请求命中」。", "ts td"))
    f.save(OUT)


if __name__ == "__main__":
    fns = (
        nvidia_servers_form_factors, nvidia_servers_hgx_dgx, nvidia_servers_bandwidth_ladder,
        nvidia_servers_generations, nvidia_servers_scenario,
        ascend_servers_lineup, ascend_servers_forms, ascend_servers_superpod, ascend_servers_vs_nvidia,
        other_accelerators_capacity, other_accelerators_stack, other_accelerators_decision,
        edge_workstations_spectrum, edge_workstations_unified_discrete, edge_workstations_fit,
        edge_workstations_decode,
        storage_io_tiers, storage_io_amplification, storage_io_path, storage_io_read_time,
        checkpoint_loading_stages, checkpoint_loading_formats, checkpoint_loading_strategies,
        checkpoint_loading_coldstart,
        kv_offload_path_ladder, kv_offload_path_arch, kv_offload_path_request, kv_offload_path_when,
    )
    for fn in fns:
        fn()
        print("✓", fn.__name__)
