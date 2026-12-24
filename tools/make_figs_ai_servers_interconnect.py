#!/usr/bin/env python3
"""生成「算力服务器」专题第二组（互联：机内与机间）的插图。

用法：python tools/make_figs_ai_servers_interconnect.py
输出：content/projects/topics/ai-servers/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (A, Fig, arrow, axes, badge, bar, box, bracket, curve, dot, frame,  # noqa: E402
                           dot, elbow, grid, legend, line, lines, polyline, rect, text, tw)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "ai-servers" / "figs"


def hbar_row(x, y, w, h, cls, value, label=""):
    """一根带数值标签的横条。"""
    out = rect(x, y, w, h, cls, 3)
    if label:
        out += text(x + w + 8, y + h / 2 + 4, label, "ts tb")
    return out


# ---------------------------------------------------------------- 1. NVLink 与 NVSwitch

def nvlink_bandwidth():
    f = Fig("nvlink-nvswitch-bandwidth", 720, 320, "每张加速卡的双向互联带宽：PCIe 与 NVLink 各代")
    f.add(text(20, 28, "每张加速卡的双向互联带宽（GB/s，官方口径）", "tb"), step=0)
    rows = [
        ("PCIe 5.0 x16", 64, "c0", "通用总线"),
        ("NVLink 1", 160, "cb", "P100"),
        ("NVLink 2", 300, "cb", "V100"),
        ("NVLink 3", 600, "cb", "A100"),
        ("NVLink 4", 900, "cw", "H100"),
        ("NVLink 5", 1800, "ca", "B200"),
    ]
    scale = 470 / 1800
    for i, (name, v, cls, sub) in enumerate(rows):
        y = 50 + i * 40
        f.add(text(112, y + 16, name, "ts tb", "e"), step=1 + i)
        f.add(hbar_row(122, y, max(4, v * scale), 22, cls, f"{v} GB/s"), step=1 + i)
        f.add(text(122 + v * scale + 68, y + 16, sub, "ts td"), step=1 + i)
    f.add(text(20, 296, "双向 = 收 + 发；单向约为一半。PCIe 5.0 为 x16 标称；NVLink 数字见 NVIDIA HGX H100 与 GB200 NVL72 官方页。",
               "ts td"), step=8)
    f.save(OUT, anim=True)


def nvlink_crossbar():
    f = Fig("nvlink-nvswitch-crossbar", 720, 270, "没有 NVSwitch 的点对点直连与有 NVSwitch 的全交叉开关")
    f.add(text(20, 28, "没有 NVSwitch：只能相邻直连", "tb"), step=0)
    for i in range(4):
        x = 20 + i * 84
        f.add(box(x, 48, 64, 40, f"GPU{i}", "cb"), step=1)
        if i:
            f.add(arrow(x - 20, 68, x - 2, 68, "nvlink-nvswitch-crossbar", "i"), step=2)
    f.add(text(20, 112, "GPU0 → GPU3 要经过 3 跳", "ts td"), step=3)
    f.add(text(20, 130, "链路被多对通信共享，卡越多越堵", "ts td"), step=3)
    f.add(text(380, 28, "有 NVSwitch：任意两卡一跳", "tb"), step=4)
    for i in range(4):
        x = 384 + i * 76
        f.add(box(x, 48, 64, 40, f"GPU{i}", "cb"), step=5)
        f.add(line(x + 32, 88, x + 32, 140, "ln"), step=6)
    f.add(rect(384, 140, 304, 40, "cw", 5) + text(536, 165, "NVSwitch 交叉开关", "tb", "m"), step=6)
    f.add(text(384, 206, "每张卡对任意对端都能跑到链路满速", "ts td"), step=7)
    f.add(text(384, 224, "HGX H100：8 卡单向合计 3.6 TB/s", "ts td"), step=7)
    f.add(text(20, 256, "代价：NVSwitch 芯片、板卡布线和功耗都在机箱里；跨出这个域，带宽立刻掉一个数量级。", "ts td"), step=8)
    f.save(OUT, anim=True)


def nvlink_allreduce():
    f = Fig("nvlink-nvswitch-allreduce", 720, 300, "一次 64 MiB 的 all-reduce 在三条链路上分别要多久")
    f.add(text(20, 28, "一次 64 MiB all-reduce，换一条链路要多久（8 卡环，1.75 × S / B）", "tb"), step=0)
    rows = [
        ("NVLink 4 单向 450 GB/s", 0.26, "ca"),
        ("PCIe 5.0 单向 63 GB/s", 1.86, "cw"),
        ("IB NDR 400G 单向 50 GB/s", 2.35, "cb"),
    ]
    scale = 420 / 2.35
    for i, (name, t, cls) in enumerate(rows):
        y = 56 + i * 44
        f.add(text(186, y + 17, name, "ts tb", "e"), step=1 + i)
        f.add(hbar_row(196, y, t * scale, 24, cls, f"{t:.2f} ms"), step=1 + i)
    f.add(text(20, 204, "S = 4096 token × 8192 维 × 2 字节 = 64 MiB；8 卡时环因子 2(8−1)/8 = 1.75。", "ts td"), step=5)
    f.add(text(20, 226, "一个 80 层的模型每层两次 all-reduce：NVLink 约 42 ms，IB 约 376 ms。", "ts td"), step=5)
    f.add(text(20, 266, "并行策略的选择，先看链路带宽站在哪一档。", "ts ta"), step=6)
    f.save(OUT, anim=True)


def nvlink_domain():
    f = Fig("nvlink-nvswitch-domain", 720, 240, "NVLink 域的三种规模：8 卡、72 卡、256 卡")
    f.add(text(20, 28, "NVLink 域的规模：从一台机器到一个机柜，再到一个集群分区", "tb"), step=0)
    f.add(box(20, 48, 150, 76, "8 卡机内\nHGX H100", "cb", sub="NVLink 4 · 900 GB/s/卡"), step=1)
    f.add(box(232, 48, 240, 76, "72 卡一整柜\nGB200 NVL72", "cw", sub="NVLink 5 · 1.8 TB/s/卡 · 130 TB/s"), step=2)
    f.add(box(534, 48, 166, 76, "256 卡\nNVLink Switch System", "ca", sub="H100 · 57.6 TB/s 全互联"), step=3)
    f.add(arrow(170, 86, 230, 86, "nvlink-nvswitch-domain", "i"), step=4)
    f.add(arrow(472, 86, 532, 86, "nvlink-nvswitch-domain", "i"), step=4)
    f.add(text(20, 164, "同一个 NVLink 域内，GPU 之间可以当作「一块大卡」做标准 all-reduce。", "ts td"), step=5)
    f.add(text(20, 186, "域越大，张量并行与专家并行能放进一跳网络里的规模就越大——但域外就只能走网卡。", "ts td"), step=5)
    f.add(text(20, 222, "来源：NVIDIA HGX H100 博客、GB200 NVL72 产品页、第三代 NVSwitch 博客。", "ts td"), step=6)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- 2. InfiniBand 与 RoCE

def ib_stack():
    f = Fig("infiniband-roce-stack", 720, 300, "InfiniBand 与 RoCEv2 的协议栈对比")
    f.add(text(140, 26, "InfiniBand", "tb", "m"), step=0)
    f.add(text(490, 26, "RoCEv2", "tb", "m"), step=0)
    left = [("应用与集合库（NCCL / HCCL）", "c0"), ("传输层：RC / UD 可靠连接", "cb"),
            ("网络层：IB 原生寻址（LID / GID）", "cw"), ("链路层：IB 专用交换机与链路", "c0")]
    right = [("应用与集合库（NCCL / HCCL）", "c0"), ("传输层：同一套 IB 传输语义", "cb"),
             ("UDP / IP 封装", "cw"), ("以太网与支持 RoCE 的交换机", "c0")]
    for i in range(4):
        y = 40 + i * 54
        f.add(box(24, y, 232, 38, left[i][0], left[i][1], size=12), step=1 + i)
        f.add(box(374, y, 232, 38, right[i][0], right[i][1], size=12), step=1 + i)
        if i:
            f.add(arrow(140, y - 16, 140, y - 2, "infiniband-roce-stack", "i"), step=2 + i)
            f.add(arrow(490, y - 16, 490, y - 2, "infiniband-roce-stack", "i"), step=2 + i)
    f.add(text(20, 268, "RoCEv2 复用 InfiniBand 的 RDMA 语义，但跑在 UDP/IP 上：能进标准以太网，", "ts td"), step=6)
    f.add(text(20, 286, "代价是要配好 PFC / ECN 防止拥塞丢包——IB 把这件事交给专用链路与交换机。", "ts td"), step=6)
    f.save(OUT, anim=True)


def ib_tiers():
    f = Fig("infiniband-roce-tiers", 720, 280, "InfiniBand 三代速率与一台 8 卡机器的全网卡带宽")
    f.add(text(20, 28, "一台 8 卡机器的全网卡带宽（GB/s，单向标称）", "tb"), step=0)
    rows = [("每卡 1×200G · HDR", 200, "cb", "8 × 25 GB/s"), ("每卡 1×400G · NDR", 400, "cw", "8 × 50 GB/s"),
            ("每卡 1×800G · XDR", 800, "ca", "8 × 100 GB/s")]
    scale = 400 / 800
    for i, (name, v, cls, lab) in enumerate(rows):
        y = 54 + i * 52
        f.add(text(170, y + 19, name, "ts tb", "e"), step=1 + i)
        f.add(hbar_row(182, y, v * scale, 26, cls, lab), step=1 + i)
    f.add(text(20, 226, "单口：200 / 400 / 800 Gb/s = 25 / 50 / 100 GB/s；8 口并行才是整机出口。", "ts td"), step=5)
    f.add(text(20, 248, "NDR：Quantum-2（64 口 × 400G）；XDR：Quantum-X800 Q3400（144 口 × 800G，115.2 Tb/s 整机）。", "ts td"), step=5)
    f.save(OUT, anim=True)


def ib_rail():
    f = Fig("infiniband-roce-rail", 720, 300, "rail 优化拓扑：每张 GPU 的网卡固定接同一台 rail 交换机")
    f.add(text(20, 28, "rail 优化拓扑（示意：8 卡机简化为 4 卡 4 网卡）", "tb"), step=0)
    f.add(frame(20, 42, 210, 190, "节点 A"), step=1)
    f.add(frame(490, 42, 210, 190, "节点 B"), step=1)
    for i in range(4):
        gx = 32 + i * 47
        rx = 502 + i * 47
        f.add(rect(gx, 74, 40, 28, "cb", 3) + text(gx + 20, 92, str(i), "ts tb", "m"), step=2)
        f.add(rect(gx, 150, 40, 24, "cw", 3) + text(gx + 20, 166, "NIC", "ts", "m"), step=2)
        f.add(line(gx + 20, 102, gx + 20, 150, "ln"), step=2)
        f.add(rect(rx, 74, 40, 28, "cb", 3) + text(rx + 20, 92, str(i), "ts tb", "m"), step=2)
        f.add(rect(rx, 150, 40, 24, "cw", 3) + text(rx + 20, 166, "NIC", "ts", "m"), step=2)
        f.add(line(rx + 20, 102, rx + 20, 150, "ln"), step=2)
        sy = 60 + i * 44
        f.add(rect(270, sy, 180, 30, "ca", 4) + text(360, sy + 20, f"Rail {i} 交换机", "ts tb", "m"), step=3)
        f.add(line(gx + 40, 162, 270, sy + 15, "lnd"), step=3)
        f.add(line(450, sy + 15, rx, 162, "lnd"), step=3)
    f.add(text(20, 258, "同号 GPU 之间一跳直达；跨 rail 才上 spine 多一跳。", "ts td"), step=4)
    f.add(text(20, 278, "读法：并行策略把通信放在同一 rail，等价于把跨机链路「拉直」成一条。", "ts td"), step=4)
    f.save(OUT, anim=True)


def ib_latency():
    f = Fig("infiniband-roce-latency", 720, 260, "四种链路的单跳时延量级")
    f.add(text(20, 28, "单跳时延量级（条形为对数示意，右端标数值）", "tb"), step=0)
    rows = [("NVLink 域内", 0.5, 72, "ca", "< 1 µs（量级估计）"),
            ("InfiniBand NDR", 1.5, 110, "cb", "1–2 µs"),
            ("RoCEv2", 3.5, 168, "cw", "2–5 µs"),
            ("TCP/IP 以太网", 30, 300, "c0", "数十 µs")]
    for i, (name, _, w, cls, lab) in enumerate(rows):
        y = 52 + i * 40
        f.add(text(150, y + 15, name, "ts tb", "e"), step=1 + i)
        f.add(hbar_row(162, y, w, 20, cls, lab), step=1 + i)
    f.add(text(20, 230, "时延差被 all-reduce 的步数放大：80 层 × 每层 2 次 × 8 卡环 14 步 = 2240 步，1 µs 的差就是 2.2 ms。", "ts td"), step=5)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- 3. PCIe 与 CXL

def pcie_gen():
    f = Fig("pcie-cxl-gen", 720, 300, "PCIe 各代的单向带宽与 NVLink 对照")
    f.add(text(20, 28, "PCIe x16 的单向标称带宽（GB/s）与 NVLink 对照", "tb"), step=0)
    rows = [("PCIe 4.0 · 16 GT/s", 32, "c0"), ("PCIe 5.0 · 32 GT/s", 64, "cb"),
            ("PCIe 6.0 · 64 GT/s", 128, "cw"), ("PCIe 7.0 · 128 GT/s", 256, "ca"),
            ("NVLink 4 · 单卡单向", 450, "cp")]
    scale = 410 / 450
    for i, (name, v, cls) in enumerate(rows):
        y = 52 + i * 40
        f.add(text(200, y + 15, name, "ts tb", "e"), step=1 + i)
        f.add(hbar_row(210, y, v * scale, 22, cls, f"{v} GB/s"), step=1 + i)
    f.add(text(20, 256, "PCI-SIG 常报「双向」：PCIe 5.0 x16 = 128 GB/s，6.0 = 256 GB/s，正好是图中数值的 2 倍。", "ts td"), step=6)
    f.add(text(20, 278, "实际可用还要扣编码与协议开销：5.0 单向约 63 GB/s，6.0 约 121 GB/s。", "ts td"), step=6)
    f.save(OUT, anim=True)


def pcie_topology():
    f = Fig("pcie-cxl-topology", 720, 340, "CPU、GPU 与 PCIe 交换机：三条数据通路的拓扑")
    f.add(text(40, 30, "NVLink 域（GPU 之间不走 PCIe）", "ts tb"), step=0)
    for i in range(4):
        x = 40 + i * 140
        f.add(box(x, 40, 120, 44, f"GPU {i}", "cb"), step=1)
        if i:
            f.add(line(x - 20, 62, x, 62, "vb"), step=1)
    f.add(rect(40, 128, 540, 32, "cw", 4) + text(310, 149, "PCIe 交换机（Gen5 x16 上下行）", "ts tb", "m"), step=2)
    for i in range(4):
        f.add(arrow(40 + i * 140 + 60, 84, 40 + i * 140 + 60, 128, "pcie-cxl-topology", "i"), step=2)
    boxes = [(40, 170, "CPU + 主机 DRAM", "cb"), (235, 150, "网卡 NIC（RDMA）", "ca"),
             (410, 150, "NVMe SSD", "c0"), (580, 120, "CXL 内存扩展", "cp")]
    for i, (x, w, lab, cls) in enumerate(boxes):
        f.add(box(x, 216, w, 40, lab, cls, size=12), step=3 + i)
        f.add(arrow(x + w / 2, 216, x + w / 2, 160, "pcie-cxl-topology", "i"), step=3 + i)
    f.add(text(20, 288, "三条路都过 PCIe：权重加载（NVMe → 主机 → HBM）、KV 卸载（HBM → 主机 / CXL）、", "ts td"), step=7)
    f.add(text(20, 308, "机间通信（HBM → 网卡，GPUDirect RDMA 可绕过 CPU 与主机内存）。", "ts td"), step=7)
    f.save(OUT, anim=True)


def pcie_kv_time():
    f = Fig("pcie-cxl-kv-time", 720, 280, "把 4 GiB 的 KV 搬到下一层要多久")
    f.add(text(20, 28, "把 4 GiB KV（32k token，GQA 8 头、32 层、fp16）搬一次要多久", "tb"), step=0)
    rows = [("HBM 内读一遍 3.35 TB/s", 1.3, "c0"), ("NVLink 4 450 GB/s", 9.5, "ca"),
            ("8×400G 网卡 400 GB/s", 10.7, "cb"), ("PCIe 5.0 x16 63 GB/s", 68.2, "cw"),
            ("单口 400G 50 GB/s", 85.9, "cp")]
    scale = 450 / 85.9
    for i, (name, t, cls) in enumerate(rows):
        y = 52 + i * 38
        f.add(text(190, y + 15, name, "ts tb", "e"), step=1 + i)
        f.add(hbar_row(200, y, max(4, t * scale), 22, cls, f"{t} ms"), step=1 + i)
    f.add(text(20, 252, "计算：4 GiB = 4.295 GB；时间 = 字节 ÷ 带宽，不含启动时延与协议开销。", "ts td"), step=6)
    f.save(OUT, anim=True)


def pcie_latency():
    f = Fig("pcie-cxl-latency", 720, 260, "主机 DRAM、CXL 与跨 PCIe 访问的时延量级")
    f.add(text(20, 28, "访问一次的时延量级（纳秒；均为量级估计，条形对数示意）", "tb"), step=0)
    rows = [("主机 DRAM（本地）", 90, 110, "cb", "~80–100 ns"),
            ("CXL 内存扩展（附加）", 300, 170, "cw", "200–400 ns"),
            ("NVLink 域内访问对端显存", 600, 250, "cp", "~0.5–1 µs"),
            ("PCIe 到另一张卡的显存", 1500, 360, "c0", "1–2 µs")]
    for i, (name, _, w, cls, lab) in enumerate(rows):
        y = 52 + i * 40
        f.add(text(180, y + 15, name, "ts tb", "e"), step=1 + i)
        f.add(hbar_row(192, y, w, 20, cls, lab), step=1 + i)
    f.add(text(20, 230, "CXL 让 CPU 以 load/store 访问扩展内存，但每次访问比本地 DRAM 慢几倍：适合放「大而冷」的权重或 KV，不适合热路径。", "ts td"), step=5)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- 4. 昇腾互联

def ascend_hccs():
    f = Fig("ascend-interconnect-hccs", 720, 330, "昇腾卡间互联带宽与 NVIDIA NVLink 的对照")
    f.add(text(20, 26, "昇腾：卡间互联带宽（GB/s，双向）", "tb"), step=0)
    top = [("昇腾 A2 · HCCS Fullmesh", 392, "cb"), ("昇腾 A3 · D2D 1:1 无收敛", 784, "cw"),
           ("昇腾 384 超节点 · UB（双向）", 784, "ca")]
    scale = 400 / 1800
    for i, (name, v, cls) in enumerate(top):
        y = 44 + i * 38
        f.add(text(230, y + 15, name, "ts tb", "e"), step=1 + i)
        f.add(hbar_row(240, y, v * scale, 22, cls, f"{v} GB/s"), step=1 + i)
    f.add(line(20, 166, 700, 166, "lnd"), step=4)
    f.add(text(20, 190, "NVIDIA 对照（双向 / 卡）", "tb"), step=4)
    bot = [("H100 · NVLink 4", 900, "cb"), ("B200 · NVLink 5", 1800, "ca")]
    for i, (name, v, cls) in enumerate(bot):
        y = 206 + i * 38
        f.add(text(230, y + 15, name, "ts tb", "e"), step=5 + i)
        f.add(hbar_row(240, y, v * scale, 22, cls, f"{v} GB/s"), step=5 + i)
    f.add(text(20, 308, "数据：昇腾 A2/A3 整机规格；CloudMatrix384 每 NPU 单向 392 GB/s（论文 2506.12708）；NVIDIA 同第 1 页。", "ts td"), step=7)
    f.save(OUT, anim=True)


def ascend_planes():
    f = Fig("ascend-interconnect-planes", 720, 320, "CloudMatrix384 的三重通信平面：UB、RDMA、VPC")
    f.add(frame(20, 36, 680, 82, "① UB 平面：超节点内 scale-up"), step=0)
    f.add(box(36, 62, 300, 44, "384 个 NPU 全互联", "ca", sub="每 NPU 单向 392 GB/s"), step=1)
    f.add(box(360, 62, 320, 44, "全局统一编址", "cb", sub="参数同步走内存语义，不序列化"), step=1)
    f.add(frame(20, 128, 680, 78, "② RDMA 平面：超节点之间 scale-out"), step=2)
    f.add(box(36, 154, 300, 40, "RoCE（标准 RDMA 软件栈）", "cw"), step=3)
    f.add(box(360, 154, 320, 40, "跨超节点 KV cache 传输", "cw"), step=3)
    f.add(frame(20, 216, 680, 76, "③ VPC 平面：接入数据中心网络"), step=4)
    f.add(box(36, 242, 300, 38, "擎天网卡 · 每节点 400 Gbps", "cb", size=12), step=5)
    f.add(box(360, 242, 320, 38, "标准以太网 / IP（可选 UBoE）", "cb", size=12), step=5)
    f.add(text(20, 310, "分工：UB 管「一个超节点内」，RDMA 管「超节点之间」，VPC 管「进出数据中心」。", "ts td"), step=6)
    f.save(OUT, anim=True)


def ascend_stack():
    f = Fig("ascend-interconnect-stack", 720, 330, "vLLM-Ascend 的通信调用栈与 KV 传输路径")
    f.add(text(154, 26, "集合通信（TP / DP / EP）", "tb", "m"), step=0)
    f.add(text(590, 26, "PD 分离的 KV 传输", "tb", "m"), step=0)
    f.add(box(20, 40, 268, 46, "vLLM-Ascend 并行层", "c0", sub="TP / DP / EP / PD 分离"), step=1)
    f.add(box(20, 104, 268, 46, "torch.distributed（HCCL）", "cb", sub="GroupCoordinator 统一接口"), step=2)
    f.add(box(20, 168, 268, 46, "HCCL 集合通信库", "ca", sub="all_reduce / all_gather / all_to_all"), step=3)
    f.add(box(20, 232, 268, 46, "HCCS / 灵衢 UB 物理互联", "cw", sub="机内 8 卡或超节点全互联"), step=4)
    f.add(arrow(154, 86, 154, 104, "ascend-interconnect-stack", "i"), step=2)
    f.add(arrow(154, 150, 154, 168, "ascend-interconnect-stack", "i"), step=3)
    f.add(arrow(154, 214, 154, 232, "ascend-interconnect-stack", "i"), step=4)
    f.add(box(400, 40, 300, 46, "KV 分块（block）按需传输", "cp", sub="ipc / p2p / mooncake / nixl 连接器"), step=5)
    f.add(box(400, 104, 300, 46, "kv_p2p · pd_pool", "cp", sub="同机走显存 IPC，跨机走网卡 RDMA"), step=6)
    f.add(box(400, 168, 300, 46, "网卡 / UB 传输", "cw", sub="对端引擎取走后再做 prefill→decode"), step=7)
    f.add(arrow(460, 150, 460, 168, "ascend-interconnect-stack", "i"), step=7)
    f.add(text(20, 306, "源码：vllm_ascend/distributed/device_communicators/pyhccl.py 与同目录 kv_transfer/。", "ts td"), step=8)
    f.save(OUT, anim=True)


def ascend_superpod():
    f = Fig("ascend-interconnect-superpod", 720, 280, "8 卡机加 IB 与超节点的结构差别")
    f.add(text(20, 26, "8 卡机 × N 台 + IB / RoCE", "tb"), step=0)
    f.add(box(20, 44, 140, 60, "节点 A\n8×NPU", "cb", sub="HCCS fullmesh"), step=1)
    f.add(box(20, 152, 140, 60, "节点 B\n8×NPU", "cb", sub="HCCS fullmesh"), step=1)
    f.add(box(210, 96, 110, 56, "IB / RoCE\n交换机", "cw", size=12), step=2)
    f.add(elbow(160, 74, 210, 112, "ascend-interconnect-superpod", "i", "h"), step=2)
    f.add(elbow(160, 182, 210, 140, "ascend-interconnect-superpod", "i", "h"), step=2)
    f.add(text(20, 242, "跨机 = 两跳网络 + 网卡，带宽降到 400/800 Gb/s 一级", "ts td"), step=3)
    f.add(text(400, 26, "超节点：一个域内 384 / 1024 卡", "tb"), step=4)
    f.add(rect(400, 40, 300, 186, "c0", 6), step=4)
    f.add(grid(416, 52, 3, 8, 28, 22, lambda r, c: "ca", gap=4), step=5)
    f.add(text(416, 146, "全光全互联（384 卡）", "ts td"), step=5)
    f.add(text(416, 166, "统一内存编址：参数同步不序列化", "ts td"), step=6)
    f.add(text(416, 186, "Atlas 950：1024 卡 · 256 TB 全局内存", "ts td"), step=6)
    f.add(text(416, 206, "RTT 3 µs · 单卡带宽 TB 级", "ts td"), step=6)
    f.add(text(20, 266, "区别不在单卡算力，而在「跨卡通信被放进了同一个域里」。", "ts td"), step=7)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- 5. 拓扑与通信代价

def topo_model():
    f = Fig("topology-cost-model", 720, 320, "通信代价 T = α + S/B：小消息看时延，大消息看带宽")
    x0, y0, w, h = 70, 44, 600, 196
    f.add(axes(x0, y0, w, h, xticks=[(0.08, "1 KiB"), (0.35, "1 MiB"), (0.65, "64 MiB"), (0.93, "4 GiB")],
               yticks=[(0.0, "1 µs"), (0.4, "100 µs"), (0.8, "10 ms")]), step=0)
    f.add(text(20, 30, "一次集合通信的耗时（纵轴对数）", "td"), step=0)

    def ypos(frac):
        return y0 + h - frac * h

    # log5 scale: frac = log10(T_us)/5 ; 1us->0, 10us->.2, 100us->.4, 1ms->.6, 10ms->.8, 100ms->1
    nv = [(0.08, 0.0), (0.35, 0.105), (0.65, 0.435), (0.93, 0.79)]
    ib = [(0.08, 0.06), (0.35, 0.272), (0.65, 0.627), (0.93, 0.987)]
    f.add(polyline([(x0 + fx * w, ypos(fy)) for fx, fy in nv], "va"), step=1)
    f.add(polyline([(x0 + fx * w, ypos(fy)) for fx, fy in ib], "vb"), step=1)
    f.add(text(x0 + 0.40 * w, ypos(0.16) - 8, "NVLink 450 GB/s，α ≈ 1 µs", "ts tb"), step=2)
    f.add(text(x0 + 0.40 * w, ypos(0.36), "IB 50 GB/s，α ≈ 2 µs", "ts tb"), step=2)
    f.add(line(x0 + 0.08 * w, ypos(0.0), x0 + 0.20 * w, ypos(0.0), "lnd"), step=3)
    f.add(text(x0 + 0.10 * w, ypos(0.04) + 20, "小消息被 α 卡住", "ts td"), step=3)
    f.add(text(x0 + 0.68 * w, ypos(0.30), "大消息被 S/B 卡住", "ts td"), step=3)
    f.add(text(20, 282, "T = α + S/B：α 是启动时延（跳数、协议栈、软件开销），B 是有效带宽。", "ts td"), step=4)
    f.add(text(20, 304, "两条线的拐点分别是 α×B ≈ 450 KB（NVLink）与 100 KB（IB）——小于拐点时加带宽没用。", "ts td"), step=4)
    f.save(OUT, anim=True)


def topo_ring():
    f = Fig("topology-cost-ring", 720, 280, "环 all-reduce 的带宽项：环因子从 1.75 涨到 1.97 只多 12%，链路换一档慢 9 倍")
    f.add(text(20, 28, "一次 64 MiB all-reduce 的耗时：2(N−1)/N × S/B", "tb"), step=0)
    rows = [("N=8 · NVLink 450 GB/s", 0.26, "ca"), ("N=64 · NVLink 450 GB/s", 0.29, "cw"),
            ("N=8 · IB 50 GB/s", 2.35, "cb"), ("N=64 · IB 50 GB/s", 2.62, "cp")]
    scale = 430 / 2.62
    for i, (name, t, cls) in enumerate(rows):
        y = 50 + i * 38
        f.add(text(196, y + 15, name, "ts tb", "e"), step=1 + i)
        f.add(hbar_row(206, y, t * scale, 22, cls, f"{t:.2f} ms"), step=1 + i)
    f.add(text(20, 218, "环因子 2(N−1)/N：N=8 是 1.75，N=64 是 1.97，带宽项只多 12%；启动时延另计。", "ts td"), step=6)
    f.add(text(20, 242, "真正决定时间的是 B：NVLink 单向 450 GB/s 与单口 IB 50 GB/s 差 9 倍。", "ts td"), step=6)
    f.save(OUT, anim=True)


def topo_ladder():
    f = Fig("topology-cost-ladder", 720, 330, "带宽阶梯：从 HBM 到 NVMe，每下一级掉一个档")
    f.add(text(20, 26, "各层带宽量级（GB/s，条形为对数尺度示意）", "tb"), step=0)
    rows = [("HBM（单卡，H100）3.35 TB/s", 420, "c0"),
            ("NVLink 4 单向 450 GB/s", 360, "ca"),
            ("8×400G 网卡聚合 400 GB/s", 356, "cb"),
            ("PCIe 5.0 x16 63 GB/s", 275, "cw"),
            ("单口 400G IB 50 GB/s", 260, "cp"),
            ("单口 200GbE 25 GB/s", 216, "c0"),
            ("NVMe SSD ~7 GB/s", 150, "c0")]
    for i, (name, w, cls) in enumerate(rows):
        y = 44 + i * 34
        f.add(text(250, y + 15, name, "ts tb", "e"), step=1 + i)
        f.add(rect(260, y, w, 22, cls, 3), step=1 + i)
    f.add(text(20, 300, "每往下一级，带宽掉一个档；机间并行只能用最下面几级的链路。", "ts td"), step=8)
    f.add(text(20, 320, "参考：H100 SXM HBM 3.35 TB/s（NVIDIA 规格）；NVMe 为 PCIe 5.0 SSD 量级估计。", "ts td"), step=8)
    f.save(OUT, anim=True)


def topo_pd():
    f = Fig("topology-cost-pd", 720, 310, "PD 分离中 32k token 的 KV 传输时间对比")
    f.add(text(20, 26, "32k token 的 KV（4 GiB）从 prefill 节点传到 decode 节点：", "tb"), step=0)
    f.add(text(20, 46, "这段时间直接加在 TTFT 上，且不产出任何 token。", "ts td"), step=0)
    rows = [("同机 NVLink 450 GB/s", 9.5, "ca"), ("8×400G 网卡 400 GB/s", 10.7, "cb"),
            ("PCIe 5.0 63 GB/s", 68.2, "cw"), ("单口 400G 50 GB/s", 85.9, "cp"),
            ("单口 200GbE 25 GB/s", 171.8, "c0")]
    scale = 440 / 171.8
    for i, (name, t, cls) in enumerate(rows):
        y = 66 + i * 38
        f.add(text(196, y + 15, name, "ts tb", "e"), step=1 + i)
        f.add(hbar_row(206, y, max(4, t * scale), 22, cls, f"{t} ms"), step=1 + i)
    f.add(text(20, 278, "结论：跨机 PD 分离要配多网卡 / RDMA 聚合；上下文越长、KV 越大，越吃机间带宽。", "ts td"), step=6)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (nvlink_bandwidth, nvlink_crossbar, nvlink_allreduce, nvlink_domain,
               ib_stack, ib_tiers, ib_rail, ib_latency,
               pcie_gen, pcie_topology, pcie_kv_time, pcie_latency,
               ascend_hccs, ascend_planes, ascend_stack, ascend_superpod,
               topo_model, topo_ring, topo_ladder, topo_pd):
        fn()
        print("✓", fn.__name__)
