#!/usr/bin/env python3
"""生成「算力服务器」专题第二组（互联：机内与机间）的插图。

用法：python tools/make_figs_ai_servers_interconnect.py
输出：content/projects/topics/ai-servers/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (A, Fig, arrow, axes, badge, bar, box, bracket, curve, dot, frame,  # noqa: E402
                           elbow, grid, legend, line, lines, polyline, rect, text, tw)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "ai-servers" / "figs"


def hbar_row(x, y, w, h, cls, label):
    """一根带数值标签的横条。"""
    out = rect(x, y, w, h, cls, 3)
    if label:
        out += text(x + w + 8, y + h / 2 + 4, label, "ts tb")
    return out


# ---------------------------------------------------------------- 1. NVLink 与 NVSwitch

def nvlink_bandwidth():
    f = Fig("nvlink-nvswitch-bandwidth", 720, 364, "每张加速卡的双向互联带宽：PCIe 与 NVLink 各代")
    f.add(text(20, 28, "每张加速卡的双向互联带宽（GB/s，官方口径）", "tb"), step=0)
    rows = [
        ("PCIe 5.0 x16", 128, "c0", "通用总线"),
        ("NVLink 1", 160, "cb", "P100"),
        ("NVLink 2", 300, "cb", "V100"),
        ("NVLink 3", 600, "cb", "A100"),
        ("NVLink 4", 900, "cw", "H100"),
        ("NVLink 5", 1800, "ca", "B200"),
        ("NVLink 6", 3000, "cp", "Rubin"),
    ]
    scale = 430 / 3000
    for i, (name, v, cls, sub) in enumerate(rows):
        y = 50 + i * 40
        f.add(text(112, y + 16, name, "ts tb", "e"), step=1 + i)
        f.add(hbar_row(122, y, max(4, v * scale), 22, cls, f"{v} GB/s"), step=1 + i)
        f.add(text(122 + v * scale + 94, y + 16, sub, "ts td"), step=1 + i)
    f.add(text(20, 346, "双向为发送与接收合计。PCIe 为单个 x16 端口，NVLink 取代表配置的单卡链路总和。",
               "ts td"), step=8)
    f.save(OUT, anim=True)


def nvlink_crossbar():
    f = Fig("nvlink-nvswitch-crossbar", 720, 270, "没有 NVSwitch 的点对点直连与有 NVSwitch 的全交叉开关")
    f.add(text(20, 28, "示例一：四卡线形直连", "tb"), step=0)
    for i in range(4):
        x = 20 + i * 84
        f.add(box(x, 48, 64, 40, f"GPU{i}", "cb"), step=1)
        if i:
            f.add(arrow(x - 20, 68, x - 2, 68, "nvlink-nvswitch-crossbar", "i"), step=2)
    f.add(text(20, 112, "GPU0 → GPU3 要经过 3 跳", "ts td"), step=3)
    f.add(text(20, 130, "需要程序或通信库安排中间转发", "ts td"), step=3)
    f.add(text(380, 28, "示例二：经 NVSwitch 互联", "tb"), step=4)
    for i in range(4):
        x = 384 + i * 76
        f.add(box(x, 48, 64, 40, f"GPU{i}", "cb"), step=5)
        f.add(line(x + 32, 88, x + 32, 140, "ln"), step=6)
    f.add(rect(384, 140, 304, 40, "cw", 5) + text(536, 165, "NVSwitch 交叉开关", "tb", "m"), step=6)
    f.add(text(384, 206, "每张卡上的多条流共享端口", "ts td"), step=7)
    f.add(text(384, 224, "HGX H100 八卡双向截面 3.6 TB/s", "ts td"), step=7)
    f.add(text(20, 256, "七张卡同时发给同一张卡，各流都要分享接收端 450 GB/s 的理想上限。", "ts td"), step=8)
    f.save(OUT, anim=True)


def nvlink_allreduce():
    f = Fig("nvlink-nvswitch-allreduce", 720, 300, "一次 64 MiB 的 all-reduce 在三条链路上分别要多久")
    f.add(text(20, 28, "一次 64 MiB all-reduce 的理想传输项（8 卡环，1.75 × S / B）", "tb"), step=0)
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
    f.add(text(20, 266, "忽略固定延迟、协议损耗与共享链路竞争。实际集合算法可能改变每卡传输量。", "ts ta"), step=6)
    f.save(OUT, anim=True)


def nvlink_domain():
    f = Fig("nvlink-nvswitch-domain", 720, 240, "NVLink 域的三种规模：8 卡、72 卡、256 卡")
    f.add(text(20, 28, "NVLink 域的规模：从一台机器到一个机柜，再到一个集群分区", "tb"), step=0)
    f.add(box(20, 48, 150, 76, "8 卡机内\nHGX H100", "cb", sub="NVLink 4 · 900 GB/s/卡"), step=1)
    f.add(box(232, 48, 240, 76, "72 卡一整柜\nGB200 NVL72", "cw", sub="NVLink 5 · 1.8 TB/s/卡 · 130 TB/s"), step=2)
    f.add(box(534, 48, 166, 76, "256 卡\nNVLink Switch System", "ca", sub="H100 · 57.6 TB/s 全互联"), step=3)
    f.add(arrow(170, 86, 230, 86, "nvlink-nvswitch-domain", "i"), step=4)
    f.add(arrow(472, 86, 532, 86, "nvlink-nvswitch-domain", "i"), step=4)
    f.add(text(20, 164, "8 卡配置标单卡双向带宽，72 卡列单卡和整柜值。256 卡列厂商给出的 all-to-all 带宽。", "ts td"), step=5)
    f.add(text(20, 186, "上图对比可连通规模。统计范围、方向与操作不同，不能直接用三个数字给单流速度排名。", "ts td"), step=5)
    f.add(text(20, 222, "来源：NVIDIA HGX H100 博客、GB200 NVL72 产品页、第三代 NVSwitch 博客。", "ts td"), step=6)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- 2. InfiniBand 与 RoCE

def ib_stack():
    f = Fig("infiniband-roce-stack", 720, 300, "InfiniBand 与 RoCEv2 的协议栈对比")
    f.add(text(140, 26, "InfiniBand", "tb", "m"), step=0)
    f.add(text(490, 26, "RoCEv2", "tb", "m"), step=0)
    left = [("应用与集合库（NCCL / HCCL）", "c0"), ("RC 可靠连接 / UD 不可靠数据报", "cb"),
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
    f.add(text(20, 286, "先确认有损或无损配置，再检查 ECN、丢弃、重传和已启用的 PFC。", "ts td"), step=6)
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
    f.add(text(20, 248, "NDR：Quantum-2（64 口 × 400G）；XDR：Quantum-X800 Q3400（144 口 × 800G，115.2 Tb/s 单向合计）。", "ts td"), step=5)
    f.save(OUT, anim=True)


def ib_rail():
    f = Fig("infiniband-roce-rail", 720, 310, "两个节点之间的四条 rail")
    f.add(text(20, 25, "同号网口连接同一台交换机，按物理路径核对流量", "tb"), step=0)
    f.add(frame(20, 42, 204, 202, "节点 A") + frame(496, 42, 204, 202, "节点 B"), step=0)
    for i in range(4):
        y = 75 + i * 42
        for x, lab, cls in [(34, "GPU", "cb"), (132, "NIC", "cw"), (512, "NIC", "cw"), (610, "GPU", "cb")]:
            f.add(box(x, y, 76, 30, f"{lab} {i}", cls), step=i+1)
        for a, b in [(110, 132), (208, 280), (440, 512), (588, 610)]:
            f.add(line(a, y+15, b, y+15, "ln"), step=i+1)
        f.add(box(280, y, 160, 30, f"Rail {i} 交换机", "ca"), step=i+1)
    f.add(text(20, 270, "图中只画接入层。跨 rail 是否需要上行与汇聚，取决于现场布线。", "ts td"), step=5)
    f.add(text(20, 292, "同一时窗分别记录各个端口的收、发字节和排队，不用全机总量代替最忙端口。", "ts td"), step=5)
    f.save(OUT, anim=True)


def ib_latency():
    f = Fig("infiniband-roce-latency", 720, 264, "单个通信步骤的固定开销如何累积")
    f.add(text(20, 26, "16 卡环，每层两次归约，80 层共 4800 个通信步骤", "tb"), step=0)
    for i, (alpha, cls) in enumerate([(1, "ca"), (3, "cb"), (5, "cw")]):
        y = 50 + i*46
        t = alpha*4800/1000
        f.add(text(148, y+17, f"每步 {alpha} µs", "ts tb", "e") +
              hbar_row(170, y, 18*t, 24, cls, f"{t:g} ms"), step=i+1)
    f.add(text(20, 213, "只计算固定开销，忽略传输项、分层算法与重叠。每步多 1 µs，总共多 4.8 ms。", "ts td"), step=4)
    f.add(text(20, 238, "三个档位为假设。交换机单跳时延或主机往返时间不能直接替代通信步骤耗时。", "ts td"), step=4)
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
    f.add(text(20, 278, "Gen5 扣编码约 63 GB/s。Gen6 的 TLP 区约 118 GB/s，仍含包头。", "ts td"), step=6)
    f.save(OUT, anim=True)


def pcie_topology():
    f = Fig("pcie-cxl-topology", 720, 332, "同一交换机下的设备与主机上的 CXL 端口")
    f.add(text(20, 26, "示例拓扑。按传输对象检查是否经过主机上行", "tb"), step=0)
    f.add(box(126, 50, 290, 44, "CPU 与主机 DRAM", "cb"), step=0)
    f.add(line(416, 72, 526, 72, "ln") + text(471, 64, "CXL.mem", "ts td", "m")
          + box(526, 50, 168, 44, "CXL 内存扩展", "cp"), step=1)
    f.add(line(271, 94, 271, 144, "ln") + text(288, 124, "PCIe 上行", "ts td")
          + box(46, 144, 450, 36, "PCIe 交换机", "cw"), step=2)
    for i, (lab, cls) in enumerate([("GPU", "cb"), ("网卡", "ca"), ("NVMe", "c0")]):
        x = 46 + 160*i
        f.add(line(x+65, 180, x+65, 212, "ln") + box(x, 212, 130, 40, lab, cls), step=3)
    f.add(lines(522, 162, ["允许 P2P 时", "网卡可经交换机", "直接访问已注册的", "GPU 显存。"], "ts td", "", 20), step=4)
    f.add(text(20, 286, "主机暂存的冷启动会占用上行。网卡与 GPU 直接传输时，事务可能留在交换机内。", "ts td"), step=5)
    f.add(text(20, 310, "内存扩展接在主机的 CXL 端口上。普通 PCIe 交换机不自动提供 CXL.mem。", "ts td"), step=5)
    f.save(OUT, anim=True)


def pcie_kv_time():
    f = Fig("pcie-cxl-kv-time", 720, 280, "把 4 GiB 的 KV 搬到下一层要多久")
    f.add(text(20, 28, "4 GiB 的单段时间下界（32768 个位置，8 个 KV 头，头宽 128，32 层，fp16）", "tb"), step=0)
    rows = [("HBM 内读一遍 3.35 TB/s", 1.3, "c0"), ("NVLink 4 450 GB/s", 9.5, "ca"),
            ("8×400G 网卡 400 GB/s", 10.7, "cb"), ("PCIe 5.0 x16 63 GB/s", 68.2, "cw"),
            ("单口 400G 50 GB/s", 85.9, "cp")]
    scale = 420 / 85.9
    for i, (name, t, cls) in enumerate(rows):
        y = 52 + i * 38
        f.add(text(190, y + 15, name, "ts tb", "e"), step=1 + i)
        f.add(hbar_row(200, y, max(4, t * scale), 22, cls, f"{t} ms"), step=1 + i)
    f.add(text(20, 252, "网口均衡且路径独立时才可聚合。共同经过一条 63 GB/s 入口，至少约 68.2 ms。", "ts td"), step=6)
    f.save(OUT, anim=True)


def pcie_latency():
    f = Fig("pcie-cxl-latency", 720, 266, "相同目标下的延迟与在途访问数")
    f.add(text(20, 28, "目标 16 GB/s，每次取 64 B，假设访问彼此独立", "tb"), step=0)
    for i, (lat, cls) in enumerate([(100, "cb"), (300, "cw")]):
        y = 52 + i*60
        count = 16*lat//64
        f.add(text(152, y+19, f"往返 {lat} ns", "ts tb", "e") +
              hbar_row(178, y, count*5, 26, cls, f"{count} 个在途"), step=1+i)
    f.add(text(20, 188, "所需平均在途数 = 每秒字节数 × 单次往返秒数 ÷ 每次访问字节数。", "ts td"), step=3)
    f.add(text(20, 212, "当往返 300 ns、同时只允许 25 个在途时，按延迟推得的带宽上限约为 5.33 GB/s。", "ts td"), step=3)
    f.add(text(20, 236, "示例仅做灵敏度分析。实际还要取路径带宽上限与内存能力的较小值。", "ts td"), step=4)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- 4. 昇腾互联

def ascend_hccs():
    f = Fig("ascend-interconnect-hccs", 720, 330, "昇腾卡间互联带宽与 NVIDIA NVLink 的对照")
    f.add(text(20, 26, "昇腾：卡间互联带宽（GB/s，双向）", "tb"), step=0)
    top = [("昇腾 A2 · HCCS Fullmesh", 392, "cb"), ("昇腾 A3 · D2D 1:1 无收敛", 784, "cw"),
           ("昇腾 384 超节点 · UB（双向）", 784, "ca")]
    scale = 370 / 1800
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
    f = Fig("topology-cost-model", 720, 336, "单次点对点耗时的固定项与传输项")
    x0, y0, w, h = 72, 58, 592, 192
    f.add(text(20, 24, "单次点对点传输，T = α + S/B，两轴均为对数刻度", "tb"), step=0)
    f.add(axes(x0, y0, w, h,
               xticks=[((e-10)/22, lab) for e, lab in [(10, "1 KiB"), (15, "32 KiB"), (20, "1 MiB"), (26, "64 MiB"), (32, "4 GiB")]],
               yticks=[(k/5, t) for k, t in enumerate(["1 µs", "10 µs", "100 µs", "1 ms", "10 ms", "100 ms"])]), step=0)
    def pos(s, alpha, gbps):
        us = alpha + s/(gbps*1000)
        return x0+w*(math.log2(s)-10)/22, y0+h*(1-math.log10(us)/5)
    for i, (label, alpha, gbps, cls) in enumerate([("NVLink", 1, 450, "va"), ("IB", 2, 50, "vb")]):
        pts = [pos(2**(10+k/8), alpha, gbps) for k in range(177)]
        f.add(polyline(pts, cls), step=i+1)
        x,y=pos(gbps*1000*alpha, alpha, gbps)
        f.add(dot(x,y,r=4), step=i+1)
        top = 84 + 24*i
        f.add(line(98,top,130,top,cls) + text(142,top+4,f"{label} {gbps} GB/s，α = {alpha} µs", "ts td"), step=i+1)
    f.add(text(20, 298, "标记点 S = αB。NVLink 在 450 KB 处为 2 µs，IB 在 100 KB 处为 4 µs。", "ts td"), step=3)
    f.add(text(20, 320, "均为教学输入。环形归约把每步消息切成 S/N，不能直接拿本图查整次调用。", "ts td"), step=3)
    f.save(OUT, anim=True)


def topo_ring():
    f = Fig("topology-cost-ring", 720, 280, "环 all-reduce 的带宽项：环因子从 1.75 涨到 1.97 只多 12.5%，链路换一档慢 9 倍")
    f.add(text(20, 28, "一次 64 MiB all-reduce 的传输项：2(N−1)/N × S/B", "tb"), step=0)
    rows = [("N=8 · NVLink 450 GB/s", 0.26, "ca"), ("N=64 · NVLink 450 GB/s", 0.29, "cw"),
            ("N=8 · IB 50 GB/s", 2.35, "cb"), ("N=64 · IB 50 GB/s", 2.64, "cp")]
    scale = 408 / 2.64
    for i, (name, t, cls) in enumerate(rows):
        y = 50 + i * 38
        f.add(text(196, y + 15, name, "ts tb", "e"), step=1 + i)
        f.add(hbar_row(206, y, t * scale, 22, cls, f"{t:.2f} ms"), step=1 + i)
    f.add(text(20, 218, "环因子 2(N−1)/N：N=8 是 1.75，N=64 是 1.97，带宽项只多 12.5%；启动时延另计。", "ts td"), step=6)
    f.add(text(20, 242, "同样一次调用，8 卡时固定项计 14 步，64 卡时要计 126 步。", "ts td"), step=6)
    f.save(OUT, anim=True)


def topo_ladder():
    f = Fig("topology-cost-ladder", 720, 330, "带宽阶梯：规格、单机聚合与存储速率假设")
    f.add(text(20, 26, "单向带宽比较，条长按以 1 GB/s 为起点的对数刻度绘制", "tb"), step=0)
    rows = [("HBM（单卡，H100）3.35 TB/s", 3350, "c0"),
            ("NVLink 4 单向 450 GB/s", 450, "ca"),
            ("8×400G 网卡聚合 400 GB/s", 400, "cb"),
            ("PCIe 5.0 x16 63 GB/s", 63, "cw"),
            ("单口 400G IB 50 GB/s", 50, "cp"),
            ("单口 200GbE 25 GB/s", 25, "c0"),
            ("NVMe SSD ~7 GB/s", 7, "c0")]
    for i, (name, gbps, cls) in enumerate(rows):
        w = 420 * math.log(gbps) / math.log(3350)
        y = 44 + i * 34
        f.add(text(250, y + 15, name, "ts tb", "e"), step=1 + i)
        f.add(rect(260, y, w, 22, cls, 3), step=1 + i)
    f.add(text(20, 300, "八口聚合是整机条件，单卡上限要按实际路径的最窄共享段计算。", "ts td"), step=8)
    f.add(text(20, 320, "参考：H100 SXM HBM 3.35 TB/s（NVIDIA 规格）；NVMe 为假设的持续读带宽。", "ts td"), step=8)
    f.save(OUT, anim=True)


def topo_pd():
    f = Fig("topology-cost-pd", 720, 310, "PD 分离中 32k token 的 KV 传输时间对比")
    f.add(text(20, 26, "32k token 的 KV（4 GiB）从 prefill 节点传到 decode 节点：", "tb"), step=0)
    f.add(text(20, 46, "以下只计带宽项。首段在交接前已经发出时，未重叠的等待会推迟后续段。", "ts td"), step=0)
    rows = [("同机 NVLink 450 GB/s", 9.5, "ca"), ("8×400G 网卡 400 GB/s", 10.7, "cb"),
            ("PCIe 5.0 63 GB/s", 68.2, "cw"), ("单口 400G 50 GB/s", 85.9, "cp"),
            ("单口 200GbE 25 GB/s", 171.8, "c0")]
    scale = 410 / 171.8
    for i, (name, t, cls) in enumerate(rows):
        y = 66 + i * 38
        f.add(text(196, y + 15, name, "ts tb", "e"), step=1 + i)
        f.add(hbar_row(206, y, max(4, t * scale), 22, cls, f"{t} ms"), step=1 + i)
    f.add(text(20, 278, "八口聚合要求各路均衡且没有共享瓶颈。实际单流时间还受排队、握手和重试影响。", "ts td"), step=6)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (nvlink_bandwidth, nvlink_crossbar, nvlink_allreduce, nvlink_domain,
               ib_stack, ib_tiers, ib_rail, ib_latency,
               pcie_gen, pcie_topology, pcie_kv_time, pcie_latency,
               ascend_hccs, ascend_planes, ascend_stack, ascend_superpod,
               topo_model, topo_ring, topo_ladder, topo_pd):
        fn()
        print("✓", fn.__name__)
