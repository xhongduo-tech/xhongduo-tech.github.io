#!/usr/bin/env python3
"""生成「算力服务器」专题第一组（一台服务器里有什么）的插图。

用法：python tools/make_figs_ai_servers_anatomy.py
输出：content/projects/topics/ai-servers/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (A, Fig, arrow, axes, badge, bar, box, bracket, curve, dot, elbow, frame,  # noqa: E402
                           grid, legend, line, lines, polyline, rect, text, tw)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "ai-servers" / "figs"


# ---------------------------------------------------------------- server-anatomy

def server_anatomy_blueprint():
    f = Fig("server-anatomy-blueprint", 720, 432, "一台 4U 8 卡 GPU 服务器里的部件与分工")
    f.add(text(20, 26, "一台 4U 8-GPU 服务器的部件布局（以 HGX H100/H200 整机为例）", "tb"), step=0)
    f.add(frame(20, 42, 680, 244, "4U 机箱"), step=0)
    f.add(frame(34, 58, 374, 216, "8-GPU 基板（SXM）"), step=1)
    for r in range(2):
        for c in range(4):
            i = r * 4 + c
            x = 46 + c * 88
            y = 82 + r * 70
            f.add(box(x, y, 78, 44, f"GPU {i}", "ca", sub="HBM3e", size=12), step=1)
    f.add(box(46, 226, 342, 36, "NVSwitch 基板：卡间数据不走 PCIe", "cp", size=12), step=2)
    f.add(box(424, 64, 130, 52, "CPU 0", "cb", sub="8480C · 56 核"), step=3)
    f.add(box(424, 124, 130, 52, "CPU 1", "cb", sub="8480C · 56 核"), step=3)
    f.add(box(562, 64, 126, 112, "32×DIMM\n2 TB DDR5", "cw", sub="每路 8 通道", size=12), step=4)
    f.add(arrow(408, 92, 422, 92, "server-anatomy-blueprint", "i"), step=3)
    f.add(arrow(408, 152, 422, 152, "server-anatomy-blueprint", "i"), step=3)
    f.add(arrow(562, 120, 556, 120, "server-anatomy-blueprint", "i"), step=4)
    f.add(text(488, 200, "CPU↔GPU：PCIe Gen5 ×16", "ts td", "m"), step=3)
    f.add(box(34, 304, 196, 50, "8×3.84 TB NVMe", "c0", sub="数据盘，RAID 0"), step=5)
    f.add(box(244, 304, 232, 50, "4×OSFP 集群卡 + 2×双口", "cp", sub="8 路 ConnectX-7，每路 400G", size=12), step=5)
    f.add(box(490, 304, 198, 50, "6×PSU（4+2 冗余）", "c0", sub="风道与风扇墙"), step=5)
    f.add(text(20, 382, "数据通路：NVMe / 对象存储 → 主机内存 → PCIe → 显存；CPU 做分词、调度与内核发射；", "ts td"), step=6)
    f.add(text(20, 404, "GPU 只做前向计算；NVSwitch 只在张量并行等卡间通信时参与。", "ts td"), step=6)
    f.save(OUT, anim=True)


def server_anatomy_request_path():
    f = Fig("server-anatomy-request-path", 720, 360, "一条推理请求经过哪些部件")
    f.add(text(20, 26, "一条推理请求穿过部件的顺序，以及每段由谁负责", "tb"), step=0)
    stages = [
        ("请求到达", "网卡 → CPU", "c0", ["收包、排队", "KB 级数据"]),
        ("① 分词", "CPU tokenizer", "cb", ["CPU 单核", "计入首字延迟"]),
        ("② 预填充", "GPU 一次前向", "ca", ["读全部权重", "算力受限"]),
        ("③ 解码循环", "GPU 每步 1 token", "ca", ["权重+KV 全读", "带宽受限"]),
        ("④ 去分词", "CPU 增量拼文本", "cb", ["逐 token 拼回", "文本"]),
        ("⑤ 流式返回", "CPU → 网卡", "c0", ["分块回传", "延迟敏感"]),
    ]
    widths = [100, 100, 100, 112, 100, 100]  # ③ 的副标题较长，单独加宽
    x = 20
    for i, ((t, s, cls, notes), w) in enumerate(zip(stages, widths)):
        f.add(box(x, 54, w, 52, t, cls, sub=s, size=12), step=i)
        f.add(lines(x + 2, 132, notes, "ts td", ""), step=i)
        if i:
            f.add(arrow(x - 10, 80, x - 2, 80, "server-anatomy-request-path", "i"), step=i)
        x += w + 12
    f.add(rect(20, 180, 680, 30, "c0", 4), step=6)
    f.add(text(32, 200, "PCIe 热路径：只上行 token id、下行采样结果（每步几十字节），不是瓶颈", "ts td"), step=6)
    f.add(rect(20, 218, 680, 30, "c0", 4), step=7)
    f.add(text(32, 238, "主机内存：启动时权重加载、运行时分词/去分词、CPU 侧调度器；卸载时还存放权重或 KV", "ts td"), step=7)
    f.add(text(20, 280, "读法：占住 GPU 时间轴的是预填充与解码；CPU 的工作量极小，但卡在关键路径的起点和终点。", "ts td"), step=8)
    f.add(text(20, 306, "vLLM 对应：input_processor.py（分词）、output_processor.py 与 detokenizer.py（去分词）。", "ts td"), step=8)
    f.save(OUT, anim=True)


def server_anatomy_memory_ladder():
    f = Fig("server-anatomy-memory-ladder", 720, 400, "显存、主机内存、PCIe、SSD 的带宽阶梯")
    f.add(text(20, 26, "同一份数据放在不同层级：带宽每降一档，搬运时间就多一个量级", "tb"), step=0)
    rows = [
        ("HBM3e（H200 单卡）", 4800, "4.8 TB/s", "ca"),
        ("NVLink-C2C（Grace）", 900, "900 GB/s", "cp"),
        ("双路 DDR5-4800（量级）", 614, "614 GB/s", "cw"),
        ("Grace LPDDR5X", 500, "500 GB/s", "cw"),
        ("单路 DDR5-4800（8 通道）", 307, "307 GB/s", "cw"),
        ("PCIe 5.0 x16（单向）", 63, "63 GB/s", "cb"),
        ("400G 网卡", 50, "50 GB/s", "cp"),
        ("NVMe SSD（Gen4 单盘）", 7, "7 GB/s", "c0"),
    ]
    import math
    for i, (lab, gbs, val, cls) in enumerate(rows):
        y = 58 + i * 34
        f.add(text(20, y + 15, lab, "ts td"), step=1)
        w = 30 + (math.log10(gbs) - 0.7) * 140
        f.add(rect(184, y, w, 22, cls, 3), step=1 + i)
        if w > 120:
            f.add(text(184 + w - 8, y + 15, val, "ts tb", "e"), step=1 + i)
        else:
            f.add(text(184 + w + 8, y + 15, val, "ts tb"), step=1 + i)
    f.add(text(20, 354, "口径：HBM3e 4.8 TB/s（H200）、Grace LPDDR5X 500 GB/s、EPYC 12 通道 DDR5-4800 460.8 GB/s、", "ts td"), step=9)
    f.add(text(20, 376, "PCIe 5.0 x16 单向约 63 GB/s、NVMe 单盘约 7 GB/s（量级）。对数刻度：每条长度约差 10 倍。", "ts td"), step=9)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- accelerator-card

def accelerator_card_hbm_stack():
    f = Fig("accelerator-card-hbm-stack", 720, 386, "HBM 堆叠与 1024 位宽总线")
    f.add(text(20, 26, "HBM：把显存竖起来堆，再把每栈总线拉到 1024 位", "tb"), step=0)
    for i in range(8):
        f.add(rect(70, 62 + i * 21, 160, 16, "cb", 2), step=1 + i // 4)
    f.add(rect(70, 232, 160, 18, "cp", 2), step=3)
    f.add(text(250, 150, "8 层 DRAM", "ts td"), step=3)
    f.add(text(250, 172, "TSV 垂直互连", "ts td"), step=3)
    f.add(text(250, 194, "每层 3 GB", "ts td"), step=3)
    f.add(rect(54, 258, 192, 16, "cw", 2), step=4)
    f.add(text(150, 290, "硅中介层（2.5D 封装）", "ts td", "m"), step=4)
    f.add(rect(54, 300, 192, 14, "c0", 2), step=4)
    f.add(text(150, 334, "单栈 = 24 GB，总线宽 1024 bit", "ts td", "m"), step=4)
    f.add(text(370, 62, "一栈带宽 = 1024 bit × 引脚速率 ÷ 8", "tb"), step=5)
    f.add(text(370, 98, "H100：5 栈 × 16 GB，3.35 TB/s → 5.2 Gb/s/引脚", "ts td"), step=5)
    f.add(text(370, 126, "H200：6 栈 × 24 GB，4.8 TB/s → 6.25 Gb/s/引脚", "ts td"), step=6)
    f.add(text(370, 154, "B200：8 栈 × 24 GB，8.0 TB/s → 7.8 Gb/s/引脚", "ts td"), step=7)
    f.add(text(370, 182, "昇腾 910B：64 GB，1.6 TB/s（封装构成未公开）", "ts td"), step=7)
    f.add(frame(370, 204, 322, 98, "代价"), step=8)
    f.add(lines(382, 236, ["· 每栈 1024 bit 必须靠硅中介层走线", "· 8 层 TSV 堆叠，任何一层坏则整栈报废", "· 同容量比 GDDR 贵得多（量级估计）"], "ts td", ""), step=8)
    f.add(text(20, 362, "读法：带宽 = 位宽 × 引脚速率。HBM 用 1024 位/栈的宽度换 TB/s 级带宽，代价在封装与良率。", "ts td"), step=9)
    f.save(OUT, anim=True)


def accelerator_card_form_factors():
    f = Fig("accelerator-card-form-factors", 720, 384, "SXM、PCIe 与 OAM 三种板卡形态对比")
    f.add(text(20, 26, "三种板卡形态：卡间互联、单卡功耗与机箱高度由形态决定", "tb"), step=0)
    cols = [
        (20, "SXM（HGX 基板）", "8×GPU 同板", "ca",
         ["互联：NVLink", "  H100 900 GB/s", "  B200 1.8 TB/s", "功耗：700W（H100 SXM）", "  ~1 kW（B200 可配）", "形态：4U，风冷或液冷", "主机口：PCIe Gen5 ×16"]),
        (252, "PCIe 标卡", "单卡直插", "cb",
         ["互联：PCIe 5.0 x16", "  单向约 63 GB/s", "  可加 NVLink 桥接", "功耗：350W（H100 PCIe）", "  600W（H200 NVL）", "形态：双槽被动散热", "适合：单卡或少卡推理"]),
        (484, "OAM / 昇腾 8 卡模组", "8×NPU 模组", "cw",
         ["互联：HCCS 7 链路", "  每卡最大 392 GB/s", "功耗：400W（910B）", "显存：64 GB，1.6 TB/s", "形态：4U 风冷（800I A2）", "主机口：PCIe 4.0 x16", "组网：8×200GE 直出"]),
    ]
    for i, (x, title, head, cls, rows) in enumerate(cols):
        f.add(frame(x, 44, 214, 244, title), step=1 + i)
        f.add(box(x + 14, 78, 186, 42, head, cls, size=12), step=1 + i)
        f.add(lines(x + 16, 146, rows, "ts td", ""), step=1 + i)
    f.add(text(20, 318, "读法：形态决定了卡间互联带宽、单卡能给的功耗、机箱要用多高（2U 还是 4U）。", "ts td"), step=4)
    f.add(text(20, 344, "来源：NVIDIA HGX 文档与 NVLink 页、昇腾 Atlas 800I A2 / 800T A2 规格；H100 PCIe 350W 为 NVIDIA 资料标称值。", "ts td"), step=4)
    f.save(OUT, anim=True)


def accelerator_card_power_ladder():
    f = Fig("accelerator-card-power-ladder", 720, 384, "单卡功耗阶梯与散热方式")
    f.add(text(20, 26, "单卡功耗一路抬升，散热方式跟着改变", "tb"), step=0)
    rows = [
        ("H100 PCIe 标卡", 350, "350W", "c0"),
        ("昇腾 910B", 400, "400W", "cw"),
        ("H200 NVL（双槽风冷）", 600, "600W", "cb"),
        ("H100 SXM（标称）", 700, "700W", "ca"),
        ("B200（HGX 可配）", 1000, "1 kW", "ca"),
        ("GB200 NVL72 折合每卡位", 1667, "~1.67 kW", "cp"),
    ]
    for i, (lab, w, val, cls) in enumerate(rows):
        y = 58 + i * 36
        f.add(text(20, y + 16, lab, "ts td"), step=1)
        bw = 40 + w * 0.26
        f.add(rect(212, y, bw, 24, cls, 3), step=1 + i)
        if bw > 90:
            f.add(text(212 + bw - 8, y + 16, val, "ts tb", "e"), step=1 + i)
        else:
            f.add(text(212 + bw + 8, y + 16, val, "ts tb"), step=1 + i)
    f.add(legend(20, 318, [("c0", "风冷标卡"), ("cw", "风冷 4U"), ("cb", "风冷 NVL"), ("ca", "风冷或液冷"), ("cp", "液冷")], gap=130), step=8)
    f.add(text(20, 348, "读法：350W 到 1kW 是 3 倍；GB200 NVL72 用 120 kW ÷ 72 卡折算，每卡位约 1.67 kW（含 CPU 与交换机分摊）。", "ts td"), step=8)
    f.add(text(20, 370, "口径：单卡数字多为最大板卡功耗（TGP/TDP）标称值；H100 SXM 700W 为 NVIDIA 产品资料标称，未在官方页表格逐项复核。", "ts td"), step=8)
    f.save(OUT, anim=True)


def accelerator_card_bandwidth_capacity():
    f = Fig("accelerator-card-bandwidth-capacity", 720, 348, "容量与带宽要一起看：GB/s 每 GB")
    f.add(text(20, 26, "容量与带宽要一起看：每 GB 显存每秒能被扫几遍", "tb"), step=0)
    f.add(text(196, 56, "容量（GB）", "ts td"), step=1)
    f.add(text(440, 56, "带宽（TB/s）", "ts td"), step=1)
    f.add(text(706, 56, "GB/s 每 GB", "ts td", "e"), step=1)
    rows = [
        ("H100 SXM", 80, 3.35, 41.9, "ca"),
        ("H200 SXM", 141, 4.8, 34.0, "ca"),
        ("B200 SXM", 180, 8.0, 44.4, "ca"),
        ("昇腾 910B", 64, 1.6, 25.0, "cw"),
    ]
    for i, (lab, cap, bw, ratio, cls) in enumerate(rows):
        y = 72 + i * 50
        f.add(text(20, y + 17, lab, "ts tb"), step=1 + i)
        f.add(rect(196, y, cap * 0.95, 24, cls, 3), step=1 + i)
        f.add(text(196 + cap * 0.95 - 6, y + 17, f"{cap} GB", "ts tb", "e"), step=1 + i)
        f.add(rect(440, y, bw * 22, 24, cls, 3), step=1 + i)
        f.add(text(440 + bw * 22 - 6, y + 17, f"{bw} TB/s", "ts tb", "e"), step=1 + i)
        f.add(text(706, y + 17, f"{ratio:.1f}", "ts td", "e"), step=1 + i)
    f.add(text(20, 296, "读法：H200 容量比 H100 大 76%，带宽只大 43%，比值反而更低——换来的是装得下更长上下文。", "ts td"), step=6)
    f.add(text(20, 322, "B200 把比值拉回 44 GB/s per GB：容量与带宽一起翻倍，解码上限才跟着抬。910B 的比值最低（25）。", "ts td"), step=6)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- host-cpu-mem

def host_cpu_mem_cpu_role():
    f = Fig("host-cpu-mem-cpu-role", 720, 364, "一次请求里 CPU 与 GPU 的分工")
    f.add(text(20, 26, "一次请求里 CPU 与 GPU 各做什么（时间轴示意，非按比例）", "tb"), step=0)
    f.add(text(20, 72, "CPU 前端", "ts tb"), step=1)
    f.add(text(20, 208, "GPU 执行", "ts tb"), step=1)
    f.add(box(150, 50, 86, 44, "① 分词", "cb", sub="单核为主", size=12), step=1)
    f.add(box(244, 50, 100, 44, "② 调度发射", "cb", sub="EngineCore", size=12), step=2)
    f.add(box(520, 50, 100, 44, "⑥ 去分词", "cb", sub="增量拼文本", size=12), step=3)
    f.add(box(628, 50, 72, 44, "⑦ 回传", "c0", sub="流式", size=12), step=3)
    f.add(arrow(238, 72, 242, 72, "host-cpu-mem-cpu-role", "i"), step=2)
    f.add(box(340, 128, 112, 30, "token id 上行", "c0", size=12), step=4)
    f.add(box(600, 128, 100, 30, "采样结果下行", "c0", size=12), step=4)
    f.add(text(20, 148, "PCIe", "ts tb"), step=4)
    f.add(box(340, 184, 110, 44, "④ 预填充", "ca", sub="读全部权重", size=12), step=4)
    f.add(box(462, 184, 138, 44, "⑤ 解码循环 ×N", "ca", sub="权重 + KV", size=12), step=5)
    f.add(arrow(300, 94, 372, 182, "host-cpu-mem-cpu-role", "i", "lnd"), step=4)
    f.add(arrow(452, 208, 460, 208, "host-cpu-mem-cpu-role", "i"), step=5)
    f.add(arrow(600, 184, 566, 104, "host-cpu-mem-cpu-role", "i", "lnd"), step=5)
    f.add(arrow(600, 128, 566, 104, "host-cpu-mem-cpu-role", "i", "lnd"), step=5)
    f.add(text(20, 262, "CPU 在关键路径上的三段：分词、调度发射、去分词；都落在 CPU 单核与进程间通信上。", "ts td"), step=6)
    f.add(text(20, 290, "vLLM：分词在 vllm/v1/engine/input_processor.py，去分词在 output_processor.py；", "ts td"), step=6)
    f.add(text(20, 314, "采样本身在 GPU 上（vllm/v1/worker/gpu/sample/sampler.py），不占 CPU。", "ts td"), step=6)
    f.add(text(20, 342, "读法：GPU 之外的工作量很小，但它决定首字延迟、请求吞吐上限和每步的发射开销。", "ts td"), step=6)
    f.save(OUT, anim=True)


def host_cpu_mem_bandwidth_ladder():
    f = Fig("host-cpu-mem-bandwidth-ladder", 720, 400, "主机内存带宽在存储层级里的位置")
    f.add(text(20, 26, "主机内存带宽在存储层级里的位置：比 HBM 慢约 8 倍，比 PCIe 快约 7 倍", "tb"), step=0)
    rows = [
        ("HBM3e（H200 单卡）", 4800, "4.8 TB/s", "ca"),
        ("NVLink-C2C（Grace）", 900, "900 GB/s", "cp"),
        ("双路 DDR5-4800（2×8 通道）", 614, "614 GB/s", "cw"),
        ("Grace LPDDR5X", 500, "500 GB/s", "cw"),
        ("EPYC 12 通道 DDR5-4800", 461, "461 GB/s", "cw"),
        ("PCIe 5.0 x16（单向）", 63, "63 GB/s", "cb"),
        ("PCIe 4.0 x16（单向）", 32, "32 GB/s", "cb"),
        ("NVMe SSD（Gen4 单盘）", 7, "7 GB/s", "c0"),
    ]
    import math
    for i, (lab, gbs, val, cls) in enumerate(rows):
        y = 56 + i * 34
        f.add(text(20, y + 15, lab, "ts td"), step=1)
        w = 30 + (math.log10(gbs) - 0.7) * 140
        f.add(rect(192, y, w, 22, cls, 3), step=1 + i)
        if w > 120:
            f.add(text(192 + w - 8, y + 15, val, "ts tb", "e"), step=1 + i)
        else:
            f.add(text(192 + w + 8, y + 15, val, "ts tb"), step=1 + i)
    f.add(text(20, 354, "口径：DDR5 每通道 64 bit × 4.8 GT/s = 38.4 GB/s；8 通道 307 GB/s，12 通道 461 GB/s（AMD EPYC 规格页）。", "ts td"), step=9)
    f.add(text(20, 378, "Grace：72 核 Neoverse V2，LPDDR5X 最高 500 GB/s；Grace 超级芯片（双 CPU）1 TB/s，NVLink-C2C 900 GB/s。", "ts td"), step=9)
    f.save(OUT, anim=True)


def host_cpu_mem_offload_paths():
    f = Fig("host-cpu-mem-offload-paths", 720, 396, "显存不足时的三条借内存路径")
    f.add(text(20, 26, "显存不够时，权重与 KV 怎样借主机内存", "tb"), step=0)
    f.add(frame(20, 48, 230, 150, "CPU 主机内存（CPU 侧）"), step=0)
    f.add(lines(32, 88, ["· pinned 页：UVA 零拷贝", "· 预取缓冲：按层搬运", "· mmap 大页：KV 卸载区", "· 容量：1–2 TB 量级"], "ts td", ""), step=0)
    f.add(frame(470, 48, 230, 150, "显存（GPU 侧）"), step=0)
    f.add(lines(482, 88, ["· 常驻权重", "· KV cache 主体", "· 激活与临时缓冲", "· 剩余不足时触发卸载"], "ts td", ""), step=0)
    f.add(arrow(252, 96, 466, 96, "host-cpu-mem-offload-paths", "i"), step=1)
    f.add(text(360, 86, "① 权重 UVA", "ts tb", "m"), step=1)
    f.add(arrow(252, 138, 466, 138, "host-cpu-mem-offload-paths", "w"), step=2)
    f.add(arrow(466, 156, 252, 156, "host-cpu-mem-offload-paths", "b"), step=2)
    f.add(text(360, 132, "② 权重预取（H2D）", "ts tb", "m"), step=2)
    f.add(arrow(466, 182, 252, 182, "host-cpu-mem-offload-paths", "b"), step=3)
    f.add(text(360, 174, "③ KV 换出 / 换入", "ts tb", "m"), step=3)
    f.add(text(20, 240, "① UVA（--cpu-offload-gb）：pinned 页映射进 GPU 地址空间，每次前向零拷贝跨 PCIe 读。", "ts td"), step=4)
    f.add(text(20, 266, "② 预取（offload_group_size 等）：按层分组，异步 H2D 提前搬下一层，用显存换延迟。", "ts td"), step=4)
    f.add(text(20, 292, "③ KV 卸载：vllm/v1/kv_offload/cpu/，块级换入换出；主机侧用 mmap 大页缓冲。", "ts td"), step=4)
    f.add(text(20, 318, "昇腾侧：cpu_npu.py 用 NPU DMA 搬 KV；expert_offload_config.py 把 MoE 专家卸到主机。", "ts td"), step=4)
    f.add(text(20, 356, "三条路都撞同一个上限：PCIe 5.0 x16 单向约 63 GB/s，约为 HBM3e 的 1/76。", "ts td"), step=5)
    f.add(text(20, 380, "读法：越靠上的路径越简单，越靠下的路径越依赖调度与带宽优化（预取、块级、大页）。", "ts td"), step=5)
    f.save(OUT, anim=True)


def host_cpu_mem_offload_cost():
    f = Fig("host-cpu-mem-offload-cost", 720, 392, "把权重卸到主机内存后每 token 多花多久")
    f.add(text(20, 26, "8B 模型（bf16，权重 15 GB）在 4.8 TB/s 显存与 PCIe 5.0 搬运下的每 token 时间", "tb"), step=0)
    rows = [
        ("权重全在 HBM（15 GB）", 3.1, "3.1 ms", "ca"),
        ("卸 4 GB（理论 63 GB/s）", 63.5, "63 ms", "cw"),
        ("卸 4 GB（有效 40 GB/s）", 100, "100 ms", "cw"),
        ("卸 8 GB（有效 40 GB/s）", 200, "200 ms", "cw"),
        ("卸 15 GB（全部经 PCIe）", 375, "375 ms", "cp"),
    ]
    for i, (lab, ms, val, cls) in enumerate(rows):
        y = 62 + i * 42
        f.add(text(20, y + 18, lab, "ts td"), step=1)
        w = max(4, ms * 1.16)
        f.add(rect(216, y, w, 28, cls, 3), step=1 + i)
        if w > 90:
            f.add(text(216 + w - 8, y + 18, val, "ts tb", "e"), step=1 + i)
        else:
            f.add(text(216 + w + 8, y + 18, val, "ts tb"), step=1 + i)
    f.add(text(20, 294, "假设：每 token 要把全部权重读一遍；PCIe 有效带宽按峰值的约 64% 估为 40 GB/s（量级估计）。", "ts td"), step=7)
    f.add(text(20, 320, "每多卸 1 GB，每步多约 25 ms；解码从约 320 tok/s 的理论上限掉到 10 tok/s 以下。", "ts td"), step=7)
    f.add(text(20, 346, "读法：先量化（15 GB → 4 GB 仍全在 HBM）比卸载快一个量级；卸载只适合装得下但不够放的场景。", "ts td"), step=7)
    f.add(text(20, 370, "注意：预填充阶段一次读全部权重，把 15 GB 经 PCIe 搬一遍约 0.375 s，同样不便宜。", "ts td"), step=7)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- power-cooling

def power_cooling_power_ladder():
    f = Fig("power-cooling-power-ladder", 720, 420, "从单卡到单柜的功率台阶")
    f.add(text(20, 26, "从单卡 0.4 kW 到单柜 120 kW：功率的各个台阶（对数刻度）", "tb"), step=0)
    rows = [
        ("910B 单卡", 0.4, "0.4 kW", "cw"),
        ("H100 SXM 单卡", 0.7, "0.7 kW", "ca"),
        ("B200 单卡（HGX）", 1.0, "1.0 kW", "ca"),
        ("Atlas 800I A2（8 NPU）", 3.2, "3.2 kW", "cw"),
        ("DGX B200（8 GPU）", 8.0, "8.0 kW", "ca"),
        ("Atlas 800I A2 PSU 输入", 10.4, "10.4 kW", "c0"),
        ("DGX B200 PSU 输入", 19.8, "19.8 kW", "c0"),
        ("GB200 NVL72 整柜", 120, "~120 kW", "cp"),
        ("NVL72 PSU 输入容量", 264, "264 kW", "c0"),
    ]
    import math
    for i, (lab, kw, val, cls) in enumerate(rows):
        y = 54 + i * 34
        f.add(text(20, y + 15, lab, "ts td"), step=1)
        w = 34 + (math.log10(kw) + 0.5) * 130
        f.add(rect(222, y, w, 22, cls, 3), step=1 + i)
        if w > 95:
            f.add(text(222 + w - 8, y + 15, val, "ts tb", "e"), step=1 + i)
        else:
            f.add(text(222 + w + 8, y + 15, val, "ts tb"), step=1 + i)
    f.add(text(20, 372, "口径：PSU 输入 = 电源模块额定功率之和，是供电容量上限，不等于实测功耗，整机实际通常低于此值。", "ts td"), step=10)
    f.add(text(20, 396, "GB200 NVL72 的 ~120 kW 与 8 个电源架 × 6×5.5 kW（N+N，每架 33 kW 输入）来自 NVIDIA DGX GB 机架用户指南。", "ts td"), step=10)
    f.save(OUT, anim=True)


def power_cooling_air_vs_liquid():
    f = Fig("power-cooling-air-vs-liquid", 720, 360, "风冷与冷板液冷的传热路径")
    f.add(text(20, 26, "风冷与冷板液冷：同样的热量，走的路不同", "tb"), step=0)
    f.add(frame(20, 44, 332, 226, "风冷：芯片 → 空气 → 机房"), step=0)
    f.add(frame(368, 44, 332, 226, "冷板液冷：芯片 → 冷却液 → CDU"), step=0)
    left = [("GPU / CPU 芯片（发热源）", "cw"), ("被动散热器 / 风扇墙", "c0"), ("机柜内热空气（风道）", "c0"), ("CRAC / 空调（机房侧）", "cb")]
    right = [("GPU / CPU 芯片（发热源）", "cw"), ("冷板（贴着芯片盖板）", "cb"), ("冷却液 → 机柜 manifold", "cb"), ("CDU 二次侧换热 → 设施水", "cp")]
    for i in range(4):
        y = 82 + i * 46
        f.add(box(40, y, 292, 36, left[i][0], left[i][1], size=12), step=1)
        f.add(box(388, y, 292, 36, right[i][0], right[i][1], size=12), step=1)
        if i:
            f.add(arrow(186, y - 10, 186, y - 1, "power-cooling-air-vs-liquid", "i"), step=1 + i)
            f.add(arrow(534, y - 10, 534, y - 1, "power-cooling-air-vs-liquid", "i"), step=1 + i)
    f.add(text(20, 300, "分界（量级估计）：风冷机柜常见 10–30 kW，往上靠加大风量收益递减；液冷冷板把 72 卡机柜做到约 120 kW。", "ts td"), step=5)
    f.add(text(20, 326, "NVIDIA DGX GB 用户指南：冷板贴在 CPU 与 GPU 上，经机柜 manifold 循环；内存、网卡、电源仍用风冷。", "ts td"), step=5)
    f.save(OUT, anim=True)


def power_cooling_thermal_flow():
    f = Fig("power-cooling-thermal-flow", 720, 340, "带走 120 kW 需要多少冷却液")
    f.add(text(20, 26, "带走 120 kW 需要多少冷却液：F = P ÷（c × ρ × ΔT）", "tb"), step=0)
    rows = [("整柜 120 kW，ΔT = 10 K", 172, "172 L/min", "ca"),
            ("整柜 120 kW，ΔT = 15 K", 115, "115 L/min", "cb"),
            ("整柜 120 kW，ΔT = 20 K", 86, "86 L/min", "cb"),
            ("单卡 1 kW，ΔT = 10 K", 1.4, "1.4 L/min", "cw")]
    for i, (lab, lpm, val, cls) in enumerate(rows):
        y = 58 + i * 44
        f.add(text(20, y + 19, lab, "ts td"), step=1)
        w = max(4, lpm * 2.0)
        f.add(rect(214, y, w, 28, cls, 3), step=1 + i)
        if w > 90:
            f.add(text(214 + w - 8, y + 19, val, "ts tb", "e"), step=1 + i)
        else:
            f.add(text(214 + w + 8, y + 19, val, "ts tb"), step=1 + i)
    f.add(text(20, 260, "取 c = 4.18 kJ/(kg·K)、ρ ≈ 1 kg/L；1 kW 对应 1.43 L/min（ΔT = 10 K），120 kW 即约 172 L/min。", "ts td"), step=6)
    f.add(text(20, 284, "ΔT 拉到 20 K 流量减半，但芯片侧温差变小，需要更高流量或更大冷板；实际按 CDU 与冷板曲线留余量。", "ts td"), step=6)
    f.add(text(20, 308, "量级估计：这是热平衡下限，不含压降、冗余与漏液检测旁路带来的额外流量。", "ts td"), step=6)
    f.save(OUT, anim=True)


def power_cooling_rack_budget():
    f = Fig("power-cooling-rack-budget", 720, 344, "机柜功率上限决定一台机柜能放多少卡")
    f.add(text(20, 26, "机柜功率上限决定一台机柜能放多少卡", "tb"), step=0)
    f.add(frame(20, 44, 332, 196, "风冷机柜：上限约 10–30 kW（量级）"), step=0)
    f.add(box(36, 82, 130, 46, "8 卡 910B", "cw", sub="NPU 合计 3.2 kW"), step=1)
    f.add(box(178, 82, 158, 46, "整机约 5 kW", "c0", sub="含 CPU、风扇、损耗"), step=1)
    f.add(lines(36, 156, ["按 15 kW 柜算：约 3 台，共 24 张 400W 卡", "再高只能加大风量，收益递减"], "ts td", ""), step=2)
    f.add(frame(368, 44, 332, 196, "液冷机柜：NVL72 约 120 kW"), step=0)
    f.add(box(384, 82, 130, 46, "72×B200", "ca", sub="+ 36×Grace CPU"), step=3)
    f.add(box(526, 82, 158, 46, "整柜约 120 kW", "ca", sub="冷板 + manifold"), step=3)
    f.add(lines(384, 156, ["折算每卡位约 1.67 kW（含 CPU 与交换机）", "PUE 1.3 时设施侧约 156 kW"], "ts td", ""), step=4)
    f.add(text(20, 272, "读法：风冷柜里每张 1 kW 的卡都要用机柜功率换；液冷把单柜上限抬到 120 kW 量级，才装得下 72 卡全互联。", "ts td"), step=5)
    f.add(text(20, 296, "算例：15 kW ÷ 5 kW ≈ 3 台 8 卡机；这也是 700W–1kW 级卡基本走液冷整柜的原因。", "ts td"), step=5)
    f.save(OUT, anim=True)


def main():
    server_anatomy_blueprint()
    server_anatomy_request_path()
    server_anatomy_memory_ladder()
    accelerator_card_hbm_stack()
    accelerator_card_form_factors()
    accelerator_card_power_ladder()
    accelerator_card_bandwidth_capacity()
    host_cpu_mem_cpu_role()
    host_cpu_mem_bandwidth_ladder()
    host_cpu_mem_offload_paths()
    host_cpu_mem_offload_cost()
    power_cooling_power_ladder()
    power_cooling_air_vs_liquid()
    power_cooling_thermal_flow()
    power_cooling_rack_budget()


if __name__ == "__main__":
    main()
    print("OK ->", OUT)
