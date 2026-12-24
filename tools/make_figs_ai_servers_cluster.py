#!/usr/bin/env python3
"""生成「算力服务器」专题第五组（集群与运维）与第六组（硬件如何决定推理）的插图。

用法：python tools/make_figs_ai_servers_cluster.py
输出：content/projects/topics/ai-servers/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (A, Fig, arrow, axes, badge, bar, box, bracket, curve, dot, elbow, frame,  # noqa: E402
                           grid, legend, line, lines, polyline, rect, text, tw)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "ai-servers" / "figs"


def card(x, y, w, h, title, rows, cls="c0", rcls="ts td", lh=17, gap=4):
    """小卡片：底色框 + 左上角粗体标题 + 若干行小字。"""
    out = [rect(x, y, w, h, cls, 5), text(x + 10, y + 20, title, "tb")]
    for i, r in enumerate(rows):
        out.append(text(x + 10, y + 20 + (i + 1) * lh + gap, r, rcls))
    return "".join(out)


# ---------------------------------------------------------------- cluster-scheduling

def cs_layers():
    f = Fig("cluster-scheduling-layers", 720, 330, "Slurm 与 Kubernetes 的分层对照：从提交到卡")
    f.add(text(20, 26, "两套调度栈，同样的三层：提交 → 决策 → 落到卡上", "tb"), step=0)
    cols = [
        (16, "Slurm：批量作业", "cb", [
            ("sbatch / srun", "--gres=gpu:2 --gpus-per-node=8"),
            ("slurmctld + select/cons_tres", "按节点 GRES 计数分配"),
            ("slurmd + cgroup", "写设备白名单，作业独占卡"),
        ]),
        (368, "Kubernetes：长期服务", "cw", [
            ("Pod spec", "limits: nvidia.com/gpu: 2"),
            ("kube-scheduler + DRA 插件", "节点剩余 / 设备属性 / 拓扑"),
            ("kubelet + device plugin", "Allocate 注入设备与驱动"),
        ]),
    ]
    for x, title, cls, rows in cols:
        f.add(box(x, 42, 336, 34, title, cls, size=13), step=1)
        for i, (a, b) in enumerate(rows):
            y = 88 + i * 72
            f.add(box(x, y, 336, 60, a, "c0", sub=b, size=12), step=2 + i)
            if i < 2:
                f.add(arrow(x + 168, y + 60, x + 168, y + 70, "cluster-scheduling-layers", "i"), step=2 + i)
    f.add(text(20, 314, "差别不在「能不能调度 GPU」，而在「卡分给谁、分多久、能不能共享」。", "ts td"), step=5)
    f.save(OUT, anim=True)


def cs_device_plugin():
    f = Fig("cluster-scheduling-device-plugin", 720, 300, "一张卡怎样从节点注册进调度器，再到容器里")
    f.add(text(20, 26, "Kubernetes 里 GPU 的分配过程（传统 device plugin 路径）", "tb"), step=0)
    lanes = [(96, "kubelet", "cb"), (340, "device plugin", "cw"), (584, "容器 / 进程", "ca")]
    for x, name, cls in lanes:
        f.add(box(x - 70, 42, 140, 30, name, cls, size=12) + line(x, 72, x, 262, "lnd"), step=0)
    msgs = [
        (102, 100, 336, "① 发现并注册 unix socket", "i"),
        (140, 336, 100, "② ListAndWatch：上报健康设备", "i"),
        (180, 100, 336, "③ Allocate：要哪几张卡", "i"),
        (220, 336, 580, "④ 注入设备节点 / 驱动库", "i"),
    ]
    for i, (y, x1, x2, lab, kind) in enumerate(msgs):
        f.add(arrow(x1, y, x2 - (4 if x2 > x1 else -4), y, "cluster-scheduling-device-plugin", kind), step=1 + i)
        f.add(text((x1 + x2) / 2, y - 8, lab, "ts td", "m"), step=1 + i)
    f.add(text(20, 282, "调度器只看节点上报的整数个 nvidia.com/gpu；容器启动后看到 /dev/nvidia* 与驱动库。", "ts td"), step=5)
    f.save(OUT, anim=True)


def cs_request_modes():
    f = Fig("cluster-scheduling-request-modes", 720, 290, "推理服务在 Kubernetes 里申请 GPU 的三种方式")
    f.add(text(20, 26, "同一个需求（要 2 张 A 卡 / 切片），三种申请方式的表达力不同", "tb"), step=0)
    cards = [
        (16, "扩展资源（传统）", "cb", "nvidia.com/gpu: 2", [
            "只能整数张，按节点剩余",
            "没有型号与拓扑约束",
            "配置最短，兼容最广",
        ], "适用：整卡推理、TP 跨卡"),
        (248, "DRA ResourceClaim", "cw", "DeviceClass + CEL 条件", [
            "按属性选：型号、MIG、NUMA",
            "可配对 GPU 与网卡",
            "1.34 GA，1.37 扩展资源接入",
        ], "适用：拓扑敏感的推理"),
        (480, "切片：MIG / 时间片", "cp", "MIG 1g.10gb 或 replicas: 4", [
            "MIG 硬件隔离，显存也切",
            "时间片只切时间，无隔离",
            "监控要按切片看指标",
        ], "适用：小模型与共享开发"),
    ]
    for i, (x, title, cls, field, rows, footer) in enumerate(cards):
        f.add(box(x, 42, 216, 32, title, cls, size=12), step=1 + i)
        f.add(rect(x, 82, 216, 26, "c0", 4) + text(x + 108, 99, field, "ts tb", "m"), step=1 + i)
        f.add(lines(x + 8, 132, rows, "ts td", "", lh=19), step=1 + i)
        f.add(text(x + 8, 206, footer, "ts ta"), step=1 + i)
    f.add(text(20, 246, "推理服务最常见的是扩展资源 + 每副本固定卡数；要拓扑和配对的场景才值得上 DRA。", "ts td"), step=4)
    f.add(text(20, 268, "切片换来的密度有代价：时间片下显存与延迟互相干扰，MIG 下算力按 1/7、2/7 台阶分配。", "ts td"), step=5)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- monitoring

def mon_layers():
    f = Fig("monitoring-layers", 720, 300, "四层指标：从硬件到业务，靠关联键串起来")
    f.add(text(20, 24, "四层指标：排障时从业务往下钻，看容量时从硬件往上算", "tb"), step=0)
    f.add(text(600, 24, "关联键", "ts td"), step=0)
    rows = [
        ("业务", "QPS · 成功率 · TTFT / TPOT P99 · 排队长度", "cw", "request_id"),
        ("推理引擎", "running / waiting · KV 使用率 · 抢占数 · 分阶段耗时", "ca", "request_id / pod"),
        ("运行时与驱动", "CUDA / CANN 错误 · 驱动与固件版本 · 容器退出码", "cp", "node / pod"),
        ("硬件", "DCGM：利用率 · 显存 · 温度 · 功耗 · XID · NVLink 字节", "cb", "node / gpu_id"),
    ]
    for i, (name, items, cls, key) in enumerate(rows):
        y = 40 + i * 60
        f.add(box(16, y, 96, 46, name, cls, size=12), step=i)
        f.add(frame(120, y, 462, 46) + text(132, y + 28, items, "ts td"), step=i)
        f.add(text(600, y + 28, key, "ts td"), step=i)
        if i < 3:
            f.add(arrow(64, y + 46, 64, y + 59, "monitoring-layers", "i"), step=i)
    f.add(text(20, 284, "没有关联键的监控只能看「机器热不热」，不能回答「哪个用户的哪条请求变慢了」。", "ts td"), step=5)
    f.save(OUT, anim=True)


def mon_dcgm_groups():
    f = Fig("monitoring-dcgm-groups", 720, 310, "DCGM 指标按问题分组")
    f.add(text(20, 26, "DCGM 的字段很多，按「要回答的问题」分成六组就够用", "tb"), step=0)
    groups = [
        ("利用率", "GPU_UTIL · MEM_COPY_UTIL", "高 ≠ 算力用满", "cb"),
        ("显存", "FB_USED · FB_FREE", "看趋势，不看瞬时值", "ca"),
        ("温度 / 功耗", "GPU_TEMP · POWER_USAGE", "先查有没有降频", "cw"),
        ("错误 / XID", "XID_ERRORS · REMAPPED_ROWS", "XID 79 立即摘卡", "cp"),
        ("时钟与降频", "SM_CLOCK · THROTTLE", "功耗封顶还是过热", "c0"),
        ("链路", "NVLINK_BW · PCIE_REPLAY", "带宽掉一半先查拓扑", "cb"),
    ]
    for i, (name, fields, caution, cls) in enumerate(groups):
        x = 16 + (i % 3) * 232
        y = 44 + (i // 3) * 112
        f.add(card(x, y, 216, 100, name, ["DCGM_FI_DEV_", fields, caution], cls), step=1 + i)
    f.add(text(20, 292, "字段全名带 DCGM_FI_DEV_ 前缀；Prometheus 里由 dcgm-exporter 打上 gpu、UUID、Hostname 标签。", "ts td"), step=7)
    f.save(OUT, anim=True)


def mon_util_trap():
    f = Fig("monitoring-util-trap", 720, 300, "GPU util 95% 不等于算力用满")
    f.add(text(20, 24, "一小段时间轴（每格 1 ms，共 20 ms）：util 只问「有没有 kernel 在跑」", "tb"), step=0)
    busy = [i != 5 for i in range(20)]
    tc = {1, 2, 7, 8, 12, 15, 16}
    for j, (name, mask, cls, val) in enumerate([
        ("有 kernel", busy, "cb", "95%"),
        ("矩阵单元在算", [i in tc for i in range(20)], "ca", "35%"),
    ]):
        y = 44 + j * 52
        f.add(text(20, y + 15, name, "ts tb"), step=1 + j)
        f.add(grid(116, y, 1, 20, 26, 20, lambda r, c, m=mask: cls if m[c] else "c0", gap=2), step=1 + j)
        f.add(text(702, y + 15, val, "ts ta", "e"), step=1 + j)
    f.add(box(120, 168, 240, 44, "看板：GPU util 95%", "cw", size=12), step=3)
    f.add(box(380, 168, 240, 44, "Roofline 估算：MFU ≈ 35%", "ca", size=12), step=4)
    f.add(text(20, 250, "util 是时间占比：每 10 ms 里有 1 ms 在跑也算 100%。它回答「卡忙不忙」，不回答「算得快不快」。", "ts td"), step=5)
    f.add(text(20, 276, "判断算力有没有吃满，要看 tensor core 活跃度（DCGM_FI_PROF_SM_ACTIVE / 管道指标）或直接算 MFU。", "ts td"), step=6)
    f.save(OUT, anim=True)


def mon_symptom_chain():
    f = Fig("monitoring-alert-chain", 720, 310, "硬件事件到用户症状的告警链")
    f.add(text(20, 26, "每条硬件告警都要接到「用户会看到什么」和「值班该做什么」", "tb"), step=0)
    cols = [(16, 140), (182, 152), (360, 152), (538, 166)]
    heads = ["硬件事件", "可观测信号", "用户可见症状", "处置"]
    for j, (x, w) in enumerate(cols):
        f.add(text(x + 4, 52, heads[j], "ts tb"), step=0)
    rows = [
        (("掉卡", "XID 79 / 48"), ("health 返回 503", "dcgm 健康检查失败"), ("整个 TP 组不可用", "副本 0 可用"), ("drain 节点", "重建副本、报修"), "ca"),
        (("链路降速", "NVLink 带宽降"), ("all-reduce 时间涨", "TPOT 抬升"), ("P99 延迟抬升", "吞吐下降"), ("摘出慢节点", "查线缆与托盘"), "cw"),
        (("过热 / 功耗封顶", "时钟降频"), ("每步耗时变长", "排队变长"), ("用户体验变慢", "限流或迁移"), ("查风液冷", "调功率上限"), "cb"),
    ]
    for i, (a, b, c, d, cls) in enumerate(rows):
        y = 62 + i * 78
        for j, ((t1, t2), (x, w)) in enumerate(zip([a, b, c, d], cols)):
            f.add(box(x, y, w, 56, t1, cls if j == 0 else "c0", sub=t2, size=12), step=1 + i)
            if j < 3:
                f.add(arrow(x + w, y + 28, cols[j + 1][0] - 3, y + 28, "monitoring-alert-chain", "i"), step=1 + i)
    f.add(text(20, 298, "把「节点不可用」和「副本不可用」分开告警：前者触发摘除，后者才是业务影响。", "ts td"), step=5)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- failure-domain

def fd_scope():
    f = Fig("failure-domain-scope", 720, 320, "故障域的五个层级：影响半径与恢复手段")
    f.add(text(20, 26, "坏的东西越大，影响半径越大，恢复手段也越笨重", "tb"), step=0)
    rows = [
        ("卡", "XID 79 / ECC 不可修", "影响：1/8 卡 → 整组 TP 挂 · 恢复：摘卡或换卡", "cb"),
        ("链路", "NVLink / IB 降速、重传", "影响：跨卡变慢 · 恢复：重调度到好链路", "cw"),
        ("节点", "kernel panic / 卡死 / 掉电", "影响：1 台 8 卡全没 · 恢复：drain + 重建副本", "ca"),
        ("机柜 / 交换机", "交换机故障、整柜掉电", "影响：几十台 · 恢复：备用 AZ、跨柜调度", "cp"),
        ("集群", "网络分区、存储、调度器", "影响：全局 · 恢复：多集群、限流与降级", "c0"),
    ]
    for i, (name, what, impact, cls) in enumerate(rows):
        y = 44 + i * 54
        f.add(box(16, y, 96, 44, name, cls, size=12), step=1 + i)
        f.add(box(118, y, 586, 44, what, "c0", sub=impact, size=12), step=1 + i)
    f.add(text(20, 316, "设计冗余时先问：一次故障会带走几个副本、几组 TP？答案决定副本数、N+1 和备件池。", "ts td"), step=6)
    f.save(OUT, anim=True)


def fd_modes():
    f = Fig("failure-domain-modes", 720, 300, "推理服务常见的六类硬件故障")
    f.add(text(20, 26, "每类故障：看什么信号、影响什么、怎么处理", "tb"), step=0)
    modes = [
        ("掉卡", "XID 79 / 48，卡从总线消失", "TP 组整体不可用", "drain 节点、换卡", "cb"),
        ("显存错", "XID 13/31/43、remap 失败", "结果错或进程崩", "记录 RMA，禁止再调度", "cp"),
        ("链路降级", "NVLink 带宽掉、重传涨", "TPOT 抬 20% 以上", "摘节点查线缆与托盘", "cw"),
        ("网络拥塞", "IB 重传、PFC 暂停计数", "EP / PD 卡顿、超时", "查交换机，限流", "c0"),
        ("过热降频", "温度触阈、throttle reason", "吞吐降、延迟抖", "查风液冷，调功率", "ca"),
        ("慢卡 / 僵死", "步耗时离群、心跳超时", "整批等最慢的一张", "健康探测后摘除", "cb"),
    ]
    for i, (name, sig, impact, action, cls) in enumerate(modes):
        x = 16 + (i % 3) * 232
        y = 44 + (i // 3) * 118
        f.add(card(x, y, 216, 106, name, ["信号：" + sig, "影响：" + impact, "处理：" + action], cls), step=1 + i)
    f.add(text(20, 290, "「慢卡」最容易被忽略：它不报错，只让整个 TP 组每步都等它，看单卡指标反而正常。", "ts td"), step=7)
    f.save(OUT, anim=True)


def fd_degrade():
    f = Fig("failure-domain-degrade", 720, 300, "从故障到降级：四条路径")
    f.add(text(20, 26, "故障范围决定处置：能重启就不降级，能摘节点就不切 AZ", "tb"), step=0)
    cols = [(16, 148), (186, 148), (356, 148), (526, 148)]
    trig = [("单副本挂了", "进程退出 / 503"), ("掉 1 张卡", "TP 组整体不可用"), ("整节点失联", "心跳 / NotReady"), ("机柜或网络", "多节点同时异常")]
    act = [("重建副本", "kubelet 重启或重调度"), ("摘掉故障卡重起", "或降级到 4 卡"), ("drain 节点", "在备节点重建副本"), ("切备用 AZ", "跨域切换 + 限流")]
    pre = ["前提：副本数 ≥ 2", "前提：权重可切小 TP", "前提：留 N+1 备节点", "前提：双活与数据同步"]
    for i, (x, w) in enumerate(cols):
        t1, t2 = trig[i]
        a1, a2 = act[i]
        f.add(box(x, 44, w, 54, t1, "c0", sub=t2, size=12), step=1 + i)
        f.add(arrow(x + w / 2, 98, x + w / 2, 122, "failure-domain-degrade", "i"), step=1 + i)
        f.add(box(x, 126, w, 54, a1, "ca", sub=a2, size=12), step=1 + i)
        f.add(text(x + w / 2, 204, pre[i], "ts td", "m"), step=1 + i)
    f.add(text(20, 244, "降级也会掉容量：切到 4 卡后单副本吞吐大概砍半，要同时限流，否则排队把延迟打穿。", "ts td"), step=5)
    f.add(text(20, 268, "最怕的是「半死不活」：进程还在、卡不可用、健康检查仍返回 200——所以要有主动探测（/health_generate）。", "ts td"), step=6)
    f.save(OUT, anim=True)


def fd_drill():
    f = Fig("failure-domain-drill", 720, 290, "故障演练：注入、检测、切流、恢复、复盘")
    f.add(text(20, 26, "每个季度至少练一次：只有演练过，MTTD 和 MTTR 才是数字而不是口号", "tb"), step=0)
    steps = [
        ("注入", "kill 卡 / 断链路", "cw"),
        ("检测", "告警、健康检查", "cb"),
        ("切流", "副本摘除、重路由", "ca"),
        ("恢复", "重建、回切、核账", "ca"),
        ("复盘", "根因与阈值", "cp"),
    ]
    for i, (name, sub, cls) in enumerate(steps):
        x = 16 + i * 140
        f.add(box(x, 46, 126, 54, name, cls, sub=sub, size=12), step=1 + i)
    f.add(bracket(156, 296, 126, "MTTD 发现时间", up=True), step=4)
    f.add(bracket(156, 576, 152, "MTTR 业务恢复时间", up=True), step=5)
    f.add(text(20, 190, "MTTD 长：告警缺项或阈值太钝（例如只看 util，不看 XID 与链路带宽）。", "ts td"), step=6)
    f.add(text(20, 214, "MTTR 长：副本不够、备节点没预留、镜像拉取太慢、模型重加载要几分钟。", "ts td"), step=6)
    f.add(text(20, 238, "复盘要落到三样东西：阈值、自动动作、值班手册里的一行命令。", "ts td"), step=6)
    f.add(text(20, 270, "演练时故意把备节点也占满，看看 N+1 到底是「留了」还是「只是写在文档里」。", "ts td"), step=7)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- procurement

def procurement_tco():
    f = Fig("procurement-tco", 720, 300, "三年 TCO 构成与「有效卡时」的真相")
    f.add(text(20, 26, "假设：8 卡整机 200 万元、用 3 年、平均利用率 70%。三年总花费大致构成：", "tb"), step=0)
    segs = [("整机与卡 62%", 62, "ca"), ("网络 12%", 12, "cb"), ("机房与电 16%", 16, "cw"), ("运维备件 7%", 7, "cp"), ("闲置 3%", 3, "c0")]
    x, scale = 20, 6.8
    for i, (lab, pct, cls) in enumerate(segs):
        w = pct * scale
        f.add(rect(x, 44, w, 40, cls, 3), step=1 + i)
        if w > 62:
            f.add(text(x + w / 2, 69, lab, "ts tb", "m"), step=1 + i)
        x += w
    f.add(text(20, 112, "把利用率算进去：同一个三年总花费，摊到不同口径的卡时上", "ts tb"), step=6)
    f.add(text(20, 140, "名义卡时（8 卡 × 3 年 × 8760 h，按 24×7 计）", "ts td"), step=6)
    f.add(bar(20, 148, 345, 24, "11.5 元 / 卡时", "cb"), step=7)
    f.add(text(20, 198, "有效卡时（平均利用率 70%：固定成本除以 0.7，电费不变）", "ts td"), step=7)
    f.add(bar(20, 206, 477, 24, "15.9 元 / 卡时", "cw"), step=8)
    f.add(text(20, 258, "最容易被漏算的三样：光模块与网络、机房托管与电（PUE）、备件与运维人力。", "ts td"), step=9)
    f.add(text(20, 282, "利用率越低，有效卡时越贵——这就是选型时先问「你能跑多满」的原因。", "ts td"), step=9)
    f.save(OUT, anim=True)


def procurement_hour_cost():
    f = Fig("procurement-hour-cost", 720, 300, "一张卡一小时到底多少钱：拆成四项")
    f.add(text(20, 26, "单卡小时成本 = 折旧 + 电 + 机房 + 运维（示例假设，换成你的数字）", "tb"), step=0)
    rows = [("折旧", 8.56, "ca"), ("电费", 1.14, "cw"), ("机房托管", 0.80, "cb"), ("运维备件", 1.00, "cp")]
    for i, (name, v, cls) in enumerate(rows):
        y = 56 + i * 32
        f.add(text(136, y + 18, name, "ts tb", "e"), step=1 + i)
        f.add(rect(146, y, v * 40, 24, cls, 3), step=1 + i)
        f.add(text(146 + v * 40 + 8, y + 17, f"{v:.2f} 元", "ts td"), step=1 + i)
    f.add(text(136, 204, "合计", "ts tb", "e"), step=5)
    f.add(rect(146, 186, 11.5 * 40, 26, "ca", 3), step=5)
    f.add(text(146 + 11.5 * 40 + 8, 204, "11.50 元 / 卡时", "ts ta"), step=5)
    f.add(text(20, 246, "折旧 = 200 万 × (1 − 10%) ÷ (8 卡 × 3 年 × 8760 h) = 8.56 元/卡时", "ts td"), step=6)
    f.add(text(20, 268, "电费 = 10 kW ÷ 8 卡 × PUE 1.3 × 0.7 元/kWh = 1.14 元/卡时", "ts td"), step=6)
    f.add(text(20, 290, "折旧占四分之三：卡时贵不贵，主要看「买得多贵、用得多满」。", "ts td"), step=7)
    f.save(OUT, anim=True)


def procurement_buy_rent():
    f = Fig("procurement-buy-rent", 720, 300, "买还是租：平均利用率决定盈亏点")
    x0, y0, w, h = 70, 46, 600, 176
    f.add(axes(x0, y0, w, h, xticks=[(0, "30%"), (0.286, "50%"), (0.571, "70%"), (1, "100%")],
               yticks=[(0, "0"), (0.25, "10"), (0.5, "20"), (0.75, "30"), (1, "40")]), step=0)
    px = lambda u: x0 + (u - 30) / 70 * w
    py = lambda c: y0 + h - c / 40 * h
    pts = [(px(u), py(10.36 / (u / 100) + 1.14)) for u in range(30, 101, 5)]
    f.add(polyline(pts, "va"), step=1)
    f.add(text(px(41) + 6, py(10.36 / 0.41 + 1.14) - 12, "买：固定成本 ÷ 利用率 + 电", "ts tb"), step=1)
    f.add(line(px(30), py(20), px(100), py(20), "vb"), step=2)
    f.add(text(px(99), py(20) - 8, "租：20 元 / 卡时（假设）", "ts tb", "e"), step=2)
    f.add(line(px(54.9), y0, px(54.9), y0 + h, "lnd"), step=3)
    f.add(dot(px(54.9), py(20)) + text(px(54.9) - 6, py(13), "盈亏点 54.9%", "ts ta", "e"), step=3)
    f.add(text(20, 36, "元 / 卡时", "ts td"), step=0)
    f.add(text(x0 + w / 2, 262, "平均利用率（一年里卡真正在干活的时间占比）", "ts td", "m"), step=4)
    f.add(text(20, 290, "买的曲线是双曲线，租是平的；越是预期不准、换代又快，越偏向租或短合约。", "ts td"), step=5)
    f.save(OUT, anim=True)


def procurement_depreciation():
    f = Fig("procurement-depreciation", 720, 300, "折旧、残值与同价算力：换代风险来自两头")
    x0, y0, w, h = 70, 46, 600, 170
    f.add(axes(x0, y0, w, h, xticks=[(0, "买入"), (0.25, "1 年"), (0.5, "2 年"), (0.75, "3 年"), (1, "4 年")],
               yticks=[(0, "0"), (0.286, "100"), (0.571, "200"), (0.857, "300")]), step=0)
    px = lambda yr: x0 + yr / 4 * w
    py = lambda v: y0 + h - min(v, 350) / 350 * h
    series = [
        ("账面净值（3 年直线折旧）", [(0, 100), (1, 70), (2, 40), (3, 10), (4, 10)], "vb"),
        ("二手市场价（换代更快）", [(0, 100), (1, 68), (2, 38), (3, 15), (4, 8)], "va"),
        ("同预算能买到的算力", [(0, 100), (1, 150), (2, 220), (3, 300), (4, 380)], "vb2"),
    ]
    for i, (name, data, cls) in enumerate(series):
        f.add(polyline([(px(a), py(b)) for a, b in data], cls), step=1 + i)
    f.add(dot(px(3), py(10)), step=4)
    f.add(text(px(1.15), py(122), "账面还在折旧，市价已接近零", "ts td"), step=4)
    f.add(text(px(2.75), py(300) - 8, "同价算力翻倍以上", "ts td", "e"), step=4)
    # 图例
    for i, (name, _, cls) in enumerate(series):
        lx = 20 + i * 230
        f.add(rect(lx, 244, 14, 10, cls.replace("v", "c") if cls != "vb2" else "cw", 2) + text(lx + 20, 254, name, "ts td"), step=5)
    f.add(text(20, 286, "指数（买入 = 100）。账面折旧按合规年限，市场残值按「下一代来了」——两本账不同步。", "ts td"), step=6)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- hw-to-inference

def hw_map():
    f = Fig("hw-to-inference-map", 720, 360, "四个硬件参数到四个推理指标的映射")
    f.add(text(20, 26, "把规格书上的数字换成推理指标：四个箭头，四个公式", "tb"), step=0)
    left = [("显存容量", "GB / HBM", "cb"), ("带宽", "TB/s", "cw"), ("算力", "FLOP/s", "cp"), ("互联", "GB/s", "ca")]
    right = [("并发上限", "同时有多少请求", "ca"), ("解码速度", "每个请求多少 t/s", "ca"), ("预填充速度", "TTFT 的算力部分", "ca"), ("并行效率", "跨卡还能跑多快", "ca")]
    labels = ["KV 池 ÷ 每请求 KV", "t/s ≈ 带宽 ÷ 每步读的字节", "TTFT ≈ 2·N·P ÷ (峰值算力×MFU)", "通信量 ÷ 带宽 = 每步等多久"]
    for i in range(4):
        y = 46 + i * 76
        t, sub, cls = left[i]
        f.add(box(16, y, 156, 54, t, cls, sub=sub, size=13), step=1 + i)
        t2, sub2, cls2 = right[i]
        f.add(box(548, y, 156, 54, t2, cls2, sub=sub2, size=13), step=1 + i)
        f.add(arrow(178, y + 27, 542, y + 27, "hw-to-inference-map", "a"), step=1 + i)
        f.add(text(360, y + 19, labels[i], "ts ta", "m"), step=1 + i)
    f.add(text(20, 350, "容量管「能不能」，带宽与算力管「多快」，互联管「加卡还能不能变快」。", "ts td"), step=5)
    f.save(OUT, anim=True)


def hw_concurrency():
    f = Fig("hw-to-inference-concurrency", 720, 290, "显存容量决定并发上限")
    f.add(text(20, 26, "同一个 8B 模型（fp16 权重 15 GiB，每请求 4096 token 的 KV 0.5 GiB），按 0.9 利用率算", "tb"), step=0)
    rows = [("80 GB", 54.0, 108, "cb"), ("141 GB", 108.9, 217, "cw"), ("180 GB", 144.0, 288, "ca")]
    for i, (name, kv, n, cls) in enumerate(rows):
        y = 56 + i * 62
        f.add(text(80, y + 22, name, "ts tb", "e"), step=1 + i)
        f.add(bar(96, y, kv * 2.3, 32, "", cls), step=1 + i)
        f.add(text(96 + kv * 2.3 + 8, y + 21, f"KV 池 {kv:.0f} GiB → 约 {n} 并发", "ts td"), step=1 + i)
    f.add(text(20, 244, "KV 池 = 显存 × 利用率 − 权重 − 激活 − 预留；并发 = KV 池 ÷ 每请求 KV 字节数。", "ts td"), step=4)
    f.add(text(20, 268, "换成 MHA 或更长上下文，每请求 KV 涨几倍，并发按同比例掉。", "ts td"), step=5)
    f.save(OUT, anim=True)


def hw_decode():
    f = Fig("hw-to-inference-decode", 720, 300, "带宽决定解码速度")
    f.add(text(20, 26, "单请求、批大小 1：每步把权重读一遍。t/s ≈ 带宽 ÷ 每步读的字节数", "tb"), step=0)
    f.add(text(20, 48, "一条 H100（3.35 TB/s），fp8 权重，效率按 50% 折算", "ts td"), step=0)
    rows = [("8B", 8, 419, 210, "cb"), ("70B", 70, 48, 24, "cw"), ("405B", 405, 8.3, 4, "cp")]
    for i, (name, gb, theo, real, cls) in enumerate(rows):
        y = 78 + i * 62
        f.add(text(70, y + 20, name, "ts tb", "e") + text(80, y + 20, f"{gb} GB", "ts td"), step=1 + i)
        f.add(bar(150, y, max(theo * 0.7, 5), 28, "", cls), step=1 + i)
        f.add(text(460, y + 19, f"理论 {theo} t/s", "ts td"), step=1 + i)
        f.add(text(690, y + 19, f"约 {real} t/s", "ts ta", "e"), step=1 + i)
    f.add(text(20, 262, "批处理能摊薄权重：批 8 时每步多读 7 份 KV，权重仍只读一次，总吞吐上去但单请求变慢。", "ts td"), step=4)
    f.add(text(20, 286, "投机解码（MTP / DFlash）每步多出几个 token，等于把每步读的字节摊到更多 token 上。", "ts td"), step=5)
    f.save(OUT, anim=True)


def hw_prefill():
    f = Fig("hw-to-inference-prefill", 720, 300, "算力决定预填充速度")
    f.add(text(20, 26, "预填充 FLOPs ≈ 2 × N × P，TTFT ≈ FLOPs ÷ (峰值算力 × MFU)", "tb"), step=0)
    f.add(text(20, 48, "H100 fp16 dense 989 TFLOPS，MFU 取 40%；N 是提示词长度，P 是参数量", "ts td"), step=0)
    rows = [("8B · N=2048", 83, "ca"), ("8B · N=8192", 332, "ca"), ("70B · N=2048", 724, "cw"), ("70B · N=8192", 2900, "cw")]
    for i, (name, ms, cls) in enumerate(rows):
        y = 74 + i * 44
        f.add(text(142, y + 18, name, "ts tb", "e"), step=1 + i)
        w = max(ms * 0.14, 5)
        f.add(bar(152, y, w, 26, "", cls), step=1 + i)
        f.add(text(152 + w + 8, y + 18, f"{ms} ms" if ms < 1000 else f"{ms / 1000:.1f} s", "ts td"), step=1 + i)
    f.add(text(20, 264, "N 翻 4 倍、P 大约翻 9 倍，预填充时间跟着翻 35 倍——所以长提示词要分块预填充与并行分摊。", "ts td"), step=5)
    f.add(text(20, 288, "MFU 是经验值：短序列、低批大小时会掉到 20% 以下，上式应看成下界估计。", "ts td"), step=6)
    f.save(OUT, anim=True)


def hw_interconnect():
    f = Fig("hw-to-inference-interconnect", 720, 290, "互联决定并行效率")
    f.add(text(20, 26, "同样的 all-reduce 数据量，换一条链路，等的时间最多差 18 倍", "tb"), step=0)
    links = [("NVLink 4 机内 450 GB/s", 1, "ca"), ("PCIe 5.0 机内 64 GB/s", 7, "cw"),
             ("IB 400G 机间 50 GB/s", 9, "cw"), ("以太 200G 机间 25 GB/s", 18, "cp")]
    for i, (name, rel, cls) in enumerate(links):
        y = 56 + i * 44
        f.add(text(190, y + 19, name, "ts tb", "e"), step=1 + i)
        f.add(bar(200, y, rel * 13, 26, "", cls), step=1 + i)
        f.add(text(200 + rel * 13 + 8, y + 18, f"{rel}×", "ts ta"), step=1 + i)
    f.add(text(20, 244, "相对耗时 ≈ 带宽的反比（单向）：NVLink 450、PCIe 64、IB 400G 50、200G 以太 25 GB/s。", "ts td"), step=5)
    f.add(text(20, 268, "所以 TP 尽量留在 NVLink 域内；跨机交给 PP、EP、DP，它们的通信量小得多。", "ts td"), step=6)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- sizing

def sizing_flow():
    f = Fig("sizing-flow", 720, 290, "从目标 QPS 与延迟反推卡数：六步")
    f.add(text(20, 26, "反推的顺序：需求 → 单请求 → 单卡 → 卡数 → 取整", "tb"), step=0)
    boxes = [
        (16, 46, "① 目标", "QPS · 长度 · TTFT/TPOT P99", "cb"),
        (246, 46, "② 单请求账", "KV/请求 · 每步字节 · FLOPs", "cb"),
        (476, 46, "③ 单卡上限", "显存并发 vs 延迟并发", "cw"),
        (476, 148, "④ 单卡吞吐", "解码 tok/s · 预填充 req/s", "cw"),
        (246, 148, "⑤ 需求卡数", "QPS × 每请求 GPU·秒", "cp"),
        (16, 148, "⑥ 余量与取整", "峰值 · N+1 · 取整到 8 卡", "ca"),
    ]
    for i, (x, y, title, sub, cls) in enumerate(boxes):
        f.add(box(x, y, 212, 62, title, cls, sub=sub, size=13), step=1 + i)
    f.add(arrow(228, 77, 244, 77, "sizing-flow", "i"), step=1)
    f.add(arrow(458, 77, 474, 77, "sizing-flow", "i"), step=2)
    f.add(arrow(582, 108, 582, 146, "sizing-flow", "i"), step=3)
    f.add(arrow(474, 179, 460, 179, "sizing-flow", "i"), step=4)
    f.add(arrow(244, 179, 230, 179, "sizing-flow", "i"), step=5)
    f.add(text(16, 242, "顺序反了就错：先数卡再问「能扛多少 QPS」，只能得到「看起来能跑」。", "ts td"), step=7)
    f.add(text(16, 266, "每一步都能写成一行公式；下面的算例把六个格子填一遍。", "ts td"), step=7)
    f.save(OUT, anim=True)


def sizing_latency_budget():
    f = Fig("sizing-latency-budget", 720, 300, "端到端延迟预算：解码占大头")
    f.add(text(20, 26, "目标：输入 2048、输出 400 token，端到端 P99 25 s；TTFT ≤ 1.5 s，TPOT ≤ 50 ms", "tb"), step=0)
    segs = [("排队", 1.0, "c0"), ("预填充", 1.2, "cb"), ("解码", 20.0, "ca"), ("余量", 2.8, "cw")]
    for i, (name, sec, cls) in enumerate(segs):
        y = 56 + i * 40
        f.add(text(130, y + 19, name, "ts tb", "e"), step=1 + i)
        f.add(rect(140, y, sec * 22, 27, cls, 3), step=1 + i)
        f.add(text(140 + sec * 22 + 6, y + 19, f"{sec:g} s", "ts td"), step=1 + i)
    f.add(line(690, 44, 690, 214, "lnd"), step=5)
    f.add(text(686, 40, "目标 25 s", "ts ta", "e"), step=5)
    f.add(text(20, 240, "端到端 ≈ 排队 + 预填充 + 输出 token 数 × TPOT；TTFT = 排队 + 预填充。", "ts td"), step=6)
    f.add(text(20, 264, "解码 400 × 50 ms 就占了 20 s：每步多 1 ms，端到端就多 0.4 s。所以 TPOT 要单独设指标。", "ts td"), step=6)
    f.add(text(20, 288, "余量留给排队抖动与重试；预算压到 0 的方案，在 P99 上一定会破。", "ts td"), step=7)
    f.save(OUT, anim=True)


def sizing_two_caps():
    f = Fig("sizing-two-caps", 720, 300, "单卡并发被两个天花板夹住：显存与 TPOT")
    x0, y0, w, h = 70, 50, 600, 160
    f.add(axes(x0, y0, w, h, xticks=[(0, "0"), (0.192, "50"), (0.385, "100"), (0.577, "150"), (0.769, "200"), (1, "260")],
               yticks=[(0, "0"), (0.4, "2000"), (0.8, "4000")]), step=0)
    W, KV, BW = 16e9, 0.302e9, 1.675e12
    def px(b): return x0 + b / 260 * w
    def py(t): return y0 + h - t / 5000 * h
    pts = [(px(b), py(b / ((W + b * KV) / BW))) for b in range(1, 261, 4)]
    f.add(polyline(pts, "va"), step=1)
    for i, (b, lab, ly, anchor, dx) in enumerate([
        (168.9, "TPOT 40 ms 上限 169", y0 + 14, "e", -6),
        (192.0, "显存上限 192", y0 + h - 6, "", 6),
    ]):
        x = px(b)
        f.add(line(x, y0, x, y0 + h, "lnd"), step=2 + i)
        f.add(text(x + dx, ly, lab, "ts ta", anchor), step=2 + i)
    tps = 168.9 / ((W + 168.9 * KV) / BW)
    f.add(dot(px(168.9), py(tps)) + text(px(168.9) + 10, y0 + 38, f"{tps:.0f} t/s", "ts tb"), step=4)
    f.add(text(20, 36, "每卡解码吞吐（tokens/s）", "ts td"), step=0)
    f.add(text(x0 + w / 2, 254, "每卡同时在跑的请求数（并发）", "ts td", "m"), step=4)
    f.add(text(20, 276, "曲线 = 并发 ÷ 每步时间；每步读「权重 + 并发 × 每请求 KV」，批越大权重摊得越薄。", "ts td"), step=5)
    f.add(text(20, 296, "实际可用并发 = min(169, 192) = 169：显存还有余，延迟先到顶。", "ts td"), step=5)
    f.save(OUT, anim=True)


def sizing_worked():
    f = Fig("sizing-worked", 720, 290, "算例：100 QPS、8B 模型、H100，需要多少卡")
    f.add(text(20, 26, "输入 2048 / 输出 256，TPOT P99 ≤ 40 ms，TTFT P99 ≤ 1.5 s", "tb"), step=0)
    boxes = [
        (16, "14.3 卡", "100 × 0.1435 GPU·s", "cb"),
        (182, "18.7 卡", "× 1.3 峰值与维护", "cw"),
        (348, "24 卡", "取整到 3 台 8 卡机", "cp"),
        (514, "≈ 60%", "最终水位，余量是真余量", "ca"),
    ]
    for i, (x, big, sub, cls) in enumerate(boxes):
        f.add(box(x, 46, 156, 76, big, cls, sub=sub, size=14), step=1 + i)
        if i < 3:
            f.add(arrow(x + 158, 84, x + 164, 84, "sizing-worked", "i"), step=1 + i)
    f.add(text(20, 162, "单卡：解码 169 并发 × 25 t/s/请求 ≈ 4222 tok/s → 每请求 0.061 GPU·s", "ts td"), step=5)
    f.add(text(20, 186, "　　　预填充 2 × 2048 × 8e9 ÷ (989e12 × 0.4) = 0.083 s", "ts td"), step=5)
    f.add(text(20, 210, "　　　合计 0.144 GPU·s/请求；100 QPS × 0.144 = 14.3 卡（预填充占 58%，解码占 42%）", "ts td"), step=5)
    f.add(text(20, 242, "余量 1.3 = 峰值 1.2 × 维护 1.08；再向上取到 8 卡节点，得到 24 卡。", "ts td"), step=6)
    f.add(text(20, 266, "注意：预填充比解码更吃卡——输入越长、QPS 越高，越要先把预填充算力配够。", "ts td"), step=7)
    f.save(OUT, anim=True)


def sizing_headroom():
    f = Fig("sizing-headroom", 720, 290, "余量要写成「买到了什么」，不是一句百分比")
    f.add(text(20, 26, "把 14.4 卡的基线一路加到 24 卡，每一步都对应一个具体风险", "tb"), step=0)
    segs = [("14.4", 14.4, "cb"), ("2.9", 2.9, "cw"), ("1.4", 1.4, "cp"), ("5.3", 5.3, "c0")]
    x, scale = 20, 25
    for i, (lab, v, cls) in enumerate(segs):
        w = v * scale
        f.add(rect(x, 46, w, 40, cls, 3) + text(x + w / 2, 72, lab, "ts tb", "m"), step=1 + i)
        x += w
    legend_rows = [
        ("cb", "业务基线 14.4 卡：100 QPS、0.144 GPU·s/请求"),
        ("cw", "峰值与突发 ×1.2 → +2.9 卡（早晚高峰、批量任务）"),
        ("cp", "维护与 N+1 ×1.08 → +1.4 卡（滚动升级、单卡故障）"),
        ("c0", "取整到 8 卡节点 → +5.3 卡（凑成 3 台整机）"),
    ]
    for i, (cls, lab) in enumerate(legend_rows):
        y = 124 + i * 30
        f.add(rect(20, y - 11, 14, 14, cls, 3) + text(44, y, lab, "ts td"), step=5 + i)
    f.add(text(20, 262, "合计 24 卡 = 3 台；其中 1 台可以顶上滚动升级或整机故障。", "ts tb"), step=9)
    f.add(text(20, 286, "上线后每月重算一次：QPS、输入长度、KV 命中率一变，这几段的比例就变。", "ts td"), step=10)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- hw-roadmap

def hw_roadmap_nv():
    f = Fig("hw-roadmap-nv", 720, 240, "NVIDIA 数据中心 GPU 代际：已发布与路线图")
    f.add(text(20, 26, "横轴为发布年份；虚线之后是路线图口径（GTC 公布），以最终产品为准", "ts td"), step=0)
    f.add(line(40, 78, 690, 78, "axis"), step=0)
    items = [
        ("H100", "2022", ["80 GB HBM3", "3.35 TB/s"], "ca"),
        ("H200", "2024", ["141 GB HBM3e", "4.8 TB/s"], "ca"),
        ("B200", "2024 发布", ["180 GB HBM3e", "8 TB/s"], "ca"),
        ("B300", "2025", ["288 GB HBM3e", "FP4 提升"], "ca"),
        ("Vera Rubin", "2026 量产", ["HBM4", "NVLink 6 3 TB/s"], "ca"),
        ("Rubin Ultra", "2027 路线图", ["NVL576 平台", "规格未定"], "cw"),
        ("Feynman", "2028 路线图", ["细节未公布", "—"], "c0"),
    ]
    for i, (name, year, specs, cls) in enumerate(items):
        x = 66 + i * 100
        f.add(dot(x, 78, "dotc") + text(x, 58, name, "ts tb", "m"), step=1 + i)
        f.add(text(x, 100, year, "ts td", "m") + lines(x, 122, specs, "ts td", "m", 17), step=1 + i)
        if i >= 5:
            f.add(rect(x - 30, 66, 60, 24, cls, 10), step=1 + i)
    f.add(text(20, 190, "B300 的 FP16 算力、Rubin 的单卡显存容量在公开口径里不一致，采购前回到规格书核对。", "ts td"), step=8)
    f.add(text(20, 214, "读法：前四代已量产，后三代是路线图；路线图的容量与带宽不要直接写进容量规划。", "ts td"), step=9)
    f.save(OUT, anim=True)


def hw_roadmap_ascend():
    f = Fig("hw-roadmap-ascend", 720, 240, "昇腾路线图：公开计划与未核实规格")
    f.add(text(20, 26, "910B/950PR/950DT 已有官网产品页；960/970 仍是路线图口径，规格未核实——这里不写具体 TFLOPS", "ts td"), step=0)
    f.add(line(40, 78, 690, 78, "axis"), step=0)
    items = [
        ("910B", "2023", ["量产主力", "HCCS 互联"], "ca"),
        ("910C", "2025", ["量产（报道）", "整机口径可查"], "ca"),
        ("950PR", "2026 Q1", ["推理优先", "官网产品页"], "ca"),
        ("950DT", "2026 Q4", ["训练与解码", "官网产品页"], "ca"),
        ("960", "2027 Q4", ["路线图", "未核实"], "c0"),
        ("970", "2028 Q4", ["路线图", "未核实"], "c0"),
    ]
    for i, (name, year, specs, cls) in enumerate(items):
        x = 72 + i * 112
        f.add(dot(x, 78, "dotc") + text(x, 58, name, "ts tb", "m"), step=1 + i)
        f.add(text(x, 100, year, "ts td", "m") + lines(x, 122, specs, "ts td", "m", 17), step=1 + i)
        if i >= 4:
            f.add(rect(x - 32, 66, 64, 24, cls, 10), step=1 + i)
    f.add(text(20, 190, "核对方法：以昇腾官网的产品页与 CANN 版本说明为准；媒体报道只用来判断时间点。", "ts td"), step=7)
    f.add(text(20, 214, "对部署者的影响：软件栈按 CANN 与 vLLM-Ascend 的发布节奏走，不要按传闻排期。", "ts td"), step=8)
    f.save(OUT, anim=True)


def hw_roadmap_trends():
    f = Fig("hw-roadmap-trends", 720, 290, "几代 GPU 的关键规格（量级）")
    f.add(text(20, 26, "看得见的方向：显存容量与带宽涨得最快，单卡功耗也在涨", "tb"), step=0)
    heads = [(24, "代际"), (200, "显存"), (320, "带宽"), (440, "FP16 dense"), (590, "单卡功耗")]
    for x, h in heads:
        f.add(text(x, 62, h, "ts tb"), step=0)
    rows = [
        ("H100 SXM", "80 GB HBM3", "3.35 TB/s", "989 TFLOPS", "700 W", "cb"),
        ("H200", "141 GB HBM3e", "4.8 TB/s", "989 TFLOPS", "700 W", "cb"),
        ("B200", "180 GB HBM3e", "8 TB/s", "~2250 TFLOPS", "~1000 W", "cw"),
        ("B300", "288 GB HBM3e", "8 TB/s", "~2250 TFLOPS", "~1400 W", "cw"),
        ("Vera Rubin", "HBM4", "≈16.3 TB/s（单卡）", "未核实", "未核实", "cw"),
    ]
    for i, (gen, mem, bw, fp16, pw, cls) in enumerate(rows):
        y = 76 + i * 34
        f.add(rect(16, y, 686, 28, cls, 3), step=1 + i)
        f.add(text(24, y + 19, gen, "ts tb") + text(200, y + 19, mem, "ts td") + text(320, y + 19, bw, "ts td")
              + text(440, y + 19, fp16, "ts td") + text(590, y + 19, pw, "ts td"), step=1 + i)
    f.add(text(20, 258, "FP16 dense 为不带稀疏的稠密算力；B200/B300 功耗随整机形态浮动；Rubin 带宽由官方 8 卡合计折算，容量未核实。", "ts td"), step=7)
    f.add(text(20, 282, "容量对应「并发」，带宽对应「解码速度」——两项正好是推理最缺的。", "ts td"), step=8)
    f.save(OUT, anim=True)


def hw_roadmap_softstack():
    f = Fig("hw-roadmap-softstack", 720, 300, "硬件变化落在推理软件栈上的五处")
    f.add(text(20, 26, "硬件每往前走一步，软件栈都要提前一年准备", "tb"), step=0)
    pairs = [
        ("HBM 容量 80 → 180 GB", "单卡装下更大模型与更多 KV：MLA、KV 量化收益变大"),
        ("低精度算力 FP8 / FP4 翻倍", "量化内核、校准与精度回归成为上线前必需"),
        ("NVLink 域扩到 72 卡", "大规模 TP / EP、MoE 专家并行、跨卡通信优化"),
        ("网卡 400G → 800G / 1.6T", "PD 分离与 KV 传输分层，Mooncake 类方案更值钱"),
        ("整柜功率走向 100 kW 级", "液冷、功耗遥测、整柜级健康检查与断电保护"),
    ]
    for i, (hw, sw) in enumerate(pairs):
        y = 44 + i * 46
        f.add(box(16, y, 252, 40, hw, "cb", size=12), step=1 + i)
        f.add(arrow(272, y + 20, 296, y + 20, "hw-roadmap-softstack", "a"), step=1 + i)
        f.add(box(300, y, 404, 40, sw, "ca", size=12), step=1 + i)
    f.add(text(20, 288, "先写内核、再等卡：新精度、新拓扑的适配周期往往比硬件发布更早开始。", "ts td"), step=6)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (cs_layers, cs_device_plugin, cs_request_modes,
               mon_layers, mon_dcgm_groups, mon_util_trap, mon_symptom_chain,
               fd_scope, fd_modes, fd_degrade, fd_drill,
               procurement_tco, procurement_hour_cost, procurement_buy_rent, procurement_depreciation,
               hw_map, hw_concurrency, hw_decode, hw_prefill, hw_interconnect,
               sizing_flow, sizing_latency_budget, sizing_two_caps, sizing_worked, sizing_headroom,
               hw_roadmap_nv, hw_roadmap_ascend, hw_roadmap_trends, hw_roadmap_softstack):
        fn()
        print("✓", fn.__name__)
