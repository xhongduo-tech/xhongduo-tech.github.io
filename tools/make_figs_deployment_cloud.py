#!/usr/bin/env python3
"""部署专题「云上与托管」插图：cloud-managed / cloud-k8s / cloud-cost。

用法：python tools/make_figs_deployment_cloud.py
输出：content/projects/topics/inference-deployment/figs/<页面 id>-*.svg

事实来源（2026-12 核实）：
  - Kubernetes v1.38.0（2026-12-16）；GPU 仅写 limits、requests 不写取 limits 值、扩展资源为整数
    https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/
  - NVIDIA GPU Operator 共享文档（time-slicing 无显存/故障隔离、-SHARED 标签、DCGM 限制）
    https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html
  - vLLM v0.35.0（2026-12-08）；docs/deployment/k8s.md（/health vs /health_generate、启动探针）
  - AWS Spot 中断通知：提前 2 分钟、尽力而为、建议每 5 秒轮询
    https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html
  - 图中价格与性能均为示例量级，不是任何厂商报价或承诺值。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (  # noqa: E402
    Fig, arrow, axes, badge, bar, box, bracket, dot, frame, legend, line, polyline,
    rect, text, wrapped,
)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "inference-deployment" / "figs"


# ---------------------------------------------------------------- cloud-managed

def cloud_managed_spectrum():
    f = Fig("cloud-managed-spectrum", 720, 332, "四种推理部署形态：从托管 API 到自建机房")
    f.add(text(20, 26, "四种形态：越往右可控性越强，固定成本与运维负担也越重", "tb"), step=0)
    cards = [
        (16, "托管 API", ["按 token 计费", "零闲置成本", "版本由厂商定"], "cb"),
        (192, "托管端点/专属容量", ["按实例小时或吞吐", "SLA 可选", "参数受限"], "cw"),
        (368, "云上自建 VM/K8s", ["按卡时（按需/竞价）", "版本参数全控", "运维自己扛"], "ca"),
        (544, "自建机房", ["CAPEX + 折旧", "最强控制与合规", "交付周期长"], "cp"),
    ]
    for i, (x, name, rows, cls) in enumerate(cards):
        f.add(rect(x, 46, 160, 168, cls, 6), step=1 + i)
        f.add(text(x + 80, 74, name, "ts tb", "m"), step=1 + i)
        for j, r in enumerate(rows):
            f.add(text(x + 80, 108 + j * 26, r, "ts td", "m"), step=1 + i)
    f.add(arrow(24, 248, 696, 248, "cloud-managed-spectrum", "i"), step=6)
    f.add(text(24, 272, "起点：省事、弹性高、按量付费", "ts td"), step=6)
    f.add(text(696, 272, "终点：可控、可定制、成本自己扛", "ts td", "e"), step=6)
    f.add(text(20, 312, "判定顺序：先问数据能不能出域；再问用量是否大到摊薄固定成本；最后问模型要不要自己改。", "ts td"), step=7)
    f.save(OUT, anim=True)


def cloud_managed_costmix():
    f = Fig("cloud-managed-costmix", 720, 360, "托管与自建的月成本随用量变化：示例量级")
    x0, y0, w, h = 90, 60, 590, 210
    xmax, ymax = 2000.0, 3200.0

    def mx(v):
        return x0 + v / xmax * w

    def my(v):
        return y0 + h - v / ymax * h

    f.add(text(20, 26, "月成本随用量怎么变：托管是纯变动成本，自建有固定底座（示例量级，不是报价）", "tb"), step=0)
    f.add(text(690, 50, "USD/月（示意）", "ts td", "e"), step=1)
    f.add(axes(x0, y0, w, h,
               xticks=[(0, "0"), (0.25, "500"), (0.5, "1000"), (0.75, "1500"), (1.0, "2000")],
               yticks=[(0, "0"), (1000 / 3200, "1000"), (2000 / 3200, "2000"), (3000 / 3200, "3000")]), step=1)
    f.add(polyline([(mx(0), my(0)), (mx(2000), my(3000))], "vb"), step=2)
    f.add(polyline([(mx(0), my(1200)), (mx(2000), my(1400))], "va"), step=2)
    f.add(dot(mx(857), my(1286), "dotc", 5), step=3)
    f.add(text(mx(857) + 10, my(1286) - 16, "盈亏平衡 ≈ 857 M token/月", "ts tb"), step=3)
    f.add(legend(100, 40, [("cb", "托管 API：纯变动成本"), ("ca", "自建：固定 + 低变动成本")], gap=250), step=4)
    f.add(text(20, 312, "示例假设：托管 1.5 USD/M token；自建固定 1200 USD/月、变动 0.10 USD/M token；横轴单位 M token/月。", "ts td"), step=5)
    f.add(text(20, 336, "交点只是纯算力口径：把人工与峰值冗余算进去，交点上移，托管更早划算（正文代码复算）。", "ts td"), step=5)
    f.save(OUT, anim=True)


def cloud_managed_trust():
    f = Fig("cloud-managed-trust", 720, 360, "托管推理的数据边界与审计证据")
    f.add(text(20, 26, "数据出域图：箭头每跨过一条边界，就多一条要写进合同或配置的约束", "tb"), step=0)
    f.add(box(16, 56, 146, 60, "你的应用\n网关/脱敏", "cb", size=12), step=1)
    f.add(arrow(162, 86, 190, 86, "cloud-managed-trust", "i"), step=2)
    f.add(frame(190, 44, 300, 150, "云厂商区域（按区域/地理路由）"), step=2)
    f.add(box(202, 70, 128, 42, "模型推理\n无状态？", "cb", size=12), step=3)
    f.add(box(346, 70, 128, 42, "滥用监测\n内容过滤", "cw", size=12), step=3)
    f.add(box(202, 124, 128, 42, "日志/追踪\n留存多久？", "c0", size=12), step=4)
    f.add(box(346, 124, 128, 42, "第三方端点\n路由可能出域", "cp", size=12), step=4)
    f.add(arrow(490, 86, 532, 86, "cloud-managed-trust", "i"), step=5)
    f.add(box(532, 56, 172, 60, "审计证据\n控制面≠数据面", "cw", size=12), step=5)
    f.add(text(20, 222, "合同与配置里逐条核对的 5 件事（看不见就别假设）：", "ts tb"), step=6)
    checks = [
        "① 数据在哪个区域处理与存储？跨区、跨地理、第三方路由会不会发生？",
        "② 提示与补全是否用于训练或改进模型？留存多久？能否关闭或另签条款？",
        "③ 日志记的是正文还是元数据？谁有权限读？密钥由谁托管、怎么轮换？",
        "④ 滥用监测与内容过滤在厂商侧是否必然发生？会留下什么副本？",
        "⑤ 审计能证明什么：控制面调用（谁调了 API）还是数据面访问（看了什么）？",
    ]
    for i, s in enumerate(checks):
        f.add(text(20, 248 + i * 21, s, "ts td"), step=7 + i)
    f.save(OUT, anim=True)


def cloud_managed_lockin():
    f = Fig("cloud-managed-lockin", 720, 350, "托管的锁定风险与提前留好的退出路径")
    f.add(text(20, 26, "锁定不是“用不用某家”，而是“换一家要几天”：每行都是一条要提前留的退路", "tb"), step=0)
    f.add(text(24, 52, "风险点", "ts tb"), step=1)
    f.add(text(170, 52, "锁定在哪里", "ts tb"), step=1)
    f.add(text(400, 52, "提前做的动作", "ts tb"), step=1)
    f.add(line(16, 60, 704, 60, "lnd"), step=1)
    rows = [
        ("API 与 SDK", "工具调用、结构化输出、流式与错误码语义各家不同", "在应用与厂商间加适配层，对契约做回归测试"),
        ("分词器与模板", "chat template、特殊 token、默认采样改变输入分布", "把模板与分词器版本纳入发布记录与评测集"),
        ("模型版本", "别名漂移、旧模型下线，没有“上一版”可回滚", "钉版本名；准备第二供应商或自建副本做回退"),
        ("数据与评测", "日志、评测集、微调数据留在平台里", "定期导出样本与指标；本地保留离线评测集"),
        ("配额与计费", "限额、突发拒绝、突发流量单价不变", "预算告警 + 降级队列；关键业务做配额预留"),
    ]
    for i, (a, b, c) in enumerate(rows):
        y = 68 + i * 46
        f.add(rect(16, y, 688, 38, "c0", 4), step=2 + i)
        f.add(text(24, y + 24, a, "ts tb"), step=2 + i)
        f.add(wrapped(170, y + 17, b, 214, "ts td", ""), step=2 + i)
        f.add(wrapped(400, y + 17, c, 292, "ts td", ""), step=2 + i)
    f.add(text(20, 312, "退出演练：每季度用第二路径跑一次同样的评测集（延迟、质量、成本三列），确认退路真的通。", "ts td"), step=8)
    f.add(text(20, 334, "指标：把“切换需要多少天”写进架构评审；超过一个月的锁定要在设计期解决。", "ts td"), step=8)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- cloud-k8s

def cloud_k8s_yaml_annot():
    f = Fig("cloud-k8s-yaml-annot", 720, 360, "一份能跑起来的推理 Pod YAML：资源、探针与共享内存")
    f.add(text(20, 26, "一份能跑起来的 YAML：把 GPU、宿主内存、启动探针与就绪探针一次写对", "tb"), step=0)
    f.add(rect(16, 44, 356, 268, "c0", 5), step=1)
    code = [
        "resources:",
        '  requests:',
        '    cpu: "8"          # 宿主 CPU',
        '    memory: 32Gi      # 分词/采样/缓存',
        '    nvidia.com/gpu: "2"  # 必须 = limits',
        '  limits:',
        '    cpu: "16"',
        '    memory: 64Gi',
        '    nvidia.com/gpu: "2"',
        "startupProbe:",
        "  httpGet: {path: /health, port: 8000}",
        "  periodSeconds: 10",
        "  failureThreshold: 60  # 等模型加载",
        "readinessProbe:",
        "  httpGet: {path: /health_generate, port: 8000}",
        "  timeoutSeconds: 30    # 大于 timeout_s",
    ]
    for i, s in enumerate(code):
        f.add(text(28, 64 + i * 16, s, "ts td"), step=2 + i)
    notes = [
        (66, "① GPU 只写 limits；requests 不写时取 limits 值，写了必须与 limits 相等。"),
        (128, "② GPU 是整数独占：多卡拓扑靠节点标签 + 整机独占，调度器只数数量。"),
        (190, "③ CPU/内存 request 别省：分词、采样、权重加载都吃宿主内存。"),
        (252, "④ 启动窗口 = periodSeconds × failureThreshold，要大于加载 + 编译 + 余量。"),
        (310, "⑤ /health 管活；/health_generate 管就绪，探针超时要大于 timeout_s。"),
    ]
    for i, (y, s) in enumerate(notes):
        f.add(wrapped(388, y, s, 316, "ts td", ""), step=8 + i)
    f.save(OUT, anim=True)


def cloud_k8s_sharing():
    f = Fig("cloud-k8s-sharing", 720, 346, "独占、MIG、时间片与 MPS：共享 GPU 就是拿隔离换利用率")
    f.add(text(20, 26, "四种 GPU 用法：先看隔离能力，再看资源名，最后才谈共享比例", "tb"), step=0)
    heads = [(24, "方式"), (136, "隔离能力"), (322, "资源名 / 粒度"), (476, "适用场景")]
    for x, s in heads:
        f.add(text(x, 52, s, "ts tb"), step=1)
    f.add(line(16, 60, 704, 60, "lnd"), step=1)
    rows = [
        ("独占整卡", "显存、算力、故障全隔离", "nvidia.com/gpu: N", "在线推理、TP 多卡、有 SLO"),
        ("MIG 切片", "硬件级显存与故障隔离，算力按档切", "nvidia.com/mig-<profile>: 1", "小模型多租户、开发与评测"),
        ("时间片", "无显存/故障隔离，进程等分时间", "nvidia.com/gpu（节点带 -SHARED）", "突发批处理、验证环境"),
        ("MPS", "进程级并发，共享显存", "需额外配置与客户端", "单机多小任务，不适合多租户"),
    ]
    for i, (a, b, c, d) in enumerate(rows):
        y = 68 + i * 58
        f.add(rect(16, y, 688, 50, "c0", 4), step=2 + i)
        f.add(text(24, y + 28, a, "ts tb"), step=2 + i)
        f.add(wrapped(136, y + 20, b, 176, "ts td", "", 15), step=2 + i)
        f.add(wrapped(322, y + 20, c, 146, "ts td", "", 15), step=2 + i)
        f.add(wrapped(476, y + 20, d, 214, "ts td", "", 15), step=2 + i)
    f.add(text(20, 306, "NVIDIA GPU Operator 文档原话：时间片放弃 MIG 的显存与故障隔离——只在“总比没有强”的负载上用。", "ts td"), step=6)
    f.add(text(20, 328, "资源名以实际上报为准：先 kubectl describe node 看 allocatable，再写 Pod 申请。", "ts td"), step=6)
    f.save(OUT, anim=True)


def cloud_k8s_coldstart():
    f = Fig("cloud-k8s-coldstart", 720, 340, "冷启动的时间都去哪了：模型加载必须计入启动探针窗口")
    f.add(text(20, 26, "从决定扩容到能接流量：每一段都要时间，启动探针窗口必须盖住全部（示例量级）", "tb"), step=0)
    x_end = 680.0
    x0 = 60.0
    span_s = 420.0
    px_per_s = (x_end - x0) / span_s

    def mx(s):
        return x0 + s * px_per_s

    segs = [
        (0, 75, "c0", "节点供给 75s"),
        (75, 225, "cb", "镜像拉取 150s"),
        (225, 289, "cp", "权重读取 64s"),
        (289, 384, "cw", "初始化/编译 95s"),
    ]
    for a, b, cls, _ in segs:
        f.add(rect(mx(a), 70, mx(b) - mx(a), 30, cls, 2), step=1)
    f.add(dot(mx(384), 85, "dotc", 6), step=2)
    f.add(text(mx(384) + 10, 70 - 8, "就绪 384s", "ts tb"), step=2)
    f.add(line(x0, 116, x_end, 116, "axis"), step=3)
    for s in (0, 60, 120, 180, 240, 300, 360, 420):
        f.add(line(mx(s), 116, mx(s), 121, "axis"), step=3)
        f.add(text(mx(s), 136, f"{s}s" if s == 420 else str(s), "ts td", "m"), step=3)
    f.add(bracket(mx(0), mx(300), 166, "10×30 = 300s：就绪在 384s → 容器被杀", "lnd", up=False), step=4)
    f.add(text(20, 208, "改成 10×60 = 600s ≥ 384s + 余量 20s → 通过；periodSeconds=10 时 failureThreshold 至少 41。", "ts td"), step=5)
    f.add(legend(20, 238, [("c0", "节点供给 75s"), ("cb", "镜像拉取 150s"), ("cp", "权重读取 64s"), ("cw", "初始化/编译 95s")], gap=150), step=6)
    f.add(text(20, 276, "冷启动 ≈ 供给 75 + 拉镜像 150 + 读权重 64 + 初始化 95 = 384 s（按你的镜像、盘与模型替换重算）。", "ts td"), step=7)
    f.add(text(20, 300, "初始化包含引擎启动、编译/图捕获、KV 定容；权重建议放在节点本地盘或高速共享存储。", "ts td"), step=7)
    f.add(text(20, 324, "检查点：kubectl get events 看 Pod 创建到 Ready 的真实秒数，别用容器启动时间代替。", "ts td"), step=7)
    f.save(OUT, anim=True)


def cloud_k8s_tenant():
    f = Fig("cloud-k8s-tenant", 720, 322, "多租户隔离的六层边界：每一层拦住一类冲突")
    f.add(text(20, 26, "多租户隔离不是“建个 namespace”：六层各拦一类冲突，缺一层就会在故障时暴露", "tb"), step=0)
    heads = [(24, "层"), (140, "手段"), (420, "拦住什么")]
    for x, s in heads:
        f.add(text(x, 52, s, "ts tb"), step=1)
    f.add(line(16, 60, 704, 60, "lnd"), step=1)
    rows = [
        ("命名空间", "Namespace + ResourceQuota + LimitRange", "超额申请、互相挤占"),
        ("节点", "taints/tolerations + 专用节点池 + 独占整卡", "跨租户争抢与性能干扰"),
        ("网络", "NetworkPolicy 默认拒绝，只放必要入口", "越权访问其他租户的服务"),
        ("存储", "每租户独立 PVC 与缓存目录，不用共享 hostPath", "权重与缓存串读、误删"),
        ("调度", "PriorityClass + PDB；批任务可被抢占", "批任务挤掉在线推理"),
        ("审计", "RBAC 最小权限、审计日志、非 root 运行", "误操作、越权与无法追责"),
    ]
    for i, (a, b, c) in enumerate(rows):
        y = 68 + i * 38
        f.add(rect(16, y, 688, 32, "c0", 4), step=2 + i)
        f.add(text(24, y + 21, a, "ts tb"), step=2 + i)
        f.add(text(140, y + 21, b, "ts td"), step=2 + i)
        f.add(text(420, y + 21, c, "ts td"), step=2 + i)
    f.add(text(20, 314, "监控补一刀：时间片下 DCGM-Exporter 无法把指标归到容器（NVIDIA 文档），隔离失效时你会说不清是谁慢。", "ts td"), step=8)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- cloud-cost

def cloud_cost_levers():
    f = Fig("cloud-cost-levers", 720, 332, "成本优化的三个乘数：单价、使用率、浪费")
    f.add(text(20, 26, "月成本拆成三个乘数：降单价、提使用率、减浪费——三招互相牵制", "tb"), step=0)
    cards = [
        (16, "① 降单价", ["承诺折扣 / 预留", "竞价（会中断）", "检查点：折后卡时单价"], "cb"),
        (248, "② 提使用率", ["混部、错峰填谷", "批处理填谷", "检查点：GPU 有效占用"], "cw"),
        (480, "③ 减浪费", ["按需扩缩、关闲置", "少买过强卡型", "检查点：扩容成功率"], "ca"),
    ]
    for i, (x, name, rows, cls) in enumerate(cards):
        f.add(rect(x, 46, 216, 158, cls, 6), step=1 + i)
        f.add(text(x + 108, 76, name, "tb", "m"), step=1 + i)
        for j, r in enumerate(rows):
            f.add(text(x + 108, 112 + j * 28, r, "ts td", "m"), step=1 + i)
    f.add(text(20, 244, "月成本 ≈ Σ(卡时单价 × 开机小时) + 存储/网络 + 人工与浪费", "tb"), step=5)
    f.add(text(20, 276, "三招互相牵制：竞价便宜但会打断；扩缩省钱但要付冷启动；混部提利用率但会互相拖慢。", "ts td"), step=6)
    f.add(text(20, 300, "先用监控量出每个副本的“有效服务卡时”，再决定动哪一招；别先调价。", "ts td"), step=6)
    f.save(OUT, anim=True)


def cloud_cost_spot_timeline():
    f = Fig("cloud-cost-spot-timeline", 720, 340, "竞价实例中断：2 分钟通知够不够，取决于替代副本多久就绪")
    f.add(text(20, 26, "一次竞价中断的时间线：通知到回收只有约 2 分钟，替代副本耗时决定缺口", "tb"), step=0)
    x0, x_end, span_s = 60.0, 680.0, 240.0
    px_per_s = (x_end - x0) / span_s

    def mx(s):
        return x0 + s * px_per_s

    f.add(arrow(x0, 222, x_end, 222, "cloud-cost-spot-timeline", "i"), step=1)
    for s in (0, 60, 120, 180, 240):
        f.add(line(mx(s), 222, mx(s), 227, "axis"), step=1)
        f.add(text(mx(s), 240, f"{s}s", "ts td", "m"), step=1)
    f.add(text(20, 92, "竞价节点", "ts tb"), step=2)
    f.add(rect(mx(0), 72, mx(120) - mx(0), 36, "cb", 3), step=2)
    f.add(text(mx(60), 95, "服务中（0–120s）", "ts td", "m"), step=2)
    f.add(rect(mx(120), 72, mx(240) - mx(120), 36, "c0", 3), step=2)
    f.add(text(mx(180), 95, "被回收", "ts td", "m"), step=2)
    f.add(text(20, 148, "按需替代", "ts tb"), step=3)
    parts = [(5, 45, "cw", "拉起节点 40s"), (45, 165, "cp", "加载模型 120s"), (165, 240, "ca", "可服务")]
    for a, b, cls, lab in parts:
        f.add(rect(mx(a), 128, mx(b) - mx(a), 36, cls, 3), step=3)
        f.add(text((mx(a) + mx(b)) / 2, 151, lab, "ts td", "m"), step=3)
    f.add(bracket(mx(120), mx(165), 186, "缺口 45s：120s→165s 无人接流量", "lnd", up=False), step=4)
    f.add(text(20, 278, "中断通知：AWS 文档写明提前 2 分钟、尽力而为、建议每 5 秒轮询；其他云的提前量不同，以你的云文档为准。", "ts td"), step=5)
    f.add(text(20, 302, "算账：替代副本就绪 = 发现延迟 + 供节点 + 读权重 + 初始化；大于通知提前量就会掉容量。", "ts td"), step=5)
    f.add(text(20, 326, "用法边界：批量/离线/评测用竞价；在线 SLO 的基线容量不用竞价兜底，只拿来加裕度。", "ts td"), step=5)
    f.save(OUT, anim=True)


def cloud_cost_portfolio():
    f = Fig("cloud-cost-portfolio", 720, 356, "一天 24 小时的容量组合：预留基线 + 按需补峰 + 谷段竞价批处理")
    x0, w = 64, 616
    y0, h = 60, 190
    ymax = 110.0

    def mx(hr):
        return x0 + hr / 24.0 * w

    def my(v):
        return y0 + h - v / ymax * h

    demand = [30, 26, 22, 20, 20, 24, 32, 44, 58, 70, 76, 78, 72, 70, 74, 78, 84, 92, 98, 100, 92, 76, 58, 42]
    f.add(text(20, 26, "容量组合：预留基线按谷值定，峰值用按需补，谷段空出的卡跑竞价批处理（示例量级）", "tb"), step=0)
    f.add(axes(x0, y0, w, h,
               xticks=[(i / 24, f"{i}h") for i in (0, 4, 8, 12, 16, 20, 24)],
               yticks=[(0, "0"), (40 / 110, "40"), (80 / 110, "80"), (1.0, "100+")]), step=1)
    f.add(line(x0, my(40), x0 + w, my(40), "lnd"), step=2)
    f.add(text(692, my(40) + 18, "预留基线 40 卡（覆盖谷值）", "ts td", "e"), step=2)
    pts = [(mx(i + 0.5), my(d)) for i, d in enumerate(demand)]
    f.add(polyline(pts, "vb"), step=3)
    f.add(text(mx(3), 244, "谷段跑批处理（竞价 / MIG 切片）", "ts td", "m"), step=4)
    for hr, d in ((1.5, 26), (18.5, 100)):
        f.add(dot(mx(hr), my(d), "dotc", 4), step=4)
    f.add(text(mx(20.5) + 4, my(95) - 6, "峰值段：按需补峰", "ts td", "e"), step=4)
    f.add(text(20, 296, "组合：预留/承诺覆盖谷值基线（40 卡），按需补峰（需求 − 40），谷段空出的卡跑竞价批处理。", "ts td"), step=5)
    f.add(text(20, 318, "预留基线取 P20–P30 分位：取均值会在谷段浪费，取峰值等于全按需（复算见正文）。", "ts td"), step=5)
    f.add(text(20, 340, "错峰的前提是批任务可延迟、可重试；在线请求不能推迟，只能用弹性与混部。", "ts td"), step=5)
    f.save(OUT, anim=True)


def cloud_cost_elasticity():
    f = Fig("cloud-cost-elasticity", 720, 352, "弹性的边界：冷启动 6.4 分钟，决定突发多长才值得扩")
    f.add(text(20, 26, "冷启动 6.4 分钟（示例，来自上一页 384s）时，多长的突发才值得开弹性", "tb"), step=0)
    bx, bw = 130.0, 550.0
    scale = bw / 60.0  # 每分钟像素

    cold_min = 6.4
    rows = [(5, "突发 5 分钟"), (15, "突发 15 分钟"), (60, "突发 60 分钟")]
    verdicts = [
        "0 分钟可用：还没就绪就结束 → 不要扩，保持常驻副本。",
        "有效 8.6 分钟（57%）：扩一个副本勉强回本，且必须预热。",
        "有效 53.6 分钟（89%）：弹性划算了，但要先确认有节点可拉。",
    ]
    for i, (mins, title) in enumerate(rows):
        y = 56 + i * 82
        f.add(text(20, y + 20, title, "ts tb"), step=1 + i)
        total_w = mins * scale
        cold_w = min(mins, cold_min) * scale
        f.add(rect(bx, y, cold_w, 28, "cw", 3), step=1 + i)
        if mins > cold_min:
            f.add(rect(bx + cold_w, y, total_w - cold_w, 28, "ca", 3), step=1 + i)
        f.add(text(bx, y + 50, verdicts[i], "ts td"), step=1 + i)
    f.add(line(bx + cold_min * scale, 44, bx + cold_min * scale, 286, "lnd"), step=5)
    f.add(text(bx + cold_min * scale, 40, "冷启动 6.4 分钟", "ts tb", "m"), step=5)
    f.add(legend(150, 300, [("cw", "冷启动（不可服务）"), ("ca", "可服务时间")], gap=200), step=6)
    f.add(text(20, 326, "边界：突发时长必须明显大于“发现负载 + 供节点 + 拉镜像 + 读权重 + 初始化 + 摘流”。", "ts td"), step=6)
    f.add(text(20, 346, "另一头是缩容：缩到 0 后第一个请求要等完整冷启动；交互服务宁可留 1 个常驻副本。", "ts td"), step=6)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (cloud_managed_spectrum, cloud_managed_costmix, cloud_managed_trust, cloud_managed_lockin,
               cloud_k8s_yaml_annot, cloud_k8s_sharing, cloud_k8s_coldstart, cloud_k8s_tenant,
               cloud_cost_levers, cloud_cost_spot_timeline, cloud_cost_portfolio, cloud_cost_elasticity):
        fn()
        print("✓", fn.__name__)
