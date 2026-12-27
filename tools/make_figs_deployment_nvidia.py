#!/usr/bin/env python3
"""部署专题「NVIDIA 服务器部署」插图：nvidia-single / nvidia-multi / nvidia-production / nvidia-tuning。

用法：python tools/make_figs_deployment_nvidia.py
输出：content/projects/topics/inference-deployment/figs/<页面 id>-*.svg

单机、多机与调参示例采用 vLLM v0.35.0。
  - vllm/engine/arg_utils.py、vllm/config/parallel.py 与 config/scheduler.py
  - vllm/v1/core/kv_cache_manager.py 和 vllm/config/cache.py
  - docs/serving/online_serving/README.md 与 docs/serving/parallelism_scaling.md
  - docs/deployment/docker.md 及 docker/Dockerfile
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (  # noqa: E402
    Fig, arrow, badge, bar, box, bracket, frame, grid, line, rect, text, wrapped,
)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "inference-deployment" / "figs"


# ---------------------------------------------------------------- nvidia-single

def nvidia_single_startup():
    f = Fig("nvidia-single-startup", 720, 350, "从启动命令到生成就绪的六处检查")
    f.add(text(20, 26, "六处检查，逐项对照配置、可用资源和实际回复", "tb"), step=0)
    rows = [
        ("① 参数与模型", "核对模型快照、精度、最大长度与并行布局", "读配置时区分显式参数和实际生效值", "cb"),
        ("② 检查端口", "区分宿主机发布失败和容器内服务监听失败", "Docker 运行状态、容器日志和端口映射", "cb"),
        ("③ 加载权重", "核对目录、分片、实际设备编号与后端", "注意只读挂载里的符号链接", "cw"),
        ("④ 捕获与预热", "首次编译与缓存复用分开测量", "对照编译、图捕获和后续普通解码", "cw"),
        ("⑤ KV 定容", "区分可用块数与按最大长度折算的请求数", "GPU KV cache size 与实际驻留量", "ca"),
        ("⑥ 生成就绪", "检查各引擎进程，再发送真实请求", "/health_generate 与首条回答", "ca"),
    ]
    for i, (name, what, log, cls) in enumerate(rows):
        y = 46 + i * 46
        f.add(box(20, y, 120, 34, name, cls), step=1 + i)
        f.add(text(156, y + 15, what, "ts td"), step=1 + i)
        f.add(text(156, y + 31, "观察 " + log, "ts td"), step=1 + i)
        if i:
            f.add(arrow(80, y - 11, 80, y - 2, "nvidia-single-startup", "i"), step=1 + i)
    f.add(text(20, 342, "不同后端的日志顺序可能交错。端口能够连接，仍要继续核对生成路径。", "ts td"), step=8)
    f.save(OUT, anim=True)


def nvidia_single_args():
    f = Fig("nvidia-single-args", 720, 372, "启动命令逐项拆开：默认值来自源码")
    f.add(text(20, 26, "先核对五个启动参数，区分默认值与本机实际配置", "tb"), step=0)
    f.add(rect(16, 40, 688, 34, "c0", 5), step=1)
    f.add(text(28, 62, "vllm serve <模型路径> --port 8000 --max-model-len 16384 --served-model-name chat", "ts td"), step=1)
    f.add(text(20, 104, "参数（示例）", "ts tb"), step=2)
    f.add(text(300, 104, "默认值（v0.35.0）", "ts tb"), step=2)
    f.add(text(470, 104, "什么时候改它", "ts tb"), step=2)
    f.add(line(16, 112, 704, 112, "lnd"), step=2)
    rows = [
        ("--port 8000", "8000（FrontendArgs.port）", "端口被占，或一机多实例"),
        ("--tensor-parallel-size 1", "1", "单卡放不下：先算显存账本"),
        ("--max-model-len 16384", "取模型配置推导值", "核对输入和输出总长"),
        ("--gpu-memory-utilization", "未设 → 扩展 KV 下 1.0", "为额外的显存分配留空间"),
        ("--served-model-name chat", "模型路径或仓库名", "客户端只认稳定名字时"),
    ]
    for i, (a, b, c) in enumerate(rows):
        y = 122 + i * 44
        f.add(rect(16, y, 688, 36, "c0", 4), step=3 + i)
        f.add(text(28, y + 23, a, "ts td"), step=3 + i)
        f.add(text(300, y + 23, b, "ts td"), step=3 + i)
        f.add(text(470, y + 23, c, "ts td"), step=3 + i)
    f.add(text(20, 362, "首次运行保存完整参数、模型快照和镜像摘要。每次改动后重测相同负载。", "ts td"), step=9)
    f.save(OUT, anim=True)


def nvidia_single_errors():
    f = Fig("nvidia-single-errors", 720, 392, "六种启动报错：关键字、根因、怎么改")
    f.add(text(20, 26, "六类故障。先查哪项约束失效，再做可验证的对照", "tb"), step=0)
    f.add(text(28, 50, "报错关键字", "ts tb"), step=1)
    f.add(text(228, 50, "根因", "ts tb"), step=1)
    f.add(text(474, 50, "怎么改", "ts tb"), step=1)
    f.add(line(16, 58, 704, 58, "lnd"), step=1)
    rows = [
        ("KV 池不足", "No available memory", "权重与激活占满预算", "查其他进程与可用显存", "ca"),
        ("上下文装不下", "available KV too small", "最长请求需要更多 KV", "缩短上限复测，核对业务需求", "cw"),
        ("超过模型上限", "greater than the derived", "给定长度超过模型推导值", "核对位置编码与模型配置", "cw"),
        ("TP 不整除", "must be divisible", "查询头数无法均分", "改并行度，检查分层支持", "cp"),
        ("端口被占", "address already in use", "端口已有监听者", "区分宿主机与容器内的监听", "cp"),
        ("模板不一致", "正文异常或报错", "消息渲染与训练时不符", "对照分词编号与生成提示", "cb"),
    ]
    for i, (lab, sub, cause, fix, cls) in enumerate(rows):
        y = 64 + i * 52
        f.add(badge(30, y + 18, str(i + 1), cls), step=2 + i)
        f.add(text(48, y + 16, lab, "tb"), step=2 + i)
        f.add(text(48, y + 33, sub, "ts td"), step=2 + i)
        f.add(wrapped(228, y + 18, cause, 226, "ts td", ""), step=2 + i)
        f.add(wrapped(474, y + 18, fix, 226, "ts td", ""), step=2 + i)
    f.add(text(20, 382, "模板差异有时不会触发报错。把已知消息的分词结果也纳入回归。", "ts td"), step=9)
    f.save(OUT, anim=True)


def nvidia_single_request():
    f = Fig("nvidia-single-request", 720, 306, "第一次请求的四个检查点")
    f.add(text(20, 26, "沿实际请求依次核验服务", "tb"), step=0)
    steps = [
        ("① 探活", "/health", "服务与引擎存活"),
        ("② 就绪", "/health_generate", "检查各进程生成能力"),
        ("③ 列模型", "/v1/models", "核对别名 chat"),
        ("④ 发请求", "/v1/chat/completions", "核对停止原因和正文"),
    ]
    for i, (name, ep, note) in enumerate(steps):
        x = 20 + i * 172
        f.add(box(x, 44, 156, 40, name, "cb" if i < 2 else "ca", sub=ep), step=1 + i)
        f.add(wrapped(x, 102, note, 150, "ts td", ""), step=1 + i)
        if i:
            f.add(arrow(x - 14, 64, x - 2, 64, "nvidia-single-request", "i"), step=1 + i)
    f.add(text(20, 160, "固定问题，只接受一个数字。HTTP 200 后继续检查三项。", "ts tb"), step=6)
    f.add(rect(16, 170, 688, 68, "c0", 5), step=6)
    f.add(text(28, 190, "model = chat", "ts td"), step=6)
    f.add(text(28, 211, "choices[0].finish_reason = stop", "ts td"), step=6)
    f.add(text(28, 232, "choices[0].message.content = 5", "ts td"), step=6)
    f.add(text(20, 262, "若停止原因是 length，哪怕恰好已有正确数字，也要检查输出预算和模板。", "ts td"), step=7)
    f.add(text(20, 284, "这是固定问答的验收条件。工具调用和开放问题另设规则。", "ts td"), step=7)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- nvidia-multi

def nvidia_multi_topology():
    f = Fig("nvidia-multi-topology", 720, 368, "TP 与 PP 切的东西不同，通信也不同")
    f.add(text(20, 26, "稠密模型示例。张量并行在层内汇总，流水线在阶段之间传递", "tb"), step=0)
    f.add(frame(16, 42, 338, 252, "TP=4：每层权重切 4 份"), step=1)
    for r in range(4):
        f.add(text(20, 86 + r * 42, f"层{r}", "ts td"), step=2)
    f.add(grid(54, 72, 4, 4, 68, 34, cls_fn=lambda r, c: "cb" if (r + c) % 2 == 0 else "cw",
               label_fn=lambda r, c: "1/4", gap=6), step=2)
    f.add(text(30, 268, "本例前向每层两次 all-reduce", "ts td"), step=3)
    f.add(text(30, 286, "跨机时要实测小包与大包", "ts td"), step=3)
    f.add(frame(366, 42, 338, 252, "PP=2：按层切两半"), step=4)
    f.add(box(384, 80, 122, 150, "stage 0\n层 0–15", "cb"), step=5)
    f.add(box(558, 80, 122, 150, "stage 1\n层 16–31", "cw"), step=5)
    f.add(arrow(510, 150, 554, 150, "nvidia-multi-topology", "i"), step=5)
    f.add(text(532, 140, "激活", "ts td", "m"), step=5)
    f.add(text(380, 256, "在阶段边界传递激活", "ts td"), step=6)
    f.add(text(380, 276, "不同微批可在两个阶段同时执行", "ts td"), step=6)
    f.add(text(20, 322, "选型起点：单机内优先 TP（NVLink 域内）；跨机先问有没有 IB/RoCE 与 GPUDirect RDMA。", "ts td"), step=7)
    f.add(text(20, 344, "本例按普通稠密注意力切分。更换模型时先确认支持的并行布局。", "ts td"), step=7)
    f.save(OUT, anim=True)


def nvidia_multi_launch():
    f = Fig("nvidia-multi-launch", 720, 396, "三种多卡启动方式与对应检查点")
    f.add(text(20, 26, "同一模型，三种部署选择。先核对每台机器上的进程与设备", "tb"), step=0)
    f.add(frame(16, 42, 688, 92, "A. 单机多卡：一条命令"), step=1)
    f.add(text(30, 80, "vllm serve /models/qwen3-32b --tensor-parallel-size 8", "ts td"), step=1)
    f.add(text(30, 104, "本例八卡都参与，TP 为 8，PP 为 1。核对八个进程的设备归属。", "ts td"), step=2)
    f.add(text(30, 124, "主机有更多空闲设备时，进程总数不一定等于机器上的物理卡数。", "ts td"), step=2)
    f.add(frame(16, 144, 688, 122, "B. 多机（mp 后端）：每节点各起一条命令"), step=3)
    f.add(text(30, 182, "共同配置    --tensor-parallel-size 8 --pipeline-parallel-size 2 --nnodes 2", "ts td"), step=3)
    f.add(text(30, 206, "主节点    --node-rank 0       第二台    --node-rank 1 --headless", "ts td"), step=4)
    f.add(text(30, 230, "两台使用同一个会合地址和端口。主节点单独提供 HTTP。", "ts td"), step=4)
    f.add(text(30, 252, "本例共 16 个工作进程。核对 TP 分组是否留在机内。", "ts td"), step=5)
    f.add(frame(16, 276, 688, 108, "C. Ray 后端，先建集群，再提交一次服务"), step=6)
    f.add(text(30, 314, "每台节点设置自己的 VLLM_HOST_IP。模型在所有容器内使用同一路径。", "ts td"), step=6)
    f.add(text(30, 338, "ray status    ·    ray list nodes", "ts td"), step=6)
    f.add(text(30, 362, "核对可见卡数，在一处启动 vllm serve，并指定 --distributed-executor-backend ray", "ts td"), step=7)
    f.save(OUT, anim=True)


def nvidia_multi_nccl():
    f = Fig("nvidia-multi-nccl", 720, 344, "怎么确认跨机通信真的走了 RDMA")
    f.add(text(20, 26, "检查每一对跨机进程使用的传输路径", "tb"), step=0)
    steps = [
        ("① 看拓扑", "nvidia-smi topo -m"),
        ("② 开日志", "NCCL_DEBUG=TRACE"),
        ("③ 找关键字", "NET/IB 还是 Socket"),
        ("④ 判读", "按通道复核路径"),
    ]
    for i, (name, sub) in enumerate(steps):
        x = 20 + i * 172
        f.add(box(x, 44, 156, 42, name, "cb", sub=sub), step=1 + i)
        if i:
            f.add(arrow(x - 14, 65, x - 2, 65, "nvidia-multi-nccl", "i"), step=1 + i)
    f.add(box(20, 116, 330, 66, "直连示例    NET/IB/GDRDMA", "ca", sub="日志出现 via NET/IB/GDRDMA"), step=5)
    f.add(text(28, 206, "· NCCL_IB_HCA 指向 IB 网卡（如 mlx5_0）", "ts td"), step=5)
    f.add(text(28, 226, "· 查设备映射、共享内存和页锁定权限", "ts td"), step=5)
    f.add(text(28, 246, "· 两个节点的网卡名可以不同，变量要逐节点对", "ts td"), step=5)
    f.add(box(374, 116, 330, 66, "套接字示例    NET/Socket", "cw", sub="日志出现 via NET/Socket：走 TCP"), step=6)
    f.add(text(382, 206, "· NCCL_SOCKET_IFNAME 选错网卡：挂住或极慢", "ts td"), step=6)
    f.add(text(382, 226, "· 环境里有 NCCL_IB_DISABLE=1：把 IB 主动关了", "ts td"), step=6)
    f.add(text(382, 246, "· 驱动/容器没暴露 RDMA 设备：先查 /dev/infiniband", "ts td"), step=6)
    f.add(text(20, 284, "在受控测试中记录两端进程、对端和实际传输通道。一次只改变一项网络配置。", "ts td"), step=7)
    f.add(text(20, 306, "本地拓扑中 SYS 表示经过 NUMA 节点之间的互联，不能据此推断跨机传输。", "ts td"), step=7)
    f.add(text(20, 328, "文档依据：docs/serving/parallelism_scaling.md 的 GPUDirect RDMA 一节。", "ts td"), step=7)
    f.save(OUT, anim=True)


def nvidia_multi_checkpoints():
    f = Fig("nvidia-multi-checkpoints", 720, 356, "多机启动前与启动后的检查点")
    f.add(text(20, 26, "两台八卡主机，TP 为 8，PP 为 2，预填充上下文并行度为 1", "tb"), step=0)
    f.add(frame(16, 42, 338, 268, "启动前（每台都要过）"), step=1)
    pre = [
        "镜像摘要一致，核对驱动兼容性",
        "模型路径与哈希一致，放本地盘优先",
        "NCCL_SOCKET_IFNAME 指对那块网卡",
        "VLLM_HOST_IP 设为内网可达地址",
        "核对会合端口与 HTTP 监听范围",
        "检查共享内存，按需核对直连权限",
    ]
    for i, s in enumerate(pre):
        f.add(badge(32, 80 + i * 38, str(i + 1), "cb"), step=2 + i)
        f.add(text(52, 84 + i * 38, s, "ts td"), step=2 + i)
    f.add(frame(366, 42, 338, 268, "启动后（看这几个数）"), step=2)
    post = [
        "逐阶段核对占用与可用 KV 容量",
        "world_size = TP × PP = 16",
        "/health_generate 返回 200",
        "核对目标数据通道与实际路径",
        "一次 bench：对比单机 TP 的 goodput",
        "逐次解释抢占、等待和失败",
    ]
    for i, s in enumerate(post):
        f.add(badge(382, 80 + i * 38, str(i + 1), "ca"), step=3 + i)
        f.add(text(402, 84 + i * 38, s, "ts td"), step=3 + i)
    f.add(text(20, 336, "把这张表写成脚本：任一检查点不过就不发流量，别靠人肉记。", "ts td"), step=9)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- nvidia-production

def nvidia_production_layers():
    f = Fig("nvidia-production-layers", 720, 388, "镜像分层：稳定层在下，变化快的层在上")
    f.add(text(20, 26, "分层原则：越靠下越稳定；把稳定层放前面、变化快的放最后，构建缓存与拉取才省", "tb"), step=0)
    rows = [
        ("你的 Dockerfile：额外依赖、启动脚本、默认参数", "每次发布", "ca"),
        ("vLLM wheel 与编译扩展（torch、triton、flashinfer 产物）", "每次升级", "cw"),
        ("Python、PyTorch 与 NCCL（按发布标签核对）", "跟镜像走", "cw"),
        ("nvidia/cuda:13.2.1-base-ubuntu24.04（基础镜像）", "几乎不变", "cb"),
    ]
    for i, (label, freq, cls) in enumerate(rows):
        y = 46 + i * 58
        f.add(rect(20, y, 440, 46, cls, 4), step=1 + i)
        f.add(text(32, y + 28, label, "ts td"), step=1 + i)
        f.add(text(478, y + 28, freq, "ts td"), step=1 + i)
    f.add(rect(20, 278, 440, 46, "cp", 4), step=5)
    f.add(text(32, 306, "模型权重：挂载卷或对象存储，不进镜像", "ts td"), step=5)
    f.add(text(478, 306, "每模型一份", "ts td"), step=5)
    f.add(text(20, 350, "为什么权重不进镜像：体积通常是镜像的数倍，拉取慢、缓存失效，还把许可证带进镜像。", "ts td"), step=6)
    f.add(text(20, 372, "检查命令：docker images 看总量 → docker history 看哪层最大 → 只重建从变化那层往上。", "ts td"), step=6)
    f.save(OUT, anim=True)


def nvidia_production_probes():
    f = Fig("nvidia-production-probes", 720, 344, "探针分工：活、就绪、停机各看什么")
    f.add(text(20, 26, "两个接口分工不同：/health 管“活着”，/health_generate 管“现在能生成”", "tb"), step=0)
    segs = [
        (20, 180, "startup：进程与加载", "c0"),
        (200, 170, "loading：加载+捕获", "cw"),
        (370, 220, "serving：接流量", "ca"),
        (590, 100, "异常", "cp"),
    ]
    for x, w, label, cls in segs:
        f.add(bar(x, 44, w, 40, label, cls), step=1)
    f.add(line(20, 96, 690, 96, "lnd"), step=1)
    f.add(box(20, 108, 150, 40, "/health", "cb", sub="liveness"), step=2)
    f.add(wrapped(190, 124, "进程与引擎活着就 200；挂了才重启。别用 /health_generate 当存活：集体通信慢会被误杀。", 500, "ts td", ""), step=2)
    f.add(box(20, 158, 150, 40, "/health_generate", "ca", sub="readiness"), step=3)
    f.add(wrapped(190, 174, "每个 rank 都能跑一次前向才 200；失败 503 并返回原因（probe_timeout 等）。", 500, "ts td", ""), step=3)
    f.add(text(190, 206, "空闲 rank 会跑一次 dummy forward，别把探针周期打得太密。", "ts td"), step=3)
    f.add(box(20, 218, 150, 40, "SIGTERM", "cp", sub="优雅停机"), step=4)
    f.add(wrapped(190, 234, "收到信号后等在途请求结束；K8s 的 terminationGracePeriodSeconds 要覆盖排空时间。", 500, "ts td", ""), step=4)
    f.add(text(190, 266, "启动探针的 failureThreshold 要覆盖加载与编译时间（量级十秒到几分钟，按你的模型测）。", "ts td"), step=4)
    f.add(text(20, 300, "接口与返回码来源：docs/serving/online_serving/README.md（/health、/health_generate、/ping、/metrics）。", "ts td"), step=5)
    f.add(text(20, 322, "K8s 官方示例用 /health 同时做存活与就绪；上生产建议按上面的分工拆开，避免被误重启。", "ts td"), step=5)
    f.save(OUT, anim=True)


def nvidia_production_metrics():
    f = Fig("nvidia-production-metrics", 720, 356, "先看哪几个指标：从排队到尾延迟")
    f.add(text(20, 26, "看指标有顺序：先看队列与 KV 水位，再看延迟，最后看抢占与 success", "tb"), step=0)
    rows = [
        ("running / waiting", "vllm:num_requests_running", "waiting 在涨：并发超过服务能力，或 KV 池不够", "cb"),
        ("KV 水位", "vllm:kv_cache_usage_perc", "长期贴近 1：没有余量，下一次抢占就在路上", "cb"),
        ("尾延迟", "vllm:time_to_first_token_seconds", "看 P99 不看均值；均值会把抢占尖峰抹平", "cw"),
        ("抢占", "vllm:num_preemptions", "大于 0 就解释得了尖峰：先降并发或加显存", "cw"),
        ("产出", "vllm:prompt_tokens / generation_tokens", "算 goodput 的分子；success 掉是引擎层失败", "ca"),
    ]
    for i, (name, metric, rule, cls) in enumerate(rows):
        y = 46 + i * 56
        f.add(badge(30, y + 20, str(i + 1), cls), step=1 + i)
        f.add(text(48, y + 16, name, "tb"), step=1 + i)
        f.add(text(48, y + 34, metric, "ts td"), step=1 + i)
        f.add(wrapped(360, y + 22, rule, 330, "ts td", ""), step=1 + i)
    f.add(text(20, 344, "指标名来源：vllm/v1/metrics/loggers.py；直方图桶可用 --custom-histogram-buckets 改。", "ts td"), step=7)
    f.save(OUT, anim=True)


def nvidia_production_rollout():
    f = Fig("nvidia-production-rollout", 720, 330, "滚动升级与回滚门")
    f.add(text(20, 26, "滚动升级的每一步都有门；门不过就停，不要“先上完再说”", "tb"), step=0)
    steps = [
        ("① 起新副本", "不接流量"),
        ("② 就绪门\n/health_generate\n200", ""),
        ("③ 灰度", "5% → 50%"),
        ("④ 全量", "100% 接流"),
        ("⑤ 收旧副本", "等在途结束"),
    ]
    for i, (name, sub) in enumerate(steps):
        x = 20 + i * 137
        if "\n" in name:
            f.add(box(x, 44, 123, 44, name, "cb" if i < 2 else "ca", size=10, label_cls="ts tb"), step=1 + i)
        else:
            f.add(box(x, 44, 123, 44, name, "cb" if i < 2 else "ca", sub=sub), step=1 + i)
        if i:
            f.add(arrow(x - 13, 66, x - 2, 66, "nvidia-production-rollout", "i"), step=1 + i)
    f.add(text(20, 116, "每档灰度至少看：错误率、P99 TTFT、P99 ITL、抢占计数、KV 水位（对比基线的那一次压测）。", "ts td"), step=7)
    f.add(frame(16, 132, 688, 148, "回滚条件（任一触发就回滚到上一版）"), step=7)
    lines_ = [
        "· 5xx 比例或 503 准入拒绝超过基线",
        "· P99 TTFT / P99 ITL 破 SLO 且持续一个观察窗口",
        "· 出现抢占或 OOM，且下调并发后仍不消失",
        "· 固定评测集上的输出质量回归（模板、分词器、量化都可能是原因）",
    ]
    for i, s in enumerate(lines_):
        f.add(text(30, 168 + i * 24, s, "ts td"), step=7 + i)
    f.add(text(30, 266, "回滚动作：旧副本恢复流量 → 等新副本在途请求结束 → 下线新副本；镜像与配置留档。", "ts td"), step=9)
    f.add(text(20, 310, "一次只升一个变量（镜像 tag 或参数）：两个同时改，出问题说不清是谁。", "ts td"), step=9)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- nvidia-tuning

def nvidia_tuning_loop():
    f = Fig("nvidia-tuning-loop", 720, 252, "调参闭环：固定口径，一次一变量")
    f.add(text(20, 26, "调参不是“多试几个值”，而是一条可重复的闭环：口径不变，才有可比性", "tb"), step=0)
    steps = [
        ("固定口径", "输入/输出长度分布、到达率、客户端并发", "cb"),
        ("跑基线", "同一口径两次；差异大于改动幅度就加样本", "cb"),
        ("单变量", "一次只改一类：显存 / 批 / 调度开关", "cw"),
        ("同口径复测", "同一 goodput SLO 下的吞吐与 P99", "cw"),
        ("判定收档", "goodput 涨且 P99 没破才接受；否则回退", "ca"),
    ]
    for i, (name, note, cls) in enumerate(steps):
        x = 20 + i * 138
        f.add(box(x, 44, 126, 42, name, cls), step=1 + i)
        f.add(wrapped(x, 100, note, 124, "ts td", ""), step=1 + i)
        if i:
            f.add(arrow(x - 12, 65, x - 2, 65, "nvidia-tuning-loop", "i"), step=1 + i)
    f.add(bracket(40, 660, 172, "接受后重写基线，回到第 1 步重跑", "lnd", up=True), step=6)
    f.add(text(20, 214, "每一轮写进变更记录：改了哪个参数、口径是什么、四个数（goodput、P99 TTFT、P99 ITL、抢占）。", "ts td"), step=6)
    f.add(text(20, 238, "工具口径走 vllm bench serve 的 --goodput / --percentile-metrics；数字都是示例量级，以你的压测为准。", "ts td"), step=6)
    f.save(OUT, anim=True)


def nvidia_tuning_gpu_mem():
    f = Fig("nvidia-tuning-gpu-mem", 720, 356, "gpu_memory_utilization 的决策树")
    f.add(text(20, 26, "先分清你在哪种定容模式下：扩展 KV 默认 1.0，估算定容默认 0.92", "tb"), step=0)
    f.add(frame(16, 42, 340, 256, "情况 A：扩展 KV 开着（CUDA/ROCm 默认）"), step=1)
    f.add(box(30, 68, 312, 38, "未设 → 1.0，KV 按实测空闲内存", "ca"), step=1)
    f.add(text(30, 130, "· 扩展 KV 在 CUDA graph 捕获后按实测空闲内存定容", "ts td"), step=2)
    f.add(text(30, 150, "· 总预算少 10%，KV 降幅可能更大", "ts td"), step=2)
    f.add(box(30, 166, 312, 38, "哪些工作还会占显存", "cw"), step=3)
    f.add(text(30, 228, "· 同卡还有别的进程（另一个 vLLM、训练、编码器）", "ts td"), step=3)
    f.add(text(30, 248, "· 权重更新、KV connector 自分配的显存", "ts td"), step=3)
    f.add(text(30, 268, "· 统一内存设备（DGX Spark 这类）", "ts td"), step=3)
    f.add(frame(370, 42, 334, 256, "情况 B：估算定容（其他平台或显式关闭）"), step=4)
    f.add(box(384, 68, 306, 38, "未设 → 0.92", "cw"), step=4)
    f.add(text(384, 130, "· 0.92 = DEFAULT_GPU_MEMORY_UTILIZATION", "ts td"), step=5)
    f.add(text(384, 150, "· 调高 KV 变大；调低留余量", "ts td"), step=5)
    f.add(box(384, 166, 306, 38, "先看启动日志的 KV 容量", "ca"), step=6)
    f.add(text(384, 228, "· 对比改前改后的 GPU KV cache size", "ts td"), step=6)
    f.add(text(384, 248, "· 看持续负载下的 num_preemptions", "ts td"), step=6)
    f.add(text(384, 268, "· 单次只调 0.02（示例步长）", "ts td"), step=6)
    f.add(text(20, 320, "KV 池 = 显存预算 − 权重 − 激活 − 图捕获与运行时保留；调之前先知道每一项占多少。", "ts td"), step=7)
    f.add(text(20, 342, "来源 vLLM v0.35.0 的缓存配置。手工指定缓存字节数时，另查实际容量。", "ts td"), step=7)
    f.save(OUT, anim=True)


def nvidia_tuning_budget():
    f = Fig("nvidia-tuning-budget", 720, 306, "每步 token 预算怎么分给 decode 与 prefill")
    f.add(text(20, 26, "一步最多 8192 个位置与 1024 条序列。解码占用绿色，预填充占用蓝色。", "tb"), step=0)
    blocks = [
        ("① 1024 条在解码，另有一条长提示", 1024, 0, "序列名额已满，剩余 7168 个位置无法接纳新提示。"),
        ("② 1023 条在解码，仍有一条长提示", 1023, 7169, "释放一个名额，可以处理 7169 个位置。"),
        ("③ 48 条在解码，只有一条 1024 位置的提示", 48, 1024, "解码 48，预填充 1024，没有更多工作，剩余 7120。"),
    ]
    for i, (title, dec, pre, note) in enumerate(blocks):
        ty = 54 + i * 84
        f.add(text(20, ty, title, "ts tb"), step=1 + i)
        left = 20
        for amount, cls in ((dec, "ca"), (pre, "cb"), (8192 - dec - pre, "c0")):
            if amount:
                w = 660 * amount / 8192
                f.add(bar(left, ty + 8, w, 28, str(amount) if w > 45 else "", cls), step=1 + i)
                left += w
        f.add(text(20, ty + 56, note, "ts td"), step=1 + i)
    f.add(text(20, 298, "假设每条解码消耗一个位置，允许切块，KV 足够。浅色部分是未使用预算。", "ts td"), step=5)
    f.save(OUT, anim=True)


def nvidia_tuning_order():
    f = Fig("nvidia-tuning-order", 720, 326, "调参顺序：显存 → 批 → 延迟目标 → 验证")
    f.add(text(20, 26, "顺序反了会得到“指标都好看、吞吐很低”的配置；每步只动一类参数", "tb"), step=0)
    f.add(text(28, 50, "步骤", "ts tb"), step=1)
    f.add(text(190, 50, "改什么（源码里的名字）", "ts tb"), step=1)
    f.add(text(470, 50, "检查点", "ts tb"), step=1)
    f.add(line(16, 58, 704, 58, "lnd"), step=1)
    rows = [
        ("1 显存", "gpu_memory_utilization / max_model_len / kv-cache-dtype", "可用块数与真实长度分布", "cb"),
        ("2 批大小", "max_num_seqs / max_num_batched_tokens", "吞吐上来，TPOT 没有明显恶化", "cw"),
        ("3 延迟目标", "long_prefill_token_threshold / max_num_active_seqs / max_num_queued_reqs", "P99 TTFT 与 ITL 达标，抢占接近 0", "cw"),
        ("4 验证", "同一口径的 vllm bench serve --goodput", "goodput 上升且 P99 没破 SLO", "ca"),
    ]
    for i, (name, what, check, cls) in enumerate(rows):
        y = 66 + i * 60
        f.add(badge(34, y + 18, str(i + 1), cls), step=2 + i)
        f.add(text(52, y + 22, name, "tb"), step=2 + i)
        f.add(wrapped(190, y + 16, what, 250, "ts td", ""), step=2 + i)
        f.add(wrapped(470, y + 16, check, 226, "ts td", ""), step=2 + i)
    f.add(text(20, 318, "每一步的产物：一条可复现的对比记录（同一命令、同一 SLO、各自两次）。", "ts td"), step=7)
    f.save(OUT, anim=True)


def nvidia_tuning_compare():
    f = Fig("nvidia-tuning-compare", 720, 296, "调参前后怎么对比：一行四个字段")
    f.add(text(20, 26, "两组各一千条合成请求，观察五十秒。逐次间隔 P99 门槛另定为 40 毫秒。", "tb"), step=0)
    f.add(text(28, 60, "指标", "ts tb"), step=1)
    f.add(text(250, 60, "基线", "ts tb"), step=1)
    f.add(text(360, 60, "改动后", "ts tb"), step=1)
    f.add(text(470, 60, "判读", "ts tb"), step=1)
    f.add(line(16, 68, 704, 68, "lnd"), step=1)
    rows = [
        ("goodput（达标 req/s）", "18", "19.2", "满足单条门槛的速率增加", "ca"),
        ("P99 TTFT（ms）", "1200", "900", "不能破 SLO；破了就回退", "cb"),
        ("P99 ITL（ms）", "28", "45", "超过 40 毫秒，暂缓发布", "cw"),
        ("抢占次数 / 50 秒", "12", "0", "另设读数，按在途负载复查", "cp"),
    ]
    for i, (name, before, after, judge, cls) in enumerate(rows):
        y = 78 + i * 44
        f.add(rect(16, y, 688, 36, "c0", 4), step=2 + i)
        f.add(text(28, y + 23, name, "ts td"), step=2 + i)
        f.add(text(250, y + 23, before, "ts td"), step=2 + i)
        f.add(text(360, y + 23, after, "ts td"), step=2 + i)
        f.add(text(470, y + 23, judge, "ts td"), step=2 + i)
    f.add(text(20, 262, "单条门槛为首词元不超过 2000 毫秒、平均后续词元时间不超过 30 毫秒。", "ts td"), step=7)
    f.add(text(20, 284, "基线和改动后各有 100、40 条失败。错误率若有独立门槛，应另行核对。", "ts td"), step=7)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (nvidia_single_startup, nvidia_single_args, nvidia_single_errors, nvidia_single_request,
               nvidia_multi_topology, nvidia_multi_launch, nvidia_multi_nccl, nvidia_multi_checkpoints,
               nvidia_production_layers, nvidia_production_probes, nvidia_production_metrics,
               nvidia_production_rollout, nvidia_tuning_loop, nvidia_tuning_gpu_mem,
               nvidia_tuning_budget, nvidia_tuning_order, nvidia_tuning_compare):
        fn()
        print("✓", fn.__name__)
