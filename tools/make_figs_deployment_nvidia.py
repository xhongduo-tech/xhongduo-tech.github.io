#!/usr/bin/env python3
"""部署专题「NVIDIA 服务器部署」插图：nvidia-single / nvidia-multi / nvidia-production / nvidia-tuning。

用法：python tools/make_figs_deployment_nvidia.py
输出：content/projects/topics/inference-deployment/figs/<页面 id>-*.svg

事实来源（2026-12 的 vllm main，提交 2bf3418）：
  - vllm/entrypoints/launchers/launcher.py（setup_server 先绑端口）
  - vllm/config/model.py:2481（Using max model len）、vllm/config/cache.py:555（resolved_gpu_memory_utilization）
  - vllm/v1/core/kv_cache_planning.py:111（No available memory for the cache blocks）
  - vllm/engine/arg_utils.py:3133（get_batch_defaults）、vllm/config/parallel.py:507-516（多机 flag 默认值）
  - docs/serving/online_serving/README.md（/health 与 /health_generate 分工）
  - docs/serving/parallelism_scaling.md（NET/IB/GDRDMA 与 NET/Socket）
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
    f = Fig("nvidia-single-startup", 720, 350, "从 vllm serve 到 /health 返回 200 的六个阶段")
    f.add(text(20, 26, "六个阶段，每阶段一个检查点：日志里出现对应关键字，才说明这一步真的过了", "tb"), step=0)
    rows = [
        ("① 参数与模型", "解析 max_model_len、校验 TP 整除", "Using max model len <N>", "cb"),
        ("② 绑定端口", "先绑 socket，再加载权重（launcher.py）", "Uvicorn running on http://0.0.0.0:8000", "cb"),
        ("③ 加载权重", "选 attention / linear 内核，打印后端表", "Backends selected for <模型>", "cw"),
        ("④ 捕获与预热", "CUDA graph 捕获，决定每步固定开销", "捕获后才实测空闲显存，再定 KV", "cw"),
        ("⑤ KV 定容", "扩展 KV 按实测空闲内存定容", "GPU KV cache size: <N> tokens", "ca"),
        ("⑥ 就绪", "进程与引擎都活着，可以接第一个请求", "Application startup complete.", "ca"),
    ]
    for i, (name, what, log, cls) in enumerate(rows):
        y = 46 + i * 46
        f.add(box(20, y, 120, 34, name, cls), step=1 + i)
        f.add(text(156, y + 15, what, "ts td"), step=1 + i)
        f.add(text(156, y + 31, "日志：" + log, "ts td"), step=1 + i)
        if i:
            f.add(arrow(80, y - 11, 80, y - 2, "nvidia-single-startup", "i"), step=1 + i)
    f.add(text(20, 342, "卡在某一阶段，就看那一阶段后面的关键字有没有出现；没有，就是它前面的问题。", "ts td"), step=8)
    f.save(OUT, anim=True)


def nvidia_single_args():
    f = Fig("nvidia-single-args", 720, 372, "启动命令逐项拆开：默认值来自源码")
    f.add(text(20, 26, "一条能跑的命令里，每个参数都对应一个源码默认值和一个“什么时候才动它”", "tb"), step=0)
    f.add(rect(16, 40, 688, 34, "c0", 5), step=1)
    f.add(text(28, 62, "vllm serve <模型路径> --port 8000 --max-model-len 16384 --served-model-name chat", "ts td"), step=1)
    f.add(text(20, 104, "参数（示例）", "ts tb"), step=2)
    f.add(text(300, 104, "源码默认（2026-12 main）", "ts tb"), step=2)
    f.add(text(470, 104, "什么时候改它", "ts tb"), step=2)
    f.add(line(16, 112, 704, 112, "lnd"), step=2)
    rows = [
        ("--port 8000", "8000（FrontendArgs.port）", "端口被占，或一机多实例"),
        ("--tensor-parallel-size 1", "1", "单卡放不下：先算显存账本"),
        ("--max-model-len 16384", "取模型配置推导值", "显存紧：压到业务最长上下文"),
        ("--gpu-memory-utilization", "未设 → 扩展 KV 下 1.0", "同卡有别的进程时才设低"),
        ("--served-model-name chat", "模型路径或仓库名", "客户端只认稳定名字时"),
    ]
    for i, (a, b, c) in enumerate(rows):
        y = 122 + i * 44
        f.add(rect(16, y, 688, 36, "c0", 4), step=3 + i)
        f.add(text(28, y + 23, a, "ts td"), step=3 + i)
        f.add(text(300, y + 23, b, "ts td"), step=3 + i)
        f.add(text(470, y + 23, c, "ts td"), step=3 + i)
    f.add(text(20, 362, "先只用默认值跑通，再逐项改：默认值是按卡型与场景分档给的起点，不是为你的负载调好的。", "ts td"), step=9)
    f.save(OUT, anim=True)


def nvidia_single_errors():
    f = Fig("nvidia-single-errors", 720, 392, "六种启动报错：关键字、根因、怎么改")
    f.add(text(20, 26, "报错先抓关键字；根因决定改哪里，别把“显存不够”当成一句通用提示", "tb"), step=0)
    f.add(text(28, 50, "报错关键字", "ts tb"), step=1)
    f.add(text(228, 50, "根因", "ts tb"), step=1)
    f.add(text(474, 50, "怎么改", "ts tb"), step=1)
    f.add(line(16, 58, 704, 58, "lnd"), step=1)
    rows = [
        ("① KV 池为负", "No available memory", "权重与激活吃满预算，KV 池算出 ≤ 0", "别设低 gpu_memory_utilization；降 max_model_len 或序列数", "ca"),
        ("② 上下文装不下", "available KV too small", "max_model_len 需要的 KV 大于可用 KV 内存", "把 --max-model-len 降到业务上限，或用 auto 按内存缩", "cw"),
        ("③ 超过模型上限", "greater than the derived", "填的 max_model_len 超过模型配置的推导值", "换更长上下文的模型；VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 慎用", "cw"),
        ("④ TP 不整除", "must be divisible by tp", "TP 不是注意力头数的因数", "选头数的因数（2/4/8），或改用 PP 切层", "cp"),
        ("⑤ 端口被占", "address already in use", "端口被另一进程占用（或上一个实例没退干净）", "换 --port；查占用进程；确认容器里没有重复起服", "cp"),
        ("⑥ 模板不一致", "质量掉、不报错", "chat template 与训练时不符", "启动加 --chat-template；先用 /tokenize 看渲染结果", "cb"),
    ]
    for i, (lab, sub, cause, fix, cls) in enumerate(rows):
        y = 64 + i * 52
        f.add(badge(30, y + 18, str(i + 1), cls), step=2 + i)
        f.add(text(48, y + 16, lab, "tb"), step=2 + i)
        f.add(text(48, y + 33, sub, "ts td"), step=2 + i)
        f.add(wrapped(228, y + 18, cause, 226, "ts td", ""), step=2 + i)
        f.add(wrapped(474, y + 18, fix, 226, "ts td", ""), step=2 + i)
    f.add(text(20, 382, "第 ⑥ 条最危险：没有报错，只有输出变差；上线前把模板核对做成检查项。", "ts td"), step=9)
    f.save(OUT, anim=True)


def nvidia_single_request():
    f = Fig("nvidia-single-request", 720, 306, "第一次请求：四个检查点与两条命令")
    f.add(text(20, 26, "按顺序打接口：先证明活着，再证明认识模型，最后才发请求", "tb"), step=0)
    steps = [
        ("① 探活", "/health", "200 只说明进程与引擎活着"),
        ("② 列模型", "/v1/models", "返回的 id 就是请求里的 model"),
        ("③ 发请求", "/v1/chat/completions", "model 必须填上一步拿到的 id"),
        ("④ 看结果", "/metrics 与日志", "先看 TTFT、队列、KV 水位"),
    ]
    for i, (name, ep, note) in enumerate(steps):
        x = 20 + i * 172
        f.add(box(x, 44, 156, 40, name, "cb" if i < 2 else "ca", sub=ep), step=1 + i)
        f.add(wrapped(x, 102, note, 150, "ts td", ""), step=1 + i)
        if i:
            f.add(arrow(x - 14, 64, x - 2, 64, "nvidia-single-request", "i"), step=1 + i)
    f.add(text(20, 160, "第一次请求（示例，先确认你自己的模型 id、端口与是否有 API key）：", "ts tb"), step=6)
    f.add(rect(16, 170, 688, 68, "c0", 5), step=6)
    f.add(text(28, 194, "curl -s http://localhost:8000/v1/chat/completions \\", "ts td"), step=6)
    f.add(text(28, 214, "  -H 'Content-Type: application/json' \\", "ts td"), step=6)
    f.add(text(28, 232, "  -d '{\"model\":\"chat\",\"messages\":[{\"role\":\"user\",\"content\":\"你好\"}],\"max_tokens\":32}'", "ts td"), step=6)
    f.add(text(20, 262, "返回 200 且有 choices 才算跑通；返回 404 是 model 名不对，400 多半是消息结构或模板问题。", "ts td"), step=7)
    f.add(text(20, 284, "再补一条带 CSR/长上下文的请求，确认 max_model_len 与模板在真实负载下也成立。", "ts td"), step=7)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- nvidia-multi

def nvidia_multi_topology():
    f = Fig("nvidia-multi-topology", 720, 368, "TP 与 PP 切的东西不同，通信也不同")
    f.add(text(20, 26, "切法决定通信：TP 切每层权重（每层一次集合通信），PP 切层（只在边界传激活）", "tb"), step=0)
    f.add(frame(16, 42, 338, 252, "TP=4：每层权重切 4 份"), step=1)
    for r in range(4):
        f.add(text(20, 86 + r * 42, f"层{r}", "ts td"), step=2)
    f.add(grid(54, 72, 4, 4, 68, 34, cls_fn=lambda r, c: "cb" if (r + c) % 2 == 0 else "cw",
               label_fn=lambda r, c: "1/4", gap=6), step=2)
    f.add(text(30, 268, "每层结束：一次 all-reduce（每 token 都要）", "ts td"), step=3)
    f.add(text(30, 286, "跨机没有 IB/RoCE 就别做跨机 TP", "ts td"), step=3)
    f.add(frame(366, 42, 338, 252, "PP=2：按层切两半"), step=4)
    f.add(box(384, 80, 122, 150, "stage 0\n层 0–15", "cb"), step=5)
    f.add(box(558, 80, 122, 150, "stage 1\n层 16–31", "cw"), step=5)
    f.add(arrow(510, 150, 554, 150, "nvidia-multi-topology", "i"), step=5)
    f.add(text(532, 140, "激活", "ts td", "m"), step=5)
    f.add(text(380, 256, "只在边界传一次激活：带宽要求低、延迟高", "ts td"), step=6)
    f.add(text(380, 276, "同一时刻只有一个 stage 在算 → 流水线气泡", "ts td"), step=6)
    f.add(text(20, 322, "选型起点：单机内优先 TP（NVLink 域内）；跨机先问有没有 IB/RoCE 与 GPUDirect RDMA。", "ts td"), step=7)
    f.add(text(20, 344, "硬约束：TP 必须整除注意力头数（model.py:1726）；PP 可以按层数不均分。", "ts td"), step=7)
    f.save(OUT, anim=True)


def nvidia_multi_launch():
    f = Fig("nvidia-multi-launch", 720, 396, "三种多卡启动方式与对应检查点")
    f.add(text(20, 26, "先看分布式后端怎么选：单机多卡默认 mp；nnodes>1 的 CUDA 默认也是 mp；要 Ray 得显式指定", "tb"), step=0)
    f.add(frame(16, 42, 688, 92, "A. 单机多卡：一条命令"), step=1)
    f.add(text(30, 80, "vllm serve /models/qwen3-32b --tensor-parallel-size 8", "ts td"), step=1)
    f.add(text(30, 104, "检查点：日志里的 world_size 等于本地卡数；起完先 /health_generate 拿 200", "ts td"), step=2)
    f.add(text(30, 124, "注意：单机请求的 world_size 超过本机卡数会直接报错（要 Ray 需显式 --distributed-executor-backend ray）", "ts td"), step=2)
    f.add(frame(16, 144, 688, 122, "B. 多机（mp 后端）：每节点各起一条命令"), step=3)
    f.add(text(30, 182, "rank 0：vllm serve <模型> --tp 8 --pp 2 --nnodes 2 --node-rank 0 --master-addr 10.0.0.1", "ts td"), step=3)
    f.add(text(30, 206, "rank 1：vllm serve <模型> --tp 8 --pp 2 --nnodes 2 --node-rank 1 --master-addr 10.0.0.1 --headless", "ts td"), step=4)
    f.add(text(30, 230, "默认值：--nnodes 1、--node-rank 0、--master-port 29501（parallel.py:507-516）", "ts td"), step=4)
    f.add(text(30, 252, "检查点：只有 rank 0 起 HTTP；worker 加 --headless；两台权重路径完全一致", "ts td"), step=5)
    f.add(frame(16, 276, 688, 108, "C. Ray 后端：多机也可以交给 Ray 调度"), step=6)
    f.add(text(30, 314, "bash run_cluster.sh vllm/vllm-openai <HEAD_IP> --head <模型目录> -e VLLM_HOST_IP=<本机 IP>", "ts td"), step=6)
    f.add(text(30, 338, "vllm serve /models/ds-v4 --tp 8 --pp 2 --distributed-executor-backend ray", "ts td"), step=6)
    f.add(text(30, 362, "环境变量在建集群时传才会传播到每个节点（-e NCCL_SOCKET_IFNAME=eth0 -e NCCL_IB_HCA=mlx5）", "ts td"), step=7)
    f.save(OUT, anim=True)


def nvidia_multi_nccl():
    f = Fig("nvidia-multi-nccl", 720, 344, "怎么确认跨机通信真的走了 RDMA")
    f.add(text(20, 26, "别信“应该走 IB”：用 NCCL 日志里的一行关键字确认，没确认前不要谈性能", "tb"), step=0)
    steps = [
        ("① 看拓扑", "nvidia-smi topo -m"),
        ("② 开日志", "NCCL_DEBUG=TRACE"),
        ("③ 找关键字", "NET/IB 还是 Socket"),
        ("④ 判读", "GDRDMA 才算走对"),
    ]
    for i, (name, sub) in enumerate(steps):
        x = 20 + i * 172
        f.add(box(x, 44, 156, 42, name, "cb", sub=sub), step=1 + i)
        if i:
            f.add(arrow(x - 14, 65, x - 2, 65, "nvidia-multi-nccl", "i"), step=1 + i)
    f.add(box(20, 116, 330, 66, "走对了：NET/IB/GDRDMA", "ca", sub="日志出现 via NET/IB/GDRDMA"), step=5)
    f.add(text(28, 206, "· NCCL_IB_HCA 指向 IB 网卡（如 mlx5_0）", "ts td"), step=5)
    f.add(text(28, 226, "· 容器开 --ipc=host、--shm-size 足量、IPC_LOCK", "ts td"), step=5)
    f.add(text(28, 246, "· 两个节点的网卡名可以不同，变量要逐节点对", "ts td"), step=5)
    f.add(box(374, 116, 330, 66, "回退了：NET/Socket", "cw", sub="日志出现 via NET/Socket：走 TCP"), step=6)
    f.add(text(382, 206, "· NCCL_SOCKET_IFNAME 选错网卡：挂住或极慢", "ts td"), step=6)
    f.add(text(382, 226, "· 环境里有 NCCL_IB_DISABLE=1：把 IB 主动关了", "ts td"), step=6)
    f.add(text(382, 246, "· 驱动/容器没暴露 RDMA 设备：先查 /dev/infiniband", "ts td"), step=6)
    f.add(text(20, 284, "一次性测法：NCCL_DEBUG=TRACE 起服务 → 发一个请求 → 日志里找 “via NET/” 那一行。", "ts td"), step=7)
    f.add(text(20, 306, "拓扑判读：NVL=NVLink、PIX/PXB=PCIe 同桥、PHB=PCIe 同 CPU、SYS=跨 NUMA/跨机。", "ts td"), step=7)
    f.add(text(20, 328, "文档依据：docs/serving/parallelism_scaling.md 的 GPUDirect RDMA 一节。", "ts td"), step=7)
    f.save(OUT, anim=True)


def nvidia_multi_checkpoints():
    f = Fig("nvidia-multi-checkpoints", 720, 356, "多机启动前与启动后的检查点")
    f.add(text(20, 26, "多机最常见的失败是“有一台不一样”：环境、路径、网卡名、端口任一不同都会挂住", "tb"), step=0)
    f.add(frame(16, 42, 338, 268, "启动前（每台都要过）"), step=1)
    pre = [
        "镜像 digest 与驱动版本完全相同",
        "模型路径与哈希一致，放本地盘优先",
        "NCCL_SOCKET_IFNAME 指对那块网卡",
        "VLLM_HOST_IP 设为内网可达地址",
        "主节点端口可达：29501 与 8000",
        "/dev/shm 足够大，容器带 IPC_LOCK",
    ]
    for i, s in enumerate(pre):
        f.add(badge(32, 80 + i * 38, str(i + 1), "cb"), step=2 + i)
        f.add(text(52, 84 + i * 38, s, "ts td"), step=2 + i)
    f.add(frame(366, 42, 338, 268, "启动后（看这几个数）"), step=2)
    post = [
        "每个 rank 的 GPU KV cache size 一致",
        "world_size 与 TP×PP×节点数对上",
        "/health_generate 返回 200",
        "NCCL 日志：无 NET/Socket",
        "一次 bench：对比单机 TP 的 goodput",
        "日志里没有 preempt 警告",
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
        ("Python 3.14 + PyTorch + NCCL 2.32.3（随镜像 tag）", "跟镜像走", "cw"),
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
    f.add(text(30, 150, "· 设 0.9 等于把 10% 显存从 KV 池里拿走", "ts td"), step=2)
    f.add(box(30, 166, 312, 38, "只有这几种情况才设低", "cw"), step=3)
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
    f.add(text(20, 342, "来源：vllm/config/cache.py:555（resolved_gpu_memory_utilization）、docs/configuration/optimization.md。", "ts td"), step=7)
    f.save(OUT, anim=True)


def nvidia_tuning_budget():
    f = Fig("nvidia-tuning-budget", 720, 306, "每步 token 预算怎么分给 decode 与 prefill")
    f.add(text(20, 26, "每步预算 = 在跑 decode（每条 1 token）+ 待做 prefill 分块；比例由 max_num_seqs 与预算共同决定", "tb"), step=0)
    blocks = [
        ("① H100 在线默认：预算 8192、最多 1024 序列都跑满", 1024, 7168, 8192,
         "decode 占 12.5%：剩下 87.5% 留给 prefill；长 prompt 被切块（chunked prefill）", True),
        ("② A100 在线默认：预算 2048、256 序列（源码特意分到低档）", 256, 1792, 2048,
         "同样比例但总量只有 1/4：TTFT 慢、ITL 好；注释说 A100 调大反而掉吞吐", True),
        ("③ 预算 8192 但只有 48 条在跑：预算没花完", 48, 8144, 8192,
         "此时 TTFT 由单条 prefill 的算力决定，加预算帮不上忙", False),
    ]
    for i, (title, dec, pre, total, note, show_dec) in enumerate(blocks):
        ty = 54 + i * 84
        f.add(text(20, ty, title, "ts tb"), step=1 + i)
        w_dec = 660 * dec / total
        w_pre = 660 * pre / total
        f.add(bar(20, ty + 8, w_dec, 28, "decode" if show_dec else "", "ca"), step=1 + i)
        f.add(bar(20 + w_dec, ty + 8, w_pre, 28, f"prefill {pre} tokens", "cb"), step=1 + i)
        f.add(text(20, ty + 56, note, "ts td"), step=1 + i)
    f.add(text(20, 298, "decode 每步每请求只 1 token；预算大头永远是 prefill——这就是 max_num_batched_tokens 主要影响 TTFT 的原因。", "ts td"), step=5)
    f.save(OUT, anim=True)


def nvidia_tuning_order():
    f = Fig("nvidia-tuning-order", 720, 326, "调参顺序：显存 → 批 → 延迟目标 → 验证")
    f.add(text(20, 26, "顺序反了会得到“指标都好看、吞吐很低”的配置；每步只动一类参数", "tb"), step=0)
    f.add(text(28, 50, "步骤", "ts tb"), step=1)
    f.add(text(190, 50, "改什么（源码里的名字）", "ts tb"), step=1)
    f.add(text(470, 50, "检查点", "ts tb"), step=1)
    f.add(line(16, 58, 704, 58, "lnd"), step=1)
    rows = [
        ("1 显存", "gpu_memory_utilization / max_model_len / kv-cache-dtype", "启动日志的 GPU KV cache size 与最大并发", "cb"),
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
    f.add(text(20, 26, "下面四个数是示例量级（示意，不是实测，也不是承诺值），用来说明要记录什么、怎么判读", "tb"), step=0)
    f.add(text(28, 60, "指标", "ts tb"), step=1)
    f.add(text(250, 60, "基线", "ts tb"), step=1)
    f.add(text(360, 60, "改动后", "ts tb"), step=1)
    f.add(text(470, 60, "判读", "ts tb"), step=1)
    f.add(line(16, 68, 704, 68, "lnd"), step=1)
    rows = [
        ("goodput（达标 req/s）", "18", "24", "涨 33% 才算改对；没涨就是白改", "ca"),
        ("P99 TTFT（ms）", "1200", "900", "不能破 SLO；破了就回退", "cb"),
        ("P99 ITL（ms）", "28", "45", "变差要能说清是换来了什么", "cw"),
        ("抢占次数 / 10 分钟", "12", "0", "归零说明 KV 余量够了", "cp"),
    ]
    for i, (name, before, after, judge, cls) in enumerate(rows):
        y = 78 + i * 44
        f.add(rect(16, y, 688, 36, "c0", 4), step=2 + i)
        f.add(text(28, y + 23, name, "ts td"), step=2 + i)
        f.add(text(250, y + 23, before, "ts td"), step=2 + i)
        f.add(text(360, y + 23, after, "ts td"), step=2 + i)
        f.add(text(470, y + 23, judge, "ts td"), step=2 + i)
    f.add(text(20, 262, "口径：同一条 vllm bench serve（数据集、长度分布、到达率、客户端并发、goodput SLO 全同），各自跑两次。", "ts td"), step=7)
    f.add(text(20, 284, "换负载、换并发、换 SLO，前后就不可比；这类“对比”比没对比更糟。", "ts td"), step=7)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (nvidia_single_startup, nvidia_single_args, nvidia_single_errors, nvidia_single_request,
               nvidia_multi_topology, nvidia_multi_launch, nvidia_multi_nccl, nvidia_multi_checkpoints,
               nvidia_production_layers, nvidia_production_probes, nvidia_production_metrics,
               nvidia_production_rollout, nvidia_tuning_loop, nvidia_tuning_gpu_mem,
               nvidia_tuning_budget, nvidia_tuning_order, nvidia_tuning_compare):
        fn()
        print("✓", fn.__name__)
