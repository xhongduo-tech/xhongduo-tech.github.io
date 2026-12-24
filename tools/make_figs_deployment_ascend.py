#!/usr/bin/env python3
"""部署专题「在昇腾服务器上部署」插图：ascend-setup / ascend-serve / ascend-production / ascend-migration。

用法：python tools/make_figs_deployment_ascend.py
输出：content/projects/topics/inference-deployment/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import Fig, arrow, box, elbow, lines, text, wrapped  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "inference-deployment" / "figs"


# ---------------------------------------------------------------- ascend-setup

def ascend_setup_stack():
    f = Fig("ascend-setup-stack", 720, 330, "昇腾运行时的六层：驱动在宿主机，用户在镜像，权重靠挂载")
    f.add(text(20, 24, "镜像里装的是用户态；驱动、固件与容器运行时留在宿主机", "tb"), step=0)
    rows = [
        ("挂载：模型与缓存", "模型权重不进镜像；/root/.cache 与模型目录用 -v 挂进去", "cp"),
        ("镜像：vLLM + vllm-ascend", "VLLM_TAG=v0.35.0；vllm-ascend 以插件形式进平台", "ca"),
        ("镜像：torch / torch_npu", "2.13.0 / 2.13.0.post1（随 vllm-ascend 版本带）", "cb"),
        ("镜像：CANN + NNAL", "toolkit、按硬件选的 ops、NNAL 提供 libatb.so", "cw"),
        ("Ascend Docker Runtime", "docker info 的 DefaultRuntime 必须是 ascend", "cb"),
        ("宿主机：驱动与固件", "npu-smi info 能看到设备且 Health 为 OK", "cw"),
    ]
    for i, (name, note, cls) in enumerate(rows):
        y = 42 + i * 44
        f.add(box(20, y, 196, 36, name, cls, size=11.5), step=1 + i)
        f.add(text(230, y + 23, note, "ts td"), step=1 + i)
        if i:
            f.add(arrow(118, y - 8, 118, y - 1, "ascend-setup-stack", "i"), step=1 + i)
    f.add(text(20, 316, "--shm-size 给足共享内存；Ascend Docker Runtime 26.3.0+ 默认多挂 version.info 与 ascend_install.info。", "ts td"), step=8)
    f.save(OUT, anim=True)


def ascend_setup_matrix():
    f = Fig("ascend-setup-matrix", 720, 340, "版本带只按整行取：vLLM Ascend v0.35.0rc1 对应的一整套")
    f.add(text(20, 24, "查法：versioning_policy.md 选一整行，不要跨行混搭；镜像内版本见 mkdocs.yml 的 release_* 变量", "tb"), step=0)
    f.add(box(20, 66, 150, 60, "vLLM Ascend\nv0.35.0rc1", "ca", sub="2026-12-22"), step=1)
    tiles = [
        ("vLLM v0.35.0", "同名正式版", "cb"),
        ("CANN 9.3.0", "9.3.0_20261203200000", "cw"),
        ("torch 2.13.0", "torch_npu 2.13.0.post1", "cp"),
        ("Python 3.10–3.12", "镜像内为 3.12", "c0"),
        ("Triton Ascend 3.6.0", "3.6.0+dev20261215", "c0"),
        ("Mooncake 0.3.14.post1", "仅 PD 传输需要", "c0"),
    ]
    for i, (name, sub, cls) in enumerate(tiles):
        col, row = i % 2, i // 2
        x = 196 + col * 252
        y = 46 + row * 60
        f.add(box(x, y, 244, 48, name, cls, sub=sub, size=11.5), step=2 + row)
    f.add(arrow(174, 96, 192, 96, "ascend-setup-matrix", "i"), step=2)
    for y, s in [
        (246, "· final 版每 3 个月一次；rc / post 按需发。rc 版配同号 vLLM 正式版，post 版只做修补。"),
        (268, "· v0.35.0rc1 的镜像内验证栈：HDK 26.2.RC1（A2/A3/300I/200I）、25.6.RC3.1（850E/650E），"),
        (290, "  Ascend Docker Runtime 26.3.0，NNAL 9.3.0，FLA NPU 26.11.0.dev20261210。"),
        (312, "· dev 版报告的版本号与源码基线不一致时，用 VLLM_VERSION=<基线版本> 校正判定（FAQ 11）。"),
    ]:
        f.add(text(20, y, s, "ts td"), step=6)
    f.save(OUT, anim=True)


def ascend_setup_paths():
    f = Fig("ascend-setup-paths", 720, 320, "三条安装路径：能拉镜像就别手工装")
    f.add(text(20, 24, "三条路都通向同一套版本带，区别只是谁替你装用户态栈", "tb"), step=0)
    rows = [
        ("① 预构建镜像", ["最快；CANN / NNAL / torch / torch_npu / vLLM / vllm-ascend 齐全", "命令：docker pull quay.io/ascend/vllm-ascend:0.35.0rc1"], "ca"),
        ("② CANN 镜像 + 安装", ["镜像只给 CANN；pip 装 vllm-ascend（当前只出 A2 轮子）", "A3 / 300I / 950DT 走 uv 或源码安装"], "cb"),
        ("③ 裸机 / CANN 手工装", ["自己装 toolkit、ops 包与 NNAL，再 source set_env.sh", "容易缺 libatb.so；要设 ASCEND_TOOLKIT_HOME"], "cw"),
    ]
    for i, (name, notes, cls) in enumerate(rows):
        y = 44 + i * 78
        f.add(box(20, y, 196, 46, name, cls, size=11.5), step=1 + i)
        f.add(lines(234, y + 18, notes, "ts td", "", 18), step=1 + i)
        f.add(arrow(218, y + 23, 230, y + 23, "ascend-setup-paths", "i"), step=1 + i)
    f.add(text(20, 288, "选择判据：只想尽快跑起来 → ①；必须进既有 CANN 环境 → ② 或 ③。", "ts td"), step=5)
    f.add(text(20, 310, "容器前先确认：docker info 的默认运行时是 ascend（不是 runc）。", "ts td"), step=5)
    f.save(OUT, anim=True)


def ascend_setup_verify():
    f = Fig("ascend-setup-verify", 720, 350, "装完的五个检查点：前四步只证明能 import，第五步才动算子")
    f.add(text(20, 24, "按顺序做：哪一步失败，就只查那一步对应的层", "tb"), step=0)
    steps = [
        ("① npu-smi info", "Health OK", ["看不到设备", "查容器挂载", "或 Runtime"]),
        ("② source", "set_env.sh", ["libatb.so", "找不到", "→ NNAL 没装"]),
        ("③ import 检查", "is_available", ["RuntimeError", "设备未初始化", "查可见性变量"]),
        ("④ 插件日志", "ascend activated", ["插件没装", "或版本判定", "→ VLLM_VERSION"]),
        ("⑤ 离线 generate", "Qwen3-0.6B", ["OOM / 捕获", "→ 先降长度", "或 enforce_eager"]),
    ]
    for i, (name, sub, fails) in enumerate(steps):
        x = 16 + i * 140
        f.add(box(x, 46, 128, 54, name, "ca" if i == 4 else "cb", sub=sub, size=11.5), step=1 + i)
        f.add(lines(x + 4, 126, fails, "ts td", "", 16), step=1 + i)
        if i:
            f.add(arrow(x - 10, 73, x - 2, 73, "ascend-setup-verify", "i"), step=1 + i)
    f.add(text(20, 50 + 150, "最小检查（容器内，每行都应成功）：", "tb"), step=7)
    f.add(text(20, 222, "npu-smi info", "ts td"), step=7)
    f.add(text(20, 244, "source /usr/local/Ascend/ascend-toolkit/set_env.sh", "ts td"), step=7)
    f.add(text(20, 266, "python3 -c \"import torch, vllm, vllm_ascend; assert torch.npu.is_available(); print('OK')\"", "ts td"), step=7)
    f.add(text(20, 288, "VLLM_WORKER_MULTIPROC_METHOD=spawn python3 example.py   # 离线推理，断言输出非空", "ts td"), step=7)
    f.add(text(20, 322, "注：离线示例用 Qwen/Qwen3-0.6B；连不上 Hugging Face 时设 VLLM_USE_MODELSCOPE=True。", "ts td"), step=8)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- ascend-serve

def ascend_serve_options():
    f = Fig("ascend-serve-options", 720, 360, "参数分四层：通用参数、图模式、additional-config、进程环境变量")
    f.add(text(20, 24, "昇腾特有的开关不是新 CLI 参数，而是塞进 --additional-config 的字典", "tb"), step=0)
    rows = [
        ("通用参数", "cb", "--max-model-len / --max-num-seqs / --gpu-memory-utilization / --tensor-parallel-size；语义来自上游 vLLM"),
        ("图模式", "cw", "--compilation-config '{\"cudagraph_mode\": \"PIECEWISE\"}'；出问题先用 --enforce-eager 确认是捕获问题"),
        ("--additional-config", "ca", "昇腾自己的开关：scheduler_config、eplb_config、pa_shape_list、enable_cpu_binding、weight_nz_mode 等"),
        ("进程环境变量", "cp", "ASCEND_RT_VISIBLE_DEVICES、HCCL_IF_IP、TASK_QUEUE_ENABLE、PYTORCH_NPU_ALLOC_CONF 等仍在这一层"),
    ]
    for i, (name, cls, note) in enumerate(rows):
        y = 46 + i * 66
        f.add(box(20, y, 176, 40, name, cls, size=11.5), step=1 + i)
        f.add(wrapped(212, y + 16, note, 488, "ts td", "", 16), step=1 + i)
    f.add(text(20, 322, "注意：旧的 VLLM_ASCEND_* 环境变量已从运行时移除，写了不报错也不生效，只认 --additional-config。", "ts td"), step=6)
    f.add(text(20, 344, "离线模式等价写法：LLM(model=..., additional_config={\"key\": value})。", "ts td"), step=6)
    f.save(OUT, anim=True)


def ascend_serve_devices():
    f = Fig("ascend-serve-devices", 720, 340, "可见集合与 --device-ids 的关系：后者是前者的下标")
    f.add(text(20, 24, "TP 决定开几个 worker，不决定用哪几张卡；容器没给的设备两者都变不出来", "tb"), step=0)
    heads = [("ASCEND_RT_VISIBLE_DEVICES", 20), ("--device-ids", 240), ("选中的 NPU", 372), ("进程内设备", 500)]
    for h, x in heads:
        f.add(text(x, 58, h, "ts tb"), step=1)
    rows = [
        ("未设置", "省略", "0,1", "npu:0、npu:1"),
        ("未设置", "1,3", "1,3", "npu:1、npu:3"),
        ("4,5,6,7", "省略", "4,5", "npu:0、npu:1"),
        ("4,5,6,7", "1,3", "5,7", "npu:1、npu:3"),
        ("4,5,6,7", "3,1", "7,5", "npu:3、npu:1"),
    ]
    for i, (vis, ids, chosen, runtime) in enumerate(rows):
        y = 74 + i * 36
        cls = "ca" if vis == "4,5,6,7" and ids == "3,1" else "c0"
        f.add(box(20, y, 198, 28, vis, cls, size=11.5), step=2 + i)
        f.add(box(240, y, 118, 28, ids, cls, size=11.5), step=2 + i)
        f.add(box(372, y, 112, 28, chosen, cls, size=11.5), step=2 + i)
        f.add(text(500, y + 19, runtime, "ts td"), step=2 + i)
    f.add(text(20, 278, "读法：设置可见集合后，--device-ids 填的是列表下标，不是宿主机编号；下标越界会被直接拒绝。", "ts td"), step=8)
    f.add(text(20, 300, "Ray 后端下 --device-ids 无效（只打一条警告），设备由 placement group 决定。", "ts td"), step=8)
    f.add(text(20, 322, "建议：命令行启动用 --device-ids 做归一化；Python API 则在 import vllm 之前设好可见集合。", "ts td"), step=8)
    f.save(OUT, anim=True)


def ascend_serve_multinode():
    f = Fig("ascend-serve-multinode", 720, 370, "多机的两条路：Ray 单命令拉起 vs 外部 DP launcher")
    f.add(text(20, 24, "共同前提：每节点 hccn_tool 链路检查通过、跨节点 ping 无丢包、每节点同镜像同路径", "tb"), step=0)
    f.add(text(20, 56, "A. Ray：一个 vllm serve 命令，Ray 把 worker 撒到全集群", "ts tb"), step=1)
    f.add(box(20, 72, 170, 40, "head：ray start --head", "cb", size=11.5), step=2)
    f.add(box(20, 122, 170, 40, "worker：\n--address head:6379", "cb", size=11.5), step=2)
    f.add(box(230, 90, 244, 52, "vllm serve …\n--distributed-executor-backend\nray", "ca", size=11.5), step=3)
    f.add(arrow(196, 92, 226, 108, "ascend-serve-multinode", "i"), step=3)
    f.add(arrow(196, 142, 226, 124, "ascend-serve-multinode", "i"), step=3)
    f.add(lines(488, 100, ["TP = 每节点卡数", "PP = 节点数（或 TP = 总卡数）", "环境变量必须在 ray start 前设"], "ts td", "", 17), step=3)
    f.add(text(20, 196, "B. 外部 DP：每节点起多个独立引擎，共用一个 DP 地址与 RPC 端口", "ts tb"), step=4)
    f.add(box(20, 212, 198, 40, "节点 0（DP rank 0）\n--dp-size-local 2", "cw", size=11.5), step=5)
    f.add(box(20, 262, 198, 40, "节点 1（DP rank 2）\n--dp-rank-start 2", "cw", size=11.5), step=5)
    f.add(box(246, 228, 190, 52, "launch_online_dp.py\nDP4 × TP4", "ca", size=11.5), step=6)
    f.add(arrow(224, 232, 242, 246, "ascend-serve-multinode", "i"), step=6)
    f.add(arrow(224, 282, 242, 264, "ascend-serve-multinode", "i"), step=6)
    f.add(lines(470, 238, ["--data-parallel-address", "--data-parallel-rpc-port", "模板收 9 个位置参数"], "ts td", "", 17), step=6)
    f.add(text(20, 336, "选哪条：Ray 适合 TP/PP 跨机；外部 DP 适合 MoE 的 DP×EP，每 rank 独立端口、独立故障域。", "ts td"), step=7)
    f.add(text(20, 358, "两条路都要在每个节点先设好 HCCL_IF_IP、GLOO_SOCKET_IFNAME、TP_SOCKET_IFNAME。", "ts td"), step=7)
    f.save(OUT, anim=True)


def ascend_serve_triage():
    f = Fig("ascend-serve-triage", 720, 400, "启动失败的排查顺序：设备 → 环境 → 版本 → 资源 → 捕获 → 日志时间线")
    f.add(text(20, 24, "每一行是一个检查点：前一行没过，不要往后跳", "tb"), step=0)
    rows = [
        ("① npu-smi info", "cb", "看不到设备：容器挂载、Ascend Docker Runtime、驱动；都是启动前的事"),
        ("② source 与 import", "cb", "Failed to infer device type / libatb.so：先 source ascend-toolkit 与 NNAL 的 set_env.sh"),
        ("③ 版本判定", "cw", "InvalidVersion 或缺模块：VLLM_VERSION=<源码基线>，只改判定不改安装版本"),
        ("④ 主机资源", "cw", "207001 / EL0018：锁页内存与 2 MB 复合页；查 --shm-size、memlock 与 buddyinfo"),
        ("⑤ 图捕获", "ca", "207008 / EL0009：先 enforce_eager 确认，再降 capture sizes 或换 cudagraph_mode"),
        ("⑥ 日志时间线", "cp", "忽略最后一个 Python traceback；按时间排序 vllm serve、mooncake、CANN plog，读最早 ERROR"),
    ]
    for i, (name, cls, note) in enumerate(rows):
        y = 44 + i * 54
        f.add(box(20, y, 166, 40, name, cls, size=11.5), step=1 + i)
        f.add(arrow(190, y + 20, 218, y + 20, "ascend-serve-triage", "i"), step=1 + i)
        f.add(wrapped(228, y + 17, note, 470, "ts td", "", 15), step=1 + i)
    f.add(text(20, 384, "常见误判：还没确认 ① 就去调 --max-model-len；还没关图（⑤）就去换量化权重。", "ts td"), step=7)
    f.save(OUT, anim=True)



# ---------------------------------------------------------------- ascend-production

def ascend_production_metrics():
    f = Fig("ascend-production-metrics", 720, 380, "监控分四层：vLLM 指标、引擎日志、ms-service-metric、设备与 CANN")
    f.add(text(20, 24, "指标口径与 GPU 相同，差别在设备前缀变成 NPU，且 Ascend 自有指标要单独装", "tb"), step=0)
    rows = [
        ("vLLM /metrics", "ca", [
            "vllm:kv_cache_usage_perc · vllm:num_requests_running",
            "vllm:time_to_first_token_seconds · vllm:inter_token_latency_seconds",
            "vllm:num_preemptions · vllm:prefix_cache_hits · vllm:prompt_tokens",
        ]),
        ("引擎日志", "cb", [
            "NPU KV cache usage: 99.0%（接近 100% 先怀疑抢占，不是算子）",
            "NPU KV cache size: 66340 tokens",
            "Maximum concurrency for 16,384 tokens per request: 4.05",
        ]),
        ("ms-service-metric", "cw", [
            "ms-service-metric on + PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics",
            "executor:model_runner_execute_model:duration · engine:memory:kvcache_gb",
            "POST /set_metrics_level?level=detail（只改内存，不写回 JSON）",
        ]),
        ("设备与 CANN", "cp", [
            "npu-smi info：HBM 占用、进程、温度、AICore 利用率",
            "CANN plog：按时间戳排序，读最早那条 ERROR",
        ]),
    ]
    for i, (name, cls, notes) in enumerate(rows):
        y = 42 + i * 76
        f.add(box(20, y, 156, 62, name, cls, size=11.5), step=1 + i)
        f.add(lines(192, y + 18, notes, "ts td", "", 16), step=1 + i)
    f.add(text(20, 358, "读法：/metrics 看趋势与告警，日志看容量与抢占，ms-service-metric 看分阶段耗时，npu-smi 看卡。", "ts td"), step=6)
    f.save(OUT, anim=True)


def ascend_production_health():
    f = Fig("ascend-production-health", 720, 320, "三种探针：/health 只证明活着，/health_generate 才证明能跑模型")
    f.add(text(20, 24, "健康检查分三级：存活、就绪、端到端；别用一个 /v1/models 代替全部", "tb"), step=0)
    rows = [
        ("GET /health", "ca", "200 正常；引擎死亡返回 503，并在服务端触发 terminate_if_errored"),
        ("GET /health_generate", "cw", "逐个 rank 真正跑一次模型；超时默认 20s（timeout_s 可调），失败 503 + reason"),
        ("GET /v1/models", "cb", "只证明 API server 起了；设备和引擎尚未被验证"),
    ]
    for i, (name, cls, note) in enumerate(rows):
        y = 50 + i * 66
        f.add(box(20, y, 176, 46, name, cls, size=11.5), step=1 + i)
        f.add(wrapped(214, y + 18, note, 484, "ts td", "", 16), step=1 + i)
    f.add(text(20, 266, "排查 503 的顺序：先看 EngineCore 是否已退出（/health），再看哪个 rank 探针超时（/health_generate）。", "ts td"), step=5)
    f.add(text(20, 290, "多副本部署：每个副本单独探；DP 与 PD 部署要逐个实例查，不能只看 API server。", "ts td"), step=5)
    f.save(OUT, anim=True)


def ascend_production_upgrade():
    f = Fig("ascend-production-upgrade", 720, 360, "升级四步与回滚要点：整套版本带一起换、一起退")
    f.add(text(20, 24, "升级对象是版本带，不是单个包：镜像 tag、vLLM、vllm-ascend、CANN、torch_npu 一起动", "tb"), step=0)
    steps = [
        ("① 锁定目标版本带", "v0.35.0rc1 ↔ vLLM v0.35.0 ↔ CANN 9.3.0", "cb"),
        ("② 换镜像，跑最小验证", "collect_env.py + import 检查 + 离线 generate", "cb"),
        ("③ 灰度一组节点 / 一个副本", "先小流量，观察错误率与 KV 占用", "ca"),
        ("④ 对齐精度与性能基线", "greedy 对照 + 同口径压测后再扩量", "ca"),
    ]
    for i, (name, sub, cls) in enumerate(steps):
        y = 48 + i * 58
        f.add(box(20, y, 300, 46, name, cls, sub=sub, size=11.5), step=1 + i)
        if i:
            f.add(arrow(170, y - 10, 170, y - 2, "ascend-production-upgrade", "i"), step=1 + i)
    f.add(box(356, 48, 344, 216, "", "cp"), step=6)
    f.add(text(528, 70, "回滚要点", "ts tb", "m"), step=6)
    for k, s in enumerate([
        "· 保留旧镜像的完整 tag，不要只留 latest",
        "· 回滚后重跑最小验证 + 一条代表性请求",
        "· 编译与图缓存与版本绑定，回滚后首次启动要重编译",
        "· 不要跨行混搭：rc 版必须配同名 vLLM 正式版",
        "· 端到端探针确认每个副本都回来了",
    ]):
        f.add(text(372, 102 + k * 32, s, "ts td"), step=6)
    f.add(text(20, 318, "依据：versioning_policy.md 的兼容矩阵与 mkdocs.yml 的 release_* 变量；每行是验证过的一整套。", "ts td"), step=7)
    f.add(text(20, 342, "检查命令：python3 collect_env.py（打印 torch、vLLM、vllm-ascend、CANN 与 npu-smi 信息）。", "ts td"), step=7)
    f.save(OUT, anim=True)


def ascend_production_incidents():
    f = Fig("ascend-production-incidents", 720, 370, "故障处理矩阵：按症状分五类，每类只有一个「先看」")
    f.add(text(20, 24, "先分层再动手：改参数之前先确定问题在设备、内存、图捕获、传输还是输出质量", "tb"), step=0)
    f.add(text(20, 52, "症状类别", "ts tb"), step=1)
    f.add(text(204, 52, "先看什么", "ts tb"), step=1)
    f.add(text(480, 52, "先做什么", "ts tb"), step=1)
    rows = [
        ("设备与链路", "cb", "npu-smi info / hccn_tool -link -g", "查链路、驱动与容器挂载"),
        ("主机锁页 207001", "cw", "/proc/buddyinfo 里的 2 MB 空闲块", "调 --shm-size、memlock 与宿主进程"),
        ("图捕获 207008", "ca", "enforce_eager 下是否仍失败", "降 capture sizes 或换 cudagraph_mode"),
        ("KV 池 / PD 跨机", "cp", "按时间戳排序后的最早 ERROR", "按 L0–L5 分层定位，再改配置"),
        ("输出质量异常", "cp", "Runtime Guard 报告与 KV dump", "开 detector，必要时 dump_kv 复现"),
    ]
    for i, (name, cls, first, act) in enumerate(rows):
        y = 66 + i * 56
        f.add(box(20, y, 164, 44, name, cls, size=11.5), step=2 + i)
        f.add(wrapped(204, y + 18, first, 256, "ts td", "", 15), step=2 + i)
        f.add(wrapped(480, y + 18, act, 226, "ts td", "", 15), step=2 + i)
    f.add(text(20, 354, "口诀：不能复现的先留证（日志、plog、Runtime Guard 报告），再重启或调参。", "ts td"), step=8)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- ascend-migration

def ascend_migration_checklist():
    f = Fig("ascend-migration-checklist", 720, 320, "迁移五阶段：每阶段有独立检查点，别五件事一起改")
    f.add(text(20, 24, "从 GPU 迁到昇腾：环境 → 权重 → 参数 → 精度 → 性能，前一层验收不过不进下一层", "tb"), step=0)
    heads = [
        ("① 环境", "cb", ["npu-smi info", "import 三个包", "平台插件日志"]),
        ("② 权重", "cb", ["load_format", "权重哈希", "量化来源"]),
        ("③ 参数", "cw", ["块大小 128", "additional-config", "图模式开关"]),
        ("④ 精度", "ca", ["temperature=0", "确定性变量", "逐项开开关"]),
        ("⑤ 性能", "ca", ["TTFT / TPOT", "goodput", "同一长度分布"]),
    ]
    for i, (name, cls, checks) in enumerate(heads):
        x = 16 + i * 140
        f.add(box(x, 44, 128, 44, name, cls, size=12), step=1 + i)
        f.add(lines(x + 6, 110, checks, "ts td", "", 16), step=1 + i)
        if i:
            f.add(arrow(x - 10, 66, x - 2, 66, "ascend-migration-checklist", "i"), step=1 + i)
    for k, s in enumerate([
        "验收顺序：先 BF16 + eager 与 GPU 贪心输出对齐 → 开图 → 开量化 → 最后才开 PD。",
        "每加一项都重跑一次对齐；否则分不清偏差来自权重、图捕获还是量化。",
        "旧环境变量已失效：VLLM_ASCEND_* 一律改写到 --additional-config，写了不报错的也要删。",
        "块大小是 128（昇腾注意力后端声明），原来 16 或 64 的调优要先重算 KV 账本。",
    ]):
        f.add(text(20, 190 + k * 26, "· " + s, "ts td"), step=6)
    f.add(text(20, 300, "配套阅读：踩坑、迁移清单与性能对比（llm-inference/ascend-tuning）。", "ts td"), step=7)
    f.save(OUT, anim=True)


def ascend_migration_feature_map():
    f = Fig("ascend-migration-feature-map", 720, 370, "特性对照：GPU 上的常见做法与昇腾上的替代")
    f.add(text(20, 24, "先看支持矩阵，再决定是换实现、换参数，还是先不上线", "tb"), step=0)
    f.add(text(160, 52, "GPU 上常见做法", "ts tb"), step=1)
    f.add(text(535, 52, "昇腾上的做法 / 替代", "ts tb"), step=1)
    rows = [
        ("FlashInfer / FA3 后端", "FIA（默认）或 PA；用 --attention-backend 选", "cb"),
        ("GPU 量化格式（AWQ / FP8）", "ModelSlim / LLM-Compressor 重量化；原生 FP8 看 fp8_mode", "cb"),
        ("Ray 里用 --device-ids 选卡", "无效：用 placement group 与可见集合变量", "cw"),
        ("Encoder-Decoder / Beam / LoRA", "Planned / Experimental：先不上线或退到采样", "cw"),
        ("芯片厂商私有 KV 传输", "Mooncake / AscendStore + HIXL、MemFabric", "cp"),
    ]
    for i, (left, right, cls) in enumerate(rows):
        y = 64 + i * 56
        f.add(box(16, y, 296, 46, left, cls, size=11.5), step=2 + i)
        f.add(arrow(316, y + 23, 362, y + 23, "ascend-migration-feature-map", "i"), step=2 + i)
        f.add(wrapped(372, y + 18, right, 320, "ts td", "", 15), step=2 + i)
    f.add(text(20, 356, "来源：supported_features.md、device_selection.md 与 quantization.md；表中「先不上线」是工程建议。", "ts td"), step=8)
    f.save(OUT, anim=True)


def ascend_migration_align():
    f = Fig("ascend-migration-align", 720, 340, "精度对齐：一次只加一个开关，每层都有判据与不通过的先查项")
    f.add(text(20, 24, "对照基线只有一个：GPU 上 BF16 + eager 的贪心输出", "tb"), step=0)
    f.add(text(20, 56, "层级", "ts tb"), step=1)
    f.add(text(190, 56, "验收判据", "ts tb"), step=1)
    f.add(text(470, 56, "不通过先查", "ts tb"), step=1)
    rows = [
        ("BF16 + eager", "ca", "与 GPU 贪心输出对比首 token 一致率", "权重、分词器与 chat template"),
        ("+ 图模式", "ca", "同输入应与 eager 一致", "图捕获、形状、确定性变量"),
        ("+ 量化", "cw", "业务集抽样一致率与困惑度", "校准集、量化档位（W8A8 退一档）"),
        ("+ PD 分离", "cp", "跨机传输后与单机输出一致", "KV 布局、connector 配置与引擎 ID"),
    ]
    for i, (name, cls, check, debug) in enumerate(rows):
        y = 68 + i * 56
        f.add(box(20, y, 152, 44, name, cls, size=11.5), step=2 + i)
        f.add(wrapped(190, y + 18, check, 258, "ts td", "", 15), step=2 + i)
        f.add(wrapped(470, y + 18, debug, 232, "ts td", "", 15), step=2 + i)
    f.add(text(20, 304, "可复现的判据：temperature=0 下同一 prompt 的 token 序列应逐位相同；", "ts td"), step=6)
    f.add(text(20, 326, "开图或开量化后出现不一致，先回退最后一个开关定位，不要同时改两项。", "ts td"), step=6)
    f.save(OUT, anim=True)


def ascend_migration_quant():
    f = Fig("ascend-migration-quant", 720, 350, "量化权重的迁移路径：先问有没有对应内核，再问显存")
    f.add(text(20, 24, "GPU 上量化好的权重不能假定能直接加载：先查来源与昇腾后端", "tb"), step=0)
    f.add(box(262, 46, 196, 44, "GPU 上量化好的权重", "cb", size=12), step=1)
    f.add(arrow(360, 92, 360, 116, "ascend-migration-quant", "i"), step=1)
    f.add(box(236, 118, 248, 44, "昇腾有没有对应内核？", "cw", size=12), step=2)
    f.add(elbow(300, 162, 124, 196, "ascend-migration-q", "i", "ln", "v"), step=3)
    f.add(elbow(420, 162, 592, 196, "ascend-migration-q", "i", "ln", "v"), step=3)
    f.add(text(306, 182, "有", "ts td"), step=3)
    f.add(text(428, 182, "没有", "ts td"), step=3)
    f.add(box(20, 198, 208, 50, "原生 FP8 / LLM-Compressor", "ca", sub="fp8_mode 或直接加载", size=11.5), step=4)
    f.add(box(488, 198, 212, 50, "ModelSlim 重新量化", "ca", sub="--quantization ascend", size=11.5), step=4)
    f.add(arrow(124, 250, 124, 276, "ascend-migration-quant", "i"), step=5)
    f.add(arrow(594, 250, 594, 276, "ascend-migration-quant", "i"), step=5)
    f.add(box(20, 278, 208, 44, "显存够就先跑 BF16 基线", "c0", size=11.5), step=5)
    f.add(box(488, 278, 212, 44, "按显存与精度选 W8A8/W4A8/W4A4", "c0", size=11.5), step=5)
    f.add(text(20, 342, "口径（FAQ 24）：BF16 精度最好、显存最大；W8A8 平衡；W4A8/W4A4 最省但有精度代价。", "ts td"), step=6)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (ascend_setup_stack, ascend_setup_matrix, ascend_setup_paths, ascend_setup_verify,
               ascend_serve_options, ascend_serve_devices, ascend_serve_multinode, ascend_serve_triage,
               ascend_production_metrics, ascend_production_health, ascend_production_upgrade,
               ascend_production_incidents, ascend_migration_checklist, ascend_migration_feature_map,
               ascend_migration_align, ascend_migration_quant):
        fn()
        print("✓", fn.__name__)
