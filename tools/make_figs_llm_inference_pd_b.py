#!/usr/bin/env python3
"""「PD 分离（下）」四页插图：pd-vllm / pd-transport / pd-capacity / pd-alternatives。

用法：python tools/make_figs_llm_inference_pd_b.py
输出：content/projects/topics/llm-inference/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (Fig, arrow, axes, badge, box, bracket, dot, elbow, frame,  # noqa: E402
                           grid, legend, line, lines, polyline, rect, text, wrap, wrapped)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "llm-inference" / "figs"


def table(x, y, widths, header, rows, gap=2):
    out = []
    cy = y
    cx = x
    for w, c in zip(widths, header):
        out.append(text(cx + 6, cy + 15, c, "ts tb"))
        cx += w + gap
    cy += 22
    for row in rows:
        wc = [wrap(str(c), w - 10, 11.5) for w, c in zip(widths, row)]
        n = max(len(r) for r in wc)
        h = n * 14 + 10
        cx = x
        for w, cell in zip(widths, wc):
            out.append(rect(cx, cy, w, h, "c0", 3))
            for i, ln in enumerate(cell):
                out.append(text(cx + 5, cy + 16 + i * 14, ln, "ts"))
            cx += w + gap
        cy += h + gap
    return "".join(out), cy


def add_notes(f, y, items, x=20, maxw=680, step=1, lh=16, gap=8):
    for s in items:
        rows = wrap(s, maxw, 11.5)
        f.add(wrapped(x, y, s, maxw, "ts td", "", lh), step=step)
        y += len(rows) * lh + gap
    return y


# --------------------------------------------------------------- pd-vllm


def pd_vllm_lifecycle():
    name = "pd-vllm-lifecycle"
    f = Fig(name, 720, 460, "连接器的两侧：Scheduler 侧与 Worker 侧")
    f.add(text(20, 26, "KVConnectorBase_V1 在每个进程里只扮演一侧；P 与 D 的区别首先是 kv_role", "tb"), step=0)
    f.add(frame(12, 42, 340, 326, "Scheduler 侧（与调度器同进程）"), step=1)
    left = [
        "① 新请求带着 kv_transfer_params 进入 waiting（vllm/v1/request.py:129）",
        "② get_num_new_matched_tokens：远端能供多少 token、是否异步加载",
        "③ 分配块 → update_state_after_alloc：登记本请求要读/写的块",
        "④ build_connector_meta：把本步搬运计划交给 worker",
        "⑤ update_connector_output：收 finished_sending / finished_recving / 失败集合",
        "⑥ request_finished：返回 delay_free_blocks 与交给下一跳的 kv_transfer_params",
    ]
    for i, s in enumerate(left):
        f.add(wrapped(24, 78 + i * 45, s, 314, "ts td", "", 15), step=1 + i)
    f.add(frame(364, 42, 344, 326, "Worker 侧（每个 worker 一份）"), step=2)
    right = [
        "① register_kv_caches：把各层 KV 显存注册成可搬段（NIXL/Mooncake）",
        "② bind_connector_metadata：绑定本步的搬运计划",
        "③ start_load_kv / wait_for_layer_load：D 侧把 KV 写回分页缓存",
        "④ save_kv_layer / wait_for_save：P 侧逐层导出或整段导出",
        "⑤ get_transfer_results：异步完成、加载失败与校验和",
        "⑥ finish_forward / shutdown：清理与释放远端 agent",
    ]
    for i, s in enumerate(right):
        f.add(wrapped(376, 78 + i * 45, s, 320, "ts td", "", 15), step=2 + i)
    add_notes(f, 382, [
        "D 侧专有状态：请求被挂进 WAITING_FOR_REMOTE_KVS——KV 块已分配，但不参与调度，直到收到 finished_recving（scheduler.py:4192-4207）。",
        "两侧通过 ConnectorMetadata 通信而不是共享内存：调度器决定「搬什么」，worker 决定「怎么搬」。",
    ], step=8)
    f.save(OUT, anim=True)


def pd_vllm_handoff():
    name = "pd-vllm-handoff"
    f = Fig(name, 720, 410, "端到端一次请求：Proxy 串起 P 与 D")
    f.add(text(20, 24, "两段式转发：先让 P 只算 1 个 token，再把 P 返回的 kv_transfer_params 带给 D", "tb"), step=0)
    xs = {"Client": 50, "Proxy": 200, "P": 410, "D": 600}
    for k, x in xs.items():
        f.add(box(x - 48, 36, 96, 28, k, "ca" if k in ("P", "D") else "cb"), step=0)
        f.add(line(x, 64, x, 352, "lnd"), step=0)
    msgs = [
        (96, 50, 200, "POST /v1/completions", "i"),
        (124, 200, 410, "do_remote_decode=True，max_tokens=1", "i"),
        (152, 410, 200, "响应 + kv_transfer_params（块号 / engine / host / port）", "b"),
        (180, 200, 600, "do_remote_prefill=True，带远端块信息", "i"),
        (208, 600, 410, "NIXL READ（D 拉）或 P 的 WRITE（push）", "b"),
        (236, 600, 410, "心跳续租（每 kv_lease_duration//6 秒）与读完成通知", "i"),
        (264, 600, 200, "流式 token", "a"),
        (292, 200, 50, "流式返回", "a"),
    ]
    for y, x1, x2, lab, kind in msgs:
        f.add(arrow(x1, y, x2, y, name, kind), step=1)
        f.add(text((x1 + x2) / 2, y - 5, lab, "ts td", "m"), step=1)
    f.add(text(20, 332, "P 侧：prefill 结束 → request_finished 返回 delay_free_blocks=True；块保留在 P 显存（默认租约 30 s）。", "ts td"), step=2)
    f.add(text(20, 356, "D 侧：请求带 do_remote_prefill=True → get_num_new_matched_tokens 返回全量 prompt token → 分配块并挂起等待。", "ts td"), step=3)
    f.add(text(20, 380, "D 开始解码前，KV 已落到 D 自己的分页缓存；P 的块在完成通知到达后释放。", "ts td"), step=4)
    f.add(text(20, 402, "来源：tests/v1/kv_connector/nixl_integration/toy_proxy_server.py:153-200；scheduler.py:2950-3008。", "ts td"), step=5)
    f.save(OUT, anim=True)


def pd_vllm_connectors():
    name = "pd-vllm-connectors"
    f = Fig(name, 720, 470, "连接器家族：谁发起搬运、走什么库")
    f.add(text(20, 24, "同一个接口，不同的搬运方向与底层库；选型先看「谁读谁」和「要不要第三层缓存」", "tb"), step=0)
    rows = [
        ("NixlConnector（规范名 NixlPullConnector）", "D 读 P：NIXL READ", "NIXL Agent；插件默认 UCX（可换 LIBFABRIC 等）", "kv_role 两侧必填；kv_lease_duration=30 s"),
        ("NixlPushConnector / transfer_mode=push", "P 写 D 已注册的显存：NIXL WRITE", "同上；完成走 NIXL 通知", "需 D 先注册；transfer_mode 默认 pull"),
        ("MooncakeConnector", "P 写 D（push）", "Mooncake Transfer Engine（rdma / tcp / tent）", "transfer_mode 默认 request，可 layerwise"),
        ("MooncakePullConnector", "D 读 P（pull）", "同上", "与 push 协议不通用，两侧必须同名"),
        ("LMCacheConnectorV1", "缓存层与引擎之间搬运", "LMCache（PD 分离时底层常用 NIXL）", "use_native / use_layerwise；多进程另有 LMCacheMPConnector"),
        ("MultiConnector", "按子连接器顺序查 / 存", "各子连接器自己", "range_aware 分段加载；子连接器继承 engine_id"),
        ("OffloadingConnector", "本机显存 ↔ CPU 内存", "进程内拷贝，不走网络", "cpu_bytes_to_use；不是跨机 PD"),
    ]
    tb, _ = table(12, 44, [196, 148, 178, 164], ["连接器", "谁发起搬运", "底层库 / 通道", "关键开关"], rows)
    f.add(tb, step=1)
    add_notes(f, 366, [
        "NIXL 的 kv_role=kv_both 已被弃用：日志警告建议 P 用 kv_producer、D 用 kv_consumer（nixl/connector.py:112-118）。",
        "Mooncake 的 Connector 与 PullConnector 两种协议不可混搭，混用会在请求层失败而不是传错字节（mooncake_connector_usage.md）。",
        "LMCache 是缓存层：既做本机/远端 KV 缓存，也能在 PD 中充当传输入口；LMCacheMPConnector 由独立 lmcache server 共享 KV。",
    ], step=2)
    f.save(OUT, anim=True)


def pd_vllm_config():
    name = "pd-vllm-config"
    f = Fig(name, 720, 430, "预填充侧与解码侧的配置项与默认值")
    f.add(text(20, 24, "KVTransferConfig 的字段与 extra_config 常用键（以 2026-12 main 为准）", "tb"), step=0)
    f.add(frame(12, 40, 338, 328, "KVTransferConfig（vllm/config/kv_transfer.py）"), step=1)
    left = [
        "kv_connector：None；一旦设了它就必须同时给 kv_role（:149）",
        "kv_role：kv_producer / kv_consumer / kv_both",
        "kv_buffer_device：平台默认设备（通常 cuda）",
        "kv_port：14579（NIXL 不用它，用侧信道端口 5600）",
        "kv_connector_extra_config：{}",
        "kv_load_failure_policy：\"fail\"（可选 \"recompute\"）",
        "enable_permute_local_kv：False（本机 HND↔NHD 换序）",
        "enable_kv_checksum：False（校验搬运的块）",
    ]
    yy = 74
    for s in left:
        f.add(wrapped(24, yy, s, 314, "ts td", "", 15), step=1)
        yy += 15 * len(wrap(s, 314, 11.5)) + 9
    f.add(frame(360, 40, 348, 328, "kv_connector_extra_config 常用键"), step=2)
    right = [
        "backends：[\"UCX\"]（NIXL 传输插件；base_worker.py:632）",
        "kv_lease_duration：30（P 侧租约秒数，心跳间隔 = //6）",
        "kv_recompute_threshold：64（远端 token 少于此数不拉）",
        "decoder_kv_blocks_ttl：480（双向传输时 D 侧块 TTL）",
        "transfer_mode：NIXL 默认 pull；Mooncake 默认 request，可 layerwise",
        "mooncake_protocol：\"rdma\"；num_workers：10；layerwise_transfer_interval：1",
        "环境变量：VLLM_NIXL_SIDE_CHANNEL_PORT=5600、HOST=localhost；VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=480",
    ]
    yy = 74
    for s in right:
        f.add(wrapped(372, yy, s, 324, "ts td", "", 15), step=2)
        yy += 15 * len(wrap(s, 324, 11.5)) + 9
    f.add(text(20, 394, "最小配置：P 侧 {\"kv_connector\":\"NixlConnector\",\"kv_role\":\"kv_producer\"}；D 侧把角色换成 kv_consumer。", "ts td"), step=3)
    f.add(text(20, 416, "解析规则：kv_connector 与 kv_role 必须成对；extra_config 是任意字典，由各连接器自己解释。", "ts td"), step=4)
    f.save(OUT, anim=True)


def pd_vllm_failure():
    name = "pd-vllm-failure"
    f = Fig(name, 720, 460, "失败与回退：租约、拒绝读取与重算")
    f.add(text(20, 24, "P 的块不是「算完就释放」：先靠租约保住，再按四类情形决定谁回收、怎么救", "tb"), step=0)
    f.add(box(20, 40, 680, 52, "P 完成预填充 → request_finished 返回 delay_free_blocks=True\n块进入初始租约 30 s（kv_lease_duration）", "cb", size=12), step=1)
    cards = [
        (20, 100, 330, 108, "D 正常读完", "ca",
         "请求进入 D 调度器即开始心跳：每 5 s 一次，每次把租约续到 now+20 s。读完成通知到达，P 立即释放块。排队再久也不会过期。"),
        (370, 100, 330, 108, "D 崩溃 / 失联", "cw",
         "心跳停止 → 最后心跳后约 20 s 租约过期 → P 自动回收。旧设计是单超时 480 s，死块会占 P 的 KV 长达 8 分钟（PR #41383 的起因）。"),
        (20, 220, 330, 108, "D 读时租约已过", "cw",
         "D 在发起读前比对 remote_blocks_expiry_time（含安全余量），临近到期便拒绝读取，日志报 Potentially invalid KV blocks；随后走失败策略。"),
        (370, 220, 330, 108, "加载失败 / 校验不符", "cp",
         "kv_load_failure_policy=\"fail\"（默认）→ 请求失败；\"recompute\" → 坏块从缓存驱逐、num_computed_tokens 归零、重新排队重算。"),
    ]
    for i, (x, y, w, h, title, cls, body) in enumerate(cards):
        f.add(frame(x, y, w, h, title, cls), step=2 + i)
        f.add(wrapped(x + 12, y + 38, body, w - 24, "ts td", "", 16), step=2 + i)
    add_notes(f, 340, [
        "同步加载失败更严重：这一 step 的前向已经跑在不完整 KV 上 → 从第一个坏块起的所有块被驱逐，请求被抢占重算或直接失败。",
        "enable_kv_checksum（默认关）必须在 P 与 D 两侧都打开；校验不符与加载失败走同一条策略。",
        "来源：vllm/v1/core/sched/scheduler.py:4332-4430；docs/design/nixl_kv_cache_lease.md；docs/features/disagg_prefill.md",
    ], maxw=650, step=6)
    f.save(OUT, anim=True)


# ----------------------------------------------------------- pd-transport


def pd_transport_bytes():
    name = "pd-transport-bytes"
    f = Fig(name, 720, 420, "KV 块有多大：每 token 与每块")
    f.add(text(20, 24, "KV 的字节数只由模型结构决定；传输却按「块」描述，所以块大小决定了描述符数量", "tb"), step=0)
    f.add(frame(12, 38, 696, 64, "账本公式（与 memory-ledger 页一致）"), step=1)
    f.add(text(24, 74, "KV/token = 2 × L × H_kv × d × b；块字节 = KV/token × block_size（默认 64，vllm/config/cache.py:201）", "ts td"), step=1)
    f.add(text(24, 94, "例：32 层、8 KV 头、d=128、fp16 → 2×32×8×128×2 = 131072 B = 128 KiB/token → 64 token 一块 = 8 MiB", "ts td"), step=2)
    rows = [
        ("GQA 32 层 / 8 头 / d=128 / fp16", "128 KiB", "8 MiB", "512 MiB", "32,768"),
        ("GQA 64 层 / 8 头 / d=128 / fp16", "256 KiB", "16 MiB", "1 GiB", "16,384"),
        ("MHA 32 层 / 32 头 / d=128 / fp16", "512 KiB", "32 MiB", "2 GiB", "8,192"),
        ("MLA 61 层 / 576 维 / bf16", "68.6 KiB", "4.3 MiB", "274 MiB", "61,100"),
    ]
    tb, _ = table(12, 112, [206, 96, 124, 112, 148],
                  ["KV 形状", "每 token", "每块（64 token）", "4096 token", "4 GiB 能装 token 数"], rows)
    f.add(tb, step=3)
    notes = [
        "4 GiB = 2^32 B ÷ 每 token 字节数：GQA 128 KiB → 32768 token；MHA 512 KiB → 8192 token。",
        "传输按块描述符提交：块表越碎、描述符越多，post 开销越高（NIXL 指标 Avg number of descriptors）。",
        "NixlConnector 对非 MLA 模型要求 LBHNC 布局以获得更好的搬运性能；MLA 不强制（nixl/connector.py:183-190）。",
        "每层 KV 是一段注册内存：32 层、4096 token 的请求 = 64 块 × 32 层 = 2048 个块级切片。",
        "MLA 形状按 61 层 × 576 维（512 潜维 + 64 RoPE 维）× 2 B 计算，是示例假设，不是某个具体模型的出配置。",
    ]
    for i, s in enumerate(notes):
        f.add(text(20, 292 + i * 24, s, "ts td"), step=4)
    f.save(OUT, anim=True)


def pd_transport_time():
    name = "pd-transport-time"
    f = Fig(name, 720, 430, "传输要多久：字节除以带宽")
    f.add(text(20, 24, "同样的 KV 体量，换一条链路就换一个量级；这是算术下界，不含协议与握手", "tb"), step=0)
    links = [("NVLink 4（机内 GPU 直连）", 450.0), ("HCCS 392 GB/s（昇腾 A2 机内）", 392.0),
             ("8 × 400G 网卡聚合", 400.0), ("IB 800G（XDR 单口）", 100.0),
             ("PCIe 5.0 x16", 63.0), ("IB 400G（NDR 单口）", 50.0), ("RoCE 200GbE（单口）", 25.0)]
    sizes = [("8 MiB 一块", 8 * 1024 ** 2), ("512 MiB（4096 token）", 512 * 1024 ** 2), ("4 GiB（32768 token）", 4 * 1024 ** 3)]
    rows = []
    for name, gbs in links:
        vals = []
        for _, nb in sizes:
            t = nb / (gbs * 1e9) * 1e3
            vals.append(f"{t:.3f} ms" if t < 1 else f"{t:.1f} ms")
        rows.append((name, f"{gbs:.0f} GB/s", *vals))
    tb, _ = table(12, 40, [232, 132, 150, 150],
                  ["链路（按规格换算）", "有效带宽", "8 MiB 一块", "512 MiB / 4 GiB"], rows)
    f.add(tb, step=1)
    notes = [
        "4K 与 32K 两列按 128 KiB/token 的 GQA 形状计算：512 MiB 与 4 GiB。",
        "T = α + S/B：这些消息都远大于拐点（50 GB/s × 2 µs = 100 KB），所以由带宽项主导。",
        "算术下界没扣协议开销（实际约 70–85%）、握手、描述符提交（NIXL 示例日志 Avg post time 0.672 ms）与多流竞争。",
        "512 MiB 在 200GE 单口要 21.5 ms；TTFT 预算 500 ms 时占 4%。4 GiB 单口 171.8 ms → 必须多网卡聚合或留在机内。",
    ]
    for i, s in enumerate(notes):
        f.add(text(20, 356 + i * 22, s, "ts td"), step=2)
    f.save(OUT, anim=True)


def pd_transport_links():
    name = "pd-transport-links"
    f = Fig(name, 720, 420, "RDMA、RoCE、NVLink、HCCL 的差别")
    f.add(text(20, 24, "先分清四层东西：物理链路、传输语义、集合通信库、KV 传输库；它们常被混着叫", "tb"), step=0)
    rows = [
        ("NVLink（NVLink 4/5）", "机内 / NVL 域", "450 GB/s 级", "~1 µs", "NIXL 经 UCX cuda_ipc 机内直搬，不过 NIC"),
        ("InfiniBand NDR / XDR", "跨机专用网", "50 / 100 GB/s 单口", "~1–2 µs", "RDMA READ/WRITE + GPUDirect；UCX、Mooncake RDMA"),
        ("RoCEv2", "跨机以太网", "25 / 50 GB/s 单口", "~2–5 µs", "同样的 RDMA 语义，要配 PFC / ECN"),
        ("PCIe 5.0 x16", "机内 GPU↔Host/NIC", "63 GB/s", "~2 µs", "无 GDR 或 host buffer 时的中转路径"),
        ("HCCL / HCCS（昇腾）", "机内 8 卡 / 跨机 RoCE", "392–784 / 25–50 GB/s", "量级 µs", "集合通信库；KV 搬运由 Mooncake Ascend Direct 承担"),
        ("TCP（回退）", "任意 IP 网", "≤ 10–25 GB/s 级", "~10–50 µs", "无 RDMA 时的兜底，只适合调试或小流量"),
    ]
    tb, _ = table(12, 42, [146, 128, 130, 86, 202],
                  ["通道 / 协议", "覆盖范围", "带宽量级", "延迟量级", "在 KV 传输里的角色"], rows)
    f.add(tb, step=1)
    notes = [
        "带宽按 Gb/s ÷ 8 换算：400G = 50 GB/s，200G = 25 GB/s；延迟数字来自公开资料，属量级估计。",
        "NIXL 的搬运由 Agent + 插件决定：默认 UCX；同机优先 cuda_ipc，跨机走 RDMA/TCP（nixl.md）。",
        "Mooncake 用拓扑矩阵为每块内存选首选 NIC；单个请求超过 64 KB 会切片到多张 NIC 并行（transfer-engine/index.md）。",
        "HCCL 是昇腾的集合通信库（类比 NCCL），不是 KV 传输层；做 PD 时 vLLM-Ascend 走 Mooncake 传输引擎。",
    ]
    for i, s in enumerate(notes):
        f.add(text(20, 338 + i * 22, s, "ts td"), step=2)
    f.save(OUT, anim=True)


def pd_transport_nixl():
    name = "pd-transport-nixl"
    f = Fig(name, 720, 430, "NIXL 的抽象与 vLLM、Mooncake 的对应关系")
    f.add(text(20, 24, "把「调度搬什么」与「怎么搬」分开：vLLM 计划，NIXL / Mooncake 执行", "tb"), step=0)
    f.add(frame(12, 38, 696, 62, "vLLM 连接器（scheduler 侧 + worker 侧）"), step=1)
    f.add(text(24, 72, "side channel（默认端口 5600）：kv_transfer_params 交换 agent 元数据与块号", "ts td"), step=1)
    f.add(text(24, 92, "worker：register_kv_caches → add_remote_agent → prep_xfer_dlist → transfer → check_xfer_state", "ts td"), step=1)
    f.add(frame(12, 110, 342, 148, "NIXL Agent（ai-dynamo/nixl）"), step=2)
    f.add(lines(24, 142, [
        "Memory Section：注册的 DRAM/VRAM 缓冲区（rkey、描述符）",
        "Metadata Handler：本地与远端 agent 元数据",
        "Notification：send_notif / get_new_notifs（完成与心跳）",
        "Telemetry：xfer time / post time / descriptors",
    ], "ts td", "", 22), step=2)
    f.add(frame(366, 110, 342, 148, "传输后端插件（按内存类型与共同能力选）"), step=3)
    f.add(lines(378, 142, [
        "UCX：RDMA / cuda_ipc / TCP（默认后端）",
        "GDS：GPUDirect Storage",
        "LIBFABRIC、Mooncake 等插件",
        "kv_buffer_device=cuda 注册显存；=cpu 先落主机缓冲",
    ], "ts td", "", 22), step=3)
    f.add(arrow(180, 100, 180, 108, name, "i") + arrow(540, 100, 540, 108, name, "i"), step=3)
    f.add(frame(12, 270, 696, 98, "同层对照：Mooncake Transfer Engine"), step=4)
    f.add(lines(24, 302, [
        "Segment（RAM / VRAM / NVMe-oF）+ BatchTransfer（异步读 / 写，Read / Write 双向）",
        "拓扑矩阵选 NIC；>64 KB 切片多网卡并行；元数据走 etcd / redis / http 或 P2PHANDSHAKE",
        "TENT 引擎：批量数组提交（transfer_sync_arrays），超时取消、排空与关闭",
    ], "ts td", "", 22), step=4)
    add_notes(f, 388, [
        "NIXL 是点对点数据面库，与「谁调度」解耦；Mooncake 的 Store 与 Conductor 在其上方再提供共享池与路由。",
        "来源：ai-dynamo/nixl的docs/nixl.md；vLLM的nixl/base_worker.py 与 pull_worker.py；Mooncake的transfer-engine/index.md。",
    ], step=5, maxw=650)
    f.save(OUT, anim=True)


def pd_transport_overlap():
    name = "pd-transport-overlap"
    f = Fig(name, 720, 478, "传输与计算的重叠条件")
    f.add(text(20, 24, "整段传（request 模式）让 D 干等；逐层传（layerwise）把搬运藏进 P 的计算里", "tb"), step=0)
    # Panel A
    f.add(frame(12, 38, 696, 106, "① request 模式：prefill 完 → 整段搬运 → D 才能开工"), step=1)
    f.add(text(20, 78, "P", "ts tb"), step=1)
    f.add(rect(48, 66, 180, 22, "cb", 3) + text(138, 82, "prefill 4096 token", "ts", "m"), step=1)
    f.add(rect(228, 66, 130, 22, "cw", 3) + text(293, 82, "整段 KV 搬运", "ts", "m"), step=1)
    f.add(rect(358, 66, 220, 22, "ca", 3) + text(468, 82, "D 解码（每步读全部 KV）", "ts", "m"), step=1)
    f.add(bracket(48, 358, 104, "TTFT = T_prefill + T_xfer + 排队", "lnd", up=False), step=2)
    f.add(text(590, 104, "搬运完全串行", "ts ta"), step=2)
    # Panel B
    f.add(frame(12, 154, 696, 124, "② layerwise 模式：每层算完就推，D 收到第 i 层即可做第 i 层"), step=3)
    for i in range(8):
        x = 48 + i * 44
        f.add(rect(x, 186, 40, 18, "cb", 2) + text(x + 20, 199, f"L{i}", "ts", "m"), step=3)
        f.add(rect(x + 16, 210, 40, 16, "cw", 2) + text(x + 36, 222, "推", "ts", "m"), step=3)
    f.add(rect(400, 186, 178, 18, "ca", 2) + text(489, 199, "D 解码（从 L0 开始即备好）", "ts", "m"), step=3)
    f.add(text(20, 246, "总时间 ≈ T_prefill + 最后一层的搬运 + 同步开销；前提是单层搬运 < 单层计算（且并发数没把链路占满）。", "ts td"), step=4)
    f.add(text(20, 266, "有前缀缓存时：每步开始就能推已完整的前缀块；未完整的块等层算完（mooncake_connector_usage.md）。", "ts td"), step=4)
    # Panel C
    f.add(frame(12, 288, 696, 118, "③ 藏得住的条件"), step=5)
    f.add(lines(24, 320, [
        "单请求：T_xfer,1 = 每层 KV 字节 / B  <  T_comp,1 = 该层 prefill 运算量 / 有效算力",
        "N 个并发请求共用一条出口：N × T_xfer,1 < T_comp,1 才藏得住；否则 D 仍要等前面的排队。",
        "例：4096 token、32 层、8B 模型，单层 KV = 16 MiB；50 GB/s 下 0.32 ms，而单层 prefill 约 5 ms → 能藏。",
        "但 16 个并发就变成约 5.4 ms/层 > 5.1 ms → 传不动：多网卡聚合或降并发。",
    ], "ts td", "", 22), step=5)
    add_notes(f, 424, [
        "回退情形：host 缓冲（kv_buffer_device=cpu）多一次拷贝；没有逐层钩子的融合注意力路径只能整段传。",
        "来源：vLLM KVConnectorBase_V1 的 save_kv_layer/wait_for_layer_load 契约；MooncakeConnector 的 mode comparison。",
    ], step=6, maxw=650)
    f.save(OUT, anim=True)


# ------------------------------------------------------------ pd-capacity


def pd_capacity_ratio():
    name = "pd-capacity-ratio"
    f = Fig(name, 720, 420, "预填充池与解码池的比例怎么定")
    f.add(text(20, 24, "两条约束同时成立：P 要把每个请求的提示词算完，D 要装得下并吐得动每个输出 token", "tb"), step=0)
    f.add(frame(12, 38, 696, 82, "容量方程"), step=1)
    f.add(text(24, 68, "P 池：λ ≤ R_p / L_eff（L_eff 为未命中前缀的 token 数）", "ts td"), step=1)
    f.add(text(24, 88, "D 池：λ ≤ min( R_d / O , N_max / (O × TPOT) )，N_max = C_d / KV_req，KV_req = (L + O) × k", "ts td"), step=1)
    f.add(text(24, 108, "比例：n_p / n_d ≈ (L / R_p,gpu) / (O / R_d,gpu) = (L / O) × (R_d,gpu / R_p,gpu)", "ts td"), step=2)
    rows = [
        ("4096 / 512", "8", "0.10", "0.80", "约 3.6 : 4.4 → 4P 4D"),
        ("8192 / 256", "32", "0.10", "3.20", "约 6.1 : 1.9 → 6P 2D"),
        ("1024 / 2048", "0.5", "0.10", "0.05", "约 0.4 : 7.6 → 1P 7D（实际只需 0~1 卡）"),
        ("8192 / 8192", "1", "0.10", "0.10", "约 0.7 : 7.3 → 1P 7D"),
    ]
    tb, _ = table(12, 128, [116, 86, 140, 108, 248],
                  ["L / O（输入 / 输出）", "L / O", "R_d / R_p（假设）", "n_p / n_d", "8 张同构卡时"], rows)
    f.add(tb, step=3)
    notes = [
        "R_p,gpu ≈ 10k tok/s 与 R_d,gpu ≈ 1k tok/s 都是量级估计；真实值必须用 vllm bench serve 在自己的卡与模型上量。",
        "上表只平衡「算力时间」，没算 D 的显存与并发上限：O 很大时 N_max 先顶住（576 MiB/请求时，51 GiB 只能放约 90 个）。",
        "L 变长比例向 P 倾，O 变长比例向 D 倾——「固定比例」只在固定长度分布下成立；长度混合时要在线上滑动。",
        "P 与 D 同构卡时比例可在线调整；异构卡型 / 不同 TP 要先确认连接器支持（NIXL 支持异构 TP 但有拓扑限制）。",
    ]
    for i, s in enumerate(notes):
        f.add(text(20, 304 + i * 24, s, "ts td"), step=4)
    f.save(OUT, anim=True)


def pd_capacity_queue():
    name = "pd-capacity-queue"
    f = Fig(name, 720, 410, "排队、路由与负载均衡：请求要过五道门")
    f.add(text(20, 24, "PD 把一条队列拆成两段；每多一段就多一个会堵的地方，也多一个可以背压的阀门", "tb"), step=0)
    boxes = [
        ("Client / Proxy", "选 P（round-robin）", "cb"),
        ("P 池", "队列→prefill→完成", "cb"),
        ("KV 挂起", "lease 30s + 心跳续租", "cw"),
        ("D waiting\nWAITING_FOR_\nREMOTE_KVS", "", "cw"),
        ("D running", "decode → 流式返回", "ca"),
    ]
    details = [
        "不看队列、不看缓存：长提示词容易扎堆；生产要 PD 感知路由",
        "P 排队等待空闲槽位；P 侧 prefill 批太大也会拖慢 TTFT",
        "未读之前块不能复用；D 不心跳就会过期回收（白算一次 P）",
        "parked 请求不参与调度，但已预分配 D 的 KV 块，占着名额等传输",
        "受 max_num_seqs（默认 128）与 KV 容量封顶；TPOT 约束在跑批里兑现",
    ]
    for i, ((lab, sub, cls), det) in enumerate(zip(boxes, details)):
        x = 12 + i * 142
        if "\n" in lab:
            f.add(box(x, 46, 132, 52, lab, cls, size=12, label_cls="ts tb"), step=1)
        else:
            f.add(box(x, 46, 132, 52, lab, cls, sub=sub, size=12), step=1)
        if i:
            f.add(arrow(x - 9, 72, x - 1, 72, name, "i"), step=1)
        f.add(wrapped(x + 2, 120, det, 128, "ts td", "", 15), step=2)
    f.add(frame(12, 208, 696, 150, "两个必须设的上限与反压"), step=3)
    f.add(lines(24, 240, [
        "max_num_inflight_kv_loads（默认 None = 不限）：限制同时在飞的远端加载数，避免 waiting 里堆着一堆已占块的请求。",
        "先选 D、预留槽位，再发 P：否则 P 算完却没人读，只能等 lease 过期，白占 P 的 KV 与算力。",
        "kv_recompute_threshold = 64：远端只剩几十个 token 时，D 本地重算比握手 + 搬运便宜。",
        "监控：vllm:nixl_num_kv_expired_reqs 高 → kv_lease_duration 太短；failed_transfers 高 → 链路或握手问题。",
        "代理示例有 /instances/add 与失败实例摘除；生产路由还需队列深度与 KV 命中状态（Dynamo / Conductor）。",
    ], "ts td", "", 23), step=3)
    f.add(text(20, 388, "读法：红色位置是 KV 已经在飞、但还没法调度或释放的区间——它决定「有效并发」而不是「卡上并发」。", "ts td"), step=4)
    f.save(OUT, anim=True)


def pd_capacity_curve():
    name = "pd-capacity-curve"
    f = Fig(name, 720, 440, "分离部署的容量曲线：瓶颈随配比切换")
    f.add(text(20, 24, "示意模型：8 张同构卡，R_p=10k tok/s、R_d=1k tok/s，L=4096、O=512、TPOT=0.1 s、每卡 51 GiB KV", "tb"), step=0)
    rp, rd, L, O, tpot, kv_gb, kv_per_tok = 10000.0, 1000.0, 4096.0, 512.0, 0.1, 51.0, 128 * 1024
    kv_req_gb = (L + O) * kv_per_tok / 1024 ** 3
    n_max = kv_gb / kv_req_gb
    d_kv_per_gpu = n_max / (O * tpot)
    x0, y0, w, h = 70, 96, 470, 200
    ymax = 12.0
    f.add(axes(x0, y0, w, h, xticks=[(i / 8, str(i)) for i in range(9)],
               yticks=[(v / ymax, str(v)) for v in (0, 4, 8, 12)]), step=1)
    f.add(text(x0 + w / 2, y0 + h + 34, "P 卡数 n_p（总共 8 张，其余给 D）", "ts td", "m"), step=1)
    f.add(text(x0 - 32, y0 - 12, "QPS", "ts td"), step=1)

    def to_pt(n, q):
        return x0 + n / 8 * w, y0 + h - q / ymax * h

    p_line = [to_pt(n, rp * n / L) for n in range(8)]
    d_tok = [to_pt(n, rd * (8 - n) / O) for n in range(8)]
    d_kv = [to_pt(n, d_kv_per_gpu * (8 - n)) for n in range(8)]
    eff = [to_pt(n, min(rp * n / L, rd * (8 - n) / O, d_kv_per_gpu * (8 - n))) for n in range(8)]
    f.add(polyline(p_line, "vb"), step=2)
    f.add(polyline(d_tok, "vp2") if False else polyline(d_tok, "vw"), step=2)
    f.add(polyline(d_kv, "va"), step=3)
    f.add(polyline(eff, "vb2"), step=3)
    opt = None
    best = -1
    for n in [i * 0.1 for i in range(81)]:
        q = min(rp * n / L, rd * (8 - n) / O, d_kv_per_gpu * (8 - n))
        if q > best:
            best, opt = q, n
    ox, oy = to_pt(opt, best)
    f.add(dot(ox, oy, "dotc", 4) + text(ox + 10, oy - 8, f"最优 ≈ {opt:.1f}P : {8 - opt:.1f}D → {best:.1f} QPS", "ts ta"), step=4)
    add_notes(f, 352, [
        f"三条上限：P 侧算力（蓝斜线）、D 侧解码算力（黄斜线）、D 侧 KV/并发（绿，N_max={n_max:.0f} 请求/卡 → {d_kv_per_gpu:.2f} QPS/卡）。",
        "曲线顶部很平：比例略偏没事；但 P 一旦低于约 3 卡，P 上限线陡降，TTFT 队列会急剧恶化。",
        "同样地，D 少于 4 卡时 KV/并发线先顶住——这时加 P 没用，要加 D。",
        "全部数字是示意量级（KV 128 KiB/token、51 GiB/卡），只用于说明曲线形状与瓶颈切换；真实值请实测。",
    ], step=4, maxw=684)
    f.save(OUT, anim=True)


def pd_capacity_failure():
    name = "pd-capacity-failure"
    f = Fig(name, 720, 465, "节点故障时 KV 怎么办")
    f.add(text(20, 24, "所有恢复路径都依赖两件事：谁负责把坏实例摘掉，以及 KV 的副本在哪一层", "tb"), step=0)
    rows = [
        ("P 进程崩溃 / 重启", "KV 只在 P 显存，随进程消失；D 读不到", "fail：请求失败；recompute：D 本地重算整段并重排队"),
        ("D 进程崩溃", "P 侧块等租约到期（最后心跳后约 20 s）自动回收", "新请求重新选 P；P 不会长期被死块占满"),
        ("D 长时间排队", "D 的心跳不断把 P 的租约续期，块一直保留", "排到即读；但 P 的 KV 被长期占住 → 限制在飞请求数"),
        ("网络抖动 / 链路故障", "NIXL 传输失败或通知丢失；租约到期后读会被拒绝", "重试或换路径（Mooncake 端点池 / 备用 NIC）；failed_transfers 上升"),
        ("读时租约已过", "D 拒绝读取，日志报 Potentially invalid KV blocks", "按 kv_load_failure_policy 走 fail / recompute"),
        ("加载了坏数据", "enable_kv_checksum 校验不符（默认关闭）", "同失败策略；同步加载失败还会驱逐所有受影响块"),
    ]
    tb, _ = table(12, 42, [148, 250, 292], ["故障", "KV 的命运", "恢复路径"], rows)
    f.add(tb, step=1)
    notes = [
        "共同前提：路由要把崩溃的 P/D 摘掉（示例代理的 remove_instance_endpoint，或生产路由的健康检查），否则请求继续打到死实例。",
        "重算的代价 = 一次完整预填充；长上下文时是否开 enable_kv_checksum 与 recompute，要按 TTFT 预算与错误率权衡。",
        "有共享 KV 层（Mooncake Store / LMCache）时，KV 不再只靠 P 的租约；缺了它，P 崩溃就等于这次预填充白做。",
        "来源：scheduler.py:4332-4430；docs/design/nixl_kv_cache_lease.md；nixl_connector_usage.md（监控指标）；mooncake_connector_usage.md。",
    ]
    add_notes(f, 308, notes, step=2, maxw=684)
    f.save(OUT, anim=True)


# -------------------------------------------------------- pd-alternatives


def pd_alternatives_spectrum():
    name = "pd-alternatives-spectrum"
    f = Fig(name, 720, 410, "替代方案光谱：从改参数到拆池")
    f.add(text(20, 24, "先问「ITL 尾巴是否真的超 SLO」，再决定走到哪一档；越往右收益越确定、代价越大", "tb"), step=0)
    cols = [
        ("调调度预算", "分块预填充 / token 预算", "cb",
         "改动最小、同池运行；TTFT 与 ITL 直接互换。max_num_batched_tokens 默认 2048，long_prefill_token_threshold 控制单请求 chunk。"),
        ("前缀缓存 + 缓存感知路由", "KV 事件 + 路由索引", "cw",
         "减少重复预填充，不拆池；路由按最长可复用前缀选实例（Mooncake Conductor 订阅 vLLM/SGLang/Store 事件）。"),
        ("条件 P/D + 双向 KV", "按请求分工，多轮复用", "cp",
         "同一批实例按请求分工；多轮时 D 的块可被 P 拉回（NIXL 双向 KV，decoder_kv_blocks_ttl 默认 480 s）。"),
        ("完全 PD 分离", "独立扩缩、SLO 隔离", "ca",
         "代价是搬运、双份 KV、代理与路由；只在 ITL 硬约束 + 长提示词占比高时划算。"),
    ]
    for i, (lab, sub, cls, body) in enumerate(cols):
        x = 12 + i * 174
        f.add(box(x, 46, 162, 54, lab, cls, sub=sub, size=12), step=1)
        if i:
            f.add(arrow(x - 8, 73, x - 1, 73, name, "i"), step=1)
        f.add(wrapped(x + 2, 122, body, 158, "ts td", "", 15), step=2)
    f.add(frame(12, 240, 696, 148, "判断顺序（先便宜后贵）"), step=3)
    f.add(lines(24, 272, [
        "① 量 ITL 尾巴：P95/P99 是否真超 SLO；用分块预填充把 chunk 调到「step 时间 ≤ ITL 预算」。",
        "② 算前缀命中率：命中 50% 的 8K 提示词，聚合实例只需约 0.4 s；跨机搬 512 MiB + 排队往往更贵。",
        "③ 看多轮占比：用双向 KV 或路由回持有块的 D，避免每轮重算整段历史。",
        "④ 最后才拆池：长提示词占比高、QPS 足够高、网络 ≥ 400G，且愿意维护路由与故障恢复。",
    ], "ts td", "", 24), step=3)
    f.add(text(20, 406, "本页只给判据与量级；具体机制分别落在 scheduler、pd-vllm、pd-transport、pd-capacity 四页。", "ts td"), step=4)
    f.save(OUT, anim=True)


def pd_alternatives_chunked():
    name = "pd-alternatives-chunked"
    f = Fig(name, 720, 470, "三条路线的时间线：不分块、分块、PD 分离" )
    f.add(text(20, 24, "同一台卡上的干扰来自「一步里混进了多少预填充 token」；三种办法都在管这件事", "tb"), step=0)
    # panel 1
    f.add(frame(12, 38, 696, 92, "① 不分块：长提示词独占一步，已在解码的请求被拖住"), step=1)
    f.add(text(20, 74, "步", "ts td"), step=1)
    f.add(rect(52, 62, 24, 20, "ca", 2) + text(64, 76, "A", "ts", "m"), step=1)
    f.add(rect(76, 62, 330, 20, "cb", 2) + text(241, 76, "B：4096 token 一次算完（≈0.4 s）", "ts", "m"), step=1)
    f.add(rect(406, 62, 280, 20, "ca", 2) + text(546, 76, "A 的下一步：ITL 被拉长到 0.4 s", "ts", "m"), step=1)
    f.add(bracket(52, 406, 98, "A 等待", "lnd", up=False), step=2)
    # panel 2
    f.add(frame(12, 140, 696, 112, "② 分块预填充：每步只给长提示词一个 chunk，解码请求每步都有份"), step=3)
    for i, x in enumerate((52, 196, 340, 484)):
        f.add(line(x, 170, x, 228, "lnd"), step=3)
        f.add(text(x + 6, 182, f"step {i}", "ts td"), step=3)
    f.add(rect(52, 188, 20, 16, "ca", 2), step=3)
    f.add(rect(72, 188, 124, 16, "cb", 2) + text(134, 200, "B chunk 2048", "ts", "m"), step=3)
    f.add(rect(196, 188, 20, 16, "ca", 2), step=3)
    f.add(rect(216, 188, 124, 16, "cb", 2) + text(278, 200, "B chunk 2048", "ts", "m"), step=3)
    f.add(rect(340, 188, 20, 16, "ca", 2), step=3)
    f.add(rect(360, 188, 124, 16, "ga" if False else "c0", 2) + text(422, 200, "解码步 A 1 token/步", "ts", "m"), step=4)
    f.add(rect(484, 188, 20, 16, "ca", 2), step=4)
    f.add(rect(504, 188, 160, 16, "c0", 2) + text(584, 200, "继续解码", "ts", "m"), step=4)
    f.add(text(24, 230, "ITL ≈ 每 step 时间 ≈ 0.2 s；B 的 TTFT 从 1 步变 2 步。chunk 越小 ITL 越稳，但前向次数越多、算术强度越低。", "ts td"), step=4)
    # panel 3
    f.add(frame(12, 264, 696, 108, "③ PD 分离：P 池只吃预填充，D 池只吃解码，各自调并行度"), step=5)
    f.add(rect(52, 300, 180, 20, "cb", 2) + text(142, 314, "P：prefill 4096（步骤同 ①）", "ts", "m"), step=5)
    f.add(rect(232, 300, 110, 20, "cw", 2) + text(287, 314, "搬运 KV", "ts", "m"), step=5)
    f.add(rect(342, 300, 340, 20, "ca", 2) + text(512, 314, "D：每步只有解码 token，ITL 稳定", "ts", "m"), step=5)
    f.add(text(24, 352, "代价：TTFT 多出 T_xfer；多一个资源池与代理；KV 在 P、D 两份。", "ts td"), step=5)
    add_notes(f, 384, [
        "官方口径：分块预填充也能控制 tail ITL，只是 chunk size 难调；PD 分离是更可靠的控制方式，但本身不提升吞吐（disagg_prefill.md）。",
        "来源：vllm/config/scheduler.py（enable_chunked_prefill 默认 True、budget 默认 2048）；scheduler.md 页。",
    ], step=6, maxw=684)
    f.save(OUT, anim=True)


def pd_alternatives_routing():
    name = "pd-alternatives-routing"
    f = Fig(name, 720, 420, "缓存感知路由：把前缀命中率变成 TTFT")
    f.add(text(20, 24, "同样的卡数，请求落到「有这块前缀」的实例上，预填充时间可以少掉一大半", "tb"), step=0)
    f.add(box(16, 64, 116, 40, "实例 D1", "cb", sub="KV 缓存事件"), step=1)
    f.add(box(16, 120, 116, 40, "实例 D2", "cb", sub="或预填充实例"), step=1)
    f.add(box(16, 176, 116, 40, "实例 D3", "cb", sub="或 Store master"), step=1)
    f.add(frame(176, 82, 152, 112, "Conductor / 前缀索引"), step=2)
    f.add(lines(188, 116, ["归一化各种哈希", "记录块在设备/主机/盘", "回答最长可复用前缀"], "ts td", "", 18), step=2)
    for y in (84, 140, 196):
        f.add(arrow(136, y, 172, 140 if y != 140 else 140, name, "i"), step=1)
    f.add(box(376, 104, 146, 66, "Router / 代理", "ca", sub="按前缀选实例"), step=3)
    f.add(arrow(332, 140, 372, 140, name, "b"), step=3)
    f.add(text(352, 132, "查询", "ts td", "m"), step=3)
    f.add(box(574, 104, 118, 66, "Client", "cw", sub="请求"), step=3)
    f.add(arrow(570, 140, 526, 140, name, "i"), step=3)
    f.add(text(548, 132, "请求", "ts td", "m"), step=3)
    f.add(arrow(404, 170, 300, 240, name, "a"), step=4)
    f.add(text(250, 214, "命中则跳过重复预填充", "ts td"), step=4)
    f.add(frame(12, 244, 696, 100, "命中率 h 的账（p_tok = 10000 tok/s，L = 8192）"), step=5)
    f.add(lines(24, 276, [
        "T_prefill = (1 − h) × L / p_tok：h=0 → 0.82 s；h=0.5 → 0.41 s；h=0.8 → 0.16 s。",
        "在 PD 里命中率还决定「搬多少」：P 只算并搬未命中的后缀；若 D 持有前缀块，P 可先从 D 拉回（双向 KV）。",
        "轮询到没有该前缀的实例，等于把命中率打回 0——路由必须感知缓存（cache-aware），且索引要吸收淘汰事件。",
    ], "ts td", "", 22), step=5)
    add_notes(f, 366, ["源码线索：vLLM 连接器通过 take_events / get_kv_connector_kv_cache_events 暴露 KV 事件（BlockStored / BlockRemoved，kv_events.py）。"], step=6, maxw=684)
    f.save(OUT, anim=True)


def pd_alternatives_slower():
    name = "pd-alternatives-slower"
    f = Fig(name, 720, 460, "什么时候分离反而更慢")
    f.add(text(20, 24, "六种常见情形：收益还没兑现，代价先发生", "tb"), step=0)
    cards = [
        ("小提示词 + 短输出", "cb",
         "代理两跳、侧信道握手、描述符提交（示例 0.67 ms）、D 侧再分词——固定开销摊不平；几百 token 的 prefill 本身不到 1 ms。"),
        ("低 QPS / 请求稀疏", "cb",
         "聚合实例本来就没有干扰；分离只多出搬运和排队。官方文档：分离本身不提升吞吐。"),
        ("高前缀命中 / 固定系统提示", "cw",
         "聚合实例本机命中、一步出首 token；分离后仍要跨机搬一次，或让 P 重算命中部分。"),
        ("多轮对话", "cw",
         "每轮长度增加 → P 重算整段历史，除非开双向 KV 或把后续轮路由回持有块的 D（TTL 480 s）。"),
        ("网络慢或并发高", "cp",
         "T_xfer 随并发线性上升并抢占 NIC；与 EP/TP 流量共用网卡时更明显。"),
        ("双份 KV 的容量税", "cp",
         "搬运窗口内 P 的块（租约）与 D 的块同时存在：同等显存能容纳的并发大约减半。"),
    ]
    for i, (title, cls, body) in enumerate(cards):
        col, row = i % 2, i // 2
        x = 12 + col * 352
        y = 44 + row * 88
        f.add(frame(x, y, 342, 80, title, cls), step=1 + i)
        f.add(wrapped(x + 12, y + 38, body, 318, "ts td", "", 16), step=1 + i)
    add_notes(f, 334, [
        "判断式：净收益 = 减少的 ITL 违例损失 − (T_xfer + 固定开销 + 双份 KV 的机会成本 + 路由与运维复杂度)。",
        "先用分块预填充与前缀缓存把尾巴压下去；只有尾巴仍压不住、长提示词多、QPS 高、网络够快时才拆池。",
        "对照：Splitwise / DistServe / Mooncake 论文报告的收益都有各自的工作负载前提，条件不满足时结论会反转（见 pd-why 页）。",
    ], step=7, maxw=684)
    f.save(OUT, anim=True)


def pd_alternatives_hybrid():
    name = "pd-alternatives-hybrid"
    f = Fig(name, 720, 420, "条件路由与双向 KV：不拆池也能分工")
    f.add(text(20, 24, "同一批实例按请求类型分工；多轮对话让块留在 D，下一轮由 P 拉回", "tb"), step=0)
    f.add(frame(12, 38, 696, 138, "① 条件路由：冷/长提示词走 P，续写与短请求直接到 D"), step=1)
    f.add(box(24, 72, 150, 42, "新长提示词", "cb", sub="P 预填充 1 token"), step=1)
    f.add(arrow(174, 93, 214, 93, name, "i"), step=1)
    f.add(box(218, 72, 130, 42, "KV 搬运", "cw", sub="D 读或 P 写"), step=1)
    f.add(arrow(348, 93, 388, 93, name, "i"), step=1)
    f.add(box(392, 72, 136, 42, "D 解码", "ca", sub="完整输出"), step=1)
    f.add(box(24, 122, 150, 42, "续写 / 短请求", "cb", sub="已有上下文"), step=2)
    f.add(arrow(174, 143, 388, 143, name, "a"), step=2)
    f.add(box(392, 122, 136, 42, "D 直接处理", "ca", sub="少一次预填充"), step=2)
    f.add(text(548, 96, "短请求不过 P，", "ts td"), step=2)
    f.add(text(548, 118, "省掉搬运；P 只接", "ts td"), step=2)
    f.add(text(548, 140, "长/冷提示词。", "ts td"), step=2)
    f.add(frame(12, 190, 696, 142, "② 双向 KV（多轮）：Turn 1 P→D；Turn 2 P 从 D 拉回已有块"), step=3)
    f.add(box(24, 224, 122, 42, "Turn 1", "cb", sub="P prefill → D"), step=3)
    f.add(arrow(146, 245, 186, 245, name, "i"), step=3)
    f.add(box(190, 224, 176, 42, "D 生成并持有 KV", "ca", sub="块受 decoder TTL 保护"), step=3)
    f.add(arrow(366, 245, 406, 245, name, "i"), step=3)
    f.add(box(410, 224, 150, 42, "Turn 2 请求", "cw", sub="proxy 记着上轮参数"), step=3)
    f.add(arrow(485, 266, 485, 290, name, "i"), step=4)
    f.add(box(410, 290, 282, 46, "P 用 NIXL READ 拉回前缀\n只算新增 token → D 读新块", "c0", size=11.5), step=4)
    f.add(text(24, 294, "NIXL 双向开关：", "ts td"), step=4)
    f.add(text(24, 312, "bidirectional_kv_xfer", "ts td"), step=4)
    f.add(text(24, 330, "（默认 False）", "ts td"), step=4)
    add_notes(f, 350, [
        "代价：状态化代理（按 conversation_id 缓存 kv_transfer_params）；P 与 D 必须约定 TTL 与 KV 布局（docs/features/nixl_connector_usage.md）。",
        "源码：nixl/base_scheduler.py:184-215；decoder_kv_blocks_ttl 默认 480s；mooncake_connector_usage.md 的 Mamba checkpoint backoff 是同类思路。",
    ], step=5, maxw=650)
    f.save(OUT, anim=True)


def main():
    fns = [
        pd_vllm_lifecycle, pd_vllm_handoff, pd_vllm_connectors, pd_vllm_config, pd_vllm_failure,
        pd_transport_bytes, pd_transport_time, pd_transport_links, pd_transport_nixl, pd_transport_overlap,
        pd_capacity_ratio, pd_capacity_queue, pd_capacity_curve, pd_capacity_failure,
        pd_alternatives_spectrum, pd_alternatives_chunked, pd_alternatives_routing,
        pd_alternatives_slower, pd_alternatives_hybrid,
    ]
    for fn in fns:
        fn()
    print(f"wrote {len(fns)} figures to {OUT}")


if __name__ == "__main__":
    main()
