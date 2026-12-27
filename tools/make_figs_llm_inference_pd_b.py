#!/usr/bin/env python3
"""「PD 分离（下）」四页插图：pd-vllm / pd-transport / pd-capacity / pd-alternatives。

用法：python tools/make_figs_llm_inference_pd_b.py
输出：content/projects/topics/llm-inference/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (Fig, arrow, axes, box, bracket, dot, frame,  # noqa: E402
                           line, lines, polyline, rect, text, wrap, wrapped)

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
        "D 异步加载请求进入 WAITING_FOR_REMOTE_KVS。它先占用 KV 块，等待远端传输结束后才可进入运行批次。",
        "两侧通过 ConnectorMetadata 通信而不是共享内存：调度器决定「搬什么」，worker 决定「怎么搬」。",
    ], step=8)
    f.save(OUT, anim=True)


def pd_vllm_handoff():
    name = "pd-vllm-handoff"
    f = Fig(name, 720, 410, "端到端一次请求：Proxy 串起 P 与 D")
    f.add(text(20, 24, "NIXL 拉取示例：P 处理提示词并生成 1 个词元。代理取回块信息，再向 D 提交。", "tb"), step=0)
    xs = {"Client": 50, "Proxy": 200, "P": 410, "D": 600}
    for k, x in xs.items():
        f.add(box(x - 48, 36, 96, 28, k, "ca" if k in ("P", "D") else "cb"), step=0)
        f.add(line(x, 64, x, 352, "lnd"), step=0)
    msgs = [
        (96, 50, 200, "POST /v1/completions", "i"),
        (124, 200, 410, "do_remote_decode=True，max_tokens=1", "i"),
        (152, 410, 200, "响应 + kv_transfer_params（块号 / engine / host / port）", "b"),
        (180, 200, 600, "do_remote_prefill=True，带远端块信息", "i"),
        (208, 600, 410, "NIXL READ（D 向 P 发起读取）", "b"),
        (236, 600, 410, "排队或传输时续租，读完通知 P", "i"),
        (264, 600, 200, "流式 token", "a"),
        (292, 200, 50, "流式返回", "a"),
    ]
    for y, x1, x2, lab, kind in msgs:
        f.add(arrow(x1, y, x2, y, name, kind), step=1)
        f.add(text((x1 + x2) / 2, y - 5, lab, "ts td", "m"), step=1)
    f.add(text(20, 332, "P 侧：prefill 结束 → request_finished 返回 delay_free_blocks=True；块保留在 P 显存（默认租约 30 s）。", "ts td"), step=2)
    f.add(text(20, 356, "D 侧：仅在需要加载远端词元时分配接收块并等待。本地全部命中也要通知 P。", "ts td"), step=3)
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
        ("MooncakeConnector", "P 写 D（push）", "Transfer Engine（te / tent）", "transfer_mode 默认 request，可 layerwise"),
        ("MooncakePullConnector", "D 读 P（pull）", "同上", "与 push 协议不通用，两侧必须同名"),
        ("LMCacheConnectorV1", "缓存层与引擎之间搬运", "LMCache（PD 分离时底层常用 NIXL）", "use_native / use_layerwise；多进程另有 LMCacheMPConnector"),
        ("MultiConnector", "按子连接器顺序查 / 存", "各子连接器自己", "range_aware 分段加载；子连接器继承 engine_id"),
        ("OffloadingConnector", "本机显存 ↔ CPU 内存", "进程内拷贝，不走网络", "cpu_bytes_to_use；不是跨机 PD"),
    ]
    tb, _ = table(12, 44, [196, 148, 178, 164], ["连接器", "谁发起搬运", "底层库 / 通道", "关键开关"], rows)
    f.add(tb, step=1)
    add_notes(f, 366, [
        "NIXL 的 kv_role=kv_both 已被弃用：日志警告建议 P 用 kv_producer、D 用 kv_consumer（nixl/connector.py:112-118）。",
        "开发快照 15ed2a49：Mooncake 逐层推送要求代理并发提交 P、D，v0.35.0 不支持此逐层路径。",
        "LMCache 是缓存层：既做本机/远端 KV 缓存，也能在 PD 中充当传输入口；LMCacheMPConnector 由独立 lmcache server 共享 KV。",
    ], step=2)
    f.save(OUT, anim=True)


def pd_vllm_config():
    name = "pd-vllm-config"
    f = Fig(name, 720, 430, "预填充侧与解码侧的配置项与默认值")
    f.add(text(20, 24, "KVTransferConfig 的字段与 extra_config 常用键（开发快照 15ed2a49）", "tb"), step=0)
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
        "kv_recompute_threshold：64（P 拉回 D 的块时）",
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
    f.add(text(20, 416, "解析规则：启用 kv_connector 时要提供 kv_role；extra_config 是任意字典，由各连接器自己解释。", "ts td"), step=4)
    f.save(OUT, anim=True)


def pd_vllm_failure():
    name = "pd-vllm-failure"
    f = Fig(name, 720, 460, "失败与回退：租约、拒绝读取与重算")
    f.add(text(20, 24, "P 的块不是「算完就释放」：先靠租约保住，再按四类情形决定谁回收、怎么救", "tb"), step=0)
    f.add(box(20, 40, 680, 52, "P 完成预填充 → request_finished 返回 delay_free_blocks=True\n块进入初始租约 30 s（kv_lease_duration）", "cb", size=12), step=1)
    cards = [
        (20, 100, 330, 108, "D 正常读完", "ca",
         "D 从入队开始跟踪续租，默认间隔约 5 秒。P 按新旧截止的较大值更新。读完后通知 P 回收。"),
        (370, 100, 330, 108, "D 崩溃 / 失联", "cw",
         "P 在第 5 秒收到最后心跳。第 30 秒的初始截止晚于第 5 加 20 秒，故第 30 秒才到期。"),
        (20, 220, 330, 108, "D 读时租约已过", "cw",
         "D 在读取前与完成时都检查本地期限。时钟偏移和安全余量会影响判断。"),
        (370, 220, 330, 108, "加载失败 / 校验不符", "cp",
         "kv_load_failure_policy=\"fail\"（默认）→ 请求失败；\"recompute\" → 根据上报的失败范围重算。"),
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
    f.add(text(20, 24, "每层、每块与每个请求分别计量，传输操作数还要查实际分片", "tb"), step=0)
    f.add(frame(12, 38, 696, 64, "账本公式（与 memory-ledger 页一致）"), step=1)
    f.add(text(24, 74, "KV/token = 2 × L × H_kv × d × b；块字节 = KV/token × block_size（这里取 64）", "ts td"), step=1)
    f.add(text(24, 94, "例：32 层、8 KV 头、d=128、fp16 → 2×32×8×128×2 = 131072 B = 128 KiB/token → 64 token 一块 = 8 MiB", "ts td"), step=2)
    rows = [
        ("GQA 32 层 / 8 头 / d=128 / fp16", "128 KiB", "8 MiB", "512 MiB", "32,768"),
        ("GQA 64 层 / 8 头 / d=128 / fp16", "256 KiB", "16 MiB", "1 GiB", "16,384"),
        ("MHA 32 层 / 32 头 / d=128 / fp16", "512 KiB", "32 MiB", "2 GiB", "8,192"),
        ("MLA 61 层 / 576 维 / bf16", "68.6 KiB", "4.3 MiB", "274.5 MiB", "61,119"),
    ]
    tb, _ = table(12, 112, [206, 96, 124, 112, 148],
                  ["KV 形状", "每 token", "每块（64 token）", "4096 token", "4 GiB 能装 token 数"], rows)
    f.add(tb, step=3)
    notes = [
        "4 GiB = 2^32 B ÷ 每 token 字节数：GQA 128 KiB → 32768 token；MHA 512 KiB → 8192 token。",
        "MLA 示例为 70272 B/词元。按 64 词元整块分配，4 GiB 可放 954 块，共 61056 个词元。",
        "NixlConnector 在模型已知且非 MLA 时返回 LBHNC 布局，MLA 返回 None。",
        "32 层与 4096 个词元给出 2048 份逻辑切片。描述符数量还受连续块合并和 K、V 组织方式影响。",
        "最后一行假设每层每词元保存 512 维压缩表征和 64 维位置分量，不重复存储 K、V。",
    ]
    for i, s in enumerate(notes):
        f.add(text(20, 292 + i * 24, s, "ts td"), step=4)
    f.save(OUT, anim=True)


def pd_transport_time():
    name = "pd-transport-time"
    f = Fig(name, 720, 388, "传输要多久：字节除以带宽")
    f.add(text(20, 24, "同样的 KV 体量，换一条链路就换一个量级；这是算术下界，不含协议与握手", "tb"), step=0)
    links = [("8 卡 HGX H100 的 NVLink 4", 450.0), ("8 × 400G 并行", 400.0),
             ("4 × 400G 并行", 200.0), ("IB 800G（XDR 单口）", 100.0),
             ("PCIe 5.0 x16", 63.0), ("IB 400G（NDR 单口）", 50.0), ("RoCE 200GbE（单口）", 25.0)]
    sizes = [("8 MiB 一块", 8 * 1024 ** 2), ("512 MiB（4096 token）", 512 * 1024 ** 2), ("4 GiB（32768 token）", 4 * 1024 ** 3)]
    rows = []
    for name, gbs in links:
        vals = []
        for _, nb in sizes:
            t = nb / (gbs * 1e9) * 1e3
            vals.append(f"{t:.2f} ms" if t < 1 else f"{t:.1f} ms")
        rows.append((name, f"{gbs:.0f} GB/s", *vals))
    tb, _ = table(12, 40, [220, 132, 112, 112, 110],
                  ["路径", "单向速率假设", "8 MiB", "512 MiB", "4 GiB"], rows)
    f.add(tb, step=1)
    notes = [
        "4K 与 32K 两列按 128 KiB/token 的 GQA 形状计算：512 MiB 与 4 GiB。",
        "时间等于净载荷字节数除以字节速率。首行取单个 GPU 的单向总量，不代表每条链路的速率。",
        "多口聚合要求两端都能并行传输。如果所有数据共用 63 GB/s 通道，搬运 4 GiB 仍要约 68.2 ms。",
        "实际还要检查协议开销、握手、描述符提交和多流竞争。单口 400G 若按八成效率估算，4 GiB 需要 107.4 ms。",
    ]
    for i, s in enumerate(notes):
        f.add(text(20, 278 + i * 26, s, "ts td"), step=2)
    f.save(OUT, anim=True)


def pd_transport_links():
    name = "pd-transport-links"
    f = Fig(name, 720, 360, "RDMA、RoCE、NVLink、HCCL 在哪里起作用")
    f.add(text(20, 24, "沿一次跨实例的块传输，区分硬件路径、传输语义、通信库与缓存系统", "tb"), step=0)
    rows = [
        ("NVLink、PCIe", "设备互联", "GPU 对实际走哪条路径？网卡与设备会不会共用根端口？"),
        ("IB、以太网", "主机间网络", "单向有几条可独立使用的链路？两端是否都有对应能力？"),
        ("RDMA、RoCEv2", "内存访问与协议", "远端能否读取已注册区域？以太网上的拥塞策略是什么？"),
        ("NCCL、HCCL", "通信库", "集合通信或点对点操作是否与本次搬运争用带宽？"),
        ("NIXL、Mooncake TE", "传输引擎", "提交了多少描述符？后端选了哪些设备？如何获得完成通知？"),
        ("LMCache、Mooncake Store", "缓存系统", "数据已经存在哪里？还能否复用？何时回收？"),
    ]
    tb, end = table(12, 46, [164, 132, 394], ["对象", "层次", "要核对的问题"], rows)
    f.add(tb, step=1)
    add_notes(f, end + 28, [
        "例：50 请求/秒 × 8192 词元 × 128 KiB/词元 = 53.69 GB/s。若全部传出，单口 400 Gb/s 的 50 GB/s 不够。",
        "先算数据需要经过的实际路径。控制面可达、成功握手或集合通信测得高吞吐，都不能替代缓存载荷测量。",
        "对齐同一时间窗的成功字节、失败、重试与端口计数，按传输方向分别核算。",
    ], step=2)
    f.save(OUT, anim=True)


def pd_transport_nixl():
    name = "pd-transport-nixl"
    f = Fig(name, 720, 430, "NIXL 的抽象与 vLLM、Mooncake 的对应关系")
    f.add(text(20, 24, "把「调度搬什么」与「怎么搬」分开：vLLM 计划，NIXL / Mooncake 执行", "tb"), step=0)
    f.add(frame(12, 38, 696, 62, "vLLM 连接器（scheduler 侧 + worker 侧）"), step=1)
    f.add(text(24, 72, "请求携带地址与块号；NIXL 侧信道（默认端口 5600）另行交换 agent 元数据。", "ts td"), step=1)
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
        "按拓扑选择 NIC，可并行传输切片；元数据走集中服务或点对点握手。",
        "TENT 引擎：批量数组提交（transfer_sync_arrays），超时取消、排空与关闭",
    ], "ts td", "", 22), step=4)
    add_notes(f, 388, [
        "NIXL 与 Mooncake Transfer Engine 都处理数据搬运。Mooncake Store 和 Conductor 另管共享池与路由。",
        "源码线索：ai-dynamo/nixl 的 docs/nixl.md、vLLM 的 nixl/base_worker.py 与 pull_worker.py。",
    ], step=5, maxw=650)
    f.save(OUT, anim=True)


def pd_transport_overlap():
    name = "pd-transport-overlap"
    f = Fig(name, 720, 400, "何时能将搬运隐藏在预填充中")
    f.add(text(20, 24, "Mooncake 开发快照示意：D 等所需 KV 全部到齐才能解码", "tb"), step=0)
    f.add(frame(12, 38, 696, 86, "① 整段传输。预填充完成后再发送全部 KV。"), step=1)
    f.add(rect(48, 74, 352, 24, "cb", 2) + text(224, 90, "P 预填充", "ts", "m"), step=1)
    f.add(rect(400, 74, 144, 24, "cw", 2) + text(472, 90, "整段传输", "ts", "m"), step=1)
    f.add(rect(544, 74, 130, 24, "ca", 2) + text(609, 90, "D 可解码", "ts", "m"), step=1)
    f.add(frame(12, 134, 696, 112, "② 逐层传输。源端每完成一层，若目标缓冲已就绪，则立即发送。"), step=2)
    for i in range(8):
        x = 48 + i * 44
        f.add(rect(x, 166, 44, 20, "cb", 2) + text(x + 22, 180, f"L{i}", "ts", "m"), step=2)
        f.add(rect(x + 44, 190, 18, 18, "cw", 2) + text(x + 53, 203, str(i), "ts", "m"), step=2)
    f.add(rect(418, 166, 130, 20, "ca", 2) + text(483, 180, "D 可解码", "ts", "m"), step=3)
    f.add(line(418, 186, 418, 214, "lnd"), step=3)
    f.add(text(28, 232, "示意图仅展示 8 层的先后关系。末层传输之后才开始解码，时间比例见下表。", "ts td"), step=3)
    rows = [
        ("1 路，立即就绪", "174.58 ms", "164.18 ms", "0.34 ms"),
        ("16 路，立即就绪", "335.64 ms", "176.92 ms", "13.08 ms"),
        ("1 路，180 ms 就绪", "190.74 ms", "190.74 ms", "26.90 ms"),
    ]
    tb, end = table(12, 254, [194, 124, 132, 238],
                    ["32 层算例", "整段完成", "逐层完成", "逐层模式预填充后仍需等待"], rows)
    f.add(tb, step=4)
    f.add(text(20, end + 24, "每层间隔 5.12 ms，每路每层 16 MiB。各路共享 50 GB/s 出口，未计通知与提交开销。", "ts td"), step=4)
    f.save(OUT, anim=True)


# ------------------------------------------------------------ pd-capacity


def pd_capacity_ratio():
    name = "pd-capacity-ratio"
    f = Fig(name, 720, 420, "预填充池与解码池的比例怎么定")
    f.add(text(20, 24, "两条约束同时成立：P 要把每个请求的提示词算完，D 要装得下并吐得动每个输出 token", "tb"), step=0)
    f.add(frame(12, 38, 696, 82, "容量方程"), step=1)
    f.add(text(24, 68, "P 池：λ ≤ n_p × r_p / L。每卡 r_p 个输入词元/秒，每请求 L 个词元。", "ts td"), step=1)
    f.add(text(24, 88, "D 池：λ ≤ n_d × min(r_d / O, 槽位 / W)。每卡槽位向下取整，W 为平均持有秒数。", "ts td"), step=1)
    f.add(text(24, 108, "仅平衡计算时，n_p / n_d ≈ (L / O) × (r_d / r_p)。网络另计。", "ts td"), step=2)
    rows = [
        ("4096 / 512", "8", "0.10", "0.80", "约 3.6 : 4.4 → 4P 4D"),
        ("8192 / 256", "32", "0.10", "3.20", "约 6.1 : 1.9 → 6P 2D"),
        ("1024 / 2048", "0.5", "0.10", "0.05", "约 0.4 : 7.6 → 1P 7D"),
        ("8192 / 8192", "1", "0.10", "0.10", "约 0.7 : 7.3 → 1P 7D"),
    ]
    tb, _ = table(12, 128, [116, 86, 140, 108, 248],
                  ["L / O（输入 / 输出）", "L / O", "R_d / R_p（假设）", "n_p / n_d", "8 张同构卡时"], rows)
    f.add(tb, step=3)
    notes = [
        "教学假设 r_p = 10000 词元/秒，r_d = 1000 词元/秒。上表只比较两个阶段的计算量。",
        "第一行按每请求预留 576 MiB、每卡 51 GiB 计，可放 90 个请求。第 91 个还差 192 MiB。",
        "若 8 卡各自运行一个完整副本，至少各留 1 张给 P 和 D。选择时要枚举整数配比。",
        "若改成 TP 或 PP 组服务，按整组的吞吐和可用槽位重算。单卡的零头不能直接跨副本拼接。",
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
        "D 续租，P 处理并保留源块",
        "已预分配接收块，等待可调度",
        "解码槽位还受显存和每步预算限制",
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
        "max_num_inflight_kv_loads：统计正在加载、已完成等槽位、已取消尚未清理的请求。",
        "max_async_kv_loads_per_step：限制单步新发起的异步加载数。",
        "kv_recompute_threshold = 64：指双向模式中 P 从 D 拉回已有的块，少于阈值则跳过此次拉取。",
        "租约过期先查代理排队、D 发心跳和 P 处理心跳的时刻。",
        "代理要控制已交给 P 但还没有到 D 调度器的请求数量与等待时间。",
    ], "ts td", "", 23), step=3)
    f.add(text(20, 388, "关键区别：P 的挂起请求和 D 的待加载请求可能都在占用 KV，即使运行批次还没满。", "ts td"), step=4)
    f.save(OUT, anim=True)


def pd_capacity_curve():
    name = "pd-capacity-curve"
    f = Fig(name, 720, 444, "8 张卡的整数配比与容量上限")
    f.add(text(20, 24, "8 张卡，4096 输入、512 次解码，50 ms 一步，单副本按整段预留 90 份", "tb"), step=0)
    x0, y0, w, h = 64, 68, 424, 238
    ymax = 30
    f.add(axes(x0, y0, w, h, xticks=[(i / 8, str(i)) for i in range(9)],
               yticks=[(v / ymax, str(v)) for v in range(0, 31, 5)]), step=1)
    f.add(text(x0 + w / 2, y0 + h + 40, "P 卡数（其余给 D）", "ts td", "m"), step=1)
    f.add(text(x0 - 36, y0 - 14, "请求 / 秒", "ts td"), step=1)

    def pt(n, q):
        return x0 + n / 8 * w, y0 + h - q / ymax * h

    per_d = (51 * 1024 // 576) / (512 * 0.05)
    limits = [(n * 10000 / 4096, (8 - n) * 1000 / 512, (8 - n) * per_d)
              for n in range(9)]
    legend_rows = [("vb", "P 计算"), ("vb2", "D 解码"), ("va", "D 驻留")]
    for j, (cls, title) in enumerate(legend_rows):
        y = 88 + j * 28
        f.add(polyline([pt(n, a[j]) for n, a in enumerate(limits)], cls), step=2)
        f.add(line(516, y, 546, y, cls) + text(556, y + 4, title, "ts td"), step=2)
    for n, a in enumerate(limits):
        f.add(dot(*pt(n, min(a)), "dotc", 5), step=3)
    f.add(dot(530, 172, "dotc", 5) + text(556, 176, "三项取小", "ts td"), step=3)
    network = 3e9 / (512 * 2**20)
    f.add(line(*pt(0, network), *pt(8, network), "lnd"), step=4)
    f.add(line(516, 200, 546, 200, "lnd") + text(556, 204, "3 GB/s 出口", "ts td"), step=4)
    f.add(lines(518, 244, ["未限网  4P4D", "7.81 请求 / 秒", "限网  3P 至 5P", "5.59 请求 / 秒"], "ts tb", "", 20), step=4)
    add_notes(f, 378, [
        "每张 D 的驻留上限为 90 / 25.6 ≈ 3.52 请求/秒，高于解码的 1000 / 512 ≈ 1.95 请求/秒。",
        "圆点高于虚线时，额外的网络约束先触顶。表中三个配比打平，需要再比较排队和容错。",
        "假设卡独立、负载均衡。实测时按同一服务目标比较达标吞吐。"
    ], step=4)
    f.save(OUT, anim=True)


def pd_capacity_failure():
    name = "pd-capacity-failure"
    f = Fig(name, 720, 465, "节点故障时 KV 怎么办")
    f.add(text(20, 24, "所有恢复路径都依赖两件事：谁负责把坏实例摘掉，以及 KV 的副本在哪一层", "tb"), step=0)
    rows = [
        ("P 进程崩溃 / 重启", "KV 只在 P 显存，随进程消失；D 读不到", "若已进入 D 加载失败路径，按配置重算或失败"),
        ("D 进程崩溃", "P 按最后有效截止时间处理未读块", "新请求重新选 P；P 不会长期被死块占满"),
        ("D 长时间排队", "持续续租可能长期占住 P 的显存", "排到即读；但 P 的 KV 被长期占住 → 限制在飞请求数"),
        ("网络抖动 / 链路故障", "NIXL 传输失败或通知丢失；租约到期后读会被拒绝", "重试或换路径（Mooncake 端点池 / 备用 NIC）；failed_transfers 上升"),
        ("读时租约已过", "D 拒绝读取，日志报 Potentially invalid KV blocks", "按 kv_load_failure_policy 走 fail / recompute"),
        ("加载了坏数据", "enable_kv_checksum 校验不符（默认关闭）", "同失败策略；同步加载失败还会驱逐所有受影响块"),
    ]
    tb, _ = table(12, 42, [148, 250, 292], ["故障", "KV 的命运", "恢复路径"], rows)
    f.add(tb, step=1)
    notes = [
        "共同前提：路由要把崩溃的 P/D 摘掉（示例代理的 remove_instance_endpoint，或生产路由的健康检查），否则请求继续打到死实例。",
        "先确定失败发生在代理、P 还是 D。若尚未转交 D，D 侧的重算配置无法替代代理的容错。",
        "通知失败也计入 v0.35.0 的传输失败。直接把两个计数相加会重复。",
        "核对 scheduler.py 的 _handle_failed_recving 与 _handle_failed_sync_recving，以及 NIXL 租约设计。",
    ]
    add_notes(f, 308, notes, step=2, maxw=684)
    f.save(OUT, anim=True)


# -------------------------------------------------------- pd-alternatives


def pd_alternatives_spectrum():
    name = "pd-alternatives-spectrum"
    f = Fig(name, 720, 410, "替代方案光谱：从改参数到拆池")
    f.add(text(20, 24, "先查词元间隔是否真的超标，再比较调度、前缀复用和隔离的代价", "tb"), step=0)
    cols = [
        ("调调度预算", "分块预填充 / token 预算", "cb",
         "整步预算包含解码位置。先扣去当步解码用量，再给预填充分块。"),
        ("前缀缓存 + 缓存感知路由", "KV 事件 + 路由索引", "cw",
         "减少重复预填充，不拆池；路由按最长可复用前缀选实例（Mooncake Conductor 订阅 vLLM/SGLang/Store 事件）。"),
        ("条件 P/D + 双向 KV", "按请求分工，多轮复用", "cp",
         "同一批实例按请求分工；多轮时 D 的块可被 P 拉回（NIXL 双向 KV，decoder_kv_blocks_ttl 默认 480 s）。"),
        ("完全 PD 分离", "独立扩缩、SLO 隔离", "ca",
         "比较同成本下的达标请求数，计入交接中的双份 KV、排队与故障恢复。"),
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
        "② 区分两端命中。P 命中一半、D 全冷时，计算减少，整段 KV 仍然要搬。",
        "③ 看多轮占比：用双向 KV 或路由回持有块的 D，避免每轮重算整段历史。",
        "④ 回放相同请求，比较设备秒、达标请求数、失败与排队。没有统一的最低端口速率。",
    ], "ts td", "", 24), step=3)
    f.add(text(20, 406, "本页只给判据与量级；具体机制分别落在 scheduler、pd-vllm、pd-transport、pd-capacity 四页。", "ts td"), step=4)
    f.save(OUT, anim=True)


def pd_alternatives_chunked():
    name = "pd-alternatives-chunked"
    f = Fig(name, 720, 470, "三条路线的时间线：不分块、分块、PD 分离" )
    f.add(text(20, 24, "同一台卡上的干扰来自「一步里混进了多少预填充 token」；三种办法都在管这件事", "tb"), step=0)
    # panel 1
    f.add(frame(12, 38, 696, 92, "① 整段处理：本步容纳 4096 个新的输入词元，解码请求也要等这一步结束"), step=1)
    f.add(text(20, 74, "步", "ts td"), step=1)
    f.add(rect(52, 62, 24, 20, "ca", 2) + text(64, 76, "A", "ts", "m"), step=1)
    f.add(rect(76, 62, 330, 20, "cb", 2) + text(241, 76, "B：4096 token 一次算完（≈0.4 s）", "ts", "m"), step=1)
    f.add(rect(406, 62, 280, 20, "ca", 2) + text(546, 76, "A 的下一步：ITL 被拉长到 0.4 s", "ts", "m"), step=1)
    f.add(bracket(52, 406, 98, "A 等待", "lnd", up=False), step=2)
    # panel 2
    f.add(frame(12, 140, 696, 112, "② 总预算 2112，扣除 64 个解码位置，剩下 2048 个给长输入"), step=3)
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
    f.add(rect(342, 300, 340, 20, "ca", 2) + text(512, 314, "D：减少长输入直接干扰，另测队列和尾延迟", "ts", "m"), step=5)
    f.add(text(24, 352, "交接的直接代价取决于 P 是否已经发出首段。还要检查 D 等待、KV 驻留和代理缓冲。", "ts td"), step=5)
    add_notes(f, 384, [
        "官方口径：分块预填充也能控制 tail ITL，只是 chunk size 难调；PD 分离是更可靠的控制方式，但本身不提升吞吐（disagg_prefill.md）。",
        "配置类中的 2048 不能直接当作每个服务的实际分块长度。",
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
    f.add(frame(12, 244, 696, 100, "P 与 D 分别核算（10000 词元/秒，输入 8192 词元）"), step=5)
    f.add(lines(24, 276, [
        "P 命中 4096 个词元，计算从 819.2 ms 降至 409.6 ms。D 仍然全冷时，需要搬 1024 MiB。",
        "若 D 也能复用 4096 个词元，发送量降到 512 MiB。按单向 50 GB/s 算，串行交接约 420.3 ms。",
        "若两端都命中的路径多排队 500 ms，交接就要 920.3 ms，反而晚于无排队的全冷路径 840.7 ms。",
    ], "ts td", "", 22), step=5)
    add_notes(f, 366, ["源码线索：vLLM 连接器通过 take_events / get_kv_connector_kv_cache_events 暴露 KV 事件（BlockStored / BlockRemoved，kv_events.py）。"], step=6, maxw=684)
    f.save(OUT, anim=True)


def pd_alternatives_slower():
    name = "pd-alternatives-slower"
    f = Fig(name, 720, 460, "什么时候分离反而更慢")
    f.add(text(20, 24, "六种常见情形：收益还没兑现，代价先发生", "tb"), step=0)
    cards = [
        ("小提示词 + 短输出", "cb",
         "在同一条时间线上标出代理转发、首次握手和提交开销，再判断短请求能否摊薄这些成本。"),
        ("低 QPS / 请求稀疏", "cb",
         "混部若干扰少，分离后省下的时间也少。低平均 QPS 仍可能有突发。"),
        ("高前缀命中 / 固定系统提示", "cw",
         "P 复用了前缀，D 却没有对应块。发送量不变，计算时间缩短，搬运占比反而增加。"),
        ("多轮对话", "cw",
         "重放会话时检查代理是否转交了上轮状态、缓存是否仍有效、渲染后的词元前缀能否对齐。"),
        ("网络慢或并发高", "cp",
         "多路共用一个出口可能逐层积压。对齐同方向的 EP、TP 与缓存流量。"),
        ("双份 KV 的容量税", "cp",
         "若同时保留 50 份 512 MiB 的独立源块，P 需额外占用 25 GiB。按同时存活的副本计量。"),
    ]
    for i, (title, cls, body) in enumerate(cards):
        col, row = i % 2, i // 2
        x = 12 + col * 352
        y = 44 + row * 88
        f.add(frame(x, y, 342, 80, title, cls), step=1 + i)
        f.add(wrapped(x + 12, y + 38, body, 318, "ts td", "", 16), step=1 + i)
    add_notes(f, 334, [
        "同一硬件类型下，每个达标请求的设备秒 = 总卡数 × 计费窗口秒数 / 达标请求数。",
        "同时报告成功率、首段延迟和词元间隔。不同设备、代理与网络成本可另折算成统一货币单位。",
        "对照：Splitwise / DistServe / Mooncake 论文报告的收益都有各自的工作负载前提，条件不满足时结论会反转（见 pd-why 页）。",
    ], step=7, maxw=684)
    f.save(OUT, anim=True)


def pd_alternatives_hybrid():
    name = "pd-alternatives-hybrid"
    f = Fig(name, 720, 420, "条件路由与双向 KV：不拆池也能分工")
    f.add(text(20, 24, "同一批实例按请求类型分工；多轮对话让块留在 D，下一轮由 P 拉回", "tb"), step=0)
    f.add(frame(12, 38, 696, 138, "① 条件路由：冷/长提示词走 P，续写与短请求直接到 D"), step=1)
    f.add(box(24, 72, 150, 42, "新长提示词", "cb", sub="P 预填充并生成 1 词元"), step=1)
    f.add(arrow(174, 93, 214, 93, name, "i"), step=1)
    f.add(box(218, 72, 130, 42, "KV 搬运", "cw", sub="D 读或 P 写"), step=1)
    f.add(arrow(348, 93, 388, 93, name, "i"), step=1)
    f.add(box(392, 72, 136, 42, "D 解码", "ca", sub="完整输出"), step=1)
    f.add(box(24, 122, 150, 42, "续写 / 短请求", "cb", sub="已有上下文"), step=2)
    f.add(arrow(174, 143, 388, 143, name, "a"), step=2)
    f.add(box(392, 122, 136, 42, "D 直接处理", "ca", sub="本地补算缺失段"), step=2)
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
        "两侧都需 PP=1。D 的 decoder_kv_blocks_ttl 默认 480 s，不能靠 P 侧的心跳机制续期。",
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
