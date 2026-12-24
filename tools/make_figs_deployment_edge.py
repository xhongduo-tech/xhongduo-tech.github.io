#!/usr/bin/env python3
"""部署专题「端侧与边缘」插图：edge-llamacpp / edge-mobile / edge-hybrid。

用法：python tools/make_figs_deployment_edge.py
输出：content/projects/topics/inference-deployment/figs/<页面 id>-*.svg

源码依据（llama.cpp main @ 962e7fd）：tools/server/server.cpp、tools/server/server-context.cpp、
common/common.h、common/arg.cpp、ggml/CMakeLists.txt、src/llama-context.cpp、src/llama-hparams.cpp、docs/。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (  # noqa: E402
    Fig, arrow, axes, bar, box, dot, legend, line, polyline, rect, text, wrapped,
)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "inference-deployment" / "figs"


def wleft(x, y, s, max_px=688, cls="ts td", lh=15):
    """左对齐折行文本块。"""
    return wrapped(x, y, s, max_px, cls, "", lh)


# ---------------------------------------------------------------- edge-llamacpp

def edge_llamacpp_budget():
    f = Fig("edge-llamacpp-budget", 720, 290, "8 GiB 设备装 8B 模型的内存账本")
    f.add(text(16, 26, "8 GiB 设备装 8B（Q4_K_M）：五项加起来必须 ≤ 8 GiB", "tb"), step=0)
    total, W = 8.0, 688
    segs = [("c0", 2.0), ("cb", 4.6), ("ca", 0.3), ("cw", 0.5), ("cp", 0.6)]
    x = 16
    for i, (cls, g) in enumerate(segs):
        w = W * g / total
        f.add(rect(x, 56, w, 40, cls, 3), step=1 + i)
        if w > 70:
            f.add(text(x + w / 2, 81, f"{g:.1f} GiB", "tb", "m"), step=1 + i)
        x += w
    f.add(legend(16, 132, [("c0", "系统与其它应用 2.0 GiB"), ("cb", "权重（8B Q4_K_M）4.6 GiB"),
                            ("ca", "KV（q8_0，4K）0.3 GiB")], 232), step=7)
    f.add(legend(16, 160, [("cw", "计算缓冲 0.5 GiB"), ("cp", "余量 0.6 GiB")], 232), step=8)
    f.add(wleft(16, 204, "KV = 2 × 32 层 × 1024（8 个 KV 头 × 128 维）× 4096 token × 每元素字节：f16 是 0.5 GiB，q8_0 约 0.27 GiB。"), step=9)
    f.add(wleft(16, 244, "换 14B 的 Q4_K_M 约 8.5 GiB，8 GiB 设备直接放不下；ctx 从 4096 翻到 8192，KV 也跟着翻倍。"), step=10)
    f.save(OUT, anim=True)


def edge_llamacpp_tiers():
    f = Fig("edge-llamacpp-tiers", 720, 386, "按设备内存选模型与量化档位")
    f.add(text(16, 26, "先按总内存选档位，再用 KV 与计算缓冲做减法；表中数字是示例量级", "tb"), step=0)
    cols = [16, 128, 300, 452]
    heads = ["设备内存", "模型规模（稠密）", "量化档位", "留给上下文的余量（示例）"]
    for x, h in zip(cols, heads):
        f.add(text(x, 62, h, "ts tb"), step=1)
    f.add(line(16, 70, 704, 70, "ln"), step=1)
    rows = [
        ("4 GiB", "1–2B", "Q4_K_M", "4K ctx：KV 约 0.15–0.25 GiB"),
        ("8 GiB", "3–4B / 7–8B", "Q4_K_M", "8B + 4K ctx：KV 约 0.3–0.5 GiB"),
        ("16 GiB", "8–14B", "Q4_K_M ～ Q6_K", "14B + 8K ctx：KV 约 0.8–1.0 GiB"),
        ("24–32 GiB", "14–32B", "Q4_K_M / Q5_K_M", "32B + 8K ctx：KV 约 2–4 GiB"),
        ("48–64 GiB", "32–70B", "Q4_K_M", "70B + 32K ctx：KV 约 4–8 GiB"),
        ("128 GiB", "70B 以上 / MoE", "Q6_K / Q8_0", "MoE 用 -ncmoe 把专家留在 CPU"),
    ]
    y = 98
    for i, r in enumerate(rows):
        if i % 2 == 0:
            f.add(rect(10, y - 20, 700, 34, "c0", 4), step=2 + i)
        for x, cell in zip(cols, r):
            f.add(text(x, y, cell, "ts"), step=2 + i)
        y += 42
    f.add(wleft(16, 344, "复算：权重 ≈ 参数量 × bpw ÷ 8；KV = 2 × 层数 × KV 头维 × ctx × 每元素字节。两式都在正文代码块里。"), step=9)
    f.add(wleft(16, 366, "比表更可靠的做法：先用 llama-bench 量出 tg 速度，再用 --fit-print 看 llama.cpp 自己估的内存。"), step=10)
    f.save(OUT, anim=True)


def edge_llamacpp_build():
    f = Fig("edge-llamacpp-build", 720, 470, "编译与后端选择：先用默认跑通，再按设备加一个后端")
    f.add(text(16, 26, "编译与后端：先用默认跑通，再按设备加一个后端", "tb"), step=0)
    f.add(text(16, 50, "同一个可执行文件可以同时编进多个后端，运行时用 --device 选；先 --list-devices 看得到，再谈用完。", "ts td"), step=0)
    rows = [
        ("macOS\n（Apple Silicon）", "Metal（默认）", "cmake -B build（Metal 默认 ON）", "启动日志：device 0 = Metal", "cb"),
        ("Windows / Linux\n+ NVIDIA", "CUDA", "cmake -B build -DGGML_CUDA=ON", "cmake --build build -j；--list-devices 有 CUDA0", "ca"),
        ("AMD / Intel\n（Vulkan 路线）", "Vulkan", "cmake -B build -DGGML_VULKAN=ON", "日志 ggml_vulkan: Using <显卡名> uma: 0/1", "cw"),
        ("Android 手机", "CPU / OpenCL", "-DGGML_KLEIDIAI=ON / -DGGML_OPENCL=ON", "真机 llama-bench 对比开关前后", "cp"),
        ("iOS / macOS App", "XCFramework", "./build-xcframework.sh ios-device", "产物 .xcframework，最低 iOS 16.4", "c0"),
        ("高通骁龙 NPU", "Hexagon（HTP）", "scripts/snapdragon/build.py --target adb", "产物里有 libggml-htp-vNN.so", "c0"),
    ]
    y = 78
    for i, (plat, backend, cmake, chk, cls) in enumerate(rows):
        f.add(box(12, y, 178, 52, plat, cls, size=12), step=1 + i)
        f.add(box(200, y, 122, 52, backend, "c0", size=12), step=1 + i)
        f.add(text(338, y + 20, cmake, "ts"), step=1 + i)
        f.add(text(338, y + 40, chk, "ts td"), step=1 + i)
        if i < len(rows) - 1:
            f.add(arrow(99, y + 52, 99, y + 62, "edge-llamacpp-build", "i"), step=1 + i)
        y += 62
    f.save(OUT, anim=True)


def edge_llamacpp_kvpool():
    f = Fig("edge-llamacpp-kvpool", 720, 336, "llama-server 的端侧槽位与 KV 池")
    f.add(text(16, 26, "端侧服务化：槽位、KV 池、每槽上下文各由哪个参数决定", "tb"), step=0)
    panels = [
        (42, "① 每槽能用多少上下文", [
            "⋅ 统一 KV（-np 自动时默认开）：n_ctx_seq = n_ctx（整个池）",
            "  见 src/llama-context.cpp:467；非统一时是 n_ctx / n_seq_max",
            "⋅ 再取 min(…, --kv-unified-per-slot, n_ctx_train)",
            "  见 tools/server/server-context.cpp:5482-5492",
        ]),
        (140, "② 不给 -c 时池多大", [
            "⋅ 给了 --kv-unified-per-slot N 且没给 -c：池 = n_parallel × N",
            "  见 tools/server/server.cpp:164-174，启动日志会打印这个乘积",
            "⋅ 给了 -c：池就是 -c 的值，per-slot 只当每槽上限",
            "⋅ 不给 -np：auto → 4 个槽位 + 统一 KV（server.cpp:157-160）",
        ]),
        (238, "③ 一组槽的 KV 多大", [
            "⋅ KV = 2 × 层数 ×（KV 头数 × 头维）× ctx × 每元素字节",
            "  n_embd_k_gqa = 头维 × KV 头数（src/llama-hparams.cpp:160-169）",
            "⋅ 8B 例：f16 128 KiB/token；q8_0 约 68 KiB/token",
            "  → 4096 token：f16 0.5 GiB，q8_0 0.27 GiB",
        ]),
    ]
    for i, (y0, title, rows) in enumerate(panels):
        f.add(box(12, y0, 196, 54, title, ["cb", "cw", "cp"][i], size=12), step=1 + i * 2)
        for j, r in enumerate(rows):
            f.add(text(222, y0 + 16 + j * 18, r, "ts"), step=1 + i * 2)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- edge-mobile

def edge_mobile_routes():
    f = Fig("edge-mobile-routes", 720, 300, "手机与浏览器上的四条推理路线")
    f.add(text(16, 26, "四条路线：模型格式、加速单元、成熟度各不相同", "tb"), step=0)
    cols = [
        ("原生 llama.cpp 绑定", "cb", [
            "模型：GGUF（Q4_K_M 等）",
            "加速：CPU（KleidiAI）、Metal、OpenCL、Hexagon",
            "形态：App 内嵌库 / Termux 命令行",
            "版本：main @ 962e7fd",
        ]),
        ("MLC LLM", "cw", [
            "模型：ML 编译产物（TVM）",
            "加速：Metal、OpenCL（Adreno / Mali）、Vulkan",
            "版本：v0.20.0（2026-07-07）",
            "配套：WebLLM 走同一套编译栈",
        ]),
        ("框架运行时", "cp", [
            "LiteRT-LM v0.21.0（2026-12-17）",
            "ExecuTorch v1.6.0（2026-11-12）",
            "模型：.litertlm / .pte（各自格式）",
            "加速：GPU / NPU 委托，逐机型验证",
        ]),
        ("浏览器 WebGPU", "ca", [
            "WebLLM v0.2.89（2026-11-17）",
            "模型：MLC 预编译 web 模型库",
            "llama.cpp：-DGGML_WEBGPU=ON",
            "前提：navigator.gpu 可用",
        ]),
    ]
    for i, (name, cls, items) in enumerate(cols):
        x = 12 + i * 176
        f.add(box(x, 44, 168, 40, name, cls, size=12), step=1 + i)
        y = 104
        for it in items:
            rows_txt = _wrap_lines(it, 156)
            f.add(text(x, y, rows_txt[0], "ts td"), step=1 + i)
            for k, ln in enumerate(rows_txt[1:], 1):
                f.add(text(x, y + k * 15, ln, "ts td"), step=1 + i)
            y += 15 * len(rows_txt) + 4
    f.add(wleft(16, 240, "版本号是 2026-12-23 从各仓库的 release / tag 读到的；各路线支持的量化类型与算子不同，选型前先在目标机型上用最小模型实测。"), step=6)
    f.add(wleft(16, 270, "四条路都在变：这里记的是 2026 年 12 月的状态，以你构建时锁定的 commit / tag 为准。"), step=7)
    f.save(OUT, anim=True)


def _wrap_lines(s, max_px, size=11.5):
    from research_figs import wrap
    return wrap(s, max_px, size)


def edge_mobile_browser_support():
    f = Fig("edge-mobile-browser-support", 720, 340, "WebGPU 的浏览器支持矩阵")
    f.add(text(16, 26, "WebGPU 支持矩阵：能不能用，先看浏览器版本，再看 GPU 厂商", "tb"), step=0)
    f.add(text(16, 46, "来源：gpuweb 实现状态 wiki（2026-12-23 读取）；“默认开”= 稳定版无需 flag", "ts td"), step=0)
    f.add(text(16, 74, "平台", "ts tb"), step=1)
    f.add(text(330, 74, "浏览器与起始版本", "ts tb"), step=1)
    f.add(text(562, 74, "WebGPU 状态", "ts tb"), step=1)
    f.add(line(16, 82, 704, 82, "ln"), step=1)
    rows = [
        ("桌面（Windows / macOS / ChromeOS）", "Chrome、Edge 113 起", "默认开", "ca"),
        ("Android 12+（ARM / Qualcomm / Intel）", "Chrome 121 起", "默认开", "ca"),
        ("Android 16+（Imagination GPU）", "Chrome 139 起", "默认开", "ca"),
        ("Android（Samsung Xclipse）", "Chrome", "TBD（未落地）", "c0"),
        ("macOS 26 / iOS 26 / iPadOS 26", "Safari 26", "默认开", "ca"),
        ("Windows / Apple Silicon Mac", "Firefox 141 / 145 起", "默认开", "ca"),
        ("Android / Linux", "Firefox", "未默认开", "c0"),
    ]
    y = 104
    for i, (plat, ver, st, cls) in enumerate(rows):
        f.add(dot(552, y - 4, cls, 4.5), step=2 + i)
        f.add(text(16, y, plat, "ts"), step=2 + i)
        f.add(text(330, y, ver, "ts"), step=2 + i)
        f.add(text(566, y, st, "ts"), step=2 + i)
        y += 30
    f.add(wleft(16, 330, "没列出的组合（Firefox Android、Chrome Linux 的多数 GPU）默认不可用；上生产前用 navigator.gpu 实测。"), step=10)
    f.save(OUT, anim=True)


def edge_mobile_thermal():
    f = Fig("edge-mobile-thermal", 720, 316, "热状态阶梯与端侧降级动作")
    f.add(text(16, 26, "从正常到过热：每个状态该做什么，由你的延迟预算决定", "tb"), step=0)
    steps = [
        ("nominal / NONE", "c0", "全速：默认线程数，可选 -fa on 与 q8_0 KV"),
        ("fair / LIGHT", "cb", "略升：-t 降到物理核的 3/4，-c 收紧一档"),
        ("serious / MODERATE", "cw", "偏高：-t 降到一半，关投机解码，减小 -c"),
        ("critical / CRITICAL", "cp", "高：暂停本地推理，切云端或静态回复并提示用户"),
    ]
    for i, (name, cls, act) in enumerate(steps):
        x = 12 + i * 176
        f.add(box(x, 46, 162, 50, name, cls, size=12), step=1 + i)
        if i < 3:
            f.add(arrow(x + 166, 71, x + 180, 71, "edge-mobile-thermal", "i"), step=1 + i)
        f.add(wleft(x, 124, act, 162), step=1 + i)
    f.add(wleft(16, 240, "状态枚举：iOS ProcessInfo.ThermalState（iOS 11+）与 Android PowerManager.getCurrentThermalStatus（API 29+）。分级阈值与触发温度由系统决定，具体数值未核实。", 660), step=6)
    f.add(wleft(16, 292, "动作是常见做法，不是规范要求：降线程、缩上下文、切云端，按你 App 的延迟预算定，并记进埋点。", 660), step=7)
    f.save(OUT, anim=True)


def edge_mobile_firstload():
    f = Fig("edge-mobile-firstload", 720, 300, "首次加载的时间与内存账")
    f.add(text(16, 26, "2.2 GiB 模型第一次启动：时间花在哪，内存峰值是多少", "tb"), step=0)
    x0, W = 150, 540
    phases = [("读盘 1.1 s", 212, "cb"), ("校验 0.5 s", 96, "cw"), ("映射 0.4 s", 77, "cp"), ("预热 0.8 s", 154, "ca")]
    f.add(text(16, 80, "累积时间", "ts tb"), step=1)
    x = x0
    for i, (lab, w, cls) in enumerate(phases):
        f.add(bar(x, 56, w, 36, lab, cls), step=1 + i)
        x += w
    for t in (0, 1, 2):
        tx = x0 + int(t * 193.0)
        f.add(line(tx, 96, tx, 102, "axis") + text(tx, 116, f"{t} s", "ts td", "m"), step=2)
    f.add(text(690, 116, "2.8 s", "ts td", "e"), step=2)
    f.add(text(16, 156, "浏览器峰值", "ts tb"), step=3)
    f.add(bar(x0, 136, 270, 34, "JS 堆 / Cache 里一份", "cb"), step=3)
    f.add(bar(x0 + 270, 136, 270, 34, "GPU buffer 里一份", "cw"), step=4)
    f.add(wleft(16, 200, "速度按 UFS 顺序读约 2 GB/s、GPU 上传 5 GB/s、预热 1 次空跑估（量级）。差异来源：文件是否已在页缓存、是否压缩、是否量化 KV。"), step=5)
    f.add(wleft(16, 240, "浏览器里没有 mmap：权重先下载进内存，再上传成 GPU buffer，峰值内存接近模型大小的两倍。App 里用 mmap 可以按需缺页，但第一次 prefill 仍要等权重读进页缓存。"), step=6)
    f.add(wleft(16, 280, "检查点：记录「冷启动到第一句」的端到端时间，冷/热两种状态各测三次，别只测热启动。"), step=7)
    f.save(OUT, anim=True)


def edge_mobile_worth():
    f = Fig("edge-mobile-worth", 720, 320, "什么时候根本不值得在端上跑")
    f.add(text(16, 26, "六条判定：五条指向“不值得”，一条是端侧不可替代的理由", "tb"), step=0)
    f.add(text(16, 56, "条件", "ts tb"), step=1)
    f.add(text(376, 56, "结论", "ts tb"), step=1)
    f.add(line(16, 64, 704, 64, "ln"), step=1)
    rows = [
        ("每 token 要读的字节数让速度 < 1 tok/s", "不值得：交互体验不如云端"),
        ("长上下文（> 8K）是主要场景", "不值得：KV 与首字延迟都扛不住"),
        ("需要多步工具调用或强推理", "通常不值得：小模型能力不够"),
        ("模型要频繁替换、跟着发版走", "成本高：包体与发版节奏都被拖住"),
        ("长时间会话、设备热与电量敏感", "先别做：节流后延迟不可预测"),
        ("数据合规要求绝不出端", "值得：这是端侧唯一不可替代的理由"),
    ]
    y = 88
    for i, (cond, verdict) in enumerate(rows):
        cls = "ca" if i == len(rows) - 1 else "c0"
        if cls == "ca":
            f.add(rect(10, y - 18, 700, 34, cls, 4), step=2 + i)
        f.add(text(16, y, cond, "ts"), step=2 + i)
        f.add(text(376, y, verdict, "ts"), step=2 + i)
        y += 38
    f.add(wleft(16, 306, "判定顺序：先看能不能不上端（隐私/离线），再看值不值得（速度、能力、发版成本）。"), step=9)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- edge-hybrid

def edge_hybrid_ladder():
    f = Fig("edge-hybrid-ladder", 720, 310, "端云回退阶梯")
    f.add(text(16, 26, "回退阶梯：每一级都要有触发条件，且打上日志标记", "tb"), step=0)
    levels = [
        ("① 本地小模型", "cb", "llama-server，0 网络成本、数据不出端", 54),
        ("② 云端大模型", "ca", "同一份 system prompt 与 chat 模板", 134),
        ("③ 静态兜底", "c0", "模板回复 / 本地检索 / 明确提示当前离线", 214),
    ]
    for i, (name, cls, sub, y) in enumerate(levels):
        f.add(box(28, y, 300, 56, name, cls, sub=sub), step=1 + i)
        if i < 2:
            f.add(arrow(178, y + 56, 178, y + 74, "edge-hybrid-ladder", "i"), step=1 + i)
    f.add(text(360, 106, "触发：ctx > 4096、置信度低、本地超时 900 ms", "ts td"), step=4)
    f.add(text(360, 186, "触发：云端 5xx / 超时、离线、当日预算用尽", "ts td"), step=5)
    f.add(wleft(16, 292, "越往下越可靠但越贵或越慢；阶梯级数别超过 3 级，否则延迟不可控、埋点也难对齐。"), step=6)
    f.save(OUT, anim=True)


def edge_hybrid_decide():
    f = Fig("edge-hybrid-decide", 720, 350, "端云判定的四个问题")
    f.add(text(16, 26, "四个问题按顺序问：任何一问答完就分流，不要四个都问完再决定", "tb"), step=0)
    rows = [
        ("① 数据可以出端吗？", "否", "本地处理，或直接拒答", "ca"),
        ("② 超出本地模型能力吗？", "是", "上云：走云端大模型", "cb"),
        ("③ 网络通且延迟够吗？", "否", "本地 + 降级（缩上下文）", "cw"),
        ("④ 云端预算还有吗？", "否", "本地 / 排队等预算", "cp"),
    ]
    y = 48
    for i, (q, lab, out, cls) in enumerate(rows):
        f.add(box(20, y, 250, 44, q, "c0", size=12), step=1 + i)
        f.add(arrow(274, y + 22, 352, y + 22, "edge-hybrid-decide", "i"), step=1 + i)
        f.add(text(296, y + 16, lab, "ts tb"), step=1 + i)
        f.add(box(360, y - 2, 220, 42, out, cls, size=12), step=1 + i)
        if i < 3:
            f.add(arrow(145, y + 44, 145, y + 58, "edge-hybrid-decide", "i"), step=1 + i)
        y += 58
    f.add(arrow(145, 48 + 3 * 58 + 44, 145, 48 + 3 * 58 + 58, "edge-hybrid-decide", "i"), step=6)
    f.add(box(20, 48 + 3 * 58 + 58, 560, 40, "四问都通过 → 上云正式回答，本地兜底仍常驻", "ca", size=12), step=6)
    f.save(OUT, anim=True)


def edge_hybrid_ttft():
    f = Fig("edge-hybrid-ttft", 720, 280, "三条路的首个 token 时间")
    f.add(text(16, 26, "同一个问题，三条路的 TTFT（示例量级，单位 ms）", "tb"), step=0)
    rows = [
        ("纯本地", 150, "150 ms（能力有限）", "cb"),
        ("纯云端", 520, "520 ms = RTT 80 + 预填充 300 + 排队 140", "ca"),
        ("本地优先 + 超时上云", 1420, "1420 ms", "cw"),
    ]
    y = 76
    for i, (name, ms, note, cls) in enumerate(rows):
        w = int(ms * 420 / 1500)
        f.add(text(16, y + 18, name, "ts tb"), step=1 + i)
        f.add(bar(200, y, w, 26, "", cls), step=1 + i)
        f.add(text(208 + w, y + 18, note, "ts td"), step=1 + i)
        y += 46
    f.add(wleft(16, 232, "第三条 = 判定窗口 900 ms + 云端 520 ms。本地优先把 P50 从 520 ms 压到 150 ms，代价是 P95 多花 900 ms 判定。"), step=5)
    f.add(wleft(16, 256, "把判定窗口做成可调参数（例如 300 / 600 / 900 ms），用真实流量选：窗口越短，P95 越低，越容易误判后重答。"), step=6)
    f.save(OUT, anim=True)


def edge_hybrid_cost():
    f = Fig("edge-hybrid-cost", 720, 410, "本地命中率与月云账单")
    f.add(text(16, 26, "本地命中率 ↑，云账单 ↓（示例：1 万请求/天，2K 入 + 300 出）", "tb"), step=0)
    f.add(text(16, 44, "美元 / 月", "ts td"), step=0)
    xs = [0, 20, 40, 60, 80, 95]
    s1 = [435.00, 348.00, 261.00, 174.00, 87.00, 21.75]
    s2 = [435.00, 352.35, 269.70, 187.05, 104.40, 42.41]

    def px(h):
        return 70 + h * 5.6

    def py(v):
        return 300 - v * 240 / 450

    f.add(axes(70, 60, 560, 240,
               xticks=[(0.0, "0%"), (0.2, "20%"), (0.4, "40%"), (0.6, "60%"), (0.8, "80%"), (1.0, "100%")],
               yticks=[(0.0, "0"), (1 / 3, "150"), (2 / 3, "300"), (1.0, "450")]), step=1)
    f.add(polyline([(px(h), py(v)) for h, v in zip(xs, s1)], "va"), step=2)
    f.add(polyline([(px(h), py(v)) for h, v in zip(xs, s2)], "vb"), step=2)
    for h, v in zip(xs, s1):
        f.add(dot(px(h), py(v), "dotc", 3.5), step=2)
    for h, v in zip(xs, s2):
        f.add(dot(px(h), py(v), "dotc", 3.5), step=2)
    f.add(wleft(16, 340, "横轴是本地命中率。实线：只按 token 计费；虚线：再算 5% 本地没答好、升级到云端的请求。云端单价 0.5 / 1.5 美元每百万输入 / 输出 token（示例量级）。"), step=3)
    f.add(legend(16, 392, [("ca", "只按 token 计费（绿线）"), ("cb", "含 5% 升级/重问（蓝线）")], 220), step=4)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (edge_llamacpp_budget, edge_llamacpp_tiers, edge_llamacpp_build, edge_llamacpp_kvpool,
               edge_mobile_routes, edge_mobile_browser_support, edge_mobile_thermal, edge_mobile_firstload,
               edge_mobile_worth, edge_hybrid_ladder, edge_hybrid_decide, edge_hybrid_ttft, edge_hybrid_cost):
        fn()
        print("✓", fn.__name__)
