#!/usr/bin/env python3
"""「vLLM-Ascend：昇腾上的推理」一组插图（7 页）。

用法：python tools/make_figs_llm_inference_ascend.py
输出：content/projects/topics/llm-inference/figs/<页面 id>-*.svg

每张图只讲一件事；颜色语义与全书一致（cb 通用/输入、ca 昇腾侧/结果、cw 第二对象、c0 背景）。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (Fig, arrow, axes, badge, elbow, frame, legend,  # noqa: E402
                           line, lines, rect, text)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "llm-inference" / "figs"

FIGS = []


def fig(fn):
    FIGS.append(fn)
    return fn


def bx(x, y, w, h, label, cls="c0", sub=None, size=11.5):
    from research_figs import box
    return box(x, y, w, h, label, cls, sub=sub, size=size, label_cls="ts tb")


# ---------------------------------------------------------------- ascend-stack

@fig
def stack_layers():
    f = Fig("ascend-stack-layers", 720, 340, "昇腾栈与 CUDA 栈的逐层对应")
    f.add(text(20, 26, "同一个 vLLM，下面压着两套完全不同的栈", "ts tb"))
    f.add(frame(16, 38, 336, 252, "昇腾（Ascend）"), step=0)
    f.add(frame(372, 38, 332, 252, "NVIDIA（CUDA）"), step=0)
    left = [("模型与框架：vLLM / PyTorch", "cb"), ("torch_npu（PrivateUse1 分发）", "cb"),
            ("CANN：aclnn 算子 + ATB/GE", "ca"), ("AscendC / Triton-Ascend 内核", "cw"),
            ("HDK 驱动 + 固件 + HBM", "c0")]
    right = [("模型与框架：vLLM / PyTorch", "cb"), ("torch（CUDA 分发）", "cb"),
             ("CUDA：cuBLAS / cuDNN / FlashAttn", "ca"), ("CUDA C++ / Triton 内核", "cw"),
             ("驱动 + CUDA 运行时 + HBM", "c0")]
    for i, ((lt, lc), (rt, rc)) in enumerate(zip(left, right)):
        y = 66 + i * 44
        f.add(bx(30, y, 308, 34, lt, lc), step=i)
        f.add(bx(386, y, 304, 34, rt, rc), step=i)
    f.add(text(20, 314, "上面两行是 Python；真正落在芯片上的，是 aclnn / 自定义算子 → AI Core。", "ts td"), step=5)
    f.add(text(20, 334, "对应：torch_npu↔torch、aclnn↔cuDNN、HCCL↔NCCL、ACLGraph↔CUDA Graph。", "ts td"), step=5)
    f.save(OUT, anim=True)


@fig
def stack_aicore():
    f = Fig("ascend-stack-aicore", 720, 330, "AI Core 内部：Cube 管矩阵、Vector 管逐元素、MTE 管搬运")
    f.add(frame(16, 34, 438, 226, "一个 AI Core（耦合模式示意）"), step=0)
    f.add(bx(32, 68, 88, 30, "Scalar", "c0"), step=1)
    f.add(bx(130, 68, 130, 30, "Cube 单元", "ca"), step=1)
    f.add(bx(270, 68, 160, 30, "Vector 单元", "cw"), step=1)
    f.add(bx(32, 112, 120, 28, "L1 Buffer", "c0"), step=2)
    f.add(bx(162, 112, 118, 28, "L0A / L0B", "cb"), step=2)
    f.add(bx(290, 112, 140, 28, "L0C / BiasTable", "cb"), step=2)
    f.add(bx(32, 154, 190, 28, "UB 统一缓冲（Vector 用）", "cw"), step=3)
    f.add(bx(232, 154, 198, 28, "FixPipe / MTE1/2/3", "c0"), step=3)
    f.add(bx(32, 196, 398, 30, "HBM 片上内存（带宽账的本体）", "cb"), step=4)
    right = ["Cube：矩阵乘，算力主语", "Vector：softmax、norm、逐元素", "Scalar：指令流与标量控制",
             "MTE：L1↔L0、HBM↔UB 搬运", "Cube 与 Vector 的数量比随产品不同"]
    for i, s in enumerate(right):
        f.add(text(468, 78 + i * 26, s, "ts td"), step=1 + min(i, 3))
    f.add(text(20, 288, "官方文档：计算单元 = Cube + Vector + Scalar；存储 = L1/L0A/L0B/L0C/UB/BiasTable/FixPipe；", "ts td"), step=5)
    f.add(text(20, 312, "搬运 = MTE1/2/3 + FixPipe；分离模式下 Cube 核（AIC）与 Vector 核（AIV）按 1:N 配对。", "ts td"), step=5)
    f.save(OUT, anim=True)


@fig
def stack_bandwidth():
    f = Fig("ascend-stack-bandwidth", 720, 310, "HBM 带宽决定单步 decode 的最短时间")
    f.add(text(20, 26, "单卡读 14 GiB 权重：带宽决定一步的最短时间（批 1，量级）", "ts tb"))
    rows = [("800I A2 · 32GB", 0.8), ("800I A2 · 64GB", 1.6), ("800I A3 · 128GB", 3.2), ("650E · 950DT", 4.0)]
    weights_gb = 14 * 1024 ** 3 / 1e9
    for i, (name, bw) in enumerate(rows):
        t_ms = weights_gb / bw
        y = 58 + i * 44
        f.add(text(16, y + 18, name, "ts td"), step=i)
        w = t_ms / 20 * 380
        f.add(rect(200, y, w, 26, "ca" if i == 0 else "cb", 3), step=i)
        f.add(text(200 + w + 8, y + 18, f"{t_ms:.1f} ms", "ts tb"), step=i)
    f.add(text(20, 250, "权重 14 GiB 按 FP16 的 7B 模型估；实际每步还要读 KV cache 与激活。", "ts td"), step=5)
    f.add(text(20, 272, "带宽取自昇腾官方规格页（800I A2 32/64GB、800I A3、650E），并非本页实测。", "ts td"), step=5)
    f.add(text(20, 294, "口径与 roofline / memory-ledger 两页一致：时间 ≥ 字节 ÷ 带宽。", "ts td"), step=5)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- vllm-ascend-arch

@fig
def arch_plugin_load():
    f = Fig("vllm-ascend-plugin-load", 720, 350, "平台插件的加载路径与两批 patch 的落点")
    f.add(text(20, 24, "vllm-ascend 怎么被 vLLM 认出来：入口点 → 平台类 → 三个进程", "ts tb"))
    f.add(bx(130, 40, 460, 32, 'entry_points(group="vllm.platform_plugins")', "cb"), step=0)
    f.add(bx(130, 84, 460, 32, "vllm_ascend.register() → NPUPlatform", "ca"), step=1)
    f.add(arrow(360, 72, 360, 82, "vllm-ascend-plugin-load", "i"), step=1)
    f.add(line(360, 116, 360, 124, "ln"), step=2)
    f.add(line(126, 124, 594, 124, "ln"), step=2)
    procs = [(16, "API 进程", "分词 / 模板 / 流式"), (250, "EngineCore 进程", "调度 + KV 账本"),
             (484, "Worker 进程", "NPUModelRunner 前向")]
    for i, (x, t, s) in enumerate(procs):
        f.add(arrow(x + 110, 124, x + 110, 138, "vllm-ascend-plugin-load", "i"), step=2)
        f.add(bx(x, 140, 220, 60, t, "c0", sub=s), step=2 + i)
    notes = ["general_plugins：register_connector() / register_model() / register_model_loader()，所有进程加载",
             "平台 patch：adapt_patch(is_global_patch=True)，在 pre_register_and_update 里装好",
             "Worker patch：adapt_patch(is_global_patch=False)，在每个 NPUWorker.__init__ 里装",
             "平台类本身由 vllm.platforms.current_platform 首次访问时实例化（惰性）。"]
    for i, s in enumerate(notes):
        f.add(text(18, 238 + i * 26, s, "ts td"), step=5 + i)
    f.save(OUT, anim=True)


@fig
def arch_reuse():
    f = Fig("vllm-ascend-reuse", 720, 372, "哪些代码与上游共用，哪些由 vllm_ascend 替换")
    f.add(text(22, 26, "上游 vLLM 通用逻辑（原样复用）", "ts tb"), step=0)
    f.add(text(384, 26, "vllm_ascend 替换或扩展", "ts tb"), step=0)
    left = ["API server / OpenAI 兼容入口", "调度器 Scheduler（默认形态）", "KV 块池、块哈希与块表",
            "采样与 logits 处理", "分词、模板与流式返回", "请求状态机与指标"]
    right = ["Worker 与 NPUModelRunner", "Attention 后端（FIA / MLA / FA3）", "算子：aclnn + AscendC + Triton",
             "量化方法（W8A8 / W4A8 / MXFP）", "图执行：ACLGraph + npugraph_ex", "HCCL、KV 连接器、CaMem 分配器"]
    for i in range(6):
        y = 48 + i * 42
        f.add(bx(18, y, 330, 32, left[i], "cb"), step=1 + i)
        f.add(bx(376, y, 330, 32, right[i], "ca"), step=1 + i)
    f.add(text(18, 320, "不是绝对边界：调度器的 balance/dyntra、KV 布局与块大小、前缀缓存边界也会被 patch 改写。", "ts td"), step=8)
    f.add(text(18, 344, "越靠上的部件越通用；越靠下的部件越由达芬奇架构与 CANN 决定。", "ts td"), step=8)
    f.save(OUT, anim=True)


@fig
def arch_version():
    f = Fig("vllm-ascend-version", 720, 264, "vllm-ascend 与 vLLM、CANN 的版本一一对齐")
    f.add(text(20, 24, "版本号一一对齐：rc 版配上游同名正式版", "ts tb"))
    data = [("v0.23.0", "v0.23.0", "9.1.0"), ("v0.26.0", "v0.26.0", "9.1.0"), ("v0.30.0", "v0.30.0", "9.2.1"),
            ("v0.32.0", "v0.32.0", "9.2.1"), ("v0.34.0", "v0.34.0", "9.3.0"), ("v0.35.0", "v0.35.0", "9.3.0")]
    f.add(line(48, 112, 672, 112, "axis"), step=0)
    for i, (asc, vllm, cann) in enumerate(data):
        x = 80 + i * 112
        f.add(line(x, 106, x, 118, "axis"), step=1 + i)
        f.add(text(x, 68, asc, "ts tb", "m"), step=1 + i)
        f.add(text(x, 92, f"vLLM {vllm}", "ts td", "m"), step=1 + i)
        f.add(text(x, 140, f"CANN {cann}", "ts td", "m"), step=1 + i)
    f.add(text(16, 184, "对齐到版本号：v0.35.0rc1 ↔ vLLM v0.35.0 + CANN 9.3.0 + torch_npu 2.13.0（versioning_policy.md）", "ts td"), step=7)
    f.add(text(16, 210, "main 分支逐提交对齐：.github/vllm-main-verified.commit 与 vllm-release-tag.commit 两个 pin。", "ts td"), step=7)
    f.add(text(16, 236, "代码里用 vllm_version_is(\"0.35.0\") 这类分支吃掉小版本差异；版本不匹配先报 InvalidVersion。", "ts td"), step=7)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- ascend-attention

@fig
def attn_fia():
    f = Fig("ascend-attention-fia", 720, 340, "FIA 的输入：变长批 + 分页 KV 一起交给一个算子")
    f.add(bx(16, 44, 190, 40, "Q：TND 变长张量", "cb"), step=0)
    f.add(bx(222, 44, 230, 40, "K/V cache + block_table", "ca"), step=0)
    f.add(bx(474, 44, 230, 40, "sparse_mode / pre_tokens", "cw"), step=0)
    f.add(arrow(111, 86, 111, 116, "ascend-attention-fia", "i"), step=1)
    f.add(arrow(337, 86, 337, 116, "ascend-attention-fia", "i"), step=1)
    f.add(arrow(589, 86, 589, 116, "ascend-attention-fia", "i"), step=1)
    f.add(bx(150, 118, 420, 44, "npu_fused_infer_attention_score(_v2)", "ca"), step=2)
    f.add(arrow(360, 164, 360, 188, "ascend-attention-fia", "i"), step=3)
    f.add(bx(250, 190, 220, 32, "attn_output（TND）", "cb"), step=3)
    notes = ["变长批：actual_seq_lengths_q / _kv 把多条序列拼进一个 TND 张量",
             "分页 KV 在算子内部按 block_table 寻址，不必先 gather 成连续张量",
             "sparse_mode=3 右下因果、4 带滑窗；DecodeOnly 且 q_len=1 时用 0 省掉 mask",
             "布局默认 LBNHC [2, blocks, block, kv_heads, head_size]，部分新模型切 LBHNC"]
    for i, s in enumerate(notes):
        f.add(text(18, 250 + i * 24, s, "ts td"), step=4 + i)
    f.save(OUT, anim=True)


@fig
def attn_state():
    f = Fig("ascend-attention-state", 720, 330, "五种注意力状态决定算子与 mask 规则")
    f.add(text(18, 26, "AscendAttentionState", "ts tb"), step=0)
    f.add(text(210, 26, "算子与 mask 的选择", "ts tb"), step=0)
    rows = [("PrefillNoCache", "FIA + 因果 mask，直接用本次算出的 K/V（不读 cache）"),
            ("PrefillCacheHit", "FIA + 因果 mask，读 cache 再加新 K/V"),
            ("DecodeOnly", "FIA 跳过 mask（sparse_mode=0）；命中 pa_shape_list 时切 PA"),
            ("ChunkedPrefill", "FIA；混合批在 A5 可拆成 prefill / decode 两次调用"),
            ("SpecDecoding", "FIA 多 token 验证，mask 不能省")]
    for i, (st, rule) in enumerate(rows):
        y = 44 + i * 44
        f.add(bx(14, y, 176, 32, st, "cw"), step=1 + i)
        f.add(bx(200, y, 506, 32, rule, "ca" if i == 2 else "c0"), step=1 + i)
    f.add(text(18, 276, "同样的分页 KV，GPU 上由 FlashAttn / FlashInfer 后端接手；昇腾把批的形态显式编码成状态。", "ts td"), step=6)
    f.add(text(18, 300, "为什么：CANN 的融合算子靠 sparse_mode 与长度列表描述遮罩，状态不同，参数组合就不同。", "ts td"), step=6)
    f.save(OUT, anim=True)


@fig
def attn_mla():
    f = Fig("ascend-attention-mla", 720, 350, "MLA 在昇腾上的两条路径与约束")
    f.add(text(18, 24, "MLA（DeepSeek / GLM 系）：潜变量缓存 + 融合预处理", "ts tb"), step=0)
    f.add(text(16, 72, "prefill", "ts tb"), step=1)
    p1 = [(96, "hidden_states", "cb"), (252, "qkv_a 投影", "cb"), (408, "prolog_v3 预处理", "cw"), (564, "prefill attn", "ca")]
    for x, lab, cls in p1:
        f.add(bx(x, 50, 140, 44, lab, cls), step=1)
    for x in (236, 392, 548):
        f.add(arrow(x, 72, x + 14, 72, "ascend-attention-mla", "i"), step=1)
    f.add(text(16, 144, "decode", "ts tb"), step=2)
    p2 = [(96, "hidden_states", "cb"), (252, "q_a 投影", "cb"), (408, "写入 KV cache", "cw"), (564, "decode attention", "ca")]
    for x, lab, cls in p2:
        f.add(bx(x, 122, 140, 44, lab, cls), step=2)
    for x in (236, 392, 548):
        f.add(arrow(x, 144, x + 14, 144, "ascend-attention-mla", "i"), step=2)
    f.add(bx(96, 190, 608, 34, "MoE 与其它层：FusedMoE + MC2 融合通信 / EP 负载均衡（STAIR 策略）", "c0"), step=3)
    notes = ["图模式约束：num_heads / num_kv_heads 必须是 {32, 64, 128}，否则 MLA 图捕获报错",
             "缓存分两组：nope（kv_lora_rank）与 rope；布局分 component_major / token_interleaved",
             "回退：不满足 FlashMLA 条件时走通用 MLA（mqa）；FA3 不支持 MLA 与 SFA",
             "预处理把 q_a 投影、norm、RoPE、写 cache 融进一个算子，减少下发次数"]
    for i, s in enumerate(notes):
        f.add(text(16, 252 + i * 24, s, "ts td"), step=4 + i)
    f.save(OUT, anim=True)


@fig
def attn_kvlayout():
    f = Fig("ascend-attention-kvlayout", 720, 372, "块大小 64 换成 128：每块翻倍，尾部浪费也翻倍")
    f.add(text(18, 24, "同一份 KV 账本，换个块大小会改变什么", "ts tb"))
    scale = 400 / 16.0

    def group(y, title, unit, a, b):
        f.add(text(14, y - 8, title, "ts tb"), step=1)
        for k, (lab, val, cls) in enumerate((("64", a, "cb"), ("128", b, "ca"))):
            yy = y + k * 32
            f.add(text(184, yy + 17, lab, "ts td", "e"), step=1 + k)
            f.add(rect(194, yy, val * scale, 24, cls, 3), step=1 + k)
            f.add(text(194 + val * scale + 8, yy + 17, f"{val:g} {unit}", "ts td"), step=1 + k)

    group(62, "每块字节（32 层 / 8 头 / 头维 128 / FP16）", "MiB", 8.0, 16.0)
    group(152, "平均尾部浪费 / 请求", "MiB", 4.0, 8.0)
    group(242, "128 并发合计浪费", "GiB", 0.5, 1.0)
    f.add(legend(300, 46, [("cb", "block = 64"), ("ca", "block = 128")], gap=140), step=5)
    notes = ["块表每行长度 ∝ 序列长度 ÷ 块大小：128 让块表行数减半，但尾部浪费与碎片变大。",
             "来源：AscendAttentionBackend.get_supported_kernel_block_sizes() → [128]；refresh_block_size 默认 128。",
             "平均值是量级：真实浪费取决于请求长度分布，可用本页代码块改分布复算。"]
    for i, s in enumerate(notes):
        f.add(text(16, 310 + i * 22, s, "ts td"), step=6 + i)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- ascend-graph

@fig
def graph_why():
    f = Fig("ascend-graph-why", 720, 306, "逐算子下发 vs 图回放：省的是 host 开销")
    f.add(text(18, 24, "decode 一步里，host 要下发的算子数随层数线性增长", "ts tb"), step=0)
    f.add(text(14, 68, "逐算子下发", "ts tb"), step=1)
    for i in range(18):
        f.add(rect(104 + i * 22, 50, 16, 22, "cw", 2), step=1)
    f.add(rect(104 + 18 * 22, 50, 120, 22, "c0", 2), step=1)
    f.add(text(14, 112, "图回放", "ts tb"), step=2)
    f.add(rect(104, 94, 60, 22, "cw", 2), step=2)
    f.add(rect(168, 94, 460, 22, "ca", 2), step=2)
    notes = ["每层 10–20 个算子 × 32 层 = 320–640 次下发/步；按每次 5–10 µs 的 host 开销算，是 2–6 ms。",
             "decode 一步常只有十几到几十毫秒，所以下发占比可能到 10%–30%，批越小越明显。",
             "ACLGraph 把这些下发录成一张图，回放只发一次；代价是固定形状（分桶 + padding）与图池显存。",
             "编译期再用 npugraph_ex 把 FX 图里的算子融合（如 add + rms_norm → npu_add_rms_norm）。",
             "形状不命中桶就回退 eager；capture 本身有启动成本，所以桶的数量要节制。"]
    for i, s in enumerate(notes):
        f.add(text(16, 148 + i * 26, s, "ts td"), step=3 + i)
    f.save(OUT, anim=True)


@fig
def graph_flow():
    f = Fig("ascend-graph-flow", 720, 350, "ACLGraphWrapper 的三种去向与全图参数刷新")
    f.add(bx(20, 40, 680, 32, "一步 forward：runtime_mode 与 batch_descriptor 来自 forward_context", "cb"), step=0)
    f.add(arrow(120, 74, 120, 96, "ascend-graph-flow", "i"), step=1)
    f.add(arrow(360, 74, 360, 96, "ascend-graph-flow", "i"), step=1)
    f.add(arrow(600, 74, 600, 96, "ascend-graph-flow", "i"), step=1)
    f.add(bx(14, 100, 212, 50, "NONE 或模式不符\n→ 直接跑 eager", "c0"), step=1)
    f.add(bx(254, 100, 212, 50, "首次见该 descriptor\n→ 捕获为 ACLGraph", "cw"), step=1)
    f.add(bx(494, 100, 212, 50, "已有 entry\n→ 回放这张图", "ca"), step=1)
    f.add(bx(14, 188, 342, 66, "FULL 回放前：update_graph_params()\n刷新长度 / 块表\n(update stream + ExternalEvent)", "ca"), step=2)
    f.add(bx(366, 188, 340, 66, "PIECEWISE：attention 以外的段各自成图\n每段一个 batch descriptor", "cw"), step=2)
    notes = ["上游决定何时用哪种模式与分桶；vllm_ascend 提供 ACLGraphWrapper 负责捕获与回放",
             "注意力后端的能力位会收窄模式：attention_v1=ALWAYS，mla_v1 / sfa_v1=UNIFORM_BATCH",
             "有任务句柄的 FULL 图必须先更新 attention 参数，否则第 i 步的参数会被第 i-1 步回放看到",
             "同一 wrapper 在调试模式下会断言回放时输入张量地址与捕获时一致"]
    for i, s in enumerate(notes):
        f.add(text(16, 282 + i * 22, s, "ts td"), step=3 + i)
    f.save(OUT, anim=True)


@fig
def graph_replay():
    f = Fig("ascend-graph-replay", 720, 300, "全图回放时的 host 侧参数刷新与排序")
    f.add(text(14, 64, "Host", "ts tb"), step=0)
    f.add(text(14, 118, "update stream", "ts tb"), step=0)
    f.add(text(14, 172, "replay stream", "ts tb"), step=0)
    f.add(bx(110, 44, 180, 32, "resolve_tasks()", "cb"), step=1)
    f.add(bx(300, 44, 280, 32, "graph_task_update_begin / end", "cw"), step=1)
    f.add(bx(300, 98, 280, 32, "刷新 attention 长度 / 块表", "ca"), step=2)
    f.add(bx(110, 152, 470, 32, "图回放：设备连续执行", "ca"), step=3)
    f.add(line(608, 58, 608, 156, "lnd"), step=4)
    f.add(text(614, 110, "ExternalEvent", "ts td"), step=4)
    notes = ["顺序要求：本步的参数刷新不能越过上一步的回放，也不能被本步回放抢先，否则长度错位 → 算错或卡死。",
             "ACLGraphWrapper 在 FULL 回放前先 current_stream().synchronize()；EAGLE 草稿那一路不需要。",
             "可选的 enable_enpu 用 update_stream 显式排序（update→replay 或 replay→update）。"]
    for i, s in enumerate(notes):
        f.add(text(16, 214 + i * 24, s, "ts td"), step=5 + i)
    f.save(OUT, anim=True)


@fig
def graph_memory():
    f = Fig("ascend-graph-memory", 720, 330, "64 GiB 卡上的一次启动分配（示例：8B 模型、block=128）")
    f.add(text(18, 24, "预算 64 × 0.92 = 58.88 GiB：先扣权重与峰值，再扣图池，剩下才是 KV", "ts tb"), step=0)
    scale = 600 / 58.88
    x = 40.0
    segs = [(14.9, "cb"), (8.0, "cw"), (35.98, "ca")]
    for v, cls in segs:
        w = v * scale
        f.add(rect(x, 46, w, 40, cls, 3), step=1)
        x += w
    f.add(text(40, 76, "权重 14.9", "ts tb"), step=1)
    f.add(text(240, 76, "激活+图池 8.0", "ts tb"), step=1)
    f.add(text(400, 76, "KV 35.98 GiB", "ts tb"), step=1)
    notes = ["KV = 35.98 GiB ÷ 每块 16 MiB ≈ 2302 块 ≈ 29.5 万 token（block=128，32 层 / 8 头 / 头维 128）。",
             "换回 block=64：每块 8 MiB，块数约 4604，token 容量不变，但块表长度与碎片行为不同。",
             "图池与捕获缓冲随 capture_size 增长；updatable graph 只是少拷贝，不是不占显存。",
             "碎片控制：PYTORCH_NPU_ALLOC_CONF=expandable_segments:True 或 max_split_size_mb；sleep mode 走 CaMem。",
             "口诀：KV 容量是量出来的不是配出来的；预算不够先查被权重、图池还是碎片占了。"]
    for i, s in enumerate(notes):
        f.add(text(16, 128 + i * 30, s, "ts td"), step=2 + i)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- ascend-quant

def snr_experiment():
    """与 ascend-quant 页代码块同一份实验：纯 Python、固定种子。"""
    import math
    import random

    random.seed(7)
    rows, cols = 24, 512
    x = [[random.gauss(0.0, 1.0) for _ in range(cols)] for _ in range(12)]
    big = [[v * 40 if j == 0 else v for j, v in enumerate(row)] for row in x]

    def qt(t):
        s = max(abs(v) for row in t for v in row) / 127.0
        return [[round(v / s) * s for v in row] for row in t]

    def qtok(t):
        out = []
        for row in t:
            s = max(abs(v) for v in row) / 127.0
            out.append([round(v / s) * s for v in row])
        return out

    def snr(a, b):
        num = sum(v * v for row in a for v in row)
        den = sum((v - w) ** 2 for ra, rb in zip(a, b) for v, w in zip(ra, rb))
        return 10 * math.log10(num / den)

    return [("per-tensor，正态", snr(x, qt(x))), ("per-token，正态", snr(x, qtok(x))),
            ("per-tensor，含离群列", snr(big, qt(big))), ("per-token，含离群列", snr(big, qtok(big)))]


@fig
def quant_paths():
    f = Fig("ascend-quant-paths", 720, 314, "三条量化来路：ModelSlim、LLM-Compressor 与原生 FP8")
    f.add(text(18, 24, "量化模型怎么进来：先看 checkpoint 里写了什么", "ts tb"), step=0)
    top = [(12, "ModelSlim\n含逐权重量化说明 JSON", "cb"),
           (248, "LLM-Compressor\ncompressed-tensors 格式", "cb"),
           (484, "原生 FP8 checkpoint\nweight_block_size [128,128]", "cw")]
    for x, lab, cls in top:
        f.add(bx(x, 42, 224, 54, lab, cls), step=1)
    for i, x in enumerate((124, 360, 596)):
        f.add(arrow(x, 98, x, 124, "ascend-quant-paths", "i"), step=2)
    mid = [(12, "AscendModelSlimConfig\n--quantization ascend", "ca"),
           (248, "CompressedTensorsConfig\n自动识别", "ca"),
           (484, "fp8_mode：mxfp8 / native\n仅 950PR & 950DT", "ca")]
    for x, lab, cls in mid:
        f.add(bx(x, 126, 224, 54, lab, cls), step=2)
    f.add(bx(60, 204, 600, 36, "AscendLinearMethod / AscendFusedMoEMethod → NPU 上的量化 matmul", "c0"), step=3)
    notes = ["识别入口：maybe_auto_detect_quantization() 在平台配置阶段跑，按 config.json 的 quant_method 选路径。",
             "ModelSlim 的说明文件逐权重声明 FLOAT / W8A8 / W8A8_DYNAMIC / W4A8_DYNAMIC；融合映射在 modelslim_config.py。",
             "A2 / A3 与 300I Duo 没有 FP8 matmul：原生 FP8 checkpoint 会被启动期拒绝，请改用 BF16 或重做量化。"]
    for i, s in enumerate(notes):
        f.add(text(16, 262 + i * 20, s, "ts td"), step=4 + i)
    f.save(OUT, anim=True)


@fig
def quant_flow():
    f = Fig("ascend-quant-flow", 720, 300, "量化方法的三个钩子：建权重、后处理、前向")
    f.add(text(18, 24, "vLLM 的量化接口只有三步，昇腾要补的是「布局」与「融合算子」", "ts tb"), step=0)
    steps = [(16, "① create_weights\n建 weight / scale / offset", "cb"),
             (255, "② process_weights_\nafter_loading\n转 FRACTAL_NZ、预计算 scale", "cw"),
             (494, "③ apply\n激活量化 + matmul", "ca")]
    for x, lab, cls in steps:
        f.add(bx(x, 46, 210, 62, lab, cls), step=1)
    for x in (230, 469):
        f.add(arrow(x, 77, x + 20, 77, "ascend-quant-flow", "i"), step=1)
    notes = ["为什么 FRACTAL_NZ：Cube 单元吃分形布局，npu_format_cast 把权重从 ND 转过去，C0 随 dtype 而变。",
             "反例提醒：任何重建权重的地方（EPLB 搬家、权重切换）必须重复同样的 cast，否则 copy_ 会拒绝。",
             "静态量化：激活 scale 启动期算好（W8A8）；动态量化：每个 token 现算（W8A8_DYNAMIC / W4A8_DYNAMIC）。",
             "代价：启动时转换与额外 scale 读取；收益：Cube 用 INT8/FP8 算，权重带宽同步下降。"]
    for i, s in enumerate(notes):
        f.add(text(16, 140 + i * 28, s, "ts td"), step=2 + i)
    f.save(OUT, anim=True)


@fig
def quant_snr():
    data = snr_experiment()
    f = Fig("ascend-quant-snr", 720, 340, "逐张量 vs 逐 token 的 int8 量化信噪比")
    f.add(text(18, 26, "对称 int8 量化：12 行 × 512 列张量；含离群那组把第 0 列乘 40", "ts tb"), step=0)
    for i, (name, v) in enumerate(data):
        y = 56 + i * 44
        f.add(text(206, y + 18, name, "ts td", "e"), step=1 + i)
        w = max(0.0, v) / 40 * 360
        f.add(rect(216, y, w, 26, "cw" if i == 0 else ("ca" if i == 3 else "cb"), 3), step=1 + i)
        f.add(text(216 + w + 8, y + 18, f"{v:.1f} dB", "ts tb"), step=1 + i)
    notes = ["正态下 per-tensor 与 per-token 差距不大；加上一列离群值，per-tensor 的信噪比直接塌掉。",
             "这正是 W8A8_DYNAMIC / W4A8_DYNAMIC 默认动态量化的原因：scale 按 token 现算，离群只伤那一行。",
             "代价：每 token 多一次规约；静态 per-tensor 更快，但要校准集，且怕离群值。",
             "这只量了线性层权重这一角：端到端精度还要过注意力、MoE、KV 量化与图模式这道关。"]
    for i, s in enumerate(notes):
        f.add(text(16, 250 + i * 22, s, "ts td"), step=5 + i)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- ascend-pd

@fig
def pd_pull():
    f = Fig("ascend-pd-pull", 720, 350, "MooncakeConnectorV1 的拉取时序：P 先算，D 后拉")
    f.add(text(18, 24, "P 只做预填充、挂住 KV；D 把 KV 拉过来再解码", "ts tb"), step=0)
    steps = ["① Proxy → P\ndo_remote_decode=true\nmax_tokens=1", "② P 预填充完成\n挂住 KV 不释放\n回传 remote_block_ids",
             "③ Proxy → D\ndo_remote_prefill=true\n+ remote 元数据", "④ D：WAITING_FOR_REMOTE_KVS\n先预分配块",
             "⑤ D 拉取 KV\nkv_connector_no_forward", "⑥ D 通知 P 释放\n开始解码"]
    for i, s in enumerate(steps):
        row, col = divmod(i, 3)
        f.add(bx(12 + col * 236, 44 + row * 96, 220, 64, s, "ca" if i >= 3 else "cb"), step=1 + i)
    notes = ["P 侧：request_finished 把 KV 释放推迟；超时由 VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT 兜底（默认 480 s）。",
             "D 侧：KV 到齐之前不算新 token；拉取走 worker 侧连接器，调度仍由上游 scheduler 驱动。",
             "元数据：remote_block_ids / remote_host / remote_port / remote_engine_id / remote_request_id。",
             "失败模式：D 挂了，P 的显存要挂到超时——超时越长，P 被占的显存越久。"]
    for i, s in enumerate(notes):
        f.add(text(16, 250 + i * 24, s, "ts td"), step=7 + i)
    f.save(OUT, anim=True)


@fig
def pd_push():
    f = Fig("ascend-pd-push", 720, 330, "逐层推（layerwise push）：每算完一层就发一层")
    f.add(text(18, 24, "推模式把域名翻译反过来：D 先到，P 被 metaserver 叫来算", "ts tb"), step=0)
    steps = ["① Proxy → D\ndo_remote_prefill\n+ metaserver 地址", "② D → metaserver\n排队等 KV",
             "③ metaserver → P\ndo_remote_decode", "④ P 逐层 push\n算完一层发一层",
             "⑤ P 释放请求\n通知 D 可以开始", "⑥ D 解码并回传"]
    for i, s in enumerate(steps):
        row, col = divmod(i, 3)
        f.add(bx(12 + col * 236, 44 + row * 92, 220, 62, s, "ca" if i in (3, 4) else "cb"), step=1 + i)
    notes = ["重叠点：第 L 层一算完就发，D 收到第 L 层即可做第 L 层 attention，不必等整段 KV。",
             "配套开关：use_layerwise=true；layerwise_prefetch_layers 控制预取深度；混合模型按 cache group 提交。",
             "代价：P 与 D 必须同时在位（P 要等 D 消费），控制面多一个 metaserver 端口。",
             "SFA / DeepSeek-V4 这类压缩 KV：直接搬打包好的 C8 主缓存，不做二次 INT8 量化。"]
    for i, s in enumerate(notes):
        f.add(text(16, 234 + i * 24, s, "ts td"), step=7 + i)
    f.save(OUT, anim=True)


@fig
def pd_transport():
    f = Fig("ascend-pd-transport", 720, 320, "一次 KV 传输要多久：链路带宽 vs 字节数")
    f.add(text(18, 24, "4096 token 的 KV = 512 MiB：走 HCCS 是毫秒级，走 200GE 是几十毫秒级", "ts tb"), step=0)
    kv_mb = 512 * 1024 ** 2 / 1e6
    rows = [("A3 HCCS · 784 GB/s", 784.0), ("A2 HCCS · 392 GB/s", 392.0),
            ("RoCE 400GE · 50 GB/s", 50.0), ("RoCE 200GE · 25 GB/s", 25.0)]
    for i, (name, bw) in enumerate(rows):
        t_ms = kv_mb / bw
        y = 54 + i * 44
        f.add(text(16, y + 18, name, "ts td"), step=i)
        w = t_ms / 22 * 340
        f.add(rect(212, y, w, 26, "ca" if i < 2 else "cw", 3), step=i)
        f.add(text(212 + w + 8, y + 18, f"{t_ms:.1f} ms", "ts tb"), step=i)
    notes = ["口径：32 层、8 KV 头、头维 128、FP16 KV → 128 KiB/token，4096 token 共 512 MiB。",
             "对照：一步 decode 是几十毫秒量级；跨机 200GE 传一次 KV 与几十步解码同量级。",
             "带宽按规格换算（GB/s = Gb/s ÷ 8）；有效带宽受拓扑、并发与协议开销影响，必须实测。",
             "机内 P/D 走 HCCS，跨机走 RoCE，950 超节点走灵衢，域内不再过 200/400GE 那一档。"]
    for i, s in enumerate(notes):
        f.add(text(16, 240 + i * 20, s, "ts td"), step=5 + i)
    f.save(OUT, anim=True)


@fig
def pd_connectors():
    f = Fig("ascend-pd-connectors", 720, 340, "vllm-ascend 注册的 KV 连接器家族")
    f.add(text(18, 22, "register_connector() 一个入口，四类用途", "ts tb"), step=0)
    groups = [
        (14, 36, "点对点 KV（P↔D）", ["MooncakeConnectorV1（D 拉）", "MooncakeConnectorV2 / Push（逐层推）",
                                 "MooncakeLayerwiseConnector", "MooncakeD2RHConnectorV1（先落 host）"]),
        (366, 36, "池化 KV（跨请求复用）", ["AscendStoreConnector（mooncake 等三后端）",
                                    "MooncakeConnectorStoreV1", "LayerwisePoolConnector",
                                    "LMCacheMPConnector（vLLM 内置）"]),
        (14, 186, "卸载与稀疏 KV", ["OffloadingConnector（worker 侧改 NPU 版）", "PreemptOffloadConnector",
                               "HiSparseConnector", "UCMConnector"]),
        (366, 186, "组合与其它", ["MultiConnector → AscendMultiConnector", "weight_transfer / EC 连接器",
                              "SfaRemoteD2HConnector", "注册入口：vllm_ascend.distributed.kv_transfer"]),
    ]
    for gx, gy, title, items in groups:
        f.add(frame(gx, gy, 340, 136, title), step=1)
        for i, s in enumerate(items):
            f.add(text(gx + 12, gy + 42 + i * 22, s, "ts td"), step=2 + i)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- ascend-tuning

@fig
def tuning_symptoms():
    f = Fig("ascend-tuning-symptoms", 720, 348, "症状 → 根因 → 先看哪里")
    f.add(text(24, 38, "症状", "ts tb"), step=0)
    f.add(text(254, 38, "根因", "ts tb"), step=0)
    f.add(text(458, 38, "先看哪里 / 怎么动手", "ts tb"), step=0)
    rows = [("TPOT 随并发陡增 10–100 ms", "抢占（KV 用满）", "查 KV usage 日志；降 max_num_seqs"),
            ("graph 捕获报 207008", "流资源耗尽", "降 cudagraph_capture_sizes；换 FULL"),
            ("首 token 后报 207001", "host 锁页内存不足", "查容器内存与 pin memory 配置"),
            ("MLA + 图模式报 EZ9999", "头数比不在 {32,64,128}", "改 TP，或退回 eager / PIECEWISE"),
            ("共享长前缀命中率低", "混合 GDN/KDA 缺状态检查点", "--prefix-cache-retention-interval None")]
    for i, (a, b, c) in enumerate(rows):
        y = 50 + i * 56
        f.add(bx(12, y, 222, 46, a, "cb"), step=1 + i)
        f.add(bx(242, y, 196, 46, b, "cw"), step=1 + i)
        f.add(bx(446, y, 266, 46, c, "ca"), step=1 + i)
    f.save(OUT, anim=True)


@fig
def tuning_migrate():
    f = Fig("ascend-tuning-migrate", 720, 344, "从 GPU 迁到昇腾的四层检查清单")
    f.add(text(18, 22, "按顺序过四关，每关都能独立验证", "ts tb"), step=0)
    layers = [(34, "① 环境层", "HDK / driver / CANN / torch_npu 与 vllm-ascend 对齐；dev build 用 VLLM_VERSION 校正"),
              (106, "② 模型与精度", "量化 checkpoint 用 ModelSlim 或 LLM-Compressor 重做；原生 FP8 只在有 FP8 matmul 的卡直接服务"),
              (178, "③ 启动参数", "--quantization ascend；block_size 默认 128；多数环境变量已迁到 --additional-config"),
              (250, "④ 验收", "同分桶、同长度分布、同并发比 TTFT / ITL / 吞吐；先贪心对齐输出，再开图与量化")]
    for y, title, body in layers:
        f.add(frame(14, y, 692, 64, title), step=1)
        f.add(text(28, y + 42, body, "ts td"), step=2)
    f.save(OUT, anim=True)


@fig
def tuning_compare():
    f = Fig("ascend-tuning-compare", 720, 300, "性能对比的六个同口径条件")
    f.add(text(18, 24, "两张表的加速比能不能比，先核对这六项", "ts tb"), step=0)
    items = ["同模型与同 revision", "同精度与同量化格式", "同输入 / 输出长度分布",
             "同并发或同 QPS 曲线", "同 TP/PP 与卡数", "同图模式与阶段（prefill / decode）"]
    for i, s in enumerate(items):
        row, col = divmod(i, 2)
        f.add(bx(14 + col * 360, 46 + row * 48, 330, 36, s, "cb"), step=1 + i)
    notes = ["读对比表先问三件事：哪张卡、什么精度、什么负载；缺一条的加速比都不能比。",
             "别只看吞吐：TPOT 陡增往往是抢占；看 P99 的 ITL 与 goodput（满足 SLO 的 token/s）。",
             "昇腾的块大小 128、量化组合（W8A8 / W4A8 / MXFP4）、图模式开关都会改结果，报告里要写清。"]
    for i, s in enumerate(notes):
        f.add(text(16, 214 + i * 26, s, "ts td"), step=7 + i)
    f.save(OUT, anim=True)


# === END OF FIGURES ===


def main():
    for fn in FIGS:
        fn()
    print(f"wrote {len(FIGS)} figures to {OUT}")


if __name__ == "__main__":
    main()
