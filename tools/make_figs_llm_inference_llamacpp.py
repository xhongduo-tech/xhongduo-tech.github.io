#!/usr/bin/env python3
"""「llama.cpp：端侧与 CPU 推理」组插图：ggml / gguf / quantization-families / cpu-path /
gpu-backends / llama-server / llama-spec / llama-vs-vllm。

用法：python tools/make_figs_llm_inference_llamacpp.py
输出：content/projects/topics/llm-inference/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (A, Fig, arrow, axes, bar, box, bracket, curve, dot, elbow,  # noqa: E402
                           frame, legend, line, lines, polyline, rect, text, tw, wrapped)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "llm-inference" / "figs"


def fit(s: str, max_px: float, size: float = 11.5) -> str:
    if tw(s, size) > max_px + 0.5:
        raise ValueError(f"text too wide ({tw(s, size):.0f} > {max_px:.0f}): {s}")
    return s


def chip(x, y, w, h, label, cls="c0", size=11.5):
    rows = label.split("\n")
    lh = size + 3
    out = [rect(x, y, w, h, cls, 4)]
    y0 = y + (h - len(rows) * lh) / 2 + size - 1
    for i, r in enumerate(rows):
        out.append(text(x + w / 2, y0 + i * lh, fit(r, w - 8, size), "ts tb", "m"))
    return "".join(out)


def bx(x, y, w, h, label, cls="c0", sub=None, size=13.0, lcls="tb"):
    rows = label.split("\n")
    for r in rows:
        fit(r, w - 10, 11.5 if "ts" in lcls.split() else size)
    if sub:
        fit(sub, w - 6, 11.5)
    return box(x, y, w, h, label, cls, sub=sub, size=size, label_cls=lcls)


def note(x, y, s, max_px=680, cls="ts td", lh=15):
    return wrapped(x, y, s, max_px, cls, "", lh)


# ---------------------------------------------------------------- ggml

def ggml_tensor_layout():
    f = Fig("ggml-tensor-layout", 720, 350, "ggml_tensor 的字段与一个 Q4_K 块的字节构成")
    f.add(text(20, 26, "ggml_tensor：类型、形状、步长、算子、数据指针，五个字段说清一个张量", "tb"))
    f.add(frame(20, 44, 330, 214, "结构体字段（ggml/include/ggml.h:521）"))
    rows = [
        "type = q4_K：块大小 256 个权重",
        "ne[0..3] = {4096, 4096, 1, 1}",
        "nb[0] = 144 B（一个块的字节数）",
        "nb[1] = 144 × 4096/256 = 2304 B",
        "nb[2] = nb[1] × 4096 = 9437184 B",
        "op = GGML_OP_MUL_MAT",
        "data → 缓冲区；src[10] 指向上游",
    ]
    f.add(lines(34, 84, rows, "ts td", "", 20))
    f.add(frame(370, 44, 330, 214, "block_q4_K：144 B 装 256 个权重"))
    seg = [
        (80, "d  2 B：super-block 缩放，fp16", "cw"),
        (110, "dmin  2 B：super-block 最小偏移，fp16", "cp"),
        (140, "scales 12 B：8 组 scale 与 min，各 6 bit", "cb"),
        (170, "qs 128 B：256 个 4-bit 值，每字节两个", "ca"),
    ]
    for y, lab, cls in seg:
        f.add(rect(382, y, 306, 22, cls, 3))
        f.add(text(535, y + 15.5, fit(lab, 296, 11.5), "ts tb", "m"))
    f.add(text(382, 214, "2 + 2 + 12 + 128 = 144 B", "ts tb"))
    f.add(text(688, 214, "144×8÷256 = 4.5 bit/权重", "ts td", "e"))
    f.add(text(20, 288, "行内 4096 个权重 = 4096/256 = 16 个块 = 16 × 144 = 2304 B；整行 4096 行的矩阵 = 2304 × 4096 B ≈ 9.0 MiB。", "ts td"))
    f.add(text(20, 314, "量化张量的元素下标先除块大小：第 j 个元素落在第 j//256 个块里，块内偏移 j%256。", "ts td"))
    f.add(text(20, 340, "ne 是元素个数，nb 是字节步长；量化只改「一个元素多大」，不改变 nn 维度的语义。", "ts td"))
    f.save(OUT)


def ggml_graph_build():
    f = Fig("ggml-graph-build", 720, 380, "从张量表达式到 ggml_cgraph，再到后端切分")
    f.add(text(20, 26, "建图只收集节点与边；真正的分派、内存分配和计算都交给调度器", "tb"), step=0)
    chain = [("RMS_NORM", "c0"), ("MUL_MAT", "cw"), ("ROPE", "c0"), ("ADD", "c0")]
    for i, (name, cls) in enumerate(chain):
        x = 20 + i * 164
        f.add(bx(x, 48, 140, 40, name, cls), step=1)
        if i:
            f.add(arrow(x - 22, 68, x - 2, 68, "ggml-graph-build", "i"), step=1)
    f.add(text(20, 112, "内存里的权重 w 与输入 x 是叶子（leaf）；RMS_NORM 以后每个框是一个 ggml_tensor 节点。", "ts td"), step=2)
    f.add(arrow(360, 120, 360, 148, "ggml-graph-build", "b"), step=2)
    f.add(text(372, 140, "ggml_build_forward_expand(graph, out)", "ts tb"), step=2)
    f.add(frame(20, 152, 680, 74, "ggml_cgraph（ggml-impl.h:384）"))
    f.add(text(34, 190, "nodes[]：按拓扑序存放可执行节点，去重靠 visited 哈希表（ngml 同名节点只进一次）".replace("ngml 同名", "同名"), "ts td"), step=3)
    f.add(text(34, 213, "leafs[]：权重与输入张量；同一张图按 ubatch 形状重建，结构随 batch 改变。", "ts td"), step=3)
    f.add(text(20, 248, "调度器把节点切到不同后端：", "ts tb"), step=4)
    f.add(frame(20, 258, 330, 76, "split 0 → CUDA（GPU）"))
    f.add(chip(34, 296, 136, 26, "MUL_MAT", "cw"), step=5)
    f.add(chip(180, 296, 136, 26, "ROPE", "cw"), step=5)
    f.add(frame(370, 258, 330, 76, "split 1 → CPU"))
    f.add(chip(384, 296, 136, 26, "RMS_NORM", "cb"), step=5)
    f.add(chip(530, 296, 136, 26, "ADD", "cb"), step=5)
    f.add(arrow(354, 326, 366, 326, "ggml-graph-build", "w"), step=6)
    f.add(text(360, 350, "跨 split 边界自动插入拷贝", "ts td", "m"), step=6)
    f.add(text(20, 368, "ggml_backend_sched_alloc_graph() 负责分配，ggml_backend_sched_graph_compute_async() 负责提交。", "ts td"), step=6)
    f.save(OUT, anim=True)


def ggml_backend_sched():
    f = Fig("ggml-backend-sched", 720, 310, "一张图在调度器里的五步生命周期")
    f.add(text(20, 26, "同一套图接口，换后端只换注册表；调度器负责切分、分配与异步提交", "tb"), step=0)
    stages = [
        ("建图", "cb", "每 ubatch 重建；节点形状由当前 batch 决定"),
        ("切分", "cw", "按 supports_op 判设备；跨设备边界插入拷贝"),
        ("分配", "cp", "按 split 分配 buffer；首次或结构变化时重做"),
        ("计算", "ca", "各后端异步提交，按依赖等待"),
        ("读回", "c0", "取 logits / 采样结果，进入下一步"),
    ]
    for i, (name, cls, desc) in enumerate(stages):
        x = 14 + i * 142
        f.add(bx(x, 50, 126, 46, name, cls), step=1 + i)
        if i:
            f.add(arrow(x - 14, 73, x - 2, 73, "ggml-backend-sched", "i"), step=1 + i)
        f.add(wrapped(x + 63, 122, desc, 122, "ts td", "m"), step=1 + i)
    f.add(frame(20, 190, 680, 96, "调度器关心的三个接口"))
    f.add(text(34, 226, "ggml_backend_dev_supports_op(dev, op) → 这个节点归谁算", "ts td"), step=7)
    f.add(text(34, 248, "ggml_backend_buffer_type_t → 张量放哪种内存（设备显存 / 主机内存 / 重排缓冲）", "ts td"), step=7)
    f.add(text(34, 270, "ggml_backend_sched_graph_compute_async() → 提交执行（llama-context.cpp:3549）", "ts td"), step=7)
    f.add(text(20, 300, "后端注册见 ggml/src/ggml-backend-reg.cpp:125-179；动态库加载走 ggml_backend_load_all()。", "ts td"), step=8)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- gguf

def gguf_layout():
    f = Fig("gguf-layout", 720, 400, "GGUF v3 文件布局与 32 字节对齐")
    f.add(text(20, 26, "GGUF v3：头部 → 键值元数据 → 张量信息 → 对齐 → 张量数据（ggml/include/gguf.h:42-47）", "tb"))
    rows = [
        ("文件头 24 B", "magic「GGUF」4 B · version=3 4 B · n_tensors 8 B · n_kv 8 B", "cb"),
        ("键值元数据区（n_kv 条）", "每条：key 字符串 · type(u32) · value；数组再跟长度与元素", "cw"),
        ("张量信息区（n_tensors 条）", "每条：name · n_dims · ne[] · ggml type · offset(u64)", "cp"),
        ("对齐填充", "数据区偏移向上取到 general.alignment（默认 32 B）", "c0"),
        ("张量数据区", "按 offset 紧排；可直接 mmap 成只读内存，不必整块拷贝", "ca"),
    ]
    for i, (lab, sub, cls) in enumerate(rows):
        y = 46 + i * 62
        f.add(bx(20, y, 680, 52, lab, cls, sub=sub), step=i)
    f.add(text(20, 372, "读取顺序与写入一致：先 version，再 n_tensors、n_kv（ggml/src/gguf.cpp:475-523）。", "ts td"), step=5)
    f.add(text(20, 392, "每个张量的 offset 是相对数据区起点的字节偏移，必须是 alignment 的倍数。", "ts td"), step=5)
    f.save(OUT, anim=True)


def gguf_convert_flow():
    f = Fig("gguf-convert-flow", 720, 390, "从 Hugging Face 权重到量化 GGUF 的两步流程")
    f.add(text(20, 26, "转换只换容器不改数值；量化才丢精度，而且可以对同一个母本重跑不同档位", "tb"))
    steps = [
        (250, 44, "safetensors + config.json", "cb", "HF 模型目录与配置", "ts tb"),
        (250, 106, "convert_hf_to_gguf.py", "cw", "--outtype bf16 --outfile", "ts tb"),
        (250, 168, "model-bf16.gguf", "ca", "权重 + 元数据 + 分词器 + 模板", "ts tb"),
        (250, 230, "llama-quantize", "cw", "Q4_K_M --imatrix imatrix.gguf", "ts tb"),
    ]
    for i, (x, y, lab, cls, sub, lc) in enumerate(steps):
        f.add(bx(x, y, 220, 46, lab, cls, sub=sub, size=11.5, lcls=lc), step=i)
        if i < 3:
            f.add(arrow(x + 110, y + 46, x + 110, y + 58, "gguf-convert-flow", "i"), step=i + 1)
    f.add(bx(40, 230, 180, 46, "llama-imatrix", "cp", sub="校准文本 → imatrix.gguf", size=11.5, lcls="ts tb"), step=4)
    f.add(arrow(222, 253, 248, 253, "gguf-convert-flow", "w"), step=4)
    f.add(bx(490, 230, 200, 46, "model-Q4_K_M.gguf", "ca", sub="分发；llama-server mmap", size=11.5, lcls="ts tb"), step=4)
    f.add(arrow(472, 253, 488, 253, "gguf-convert-flow", "i"), step=4)
    f.add(text(20, 304, "量化档位（Q4_0、Q4_K_M、Q6_K、IQ4_XS …）与 imatrix 都在第二步决定；母本 GGUF 可以复用。", "ts td"), step=5)
    f.add(text(20, 328, "草稿模型（EAGLE-3 / DFlash / DSpark）转换时加 --target-model-dir，继承目标模型分词器与层索引。", "ts td"), step=5)
    f.add(text(20, 352, "--outtype 只提供 f32 / f16 / bf16 / q8_0 / tq1_0 / tq2_0 / auto；其余量化类型用 llama-quantize。", "ts td"), step=5)
    f.add(text(20, 376, "多片分发用 gguf-split；大端机器用 --bigendian；只导词表用 --vocab-only。", "ts td"), step=5)
    f.save(OUT, anim=True)


def gguf_selfcontained():
    f = Fig("gguf-selfcontained", 720, 330, "GGUF 自包含：权重、超参、分词器与模板在同一个文件里")
    f.add(text(20, 26, "为什么要把分词器一起放进文件：拿到模型文件就能跑，不用再配对词表与模板", "tb"))
    f.add(frame(20, 46, 320, 226, "旧格式 ggml：权重之外靠约定"))
    f.add(chip(44, 92, 272, 34, "权重张量", "ca"), step=0)
    f.add(chip(44, 136, 272, 34, "分词器：外部 vocab 文件", "c0"), step=1)
    f.add(chip(44, 180, 272, 34, "模板：命令行手填或外部文件", "c0"), step=1)
    f.add(text(44, 246, "拷走文件还要记得带上另外几个文件", "ts td"), step=1)
    f.add(frame(360, 46, 340, 226, "GGUF：一个文件四样东西"))
    f.add(chip(382, 86, 296, 32, "权重张量：块量化，可 mmap", "ca"), step=2)
    f.add(chip(382, 126, 296, 32, "超参与架构键：general.*", "cb"), step=2)
    f.add(chip(382, 166, 296, 32, "分词器数组：tokens / merges", "cw"), step=2)
    f.add(chip(382, 206, 296, 32, "聊天模板：tokenizer.chat_template", "cp"), step=2)
    f.add(text(20, 298, "代价：模板与特殊 token 随权重分发，换模板要改 GGUF 元数据（或用服务器参数覆盖）。", "ts td"), step=3)
    f.add(text(20, 322, "收益：同一份文件在 llama.cpp、llama-server、第三方运行时里行为一致，元数据可被校验。", "ts td"), step=3)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- quantization-families

def quant_block():
    f = Fig("quantization-families-block", 720, 392, "Q4_0、Q4_K 与 Q6_K 的块结构对比")
    f.add(text(20, 26, "三种块：缩放放哪、子块多细、每权重几 bit（按 ggml-common.h 结构体）", "tb"))
    # Q4_0
    f.add(text(20, 66, "Q4_0：32 个权重一块 = 18 B = 4.5 bit/权重", "ts tb"))
    f.add(chip(120, 76, 40, 28, "d", "cw"), step=0)
    f.add(chip(166, 76, 300, 28, "qs：32 个 4-bit = 16 B", "cb"), step=0)
    f.add(text(482, 95, "每 32 个权重共享 1 个 fp16 scale", "ts td"), step=0)
    # Q4_K
    f.add(text(20, 140, "Q4_K：256 个权重一块 = 144 B = 4.5 bit/权重（8 个子块 × 32）", "ts tb"))
    f.add(chip(120, 150, 32, 28, "d", "cw"), step=1)
    f.add(chip(158, 150, 40, 28, "dmin", "cp"), step=1)
    f.add(chip(204, 150, 70, 28, "scales", "c0"), step=1)
    f.add(chip(280, 150, 380, 28, "qs：256 个 4-bit = 128 B（8 个子块各 32）", "ca"), step=1)
    for i in range(1, 8):
        f.add(line(280 + i * 47.5, 150, 280 + i * 47.5, 178, "lnd"), step=1)
    f.add(text(280, 198, "每个 32 元素子块有自己的 6-bit scale 与 min；d/dmin 全块共享", "ts td"), step=1)
    # Q6_K
    f.add(text(20, 236, "Q6_K：256 个权重一块 = 210 B = 6.5625 bit/权重（16 个子块 × 16）", "ts tb"))
    f.add(chip(120, 246, 300, 28, "ql：低 4 bit = 128 B", "cb"), step=2)
    f.add(chip(426, 246, 150, 28, "qh：高 2 bit = 64 B", "c0"), step=2)
    f.add(chip(582, 246, 66, 28, "scales", "cw"), step=2)
    f.add(chip(654, 246, 34, 28, "d", "cp"), step=2)
    f.add(text(120, 294, "scales 是 16 个 int8（每 16 个权重一个），d 是 1 个 fp16；总字节 128+64+16+2 = 210", "ts td"), step=2)
    f.add(text(20, 330, "块越大，元数据越省，但一个 scale 摊到的权重更多；Q4_0 与 Q4_K 同为 4.5 bit，差在子块粒度与 min。", "ts td"), step=3)
    f.add(text(20, 354, "6-bit 打包验算：8 个 scale + 8 个 min = 16 个 6-bit = 96 bit = 12 B，正好是 uint8_t scales[12]。", "ts td"), step=3)
    f.add(text(20, 378, "Q6_K 把 6 bit 拆成 ql 128 B + qh 64 B，而不是直接 6-bit 紧排：SIMD 按 4-bit 读取更快。", "ts td"), step=3)
    f.save(OUT, anim=True)


def quant_bpw():
    f = Fig("quantization-families-bpw", 720, 380, "各量化类型的每权重比特数（由块字节数复算）")
    f.add(text(20, 26, "bpw = 块字节数 × 8 ÷ 块内权重数；数字全部由结构体字段算出", "tb"))
    items = [
        ("IQ1_S", 1.5625, "cp"), ("IQ1_M", 1.75, "cp"), ("TQ1_0", 1.6875, "cp"),
        ("IQ2_XXS", 2.0625, "cp"), ("TQ2_0", 2.0625, "cp"), ("IQ2_XS", 2.3125, "cp"),
        ("Q2_K", 2.625, "ca"), ("IQ3_XXS", 3.0625, "cp"), ("Q3_K", 3.4375, "ca"),
        ("IQ4_XS", 4.25, "cp"), ("Q4_0", 4.5, "cb"), ("Q4_K", 4.5, "ca"),
        ("Q5_K", 5.5, "ca"), ("Q6_K", 6.5625, "ca"), ("Q8_0", 8.5, "cb"), ("F16", 16.0, "c0"),
    ]
    x0, maxw = 140, 420.0
    scale = maxw / 16.0
    for i, (name, bpw, cls) in enumerate(items):
        y = 48 + i * 19
        f.add(text(52, y + 13, name, "ts tb", "e"))
        f.add(rect(x0, y, bpw * scale, 14, cls, 2))
        f.add(text(x0 + bpw * scale + 6, y + 12, f"{bpw:g}", "ts td"))
    f.add(line(x0 + 4 * scale, 44, x0 + 4 * scale, 352, "lnd"))
    f.add(line(x0 + 8 * scale, 44, x0 + 8 * scale, 352, "lnd"))
    f.add(text(x0 + 4 * scale, 366, "4 bit", "ts td", "m"))
    f.add(text(x0 + 8 * scale, 366, "8 bit", "ts td", "m"))
    f.add(text(x0 + 16 * scale, 366, "16 bit", "ts td", "m"))
    f.add(text(20, 378, "灰 = F16 基准，蓝 = 旧式 0 系列，绿 = K 系列，紫 = IQ/TQ 码本或三进制。", "ts td"))
    f.save(OUT)


def quant_imatrix():
    f = Fig("quantization-families-imatrix", 720, 310, "imatrix 怎样参与加权量化")
    f.add(text(20, 26, "imatrix：先跑一遍校准文本，记下每列权重的重要性，再让量化误差避开重要列", "tb"))
    stages = [
        ("校准文本", "cb", "wiki.train.raw 等"),
        ("逐层前向", "cp", "统计激活的平方"),
        ("重要性向量", "cw", "每个输入列一个权重"),
        ("加权量化", "ca", "最小化 Σ w·误差²"),
    ]
    for i, (name, cls, sub) in enumerate(stages):
        x = 20 + i * 172
        f.add(bx(x, 54, 150, 56, name, cls, sub=sub, size=11.5, lcls="ts tb"), step=i)
        if i:
            f.add(arrow(x - 20, 82, x - 2, 82, "quantization-families-imatrix", "i"), step=i)
    f.add(text(20, 146, "llama-imatrix 把结果存成 GGUF（--output-format gguf），作为 llama-quantize --imatrix 的输入；", "ts td"), step=4)
    f.add(text(20, 170, "量化时按列加权：weights[l] = qw[l] × √(σ² + x²)（ggml/src/ggml-quants.c:1583-1588）。", "ts td"), step=4)
    f.add(text(20, 194, "重要度高的列分到更细的 scale / min，或在混合档位（如 Q4_K_M）里升级到更高 bit 类型。", "ts td"), step=4)
    f.add(text(20, 230, "IQ 系列没有普通参考量化器（from_float_ref = NULL，ggml.c:825-888），缺 imatrix 会直接拒绝或回退。", "ts td"), step=5)
    f.add(text(20, 254, "量化后衡量：跑困惑度（perplexity），或算与高精度输出的 KL 散度（tools/quantize/README.md）。", "ts td"), step=5)
    f.add(text(20, 286, "校准集要贴近目标语料；imatrix 不是万能药，2-bit 仍会明显掉质量。", "ts td"), step=5)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- cpu-path

def cpu_simd():
    f = Fig("cpu-path-simd", 720, 350, "Q4_K 权重块与 Q8_K 激活块的 SIMD 点积")
    f.add(text(20, 26, "解码里的矩阵乘：权重块 × 激活块，整数点积后再乘回浮点缩放", "tb"))
    f.add(text(20, 76, "权重 Q4_K", "ts tb"))
    f.add(text(20, 126, "激活 Q8_K", "ts tb"))
    for i in range(8):
        x = 110 + i * 72
        f.add(chip(x, 54, 66, 34, "32×4b", "ca"))
        f.add(chip(x, 104, 66, 34, "32×8b", "cw"))
    f.add(arrow(360, 142, 360, 158, "cpu-path-simd", "i"))
    f.add(bx(60, 162, 600, 38, "8 个子块各自做 32 个 int8 乘加 → 乘 (d×sc)×d_act 累加到 float", "cb", size=11.5, lcls="ts tb"))
    f.add(text(20, 232, "AVX2 寄存器 256 bit = 32 个 int8，正好对齐 Q4_K 的一个 32 元素子块；更宽向量一次跑多个子块。", "ts td"))
    f.add(text(20, 258, "实现分散在 ggml-cpu/arch/x86/quants.c 与 arch/arm/quants.c：同一个 ggml_vec_dot_q4_K_q8_K 按架构分派。", "ts td"))
    f.add(text(20, 284, "编译时开 GGML_NATIVE，或运行期用 ggml_cpu_has_avx2() 等能力查询（ggml-cpu.h:81-110）选择变体。", "ts td"))
    f.add(text(20, 310, "没有 SIMD 时走 generic 路径（arch-fallback.h），数值一致但慢一个量级（量级估计）。", "ts td"))
    f.add(text(20, 336, "激活量化成 q8_K / q8_0 是同一思路：用整数乘加换吞吐，缩放留在块头里。", "ts td"))
    f.save(OUT)


def cpu_threads():
    f = Fig("cpu-path-threads", 720, 360, "线程按行切分算子，但速度受内存带宽封顶")
    f.add(text(20, 26, "多线程能做的是把一趟矩阵乘按行切开；进不去的是内存带宽", "tb"))
    f.add(frame(20, 44, 330, 204, "线程数与解码速度（示意，非实测）"))
    x0, y0, w, h = 66, 86, 250, 118
    f.add(axes(x0, y0, w, h, xticks=[(0, "1"), (0.25, "2"), (0.5, "4"), (0.75, "8"), (1, "16")],
               yticks=[(0.0, "0"), (0.5, "半"), (1.0, "上限")]))
    f.add(text(x0 + w / 2, y0 + h + 38, "线程数 -t", "ts td", "m"))
    pts = []
    for i in range(5):
        t = 1 + 1.75 * (1 - math.exp(-i * 1.1))
        pts.append((x0 + i / 4 * w, y0 + h - t / 2.75 * h))
    f.add(polyline(pts, "va"))
    ycap = y0 + h - 2.1 / 2.75 * h
    f.add(line(x0, ycap, x0 + w, ycap, "lnd"))
    f.add(text(x0 + w - 2, ycap - 6, "内存带宽上限", "ts td", "e"))
    f.add(frame(370, 44, 330, 204, "一个 mul_mat 节点内：按行切块"))
    for i in range(4):
        y = 86 + i * 32
        f.add(chip(384, y, 300, 26, f"线程 {i}：行 {i}024 – {i}023" if i else "线程 0：行 0 – 1023", "cb" if i % 2 == 0 else "cw"))
    f.add(line(384, 218, 684, 218, "lnd"))
    f.add(text(534, 236, "节点末尾 barrier，再进入下一节点", "ts td", "m"))
    f.add(text(20, 278, "解码是带宽受限的：线程越多，越是在抢同一条内存通道，曲线很快变平；常见取物理核数或略少。", "ts td"))
    f.add(text(20, 304, "prompt 处理更偏算力受限，可用 -tb 单独设线程数；llama-bench -t 1,2,4,8 能量出本机拐点。", "ts td"))
    f.add(text(20, 330, "线程按行分块在 ggml_get_n_tasks()（ggml-cpu.c:2448）决定；线程池与 barrier 见 ggml_threadpool。", "ts td"))
    f.save(OUT)


def cpu_mmap():
    f = Fig("cpu-path-mmap", 720, 404, "内存映射加载与 KV cache 量化后的体积")
    f.add(text(20, 26, "mmap 把模型文件当内存读：页按需缺页，常驻的部分留在页缓存里", "tb"))
    f.add(frame(20, 46, 180, 164, "磁盘上的 GGUF"))
    for i in range(6):
        r, c = divmod(i, 2)
        f.add(chip(38 + c * 78, 82 + r * 40, 70, 30, f"页 {i}", "cb"))
    f.add(arrow(204, 128, 240, 128, "cpu-path-mmap", "i"))
    f.add(text(222, 118, "mmap", "ts td", "m"))
    f.add(frame(244, 46, 220, 164, "进程地址空间"))
    for i in range(6):
        r, c = divmod(i, 2)
        f.add(chip(262 + c * 94, 82 + r * 40, 86, 30, f"页 {i}", "ca" if i in (0, 2) else "c0"))
    f.add(text(354, 200, "绿 = 已缺页常驻，灰 = 尚未触及", "ts td", "m"))
    f.add(frame(480, 46, 220, 164, "加载模式（llama.h:209）"))
    f.add(lines(494, 84, ["AUTO → 支持则 mmap", "MAP_POPULATE 预热", "POSIX_MADV_RANDOM 顺序读", "mlock 防换出", "lazy 模式按行按需读"], "ts td", "", 20))
    f.add(text(20, 242, "KV cache 每 token（32 层 · 8 KV 头 · 128 维）：默认 f16，可 -ctk/-ctv 换成 q8_0、q4_0 等", "ts tb"))
    kv_rows = [("f16", 128, "ca", "128 KiB / token（默认）"),
               ("q8_0", 68, "cw", "68 KiB / token（约 −47%）"),
               ("q4_0", 36, "cp", "36 KiB / token（约 −72%）")]
    for i, (name, kib, cls, lab) in enumerate(kv_rows):
        y = 260 + i * 30
        f.add(text(28, y + 15, name, "ts tb"))
        f.add(rect(92, y, kib * 2.2, 20, cls, 3))
        f.add(text(92 + kib * 2.2 + 8, y + 15, lab, "ts td"))
    f.add(text(20, 366, "V 量化必须开 Flash Attention（llama-context.cpp:680-684）；K 量化在注意力里多一次按块反量化。", "ts td"))
    f.add(text(20, 390, "首次加载延迟主要来自缺页；预热一次（--warmup）或 MAP_POPULATE 可把页换进来。", "ts td"))
    f.save(OUT)


# ---------------------------------------------------------------- gpu-backends

def gpu_map():
    f = Fig("gpu-backends-map", 720, 420, "ggml 后端按设备类型分组")
    f.add(text(20, 26, "后端注册表：同一套图接口，不同设备各自实现 buffer 与算子（ggml-backend-reg.cpp:125-179）", "tb"))
    cols = [
        (20, "GPU（独立显存）", ["CUDA / HIP", "Metal", "Vulkan", "SYCL", "OpenCL", "CANN"], "cw"),
        (252, "IGPU（共享主机内存）", ["Metal（统一内存）", "Vulkan（集显）", "OpenCL（集显）", "WebGPU（浏览器）"], "cb"),
        (484, "加速器 / 远程 / CPU", ["BLAS", "ZenDNN", "OpenVINO", "HRX", "ET", "zDNN", "Hexagon", "VirtGPU", "RPC", "CPU"], "cp"),
    ]
    for x, title, items, _ in cols:
        f.add(frame(x, 46, 216, 286, title))
        step = 23 if len(items) > 6 else 34
        h = 18 if len(items) > 6 else 26
        for i, name in enumerate(items):
            f.add(chip(x + 14, 82 + i * step, 188, h, name, "c0" if len(items) > 6 else "cb"))
    f.add(text(20, 356, "设备类型由后端声明：CPU / GPU / IGPU / ACCEL / META（ggml-backend.h:139-149）；META 用于张量并行。", "ts td"))
    f.add(text(20, 380, "编进哪些后端取决于 CMake 选项（docs/build.md）；HIP/ROCm 复用 CUDA 代码，NCCL 需编译期开启。", "ts td"))
    f.add(text(20, 404, "CLI 用 --list-devices 看设备名，--device 选设备，CUDA_VISIBLE_DEVICES 在系统层过滤。", "ts td"))
    f.save(OUT)


def gpu_offload():
    f = Fig("gpu-backends-offload", 720, 360, "层卸载：哪些层在 GPU、边界拷什么")
    f.add(text(20, 26, "n_gpu_layers 决定从哪一层开始往后放到显存；KV 跟着层走", "tb"))
    f.add(frame(20, 46, 250, 232, "CPU（系统内存）"))
    for i in range(4):
        f.add(chip(40, 84 + i * 38, 210, 30, f"层 {i}", "c0"))
    f.add(text(145, 262, "输入层始终在 CPU", "ts td", "m"))
    f.add(frame(350, 46, 350, 232, "GPU（VRAM）"))
    f.add(chip(370, 84, 310, 46, "层 4 – 层 27（24 层）", "ca"))
    f.add(chip(370, 138, 310, 38, "输出层 + lm_head", "ca"))
    f.add(chip(370, 184, 310, 38, "KV cache（随层放显存）", "cb"))
    f.add(chip(370, 230, 310, 32, "计算缓冲（激活、临时张量）", "c0"))
    f.add(elbow(272, 190, 348, 107, "gpu-backends-offload", "b", "v"))
    f.add(text(310, 166, "拷激活", "ts td", "m"))
    f.add(text(20, 300, "n_gpu_layers=-1 表示全部 n_layer_all+1 层（llama-model.cpp:2661）；具体能放几层要扣掉 KV 与计算缓冲。", "ts td"))
    f.add(text(20, 326, "全部卸载不等于最快：显存不够会压上下文或 OOM；iGPU 共享内存时，部分卸载有时更稳。", "ts td"))
    f.add(text(20, 352, "每次跨 CPU/GPU 边界只拷一行隐藏状态（4096 维 fp16 ≈ 8 KiB），真正的代价是 GPU 空等与逐层同步。", "ts td"))
    f.save(OUT)


def gpu_split():
    f = Fig("gpu-backends-split", 720, 340, "多 GPU 的三种切分方式与统一内存")
    f.add(text(20, 26, "-sm layer 是默认的流水线并行；tensor 是实验性的张量并行", "tb"))
    f.add(frame(20, 46, 216, 200, "layer（默认）：按层切"))
    f.add(chip(38, 84, 180, 36, "GPU 0：层 0–13", "cb"))
    f.add(arrow(128, 122, 128, 136, "gpu-backends-split", "i"))
    f.add(chip(38, 140, 180, 36, "GPU 1：层 14–27", "cw"))
    f.add(text(128, 202, "流水线串行，跨卡通信少", "ts td", "m"))
    f.add(text(128, 224, "KV 跟着层落盘到各卡", "ts td", "m"))
    f.add(frame(252, 46, 216, 200, "row（已弃用）"))
    f.add(rect(270, 88, 180, 30, "cb", 3))
    f.add(rect(270, 118, 180, 30, "cw", 3))
    f.add(line(270, 118, 450, 118, "lnd"))
    f.add(text(360, 108, "GPU 0 行", "ts tb", "m"))
    f.add(text(360, 138, "GPU 1 行", "ts tb", "m"))
    f.add(text(360, 202, "只切稠密权重，性能较差", "ts td", "m"))
    f.add(text(360, 224, "新部署不要再用", "ts td", "m"))
    f.add(frame(484, 46, 216, 200, "tensor（实验）：权重+KV 都切"))
    for i in range(4):
        f.add(chip(500, 84 + i * 28, 88, 22, "GPU 0", "cb"))
        f.add(chip(592, 84 + i * 28, 90, 22, "GPU 1", "cw"))
    f.add(text(592, 202, "每层有跨卡规约，需要 NCCL", "ts td", "m"))
    f.add(text(592, 224, "要求 FA on、KV 不量化", "ts td", "m"))
    f.add(text(20, 274, "统一内存（Metal / iGPU）：CPU 与 GPU 共用同一块内存，模型页可直接读，但容量要和系统、KV 分着用。", "ts td"))
    f.add(text(20, 300, "选型顺序：先看显存能不能装下（layer + 合适的 -ts），再谈延迟（tensor 需要快互联，docs/multi-gpu.md）。", "ts td"))
    f.add(text(20, 326, "row 模式与 tensor 模式都不支持全部模型架构；tensor 对不上架构会直接报错退出。", "ts td"))
    f.save(OUT)


# ---------------------------------------------------------------- llama-server

def server_slots():
    f = Fig("llama-server-slots", 720, 340, "llama-server 并发模型：线程池、队列、槽位与统一 KV")
    f.add(text(20, 26, "每个 decode 步重复：挑槽位 → 拼批 → 算一次 → 采样回传", "tb"))
    stages = [
        ("HTTP 线程", "cb", "并发收请求，默认线程数自动"),
        ("任务队列", "c0", "请求排队；按 slot_prompt_similarity 选槽"),
        ("槽位 0..3", "cp", "-np auto → 4；-cb 默认开"),
        ("common_batch", "cw", "各槽位 prompt 块 + 解码 token 合成一批"),
        ("llama_decode", "ca", "读统一 KV，采样后 SSE 流式返回"),
    ]
    for i, (name, cls, desc) in enumerate(stages):
        x = 14 + i * 142
        f.add(bx(x, 50, 126, 46, name, cls), step=i)
        if i:
            f.add(arrow(x - 14, 73, x - 2, 73, "llama-server-slots", "i"), step=i)
        f.add(wrapped(x + 63, 122, desc, 122, "ts td", "m"), step=i)
    f.add(frame(20, 190, 680, 92, "统一 KV 缓冲（--kv-unified）"))
    f.add(text(34, 226, "所有槽位共享一块 KV 池：总上下文按 -c 分配，n_ctx_slot() = llama_n_ctx_seq()，再受训练上限约束", "ts td"), step=5)
    f.add(text(34, 248, "-np auto 时默认开启 kv_unified（tools/server/server.cpp:156-159）；池满时可暂停最新请求稍后重算", "ts td"), step=5)
    f.add(text(34, 270, "不带 unified 时每个槽位拿独立的 KV 区；-np 越大，单槽可用上下文越短。", "ts td"), step=5)
    f.add(text(20, 306, "端口默认 9931（common.h:675），监听地址默认 127.0.0.1；生产请显式设置 --host 与访问控制。", "ts td"), step=6)
    f.add(text(20, 330, "监控：/slots 看每槽进度，/metrics 输出 llamacpp: 前缀的 Prometheus 指标。", "ts td"), step=6)
    f.save(OUT, anim=True)


def server_batching():
    f = Fig("llama-server-batching", 720, 350, "连续批处理：预填充分块与解码 token 混在同一个 batch")
    f.add(text(20, 26, "两个槽位、n_ubatch=512：长提示词被切块，与另一个槽位的解码 token 同批提交", "tb"))
    steps = 12
    x0, cw = 196, 42
    cells = [
        ("槽位 0（长 prompt）", 64, ["P1", "P2", "P3", "D", "D", "D", "D", "D", "D", "D", "D", "D"], ["cb"] * 3 + ["ca"] * 9),
        ("槽位 1（短请求）", 112, ["P", "D", "D", "D", "D", "D", "D", "D", "D", "D", "D", "D"], ["cb"] + ["ca"] * 11),
        ("本步 batch", 178, ["P1+P", "P2+D", "P3+D", "D+D", "D+D", "D+D", "D+D", "D+D", "D+D", "D+D", "D+D", "D+D"],
         ["cw", "cw", "cw"] + ["ca"] * 9),
    ]
    for title, y, seq, colors in cells:
        f.add(text(20, y + 18, title, "ts tb"))
        for i, (lab, cls) in enumerate(zip(seq, colors)):
            if i >= steps:
                break
            f.add(chip(x0 + i * cw, y, cw - 4, 26, lab, cls))
    f.add(text(20, 232, "P = 预填充块（每块 ≤ n_ubatch=512，common.h:490）；D = 解码 token；一个 batch 最多 n_batch=2048 个 token。", "ts td"))
    f.add(text(20, 258, "连续批处理（-cb，默认开启）：一个槽位结束就立即接下一条请求，不必等整批跑完。", "ts td"))
    f.add(text(20, 284, "槽位之间可以合批（can_batch_with）；请求结束释放 KV 与槽位，空闲槽位可被保存进提示词缓存。", "ts td"))
    f.add(text(20, 310, "update_slots()（server-context.cpp:3836）每步收集活跃槽位，按 batch 大小切分提交。", "ts td"))
    f.add(text(20, 336, "代价：prompt 块会拉高该步延迟，所以另设 -tb 线程加速预填充；交互场景可限制提示词长度。", "ts td"))
    f.save(OUT)


def server_prefix_cache():
    f = Fig("llama-server-prefix-cache", 720, 354, "多轮对话的提示词缓存复用")
    f.add(text(20, 26, "cache_prompt 默认开启：最长公共前缀的 KV 直接沿用，只算后缀", "tb"))
    scale = 0.24
    x0 = 86
    turns = [
        ("第 1 轮", [(1024, "系统 1024", "cb"), (512, "H1", "cb")], 0, 1536),
        ("第 2 轮", [(1024, "系统", "ca"), (512, "H1", "ca"), (200, "A1", "cb"), (128, "Q2", "cb")], 1536, 1864),
        ("第 3 轮", [(1024, "系统", "ca"), (512, "H1", "ca"), (200, "A1", "ca"), (128, "Q2", "ca"), (180, "A2", "cb"), (100, "Q3", "cb")],
         1864, 2144),
    ]
    for i, (name, segs, reused, total) in enumerate(turns):
        y = 64 + i * 52
        f.add(text(20, y + 19, name, "ts tb"))
        x = float(x0)
        for tok, lab, cls in segs:
            w = tok * scale
            f.add(rect(x, y, w, 28, cls, 3))
            if w > 44:
                f.add(text(x + w / 2, y + 18.5, lab, "ts tb", "m"))
            x += w
        f.add(text(x + 8, y + 19, f"共 {total} tokens", "ts td"))
    f.add(legend(86, 232, [("ca", "复用缓存（不重算）"), ("cb", "本轮新预填充")], gap=210))
    f.add(text(20, 266, "命中规则：新 prompt 与槽位里已有 token 序列求最长公共前缀（get_common_prefix，server-context.cpp:4440-4442）。", "ts td"))
    f.add(text(20, 292, "缓存保留：--cache-ram 默认 8192 MiB，空闲槽位也会存入；--cache-reuse N 允许复用非前缀的匹配块。", "ts td"))
    f.add(text(20, 318, "注意：cache_prompt 会改变批大小，不同 batch 的 logits 不一定逐位一致，因此输出可能不可复现。", "ts td"))
    f.add(text(20, 344, "多轮对话收益很大：系统提示词越长、轮数越多，新算的 token 占比越小。", "ts td"))
    f.save(OUT)


# ---------------------------------------------------------------- llama-spec

def spec_flow():
    f = Fig("llama-spec-flow", 720, 340, "投机解码：草稿、一次验证、接受与回滚")
    f.add(text(20, 26, "用便宜的方式猜 γ 个 token，再把原模型一次前向的验证结果当账本", "tb"))
    f.add(bx(20, 52, 190, 52, "草稿模型 / n-gram", "cp", sub="draft-dspark / ngram-mod", size=11.5, lcls="ts tb"), step=0)
    f.add(bx(250, 52, 260, 52, "目标模型验证 batch = γ+1", "cw", sub="一次前向算 γ+1 个位置", size=11.5, lcls="ts tb"), step=1)
    f.add(bx(550, 52, 150, 52, "接受前缀 k", "ca", sub="k 为最长匹配前缀", size=11.5, lcls="ts tb"), step=2)
    f.add(arrow(212, 78, 248, 78, "llama-spec-flow", "i"), step=1)
    f.add(arrow(512, 78, 548, 78, "llama-spec-flow", "i"), step=2)
    f.add(arrow(625, 104, 625, 148, "llama-spec-flow", "i"), step=3)
    f.add(bx(20, 150, 200, 46, "拒绝：丢弃草稿", "c0", sub="多算的部分回滚", size=11.5, lcls="ts tb"), step=3)
    f.add(bx(250, 150, 260, 46, "KV 对齐到接受位置", "cb", sub="截断或保留 seq_rm 前缀", size=11.5, lcls="ts tb"), step=3)
    f.add(bx(550, 150, 150, 46, "提交接受 token", "ca", size=11.5, lcls="ts tb"), step=3)
    f.add(arrow(548, 173, 512, 173, "llama-spec-flow", "i"), step=4)
    f.add(elbow(260, 92, 222, 172, "llama-spec-flow", "i", "v"), step=4)
    f.add(text(20, 228, "验证无损：目标模型一次前向给出每个位置的条件分布；接受与拒绝按规则写回，采样分布不变。", "ts td"), step=5)
    f.add(text(20, 254, "草稿须与目标共享词表（common_speculative_are_compatible）；EAGLE-3/DFlash/DSpark 加 --target-model-dir。", "ts td"), step=5)
    f.add(text(20, 280, "DSpark 的草稿是 DFlash 骨干加 Markov 头：整块一次出草稿，块内用上一个 token 的低秩项修正 logits。", "ts td"), step=5)
    f.add(text(20, 306, "n-gram 方案不需要第二个模型，只对重复文本（代码改写、总结、推理复述）有效。", "ts td"), step=5)
    f.add(text(20, 332, "默认 --spec-draft-n-max 3、p_split 0.1；draft-dspark 会按草稿模型训练时的块大小截断。", "ts td"), step=5)
    f.save(OUT, anim=True)


def spec_types():
    f = Fig("llama-spec-types", 720, 380, "llama.cpp 投机解码实现分类")
    f.add(text(20, 26, "--spec-type 的两大类：带草稿模型与无模型 n-gram", "tb"))
    f.add(bx(250, 40, 220, 36, "投机解码实现（--spec-type）", "c0", size=11.5, lcls="ts tb"))
    f.add(line(360, 76, 185, 100, "lnd") + line(360, 76, 545, 100, "lnd"))
    f.add(bx(20, 100, 330, 34, "带草稿模型（-md / -hfrd）", "cp", size=11.5, lcls="ts tb"))
    f.add(bx(390, 100, 310, 34, "无模型（n-gram）", "cb", size=11.5, lcls="ts tb"))
    left = ["draft-simple", "draft-eagle3", "draft-mtp", "draft-dflash", "draft-dflash2", "draft-dspark", "draft-lilicorr"]
    for i, name in enumerate(left):
        col, row = divmod(i, 4)
        x = 20 if col == 0 else 185
        y = 150 + row * 40
        f.add(chip(x, y, 155, 30, name, "cp" if name != "draft-dspark" else "ca"))
    right = ["ngram-cache", "ngram-simple", "ngram-map-k", "ngram-map-k4v", "ngram-mod"]
    for i, name in enumerate(right):
        f.add(chip(420, 150 + i * 36, 190, 28, name, "cb"))
    f.add(text(20, 324, "draft-dspark 要求草稿带 Markov 头；头不匹配时不会初始化投机解码（docs/speculative.md:79）。", "ts td"))
    f.add(text(20, 348, "draft-dflash / draft-dflash2 / draft-dspark 共享 DFlash 骨干；--spec-type 决定驱动哪个头。", "ts td"))
    f.add(text(20, 372, "ngram-mod 用一个约 16 MB 的共享哈希池，跨槽位复用；draft-mtp 读取模型自带的 NextN 头。", "ts td"))
    f.save(OUT)


def spec_speedup():
    f = Fig("llama-spec-speedup", 720, 340, "投机解码加速比与接受率、草稿成本的关系")
    f.add(text(20, 26, "加速比 = (1 + α + α² + α³) ÷ (1 + 3c)；γ=3 个草稿，α 为逐位接受率", "tb"))
    x0, y0, w, h = 70, 50, 560, 190
    f.add(axes(x0, y0, w, h, xticks=[(0, "0"), (0.25, "0.25"), (0.5, "0.5"), (0.75, "0.75"), (1, "1.0")],
               yticks=[(0, "0"), (1 / 4, "1×"), (2 / 4, "2×"), (3 / 4, "3×"), (1, "4×")]))
    f.add(text(x0 + w / 2, y0 + h + 38, "逐位接受率 α", "ts td", "m"))
    cols = [("c = 0.05（草稿很便宜）", 0.05, "va"), ("c = 0.20", 0.20, "vb"), ("c = 0.40", 0.40, "i")]
    for lab, c, cls in cols:
        pts = []
        for k in range(21):
            a = k / 20
            sp = (1 + a + a ** 2 + a ** 3) / (1 + 3 * c)
            pts.append((x0 + a * w, y0 + h - min(sp, 4.0) / 4.0 * h))
        f.add(polyline(pts, cls))
        f.add(text(pts[-1][0] - 6, pts[-1][1] - 8, lab, "ts td", "e"))
    f.add(text(20, 298, "草稿越便宜（c 小）、接受率越高（α 大），投机越值；CPU 上草稿与目标抢同一批线程，c 往往偏大。", "ts td"))
    f.add(text(20, 322, "参考实测口径：CI 在 GB10 上测得 Qwen3-4B 的 DSpark 接受率 0.3367、平均接受长度 3.3246（tests/README.md:74）。", "ts td"))
    f.save(OUT)


# ---------------------------------------------------------------- llama-vs-vllm

def vs_axis():
    f = Fig("llama-vs-vllm-axis", 720, 362, "llama.cpp 与 vLLM 的适用区域")
    f.add(text(20, 26, "选型平面：横轴并发数，纵轴从端侧到多卡服务端", "tb"))
    x0, y0, w, h = 80, 48, 560, 228
    f.add(axes(x0, y0, w, h, xticks=[(0.02, "1"), (0.22, "4"), (0.52, "16"), (0.98, "64+")],
               yticks=[(0.08, "端侧/CPU"), (0.5, "单卡 GPU"), (0.92, "多卡")]))
    f.add(text(x0 + w / 2, y0 + h + 58, "同时活跃的请求数", "ts td", "m"))
    f.add(rect(80, 170, 250, 106, "cb", 8))
    f.add(text(95, 208, "llama.cpp 主场", "ts tb"))
    f.add(lines(95, 232, ["端侧、CPU、Mac、小显存", "单用户或几个槽位", "GGUF 量化 + mmap + 多后端"], "ts td", "", 18))
    f.add(rect(384, 56, 256, 135, "ca", 8))
    f.add(text(400, 92, "vLLM 主场", "ts tb"))
    f.add(lines(400, 116, ["多用户、高吞吐、分页 KV", "前缀缓存、连续批处理", "TP/PP、多卡集群"], "ts td", "", 18))
    f.add(rect(330, 196, 160, 70, "cw", 8))
    f.add(text(410, 222, "都能做", "ts tb", "m"))
    f.add(lines(410, 244, ["看格式与运维", "GGUF vs AWQ/GPTQ/FP8"], "ts td", "m", 17))
    f.add(line(330, 48, 330, 276, "lnd"))
    f.add(text(330, 308, "并发分界（经验值，非硬线）", "ts td", "m"))
    f.add(text(20, 352, "llama-server 也能多槽位并发（默认 auto=4），vLLM 也能 batch=1；区别在吞吐优化的路线，不在单点能力。", "ts td"))
    f.save(OUT)


def vs_batch():
    f = Fig("llama-vs-vllm-batch", 720, 350, "8B Q4_K_M 在 H100 上：批大小与吞吐的带宽上限估算")
    f.add(text(20, 26, "批大小涨，每步多读的 KV 也涨：吞吐趋于平台，单用户延迟同步变差", "tb"))
    P, BW, FLOPS = 8e9, 3.35e12, 989e12
    W = P * 4.5 / 8
    kv_tok = 2 * 32 * 8 * 128 * 2
    seq = 4096

    def step_ms(b):
        return ((W + b * seq * kv_tok) / BW + 2 * P * b / FLOPS) * 1000

    bs = [1, 2, 4, 8, 16, 32, 64]
    tputs = [b / step_ms(b) * 1000 for b in bs]
    x0, y0, w, h = 70, 50, 560, 190
    f.add(axes(x0, y0, w, h, xticks=[(i / 6, str(b)) for i, b in enumerate(bs)],
               yticks=[(0, "0"), (0.5, "3k"), (1.0, "6k")]))
    f.add(text(x0 + w / 2, y0 + h + 38, "批大小 B", "ts td", "m"))
    f.add(text(20, 74, "吞吐（tok/s）", "ts td"))
    pts = [(x0 + i / 6 * w, y0 + h - t / 6000 * h) for i, t in enumerate(tputs)]
    f.add(polyline(pts, "va"))
    for i, (x, y) in enumerate(pts):
        f.add(dot(x, y, "dotc" if i else "dotc", 4))
        if i in (0, 3, 6):
            f.add(text(x, y - 12, f"{tputs[i]:.0f}", "ts ta", "m"))
    f.add(rect(80, 190, 70, 46, "cb", 5))
    f.add(text(115, 210, "单用户", "ts tb", "m"))
    f.add(text(115, 228, "看延迟", "ts td", "m"))
    f.add(rect(430, 190, 190, 46, "cw", 5))
    f.add(text(525, 210, "多用户并发", "ts tb", "m"))
    f.add(text(525, 228, "看总吞吐", "ts td", "m"))
    f.add(text(20, 300, "按带宽上限估算：权重 4.5 GB，每请求 4096 token 的 KV 0.50 GiB，H100 3.35 TB/s，算力项按 bf16 989 TFLOPS。", "ts td"))
    f.add(text(20, 324, "实际内核开销会让绝对值更低，但趋势不变：解码的杠杆是「一次读权重、多算几个 token」。", "ts td"))
    f.add(text(20, 348, "这也是 llama.cpp 与 vLLM 的分工：前者把单流做便宜，后者把大 batch 的吞吐做满。", "ts td"))
    f.save(OUT)


def vs_hybrid():
    f = Fig("llama-vs-vllm-hybrid", 720, 362, "混合部署：端侧 llama.cpp + 服务侧 vLLM")
    f.add(text(20, 26, "混合部署：按请求难度、隐私与联网状态路由，两端共享同一套约定", "tb"))
    f.add(bx(250, 44, 220, 44, "客户端 / 路由层", "c0", sub="长度、隐私、离线状态", size=11.5, lcls="ts tb"), step=0)
    f.add(elbow(300, 88, 170, 132, "llama-vs-vllm-hybrid", "b", "v"), step=1)
    f.add(elbow(420, 88, 550, 132, "llama-vs-vllm-hybrid", "i", "v"), step=1)
    f.add(bx(20, 134, 300, 86, "端侧：llama.cpp / llama-server", "cb", sub="Q4 小模型 · 离线 · 本地低延迟", size=11.5, lcls="ts tb"), step=2)
    f.add(bx(400, 134, 300, 86, "服务侧：vLLM", "ca", sub="大模型 · 多卡 · 连续批处理", size=11.5, lcls="ts tb"), step=2)
    f.add(text(170, 244, "隐私 / 超长 / 大模型", "ts td", "m"), step=3)
    f.add(text(550, 244, "兜底回退", "ts td", "m"), step=3)
    f.add(bx(110, 258, 500, 40, "共享约定：分词器、chat template、停止词、评测集", "cw", size=11.5, lcls="ts tb"), step=4)
    f.add(text(20, 322, "路由规则示例：离线或隐私数据走端侧；超过端侧上下文或需要更大模型走服务侧；服务侧失败时端侧兜底。", "ts td"), step=5)
    f.add(text(20, 346, "两端量化档位不同，输出分布会有差异：对齐验收要用同一评测集（见 decision-tree / deploy-checklist）。", "ts td"), step=5)
    f.save(OUT, anim=True)


def main():
    funcs = [
        ggml_tensor_layout, ggml_graph_build, ggml_backend_sched,
        gguf_layout, gguf_convert_flow, gguf_selfcontained,
        quant_block, quant_bpw, quant_imatrix,
        cpu_simd, cpu_threads, cpu_mmap,
        gpu_map, gpu_offload, gpu_split,
        server_slots, server_batching, server_prefix_cache,
        spec_flow, spec_types, spec_speedup,
        vs_axis, vs_batch, vs_hybrid,
    ]
    for fn in funcs:
        fn()


if __name__ == "__main__":
    main()
