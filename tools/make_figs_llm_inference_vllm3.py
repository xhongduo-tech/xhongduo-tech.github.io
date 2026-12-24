#!/usr/bin/env python3
"""「vLLM 深入（后 4 页）」插图：quantization / lora-multimodal / vllm-perf / vllm-codewalk。

用法：python tools/make_figs_llm_inference_vllm3.py
输出：content/projects/topics/llm-inference/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (Fig, arrow, badge, box, bracket, curve, frame,  # noqa: E402
                           legend, line, lines, rect, text)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "llm-inference" / "figs"


# ---------------------------------------------------------------- quantization

def quant_targets():
    f = Fig("quantization-targets", 720, 340, "三个量化对象，三个不同的目标")
    f.add(text(20, 26, "量化不是一个开关：权重、激活、KV cache 是三个对象，省的资源不一样", "tb"), step=0)
    f.add(text(30, 52, "对象", "ts td") + text(250, 52, "改的是哪本账", "ts td") + text(500, 52, "代价", "ts td"), step=0)
    rows = [
        ("权重量化 W4 / W8", "显存 ↓；解码每步读的字节 ↓", "精度损失；低比特要反量化", "ca"),
        ("激活量化 A8 (fp8)", "换算力：fp8 张量核峰值翻倍", "要动态算 scale；不是省显存", "cb"),
        ("KV cache 量化 fp8", "KV 显存 ↓；长上下文读 KV ↓", "scale 误差沿序列累积", "cw"),
    ]
    for i, (name, gain, cost, cls) in enumerate(rows):
        y = 66 + i * 72
        f.add(box(20, y, 200, 46, name, cls), step=1 + i)
        f.add(arrow(224, y + 23, 244, y + 23, "quantization-targets", "i"), step=1 + i)
        f.add(box(250, y, 228, 46, gain, "c0"), step=1 + i)
        f.add(text(496, y + 28, cost, "ts td"), step=1 + i)
    f.add(text(20, 300, "判别方法：先看 Roofline 落在斜段（带宽）还是平段（算力）——落在斜段才值得做权重量化。", "ts td"), step=5)
    f.add(text(20, 324, "KV 量化是唯一能减少「每步读 KV 字节」的手段，长上下文下比权重量化更值。", "ts td"), step=6)
    f.save(OUT, anim=True)


def quant_load_path():
    f = Fig("quantization-load-path", 720, 410, "量化模型的加载路径")
    f.add(text(20, 24, "从 config.json 到一次 kernel.apply：量化配置在哪里决定、在哪一步被固化", "tb"), step=0)
    steps = [
        ("① config.json 的 quant_method，或 --quantization", "method 决定加载器"),
        ("② get_quant_config() → QuantizationConfig.from_config()", "weight_utils.py:174"),
        ("③ layer.get_quant_method(prefix) → Linear / MoE Method", "ignored_layers 按前缀跳过"),
        ("④ create_weights()：注册打包权重与 scale 参数", "AWQ/GPTQ：int32 塞 32//bits 个"),
        ("⑤ weight_loader 读 safetensors 分片", "TP 切分在这一步完成"),
        ("⑥ process_weights_after_loading()：转置、重排、打包", "AWQ→Marlin 顺序转换"),
        ("⑦ kernel.apply(layer, x)：每次前向真正跑的内核", "Fp8LinearKernel.apply_weights"),
    ]
    for i, (name, note) in enumerate(steps):
        y = 40 + i * 50
        f.add(box(24, y, 448, 38, name, "c0" if i % 2 else "cb"), step=1 + i)
        f.add(text(484, y + 24, note, "ts td"), step=1 + i)
        if i < len(steps) - 1:
            f.add(arrow(248, y + 38, 248, y + 50, "quantization-load-path", "i"), step=2 + i)
    f.add(text(20, 398, "前 6 步只在启动时各发生一次；每次请求都跑的是第 ⑦ 步。", "ts td"), step=9)
    f.save(OUT, anim=True)


def quant_fp8_kernel():
    f = Fig("quantization-fp8-kernel", 720, 320, "FP8 线性层与 FP16 基线")
    f.add(text(20, 24, "同一层线性变换的两种走法：fp8 路径多了一步量化，换来减半的权重读取和翻倍的算力", "tb"), step=0)
    # lane 1
    f.add(text(20, 74, "fp16 基线", "ts tb"), step=0)
    f.add(box(30, 86, 90, 40, "x bf16", "cb"), step=1)
    f.add(arrow(122, 106, 148, 106, "quantization-fp8-kernel", "i"), step=1)
    f.add(box(152, 86, 150, 40, "bf16 GEMM", "c0"), step=1)
    f.add(arrow(304, 106, 330, 106, "quantization-fp8-kernel", "i"), step=1)
    f.add(box(334, 86, 90, 40, "out bf16", "ca"), step=1)
    f.add(text(440, 112, "权重 2 B/参数", "ts td"), step=1)
    # lane 2
    f.add(text(20, 178, "fp8 W8A8", "ts tb"), step=2)
    f.add(box(30, 190, 78, 44, "x bf16", "cb"), step=3)
    f.add(arrow(110, 212, 132, 212, "quantization-fp8-kernel", "i"), step=3)
    f.add(box(136, 190, 138, 44, "quant_fp8\n动态 per-token", "cw"), step=3)
    f.add(arrow(276, 212, 298, 212, "quantization-fp8-kernel", "i"), step=4)
    f.add(box(302, 190, 104, 44, "A fp8\n+ s_x", "cw"), step=4)
    f.add(arrow(408, 212, 430, 212, "quantization-fp8-kernel", "i"), step=5)
    f.add(box(434, 190, 130, 44, "scaled_mm\nfp8 × fp8", "ca"), step=5)
    f.add(arrow(566, 212, 588, 212, "quantization-fp8-kernel", "i"), step=5)
    f.add(box(592, 190, 96, 44, "out bf16", "ca"), step=5)
    f.add(box(434, 136, 130, 38, "w fp8 + s_w", "cb"), step=4)
    f.add(arrow(499, 174, 499, 188, "quantization-fp8-kernel", "i"), step=4)
    f.add(text(20, 276, "快在哪：解码带宽受限，权重从 2 B 降到 1 B（上限 2×）；预填充算力受限，fp8 张量核峰值翻倍。", "ts td"), step=6)
    f.add(text(20, 300, "代价：动态量化要一次 reduce（per-token scale）+ 额外 kernel；Marlin 等回退路径还要在加载时重排权重。", "ts td"), step=7)
    f.save(OUT, anim=True)


def quant_kv_cache():
    f = Fig("quantization-kv-cache", 720, 330, "KV cache 量化：省的是容量与 KV 读取带宽")
    f.add(text(20, 24, "KV cache 的承载与权重无关：同样的「层 × KV 头 × 头维 × 序列」字节数，fp8 直接减半", "tb"), step=0)
    f.add(text(20, 62, "bf16", "ts tb"), step=1)
    f.add(rect(70, 48, 560, 26, "cb", 3) + text(350, 66, "2 B/元素", "ts", "m"), step=1)
    f.add(text(20, 104, "fp8", "ts tb"), step=2)
    f.add(rect(70, 90, 560, 26, "c0", 3) + rect(70, 90, 280, 26, "ca", 3), step=2)
    f.add(text(210, 108, "1 B/元素", "ts", "m"), step=2)
    f.add(text(360, 108, "同样显存存 2× token，或同并发上下文 2×", "ts td"), step=2)
    f.add(text(20, 152, "写入：k = round(K / k_scale) → fp8 存入块；读取：× k_scale 还原后再做注意力", "ts td"), step=3)
    f.add(frame(20, 168, 680, 84, "scale 从哪里来"), step=4)
    f.add(text(36, 204, "checkpoint 里带了 k_scale / v_scale 就加载；没有就用 1.0，并打印 warning（vllm/.../kv_cache.py:157）", "ts td"), step=4)
    f.add(text(36, 226, "默认只支持 per-tensor scale（kv_cache.py:135）；per-token-head 动态 scale 由内核写缓存时现算", "ts td"), step=4)
    f.add(text(36, 246, "更敏感的层用 --kv-cache-dtype-skip-layers 保留原精度", "ts td"), step=5)
    f.add(text(20, 282, "代价：量化误差会累加进 softmax 输入；K 的尺度误差影响注意力分布，比 V 更敏感；未校准的 1.0 scale 常常不可用。", "ts td"), step=6)
    f.add(text(20, 306, "value_scale 与 key_scale 的差异，在不同注意力后端里落点也不一样（见 attention.py:235 对 fp8_e5m2 的特判）。", "ts td"), step=6)
    f.save(OUT, anim=True)


def quant_size_bar():
    f = Fig("quantization-size-bar", 720, 350, "70B 模型的权重与 KV 字节账")
    W = 70e9
    bf16 = W * 2 / 1024**3
    fp8 = W * 1 / 1024**3
    int4 = W * (4 + 16 / 128) / 8 / 1024**3
    kv_bf16 = 2 * 80 * 8 * 128 * 2 * 32768 / 1024**3
    kv_fp8 = kv_bf16 / 2
    f.add(text(20, 24, "70B、80 层、8 个 KV 头、头维 128：直接按字节算，不靠印象", "tb"), step=0)
    f.add(text(20, 58, "权重（70e9 参数）", "ts tb"), step=0)
    scale = 300 / bf16
    for i, (lab, v, cls) in enumerate([("bf16", bf16, "cb"), ("fp8", fp8, "ca"), ("int4 (g128)", int4, "cw")]):
        y = 70 + i * 38
        f.add(text(20, y + 18, lab, "ts td"), step=1 + i)
        f.add(rect(150, y, v * scale, 26, cls, 3), step=1 + i)
        f.add(text(158 + v * scale, y + 18, f"{v:.1f} GiB", "ts td"), step=1 + i)
    f.add(text(20, 206, "一条 32K 请求的 KV", "ts tb"), step=4)
    for i, (lab, v, cls) in enumerate([("bf16", kv_bf16, "cb"), ("fp8", kv_fp8, "ca")]):
        y = 218 + i * 38
        f.add(text(20, y + 18, lab, "ts td"), step=5 + i)
        f.add(rect(150, y, v * scale, 26, cls, 3), step=5 + i)
        f.add(text(158 + v * scale, y + 18, f"{v:.2f} GiB", "ts td"), step=5 + i)
    f.add(text(20, 308, "int4 不是 4 bit 整：每 128 个权重加一个 16-bit scale，摊到 4 + 16/128 = 4.125 bit。", "ts td"), step=7)
    f.add(text(20, 332, f"bf16 的 {bf16:.0f} GiB 连 80GB 卡都放不下；fp8 放得下但几乎不剩 KV 空间——这就是量化的出发点。", "ts td"), step=8)
    f.save(OUT, anim=True)


# ----------------------------------------------------------- lora / multimodal

def lora_layout():
    f = Fig("lora-multimodal-lora-layout", 720, 340, "多 LoRA 的权重组织")
    f.add(text(20, 24, "基座权重只有一份；每个 LoRA 是一小块 A、B，按槽位堆在同一块显存里", "tb"), step=0)
    f.add(box(20, 60, 150, 70, "基座 W\n(bf16，不动)", "cb"), step=1)
    f.add(box(210, 44, 230, 54, "lora_a_stacked", "cw", sub="(max_loras, 1, rank, input)"), step=2)
    f.add(box(210, 110, 230, 54, "lora_b_stacked", "cw", sub="(max_loras, 1, out, rank)"), step=2)
    f.add(arrow(170, 95, 206, 76, "lora-multimodal-lora-layout", "i"), step=2)
    f.add(arrow(442, 72, 476, 92, "lora-multimodal-lora-layout", "i"), step=3)
    f.add(arrow(442, 138, 476, 118, "lora-multimodal-lora-layout", "i"), step=3)
    f.add(box(480, 76, 220, 58, "y = W x + (B A x) · s", "ca"), step=3)
    f.add(text(20, 196, "每个被包裹的线性层各有一组 A/B；合并的权重按片（slice）再拆开：", "ts td"), step=4)
    f.add(box(20, 210, 210, 40, "qkv_proj：3 片 (q,k,v)", "c0"), step=4)
    f.add(box(248, 210, 210, 40, "gate_up_proj：2 片", "c0"), step=4)
    f.add(box(476, 210, 224, 40, "o_proj / down_proj：1 片", "c0"), step=4)
    f.add(text(20, 280, "算账（Llama-3-8B，32 层，hidden 4096，inter 14336，rank 16）：每层 81920×16 = 131 万参数，", "ts td"), step=5)
    f.add(text(20, 304, "全模型约 4194 万参数 ≈ 80 MiB（bf16）/ 适配器；max_loras=8 就要 640 MiB 常驻显存。", "ts td"), step=6)
    f.save(OUT, anim=True)


def lora_switch():
    f = Fig("lora-multimodal-lora-switch", 720, 350, "一次请求怎样切到自己的 LoRA")
    f.add(text(20, 24, "LoRA 不在请求里走网络：权重常驻槽位，请求只带一个 id，每步靠 token→槽位映射挑出来", "tb"), step=0)
    boxes = [
        ("请求带 lora_int_id", "LoRARequest（全局唯一 id）", "cb"),
        ("调度器组批", "同一批里可有多个适配器", "c0"),
        ("set_active_adapters()", "Worker 收到本步用到的集合", "c0"),
        ("LRU 换入 + 激活", "activate_adapter 拷到空槽", "cw"),
        ("Punica 元数据", "token_lora_mapping 长度=token 数", "cw"),
        ("shrink → expand", "两次小 GEMM 加到基座输出上", "ca"),
    ]
    for i, (t, s, cls) in enumerate(boxes):
        row, col = divmod(i, 3)
        x = 20 + col * 240
        y = 44 + row * 112
        f.add(box(x, y, 214, 62, t, cls, sub=s), step=1 + i)
        if col < 2:
            f.add(arrow(x + 218, y + 31, x + 236, y + 31, "lora-multimodal-lora-switch", "i"), step=2 + i)
    f.add(curve("M 665 110 C 665 142, 26 142, 26 152", "ln", "lora-multimodal-lora-switch", "i"), step=6)
    f.add(text(20, 288, "--max-loras 限制单批内活跃适配器数：超了要换出（换出意味着下次换入要重新拷贝 A/B）。", "ts td"), step=7)
    f.add(text(20, 312, "代价：每层多两次小 GEMM + 每步一次元数据准备（punica_gpu.py 注释里明写 gpu<->cpu 同步待优化）。", "ts td"), step=8)
    f.add(text(20, 336, "单租户只用一个适配器时，max_loras=1 也能跑；但把请求压成一批就没有 LoRA 并发收益。", "ts td"), step=8)
    f.save(OUT, anim=True)


def mm_pipeline():
    f = Fig("lora-multimodal-mm-pipeline", 720, 380, "多模态输入在同一条流水线里的位置")
    f.add(text(20, 24, "图片不变成新的请求类型：预处理在 API 进程做完，进引擎的是「占位 token + 特征」", "tb"), step=0)
    f.add(frame(20, 38, 680, 72, "API 进程：预处理与哈希"), step=1)
    f.add(lines(36, 76, ["processor 解析 → 缩放/切块 → mm_hash（内容哈希，命中缓存就不重算）",
                         "输出 mm_features（模态、identifier、mm_position 占位区间）+ 占位 token"], "ts td", ""), step=1)
    f.add(frame(20, 126, 680, 78, "引擎核心进程：预算与缓存"), step=2)
    f.add(lines(36, 164, ["scheduler 在 encoder 预算内把 scheduled_encoder_inputs 放进本步",
                         "EncoderCacheManager 按 mm_hash 判命中；容量 encoder_cache_size，超出按 LRU 淘汰",
                         "disable_chunked_mm_input：一张图的 token 不被 chunked prefill 切开"], "ts td", ""), step=2)
    f.add(frame(20, 220, 680, 78, "Worker：视觉塔与拼接"), step=3)
    f.add(lines(36, 258, ["只对未命中的项跑视觉塔；embedding 写进 encoder cache（显存，从 KV 池抢）",
                         "LM 前向把占位位置的 token embedding 换成视觉 embedding 再算注意力"], "ts td", ""), step=3)
    f.add(arrow(360, 112, 360, 124, "lora-multimodal-mm-pipeline", "i"), step=2)
    f.add(arrow(360, 206, 360, 218, "lora-multimodal-mm-pipeline", "i"), step=3)
    f.add(text(20, 326, "两套预算要分开看：每步能算多少 encoder token（compute budget）≠ 能常驻多少（cache 容量）。", "ts td"), step=4)
    f.add(text(20, 350, "代价：视觉塔把 TTFT 拉长；cache 占显存；同一张图重复编码是白算——所以才有 mm_hash 缓存。", "ts td"), step=5)
    f.save(OUT, anim=True)


def mm_budget():
    f = Fig("lora-multimodal-mm-budget", 720, 320, "两套预算：每步算多少 vs 能存多少")
    f.add(text(20, 24, "以 max_num_batched_tokens = 8192、一张图 512 个 embedding token 为例（示意）", "tb"), step=0)
    f.add(text(20, 62, "每步 encoder 计算预算", "ts tb"), step=0)
    f.add(rect(20, 72, 660, 30, "c0", 3), step=1)
    for i in range(3):
        f.add(rect(24 + i * 60, 74, 56, 26, "cb", 2), step=1)
    f.add(text(220, 92, "max_num_encoder_input_tokens =max(max_num_batched_tokens, 最大单图 token)", "ts td"), step=1)
    f.add(text(20, 134, "encoder 缓存容量", "ts tb"), step=2)
    f.add(rect(20, 144, 660, 30, "c0", 3), step=2)
    for i in range(8):
        f.add(rect(24 + i * 60, 146, 56, 26, "ca", 2), step=2)
    f.add(text(520, 164, "跨请求复用", "ts td"), step=2)
    f.add(text(20, 206, "encoder_cache_size 默认取 max_num_batched_tokens，但会被抬到「能装下最大单图」；", "ts td"), step=3)
    f.add(text(20, 230, "要复用多张图就得显式调大，否则每步换出去的图下次还要重编。", "ts td"), step=4)
    f.add(text(20, 272, "判别：如果 encoder 命中率低、TTFT 高，先看是不是 cache 太小；如果单图超过预算会报错，", "ts td"), step=5)
    f.add(text(20, 296, "要么调大 max_num_batched_tokens，要么打开 disable_chunked_mm_input（见 encoder_cache_manager.py:485）。", "ts td"), step=5)
    f.save(OUT, anim=True)


def grammar_loop():
    f = Fig("lora-multimodal-grammar", 720, 340, "结构化输出：语法编译与每步位掩码")
    f.add(text(20, 24, "约束解码把「哪些 token 合法」算成位掩码，每步在采样前用它把 logits 里不允许的项置为 -inf", "tb"), step=0)
    steps = [
        ("① 请求带 schema", "JSON/regex/grammar/choice", "cb"),
        ("② 选后端 + 编译", "auto → xgrammar → guidance 等", "c0"),
        ("③ 编译放后台", "Future，等不到就排在语法队列", "c0"),
        ("④ 每步填位掩码", "每行 ceil(vocab/32) 个 int32", "cw"),
        ("⑤ 采样前掩码", "Triton kernel 写 logits", "cw"),
        ("⑥ 接受并推进", "accept_tokens；异常时 rollback", "ca"),
    ]
    for i, (t, s, cls) in enumerate(steps):
        row, col = divmod(i, 3)
        x = 20 + col * 240
        y = 44 + row * 112
        f.add(box(x, y, 210, 62, t, cls, sub=s), step=1 + i)
        if col < 2:
            f.add(arrow(x + 214, y + 31, x + 236, y + 31, "lora-multimodal-grammar", "i"), step=2 + i)
    f.add(curve("M 665 110 C 665 142, 26 142, 26 152", "ln", "lora-multimodal-grammar", "i"), step=6)
    f.add(text(20, 282, "开销的口径：batch 128、vocab 128K 时，一行位掩码 4096 个 int32 = 16 KiB，", "ts td"), step=7)
    f.add(text(20, 306, "整批 2 MiB；这份掩码在 CPU 算、拷到 GPU、再被内核读一遍——每步都发生。", "ts td"), step=7)
    f.add(text(20, 330, "所以：不需要约束的请求不要开；schema 特别复杂时，编译时间会是首个 token 延迟的一部分。", "ts td"), step=8)
    f.save(OUT, anim=True)


# ------------------------------------------------------------------ vllm-perf

def perf_bench_flow():
    f = Fig("vllm-perf-bench-flow", 720, 400, "vllm bench serve 的一轮流程与默认值")
    f.add(text(20, 24, "读 benchmark 结果之前，先知道每个数字是怎么造出来的（默认值取自 vllm/benchmarks/serve.py）", "tb"), step=0)
    steps = [
        ("① --dataset-name random", "RandomDataset: input 1024 / output 128"),
        ("② --num-prompts 1000", "样本量不够，P99 没有意义"),
        ("③ --request-rate inf", "inf 表示全部在 t=0 发出；有限值走 Poisson"),
        ("④ --max-concurrency 限并发", "背压来自客户端，不来自服务端"),
        ("⑤ 流式计时", "TTFT / ITL / TPOT / E2EL，逐请求记录"),
        ("⑥ 聚合与 goodput", "P99 默认；--goodput ttft:800 tpot:30"),
    ]
    for i, (t, s) in enumerate(steps):
        y = 42 + i * 54
        f.add(badge(37, y + 15, str(i + 1), "ca" if i % 2 else "cb"), step=1 + i)
        f.add(box(58, y, 240, 38, t, "c0"), step=1 + i)
        f.add(text(318, y + 24, s, "ts td"), step=1 + i)
        if i < len(steps) - 1:
            f.add(arrow(90, y + 40, 90, y + 52, "vllm-perf-bench-flow", "i"), step=2 + i)
    f.add(text(20, 378, "--num-warmups 默认 0：预热请求带 unique cache_salt，不会污染本轮的 prefix cache。", "ts td"), step=8)
    f.save(OUT, anim=True)


def perf_metrics_formula():
    f = Fig("vllm-perf-metrics-formula", 720, 320, "一条请求的时间线与四个指标")
    f.add(text(20, 24, "四个指标都量在同一条时间线上：分界线是「首 token」，后面每个间隔才是 ITL", "tb"), step=0)
    y = 120
    f.add(line(50, y, 700, y, "axis"), step=1)
    toks = [80, 250, 320, 370, 440, 520, 620]
    labels = ["发送", "首 token", "t2", "t3", "t4", "t5", "结束"]
    for i, (x, lab) in enumerate(zip(toks, labels)):
        f.add(line(x, y - 8, x, y + 8, "ln"), step=1 + i)
        f.add(text(x, y + 26, lab, "ts td", "m"), step=1 + i)
    f.add(bracket(80, 250, y - 14, "TTFT：排队 + 预填充"), step=3)
    f.add(bracket(250, 320, y - 14, "ITL"), step=4)
    f.add(bracket(320, 620, y - 44, "TPOT = (E2EL − TTFT) / (输出 token 数 − 1)"), step=5)
    f.add(bracket(80, 620, y + 48, "E2EL（端到端）", up=False), step=6)
    f.add(text(20, 246, "TPOT 是均值：一个被抢占的尖峰会被抹平，看尾延迟要看 ITL 的 P99。", "ts td"), step=7)
    f.add(text(20, 270, "输出只有 1 个 token 时 TPOT 无定义（compute_tpot 返回 None），goodput 里按 0 计。", "ts td"), step=7)
    f.add(text(20, 294, "--percentile-metrics 默认 ttft,tpot,itl；--metric-percentiles 默认 99（serve.py:2000 起）。", "ts td"), step=8)
    f.save(OUT, anim=True)


def perf_param_map():
    f = Fig("vllm-perf-param-map", 720, 360, "关键参数各自动了哪一段")
    f.add(text(20, 24, "不要把参数当魔法：每个参数只改时间式子里的一项", "tb"), step=0)
    f.add(text(30, 50, "参数", "ts td") + text(360, 50, "改的东西", "ts td") + text(642, 50, "主要指标", "ts td"), step=0)
    rows = [
        ("--max-num-batched-tokens", "每步 token 预算（prefill 分块粒度）", "TTFT / 吞吐", "cb"),
        ("--max-num-seqs", "每步最多序列数（并发上限）", "TPOT / 吞吐", "cb"),
        ("--kv-cache-dtype / --gpu-mem-util", "KV 池：容量与每 token 字节", "并发 / 抢占", "ca"),
        ("--max-model-len", "单请求 KV 上限", "并发 / 尾延迟", "ca"),
        ("--enable-prefix-caching", "共享前缀的 KV 复用", "TTFT", "cw"),
        ("--enforce-eager / --compilation-config", "CUDA graph 与编译", "每步固定开销", "cw"),
        ("--tensor-parallel-size", "矩阵切分、每层多一次通信", "TPOT / 显存", "c0"),
    ]
    for i, (p, e, m, cls) in enumerate(rows):
        y = 58 + i * 42
        f.add(box(20, y, 280, 34, p, cls, size=11, label_cls="ts tb"), step=1 + i)
        f.add(arrow(304, y + 17, 326, y + 17, "vllm-perf-param-map", "i"), step=1 + i)
        f.add(text(332, y + 22, e, "ts td"), step=1 + i)
        f.add(text(630, y + 22, m, "ts td"), step=1 + i)
    f.save(OUT, anim=True)


def perf_bottleneck_order():
    f = Fig("vllm-perf-bottleneck-order", 720, 350, "瓶颈定位的顺序")
    f.add(text(20, 24, "从现象往回查：先确定是哪一段超了 SLO，再进对应的清单，最后才动参数", "tb"), step=0)
    f.add(box(20, 38, 680, 40, "⓪ 复现真实负载：输入/输出长度分布、到达率、并发", "cb"), step=1)
    f.add(arrow(360, 80, 360, 94, "vllm-perf-bottleneck-order", "i"), step=1)
    f.add(box(20, 96, 680, 40, "① 哪一个指标先超 SLO：TTFT 还是 TPOT / ITL 的 P99", "c0"), step=2)
    f.add(arrow(196, 138, 196, 158, "vllm-perf-bottleneck-order", "i"), step=3)
    f.add(arrow(524, 138, 524, 158, "vllm-perf-bottleneck-order", "i"), step=3)
    f.add(frame(20, 160, 330, 150, "TTFT 高：瓶颈在排队或预填充"), step=3)
    f.add(lines(34, 196, ["· 队列长度（waiting/running）是否在涨",
                          "· 前缀缓存命中（cached tokens / prompt）",
                          "· prefill 是否被 chunked 拖长",
                          "· MM：encoder 命中率与每步预算",
                          "· 客户端是否在限并发"], "ts td", ""), step=4)
    f.add(frame(370, 160, 330, 150, "TPOT/ITL 高：瓶颈在解码每步"), step=3)
    f.add(lines(384, 196, ["· 实际批量有没有吃满 max_num_seqs",
                           "· 上下文长度与 KV 读取（量化 KV）",
                           "· 抢占次数（显存不够会反复换出/重算）",
                           "· eager 是否关掉了 CUDA graph",
                           "· TP 通信与 CPU 落点"], "ts td", ""), step=5)
    f.add(text(20, 336, "每次只改一个参数；改完重测同一负载。无法复现的优化，不算优化。", "ts td"), step=6)
    f.save(OUT, anim=True)


def perf_batch_defaults():
    f = Fig("vllm-perf-batch-defaults", 720, 300, "max_num_batched_tokens 与 max_num_seqs 的默认分档")
    f.add(text(20, 24, "默认值不是常数：arg_utils.get_batch_defaults() 按显存和卡型分档（API server 口径）", "tb"), step=0)
    f.add(text(120, 60, "max_num_batched_tokens", "ts td") + text(470, 60, "max_num_seqs", "ts td"), step=0)
    rows = [
        ("B200 / B300（≥160 GiB）", 16384, 1024, "ca"),
        ("H100 / H200（≥70 GiB）", 8192, 1024, "cb"),
        ("A100 / 其它（<70 GiB）", 2048, 256, "c0"),
    ]
    for i, (dev, bt, seqs, cls) in enumerate(rows):
        y = 76 + i * 56
        f.add(text(20, y + 22, dev, "ts tb"), step=1 + i)
        f.add(rect(215, y + 6, bt / 16384 * 170, 26, cls, 3), step=1 + i)
        f.add(text(225 + bt / 16384 * 170, y + 24, str(bt), "ts td"), step=1 + i)
        f.add(rect(500, y + 6, seqs / 1024 * 120, 26, cls, 3), step=1 + i)
        f.add(text(510 + seqs / 1024 * 120, y + 24, str(seqs), "ts td"), step=1 + i)
    f.add(text(20, 252, "A100 落进最低档是故意的：源码注释说调大 max_num_batched_tokens 反而降低 A100 吞吐（PR #17885）。", "ts td"), step=5)
    f.add(text(20, 276, "离线 LLM 类（非 API server）的默认不同：H100 是 16384 / 1024，其它是 8192 / 256。", "ts td"), step=6)
    f.save(OUT, anim=True)


# -------------------------------------------------------------- vllm-codewalk

def codewalk_callchain():
    f = Fig("vllm-codewalk-callchain", 720, 380, "一次 generate 的三段函数级调用链")
    f.add(text(20, 24, "默认（V1）一次请求横跨三个进程；每个进程里只有一条主线，断点就按这条线打", "tb"), step=0)
    heads = [("API 进程（分词/流式）", "cb"), ("EngineCore（调度）", "cw"), ("Worker / GPU（前向/采样）", "ca")]
    for i, (h, cls) in enumerate(heads):
        x = 20 + i * 232
        f.add(box(x, 40, 216, 40, h, cls, size=11), step=1)
        if i < 2:
            f.add(arrow(x + 218, 60, x + 230, 60, "vllm-codewalk-callchain", "a"), step=2)
    cols = [
        ["create_chat_completion", "AsyncLLM.generate", "add_request", "process_inputs()", "client.add_request()", "RequestOutput 流"],
        ["run_busy_loop()", "_process_input_queue", "_process_engine_step", "EngineCore.step()", "Scheduler.schedule()", "update_from_output()"],
        ["execute_model()", "prepare_inputs()", "model forward", "Sampler.__call__()", "sample_tokens()", "ModelRunnerOutput"],
    ]
    for c, items in enumerate(cols):
        for r, name in enumerate(items):
            x = 20 + c * 232
            y = 96 + r * 44
            cls = "c0" if r % 2 else ("cb" if c == 0 else "cw" if c == 1 else "ca")
            f.add(box(x, y, 216, 34, name, cls, size=11), step=3 + r)
    f.add(text(20, 372, "前 5 个框在 API 进程里完成；第 6 个是 EngineCore 的输出经 ZMQ 回到 API 进程后的流式消费。", "ts td"), step=9)
    f.save(OUT, anim=True)


def codewalk_step():
    f = Fig("vllm-codewalk-step", 720, 330, "EngineCore.step 的六步与 CPU/GPU 重叠")
    f.add(text(20, 24, "EngineCore.step()：先发前向拿到 future，再算语法掩码，最后才等结果——把 CPU 活藏进 GPU 时间里", "tb"), step=0)
    # lanes
    f.add(text(20, 88, "CPU", "ts tb"), step=1)
    f.add(text(20, 158, "GPU", "ts tb"), step=1)
    # cpu segments
    f.add(rect(70, 72, 120, 26, "cb", 3) + text(130, 90, "schedule", "ts", "m"), step=1)
    f.add(rect(196, 72, 110, 26, "cw", 3) + text(251, 90, "bitmask", "ts", "m"), step=2)
    f.add(rect(310, 72, 170, 26, "c0", 3) + text(395, 90, "等待 future", "ts", "m"), step=3)
    f.add(rect(486, 72, 214, 26, "ca", 3) + text(593, 90, "update_from_output", "ts", "m"), step=4)
    # gpu segments
    f.add(rect(186, 142, 280, 26, "ca", 3) + text(326, 160, "execute_model（前向）", "ts", "m"), step=2)
    f.add(rect(472, 142, 90, 26, "cw", 3) + text(517, 160, "sample", "ts", "m"), step=4)
    f.add(line(70, 130, 700, 130, "lnd"), step=0)
    f.add(text(610, 214, "ZMQ 回传", "ts td", "m"), step=5)
    f.add(text(20, 250, "① schedule() → ② execute_model(non_block=True) → ③ get_grammar_bitmask()", "ts td"), step=5)
    f.add(text(20, 274, "④ _wait_for_output()，为 None 时再 sample_tokens() → ⑤ 处理 abort → ⑥ update_from_output()", "ts td"), step=6)
    f.add(text(20, 298, "execute_model 真的跑完前向就已经拿到 future；GRAMMAR 掩码与等待都在 GPU 时间里完成。", "ts td"), step=6)
    f.save(OUT, anim=True)


def codewalk_datastructs():
    f = Fig("vllm-codewalk-datastructs", 720, 350, "跨进程传递的六个关键数据结构")
    f.add(text(20, 24, "每一跳只传必要的字段：Request 在引擎里，Batch 在 worker 里，两边都不重复存", "tb"), step=0)
    items = [
        ("EngineCoreRequest", ["request_id", "prompt_token_ids", "sampling_params", "mm_features / lora_request"], "cb"),
        ("Request（引擎内）", ["status / arrival_time", "num_computed_tokens", "block_hashes / lora_request", "structured_output_request"], "cw"),
        ("SchedulerOutput", ["scheduled_new_reqs", "num_scheduled_tokens", "scheduled_spec_decode_tokens", "finished_req_ids"], "cw"),
        ("InputBatch（worker）", ["idx_mapping / positions", "seq_lens / query_start_loc", "logits_indices", "cu_num_logits"], "ca"),
        ("ModelRunnerOutput", ["req_ids", "sampled_token_ids", "logprobs / cudagraph_stats", "kv_connector_output"], "ca"),
        ("EngineCoreOutputs", ["outputs[]: new_token_ids", "finished_req_ids", "scheduler_stats"], "c0"),
    ]
    for i, (title, fields, cls) in enumerate(items):
        row, col = divmod(i, 3)
        x = 20 + col * 236
        y = 42 + row * 148
        f.add(rect(x, y, 212, 112, cls, 5), step=1 + i)
        f.add(text(x + 10, y + 22, title, "ts tb"), step=1 + i)
        for j, fld in enumerate(fields):
            f.add(text(x + 10, y + 44 + j * 18, fld, "ts td"), step=1 + i)
        if col < 2:
            f.add(arrow(x + 214, y + 56, x + 234, y + 56, "vllm-codewalk-datastructs", "i"), step=2 + i)
    f.add(curve("M 126 156 C 126 186, 244 168, 244 194", "ln", "vllm-codewalk-datastructs", "i"), step=7)
    f.add(text(20, 334, "从 EngineCoreRequest 到 ModelRunnerOutput 是「去程 + 回程」；下一跳 EngineCoreOutputs 又回到前端。", "ts td"), step=8)
    f.save(OUT, anim=True)


def codewalk_scheduler():
    f = Fig("vllm-codewalk-scheduler", 720, 330, "Scheduler.schedule 的两段循环与预算")
    f.add(text(20, 24, "没有预填充/解码阶段之分：调度器只让每个请求的 num_computed_tokens 追上 token 总数", "tb"), step=0)
    f.add(box(20, 44, 680, 50, "① RUNNING：先给已经在跑的请求分配 token 预算与 KV 块", "cw", sub="每步重新组批：分块预填充、投机草稿、前缀缓存复用都在这一层统一"), step=1)
    f.add(arrow(360, 96, 360, 112, "vllm-codewalk-scheduler", "i"), step=1)
    f.add(box(20, 114, 680, 50, "② WAITING：预算还有剩余，再从等待队列接纳新请求", "cb", sub="要过 KV 块分配、前缀命中、LoRA 并发、structured output 语法就绪几道闸门"), step=2)
    f.add(arrow(360, 166, 360, 182, "vllm-codewalk-scheduler", "i"), step=2)
    f.add(box(20, 184, 680, 46, "③ 预算用尽 / 显存不够 → 停止组批；不够给运行中请求时先抢占再重算", "c0"), step=3)
    f.add(text(20, 254, "预算：token_budget = max_num_scheduled_tokens；input_budget = max_num_batched_tokens；", "ts td"), step=4)
    f.add(text(20, 278, "output 是增量：新请求发 NewRequestData 全量，老请求只发 CachedRequestData（只带 diff，省通信）。", "ts td"), step=4)
    f.add(text(20, 302, "断点看这里：token_budget 的消耗顺序、req_to_new_blocks 的块分配、waiting 队列被跳过的原因。", "ts td"), step=5)
    f.save(OUT, anim=True)


def codewalk_breakpoints():
    f = Fig("vllm-codewalk-breakpoints", 720, 340, "断点打在哪里最省事")
    f.add(text(20, 24, "按「想看调度 → 想看 batch → 想看采样」三条线，六个断点覆盖一次请求的全程", "tb"), step=0)
    rows = [
        ("EngineCore.step()\nvllm/v1/engine/core.py:700", "每步的输入输出：是否执行前向、调度结果"),
        ("Scheduler.schedule()\nvllm/v1/core/sched/scheduler.py:799", "token_budget、块分配、waiting 队列为什么没被收"),
        ("Scheduler.update_from_output()\nscheduler.py:2669", "结束原因、采样 token 写回、显存回收"),
        ("GPUModelRunner.execute_model()\nvllm/v1/worker/gpu/model_runner.py:1963", "批次形状、CUDA graph 是否命中"),
        ("GPUModelRunner.prepare_inputs()\nmodel_runner.py:1580", "input_ids/positions/seq_lens/query_start_loc"),
        ("Sampler.__call__()\nvllm/v1/worker/gpu/sample/sampler.py:133", "logits 与采样出的 token"),
    ]
    for i, (where, what) in enumerate(rows):
        y = 40 + i * 48
        f.add(box(20, y, 330, 40, where, "cb" if i < 3 else "ca", size=11), step=1 + i)
        f.add(arrow(354, y + 20, 376, y + 20, "vllm-codewalk-breakpoints", "i"), step=1 + i)
        f.add(text(382, y + 26, what, "ts td"), step=1 + i)
    f.add(text(20, 332, "V1 默认 EngineCore 在独立进程：VLLM_ENABLE_V1_MULTIPROCESSING=0 可回到同进程；--enforce-eager 让栈更直。", "ts td"), step=7)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (quant_targets, quant_load_path, quant_fp8_kernel, quant_kv_cache, quant_size_bar,
               lora_layout, lora_switch, mm_pipeline, mm_budget, grammar_loop,
               perf_bench_flow, perf_metrics_formula, perf_param_map, perf_bottleneck_order, perf_batch_defaults,
               codewalk_callchain, codewalk_step, codewalk_datastructs, codewalk_scheduler, codewalk_breakpoints):
        fn()
        print("✓", fn.__name__)
