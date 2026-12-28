#!/usr/bin/env python3
"""「DeepInfer」组插图：overview / model / hardware / runtime / recipe / vs-vllm。

用法：python tools/make_figs_llm_inference_deepinfer.py
输出：content/projects/topics/llm-inference/figs/<页面 id>-*.svg
所有事实取自 /tmp/rs-src/DeepInfer @ cdd32f0 与它的 README / doc/inference_deployment_qa.md，
以及 HF 上 DeepSeek-V4.1-Flash-1017 的 config.json。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (A, Fig, arrow, axes, bar, box, bracket, curve, dot,  # noqa: E402
                           frame, grid, legend, line, lines, polyline, rect, text, wrapped)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "llm-inference" / "figs"


def chip(x, y, w, h, label, cls="c0"):
    """小号文字框（11.3px），用于清单与对照。"""
    return box(x, y, w, h, label, cls, size=11.3, label_cls="ts")


# ---------------------------------------------------------------- overview

def overview_scope():
    f = Fig("deepinfer-overview-scope", 720, 330, "DeepInfer 开源边界：引擎在，服务的三块不在")
    f.add(text(20, 26, "DeepInfer 交付的是引擎：里面的东西够做离线推理，不够直接对外开服务", "tb"), step=0)
    f.add(frame(16, 40, 342, 236, "本仓库里（README Supported features）"), step=1)
    inside = [("优化内核：FlashMLA / DeepGEMM / DeepEP", "cb"),
              ("并行：Attention DP、balanced CP、MoE EP", "cb"),
              ("DSpark 与置信度调度验证", "cb"),
              ("SWA bounded replay（YoCo 截断）", "cb"),
              ("异步调度（默认开）、批不变推理", "ca"),
              ("确定性采样、结构化输出", "ca")]
    for i, (lab, c) in enumerate(inside):
        f.add(chip(28, 66 + i * 33, 318, 26, lab, c), step=1)
    f.add(frame(362, 40, 342, 236, "完整服务还需要（README 明示未包含）"), step=2)
    outside = [("KV cache 系统", "cw"), ("VE / Prefill / Decode 分离", "cw"),
               ("跨 DP 副本的预填充与解码负载均衡", "cw")]
    for i, (lab, c) in enumerate(outside):
        f.add(chip(374, 66 + i * 33, 318, 26, lab, c), step=3)
    f.add(lines(374, 190, ["代码证据（本仓库 @ cdd32f0）：",
                           "· entrypoints/ 只有 llm.py，没有 OpenAI 服务",
                           "· block_manager.hpp 只有引用计数与分配器",
                           "· engine_type 有 PROMPT/COMPLETION，搬运钩子是空函数"],
                "ts td", "", 16), step=4)
    f.add(text(20, 302, "README：Required for a complete inference service (not included in this release)", "ts td"), step=5)
    f.add(text(20, 320, "Q&A 补充：KV cache 管理与负载均衡与内部基础设施耦合，尚未完全开源。", "ts td"), step=5)
    f.save(OUT, anim=True)


def overview_production():
    f = Fig("deepinfer-overview-production", 720, 372, "官方生产架构：E/P/D 分离 + 专用存储 + 四个负载均衡器")
    f.add(text(20, 24, "Q&A 描述的线上架构（依据文字重画，非官方原图）：引擎之外还有什么", "tb"), step=0)
    f.add(box(20, 40, 120, 42, "Entrypoint", "cb", sub="匹配前缀 / 路由"), step=1)
    f.add(box(160, 40, 96, 42, "VE 池", "cp", sub="1 GPU/实例"), step=2)
    f.add(box(274, 40, 130, 42, "Prefill 引擎", "cw", sub="EP2-8 / DP2-8"), step=2)
    f.add(box(424, 40, 150, 42, "Decode 引擎", "ca", sub="EP64-128 / DP64-128"), step=2)
    f.add(box(20, 112, 200, 40, "Prefill LB（桶化路由）", "cw", sub="按上下文长度分 4 档"), step=3)
    f.add(box(240, 112, 200, 40, "Decode LB（派发式）", "ca", sub="条数 × KV 长度两维"), step=3)
    f.add(box(460, 112, 110, 40, "VE LB", "cp", sub="按机器粒度"), step=3)
    f.add(box(586, 112, 118, 40, "EPLB", "c0", sub="组内专家洗牌"), step=3)
    f.add(box(150, 186, 276, 44, "KVCache Storage（3FS 集群）", "cb",
              sub="10+2 EC；TTL 3 天 / 7 天；约 100 PiB SSD"), step=4)
    f.add(box(430, 186, 180, 44, "SWA KV cache（本机内存）", "c0",
              sub="20 层 × 134 token × 528 B"), step=4)
    f.add(arrow(80, 82, 80, 110, "production", "i"), step=4)
    f.add(arrow(300, 82, 300, 110, "production", "i"), step=4)
    f.add(arrow(440, 110, 440, 82, "production", "b"), step=5)
    f.add(arrow(250, 152, 250, 184, "production", "i"), step=5)
    f.add(arrow(497, 82, 497, 110, "production", "i"), step=5)
    f.add(box(20, 250, 682, 80, "", "c0"), step=6)
    f.add(lines(34, 272, [
        "· 注意力用数据并行（#DP = #EP），所以 DP 副本也要均衡——这是 Prefill/Decode 两个 LB 的由来。",
        "· 预填充取 HBM 允许的最小 EP/DP（批够大、均衡好、NVLink 流量小）；解码取能开到的最大（Wide-EP 降访存）。",
        "· 不用 TP/CP：官方实测 CP 端到端最多慢 5%，且会恶化 EP 均衡；存储与计算解耦，任一台预填充机能命中任意前缀。",
    ], "ts td", "", 20), step=6)
    f.add(text(20, 352, "线上口径（Q&A）：单集群 155 万亿 token/天；每加速器小时收入 950DT-PC16 UBL128 为 US$17.6、SM100 为 US$47.5。", "ts td"), step=7)
    f.save(OUT, anim=True)


def overview_lineage():
    f = Fig("deepinfer-overview-lineage", 720, 340, "与 vLLM 的血缘：哪些沿用、哪些重写、哪些新增")
    f.add(text(20, 26, "README 致谢写明「最初主要基于 vLLM 构建」；21 个文件头写着 Derived from vLLM; modified by DeepSeek", "ts td"), step=0)
    cols = [("沿用（vLLM 骨架）", "c0", ["config.py 四个 Config 类", "EngineArgs 参数表", "entrypoints/llm.py 的 LLM", "SamplingParams / Sequence", "CacheEngine /\nModelRunner / Worker",
                                     "vocab_parallel_embedding 等"], 20),
            ("重写（同位置换实现）", "cw", ["调度器：\ncsrc/engine/scheduler.hpp", "块管理：block_manager.hpp", "模型：v4_modules（MLA+稀疏）", "注意力：只剩 FlashMLA 稀疏接口", "采样：TileLang fused_sample", "入口：单进程 LLMEngine"], 252),
            ("新增（vLLM 没有）", "ca", ["EPLB 专家重平衡（UDMA/symm_mem）", "DSpark 投机 + 置信度调度", "YoCo / SWA bounded replay", "mHC 残差、Engram n-gram 表", "ZOS 零开销异步调度", "批不变 + 确定性采样"], 484)]
    for k, (title, cls, items, x) in enumerate(cols):
        f.add(frame(x, 44, 216, 236, title, cls), step=1 + k)
        for i, it in enumerate(items):
            f.add(chip(x + 8, 72 + i * 34, 204, 30, it, cls), step=1 + k)
    f.add(text(20, 306, "文件头统计（本仓库）：带 Derived from vLLM 的 Python 文件 21 个、5922 行；deepinfer/ 下 Python 合计 51707 行。", "ts td"), step=5)
    f.add(text(20, 328, "注意：沿用的是「骨架与命名」不是「行为」——调度、KV 布局、模型结构都是 DeepSeek 自己的。", "ts td"), step=6)
    f.save(OUT, anim=True)


def overview_scale():
    f = Fig("deepinfer-overview-scale", 720, 320, "官方口径的数字：155 万亿 token/天与每加速器小时单价")
    f.add(text(20, 26, "把 Q&A 的两个数字放到一起，能反推出「每加速器每小时要产出多少 token 才付得起」", "tb"), step=0)
    f.add(box(20, 46, 200, 56, "155 万亿 token/天", "cb", sub="单集群，官方 Q&A 口径"), step=1)
    f.add(arrow(232, 74, 262, 74, "scale", "i"), step=1)
    f.add(box(270, 46, 200, 56, "≈ 1.79 × 10^9 token/s", "cb", sub="155e12 ÷ 86400"), step=2)
    f.add(arrow(482, 74, 512, 74, "scale", "i"), step=2)
    f.add(box(520, 46, 184, 56, "换算到每卡", "ca", sub="再除以加速器数量"), step=3)
    f.add(text(20, 140, "每加速器小时单价（低谷价，官方口径）：", "ts tb"), step=4)
    rows = [("950DT-PC16 UBL128", 17.6, "cw"), ("SM100", 47.5, "ca")]
    for i, (name, price, cls) in enumerate(rows):
        y = 158 + i * 48
        f.add(text(30, y + 20, name, "ts td"), step=4)
        f.add(rect(170, y + 4, price / 47.5 * 280, 22, cls, 3), step=5)
        f.add(text(178 + price / 47.5 * 280, y + 21, " US$" + str(price) + "/加速器小时", "ts tb"), step=5)
    f.add(lines(20, 268, [
        "推导（本页代码块）：单价 ÷ 每加速器每小时 token 数 = 每百万 token 成本。",
        "要让成本落到 0.5 美元/M token，每加速器每小时需产出 95M token ≈ 26.4k token/s——这是收入口径，不是吞吐承诺。",
        "原文没有给出集群的加速器总数，所以每卡吞吐只能由单价反推，不能直接当成实测值。",
    ], "ts td", "", 18), step=6)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- model

def model_layers():
    f = Fig("deepinfer-model-layers", 720, 330, "V4.1-Flash 的 43 层：层型、KV 源层、索引源层与附加模块")
    f.add(text(20, 24, "config.json 的 compress_ratios（40 主干 + 3 draft）画成一条带：0=纯滑窗，2=C2 压缩，1=C1 压缩", "ts td"), step=0)
    x0, w = 44, 15.4
    f.add(legend(20, 52, [("c0", "ratio 0 滑窗"), ("cb", "ratio 2 两倍压缩"), ("cw", "ratio 1 一倍压缩")], gap=150), step=1)
    f.add(text(20, 80, "层号", "ts td"), step=1)
    for L in range(43):
        if L in (0, 2, 8, 14, 20, 28, 36, 39, 42):
            f.add(text(x0 + L * w + w / 2, 80, str(L), "ts td", "m"), step=1)
    ratio = [0, 0] + [2] * 18 + [1] * 20 + [0, 0, 0]
    clsy = {0: "c0", 2: "cb", 1: "cw"}
    for L, r in enumerate(ratio):
        f.add(rect(x0 + L * w, 88, w - 2, 26, clsy[r], 2), step=2)
    rows = [("KV 源层  [2, 8, 14, 20]", [2, 8, 14, 20], "cb"),
            ("索引源层 [2, 8, 14, 20, 24, 28, 32, 36]", [2, 8, 14, 20, 24, 28, 32, 36], "cp"),
            ("Engram 层 [1, 14]", [1, 14], "cw"),
            ("DSpark 目标层 [37, 38, 39]", [37, 38, 39], "ca")]
    for i, (name, ls, cls) in enumerate(rows):
        y = 124 + i * 32
        f.add(text(20, y + 16, name, "ts td"), step=3 + i)
        for L in ls:
            f.add(rect(x0 + L * w, y + 3, w - 2, 20, cls, 2), step=3 + i)
    f.add(bracket(x0, x0 + 20 * w, 268, "n_prefill_layer = 20", "ln"), step=7)
    f.add(bracket(x0 + 20 * w, x0 + 40 * w, 268, "layers 20–39 复用第 20 层 KV", "ln"), step=7)
    f.add(text(20, 300, "前 20 层做预填充（encoder），后 20 层是 YoCo consumer 层；稀疏注意力（index_topk=512）开在 layers 2–39。", "ts td"), step=8)
    f.add(text(20, 322, "candidate 源层为 20（top_k 块 2048、块大小 8）；3 层 draft 的 ratio 也是 0。", "ts td"), step=8)
    f.save(OUT, anim=True)


def model_kv_record():
    f = Fig("deepinfer-model-kv-record", 720, 340, "一个 token 的 KV 记录：288 B 主 KV、528 B 滑窗、68 B 索引")
    f.add(text(20, 24, "缓存格式是代码里的常量（tilelang_ops/cache_common.py），字节数可以逐项算出来", "ts td"), step=0)
    specs = [("主 KV（FP4）", 256, 32, "ca", "512 个 e2m1 = 256 B", "+ 每 16 个 1 个 e4m3 scale = 32 B"),
             ("滑窗 KV（MXFP8）", 512, 16, "cb", "512 个 e4m3 = 512 B", "+ 每 32 个 1 个 ue8m0 scale = 16 B"),
             ("索引 KV（FP4）", 64, 4, "cp", "128 个 e2m1 = 64 B", "+ 每 32 个 1 个 ue8m0 scale = 4 B")]
    for i, (name, d, s, cls, l1, l2) in enumerate(specs):
        y = 50 + i * 74
        total = d + s
        f.add(text(20, y + 26, name, "ts tb"), step=1 + i)
        f.add(rect(140, y + 10, d / 600 * 330, 26, cls, 2), step=1 + i)
        f.add(rect(140 + d / 600 * 330, y + 10, max(s / 600 * 330, 4), 26, "c0", 2), step=1 + i)
        f.add(text(140 + d / 600 * 330 + 10, y + 28, l1, "ts"), step=1 + i)
        f.add(text(140 + d / 600 * 330 + 10, y + 46, l2, "ts td"), step=1 + i)
        f.add(text(596, y + 28, "每 token " + str(total) + " B", "ts tb"), step=1 + i)
    f.add(line(20, 274, 700, 274, "lnd"), step=5)
    f.add(lines(20, 296, [
        "每 token 的块 KV = 4 个 KV 源层 × 288 B + 8 个索引源层 × 68 B = 1,152 + 544 = 1,696 B；",
        "滑窗不进块，而是一个 state slot：20 层 × 134 token × 528 B = 1,415,040 B（即 Q&A 的 state_size_to_disk）。",
        "128K 上下文单请求的块 KV = 131072 × 1696 B ≈ 212 MiB。",
    ], "ts td", "", 17), step=5)
    f.save(OUT, anim=True)


def model_attn_flow():
    f = Fig("deepinfer-model-attn-flow", 720, 350, "一层主干：MLA 低秩 + 压缩 KV + 稀疏索引 + mHC 残差")
    f.add(text(20, 24, "一层里发生的事：x（hidden 5120）经 q_lora 投影，索引选 top-512，稀疏注意力，再 o_lora", "ts td"), step=0)
    f.add(box(14, 56, 108, 44, "mHC 残差", "c0", sub="hc_mult=4 路"), step=1)
    f.add(arrow(126, 78, 148, 78, "attn", "i"), step=1)
    f.add(box(152, 56, 112, 44, "q_lora A+B", "cb", sub="1280 → 64×512"), step=2)
    f.add(arrow(268, 78, 280, 78, "attn", "i"), step=2)
    f.add(box(284, 46, 160, 64, "稀疏索引 MQA", "cp", sub="32 头 × 128 维，top-512"), step=3)
    f.add(arrow(360, 114, 360, 136, "attn", "i"), step=3)
    f.add(box(294, 140, 130, 50, "稀疏 MLA 注意力", "ca", sub="头维 512，KV 压缩"), step=4)
    f.add(arrow(294, 165, 272, 165, "attn", "i"), step=4)
    f.add(box(152, 140, 112, 50, "o_lora（8 组）", "cb", sub="1024 → 5120"), step=5)
    f.add(arrow(208, 194, 208, 216, "attn", "i"), step=5)
    f.add(box(100, 220, 216, 44, "MoE：384 选中 6 + 1 共享", "cw", sub="MXFP4 权重，EP 切专家"), step=6)
    f.add(arrow(320, 242, 352, 242, "attn", "i"), step=6)
    f.add(box(356, 220, 170, 44, "mHC post 写回残差", "c0", sub="Sinkhorn 20 次归一 mix"), step=6)
    f.add(frame(546, 46, 158, 218, "三种层型"), step=7)
    f.add(lines(556, 76, ["ratio 0（层 0–1）", "  只保留 128 滑窗", "",
                          "ratio 2（层 2–19）", "  每 2 token 压成 1 个", "",
                          "ratio 1（层 20–39）", "  1 比 1 压缩，稀疏", "",
                          "层 20 之后是 YoCo", "  consumer 层"],
                "ts td", "", 16), step=7)
    f.add(text(20, 300, "关键数字：head_dim 512，num_key_value_heads 1（config.py 强制要求），所以每 token 只存 1 份 512 维潜向量；", "ts td"), step=8)
    f.add(text(20, 322, "qk_rope_head_dim 64，代码里 kv_lora_rank = 512 − 64 = 448（hugging_face/config.py）。", "ts td"), step=8)
    f.add(text(20, 342, "注意力只占参数量的零头，MoE 才是显存主体——见下一页账本。", "ts td"), step=8)
    f.save(OUT, anim=True)


def model_ledger():
    f = Fig("deepinfer-model-ledger", 720, 330, "V4.1-Flash 的显存账本：MoE 权重是大头，Engram 表在主机内存")
    f.add(text(20, 24, "按 config.json 估参数、按 Q&A 的量化格式折字节（估算，假设写在正文）", "ts td"), step=0)
    items = [("MoE 路由专家 384 × 3 × 2304 × 5120 × 40", 271.8, "ca", "FP4 0.5 B/参数 → 272 GB"),
             ("共享专家 ×1", 0.7, "ca", "按同样 FP4 估"),
             ("注意力（40 层 MLA 投影）", 4.4, "cb", "FP8 → 4.4 GB"),
             ("嵌入 + 输出头", 2.6, "c0", "bf16，129280 × 5120 × 2"),
             ("Engram 3 表（主机内存）", 98.3, "cp", "FP8，ENP 分片后 12.3 GB/rank")]
    for i, (name, gb, cls, note) in enumerate(items):
        y = 50 + i * 46
        f.add(text(20, y + 20, name, "ts td"), step=1)
        w = max(gb / 272 * 290, 3)
        f.add(rect(300, y + 4, w, 22, cls, 3), step=2)
        f.add(text(596, y + 20, str(gb) + " GB", "ts tb"), step=2)
        f.add(text(656, y + 20, note.split("：")[0] if "：" in note else note[:6], "ts td"), step=2)
    f.add(line(20, 286, 700, 286, "lnd"), step=6)
    f.add(text(20, 308, "HBM 里约 280 GB（EP2 时约 140 GB/卡）；128K 上下文单请求块 KV 只要 131072 × 1696 B ≈ 212 MiB。", "ts td"), step=6)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- hardware

def hardware_paths():
    f = Fig("deepinfer-hardware-paths", 720, 356, "两条硬件路径：同一份 Python，两套后端与运行时")
    f.add(text(20, 24, "凡是硬件相关的地方，代码里都落在一个显式的分叉点；下面是两条路径的逐项对照", "ts td"), step=0)
    rows = [("平台对象", "platform.py PlatformGPU", "platform.py PlatformNPU"),
            ("TileLang 后端目录", "tilelang_ops/cuda（35 文件）", "tilelang_ops/asc（34 文件）"),
            ("集合通信", "NCCL（max/min ctas=32）", "HCCL（BUFFSIZE=16，超时 200s）"),
            ("scale 打包 dtype", "fp8_sf_type = int32", "fp8_sf_type = int16"),
            ("设备发现", "/dev/nvidia* + NVML capability", "/sys/class/ubcore + NUMA"),
            ("scale-up 域判断", "deep_ep.get_physical_domain_size", "恒为 True（NPU 不查）"),
            ("构建依赖", "CUDA >= 13.2，torch 2.13+cu132", "CANN 9.3，torch_npu 2.13.0"),
            ("算子库", "FlashMLA / DeepGEMM / DeepEP", "DeepEP-Ascend / DeepGEMM-Ascend")]
    f.add(text(20, 54, "项", "ts tb"), step=1)
    f.add(text(200, 54, "NVIDIA SM100", "ts tb"), step=1)
    f.add(text(470, 54, "昇腾 950（aarch64）", "ts tb"), step=1)
    f.add(line(16, 62, 704, 62, "axis"), step=1)
    for i, (k, a, b) in enumerate(rows):
        y = 76 + i * 33
        if i % 2 == 0:
            f.add(rect(16, y - 14, 688, 30, "c0", 2), step=2)
        f.add(text(24, y + 6, k, "ts td"), step=2)
        f.add(text(190, y + 6, a, "ts"), step=2)
        f.add(text(460, y + 6, b, "ts"), step=2)
    f.add(text(20, 344, "来源：platform.py、deep_cluster/hardware/*.py、requirements-*.txt、vendor/.gitmodules", "ts td"), step=3)
    f.save(OUT, anim=True)


def hardware_stack():
    f = Fig("deepinfer-hardware-stack", 720, 340, "同一份代码落到两种设备的层次")
    f.add(text(20, 24, "自顶向下：上层代码只依赖 PLATFORM，不写 if is_npu；分叉收敛在少数几个文件和目录", "ts td"), step=0)
    layers = [("模型 / 调度 / 采样（与硬件无关的 Python 与 C++）", "c0"),
              ("deepinfer/platform.py → PLATFORM.tilelang_ops_backend / distributed_backend / fp8_sf_type", "cw"),
              ("tilelang_ops/cuda/*.py  |  tilelang_ops/asc/*.py（同名同签名，按平台选目录）", "ca"),
              ("vendor：FlashMLA + DeepGEMM + DeepEP + DeepSelect  |  + DeepEP-Ascend + DeepGEMM-Ascend", "cb"),
              ("torch CUDA + NCCL  |  torch_npu（transfer_to_npu 映 torch.cuda.* 到 npu）+ HCCL", "cp")]
    for i, (lab, cls) in enumerate(layers):
        f.add(chip(20, 44 + i * 46, 680, 36, lab, cls), step=1 + i)
    f.add(text(20, 282, "昇腾特有接线（platform.py）：CUDA_VISIBLE_DEVICES 必须等于 ASCEND_RT_VISIBLE_DEVICES；", "ts td"), step=6)
    f.add(lines(20, 302, ["强制 PYTORCH_NPU_ALLOC_CONF 带 pinned_mem_register:True；TILELANG_DEFAULT_TARGET=ascend；",
                          "关闭 TASK_QUEUE。"], "ts td", "", 16), step=6)
    f.save(OUT, anim=True)


def hardware_build():
    f = Fig("deepinfer-hardware-build", 720, 300, "build.sh：export 一个变量，走两条构建链")
    f.add(text(20, 24, "先把 DEEPINFER_ACCELERATOR 设为 nvidia 或 ascend 并导出，再执行 ./build.sh", "ts td"), step=0)
    f.add(box(20, 44, 150, 60, "DEEPINFER_\nACCELERATOR", "cw", sub="必须显式给出"), step=1)
    f.add(arrow(174, 74, 204, 74, "build", "i"), step=1)
    f.add(box(208, 44, 150, 60, "requirements-\n<平台>.txt", "cb", sub="+ torch 轮子"), step=2)
    f.add(arrow(362, 74, 392, 74, "build", "i"), step=2)
    f.add(box(396, 44, 150, 60, "scripts/\nbuild_vendor.sh", "ca", sub="6 个子模块"), step=3)
    f.add(arrow(550, 74, 580, 74, "build", "i"), step=3)
    f.add(box(584, 44, 120, 60, "scripts/\nbuild.sh", "c0", sub="in-tree 扩展"), step=4)
    f.add(frame(20, 110, 330, 122, "nvidia 分支"), step=5)
    f.add(lines(32, 151, ["CUDA >= 13.2，GCC >= 13.0，Python 3.12",
                          "torch==2.13.0+cu132；另装 nvidia-nccl-cu13==2.32.3",
                          "vendor：FlashMLA / DeepGEMM / DeepEP / DeepSelect"], "ts td", "", 18), step=5)
    f.add(frame(366, 110, 338, 122, "ascend 分支"), step=6)
    f.add(lines(378, 151, ["CANN 9.3，aarch64 主机，Python 3.12",
                           "torch 2.13.0+cpu+torch_npu 2.13.0+triton 3.7.1",
                           "vendor：加 DeepEP-Ascend / DeepGEMM-Ascend"], "ts td", "", 18), step=6)
    f.add(text(20, 260, "两个分支最后都落到同一个 in-tree 扩展（csrc/，含 C++ 调度器、块管理、zos、EPLB 洗牌）。", "ts td"), step=7)
    f.add(text(20, 282, "DEEPINFER_ACCELERATOR 只管构建期；运行期 platform.py 按设备发现（accelerator_kind）选 Platform。", "ts td"), step=7)
    f.save(OUT, anim=True)


def hardware_ceiling():
    f = Fig("deepinfer-hardware-ceiling", 720, 320, "算力天花板：同一份 MoE 计算，两种卡的 100% MFU 上限")
    f.add(text(20, 24, "用仓库里 FlopsEstimator 的公式算一次每 token 的 FLOPs，再除以卡上的 bf16 峰值", "ts td"), step=0)
    hidden, width, layers, routed, vocab = 5120, 2304, 40, 384, 129280
    moe = 2 * 3 * hidden * width * 7 * layers
    flops = moe + 2 * hidden * routed * layers + 2 * hidden * vocab
    f.add(box(20, 44, 330, 44, f"每 token FLOPs = {flops / 1e9:.2f} GFLOP", "cb",
              sub="MoE 19.82 + router 0.16 + logits 1.32"), step=1)
    for i, (name, tf, cls) in enumerate([("SM100（2250 TFLOPS）", 2250, "ca"), ("昇腾 950（432 TFLOPS）", 432, "cw")]):
        toks = tf * 1e12 / flops
        y = 116 + i * 56
        f.add(text(20, y + 20, name, "ts tb"), step=2)
        f.add(rect(200, y + 4, toks / 120000 * 380, 24, cls, 3), step=2)
        f.add(text(200 + toks / 120000 * 380 + 8, y + 21, f"{toks / 1000:.1f}k token/s", "ts tb"), step=2)
    f.add(text(20, 250, "读法：这是「算力说了算」的天花板（MFU = 100%、且只算 MoE MLP + router + logits 三项）。", "ts td"), step=3)
    f.add(text(20, 272, "真实解码会被权重带宽、EP 通信、批大小拖住，所以这个数是上界而不是预测。", "ts td"), step=3)
    f.add(text(20, 300, "峰值来源：deep_cluster/hardware/device.py 的 get_bf16_tflops_limit（SM100 2250/2500，昇腾 432）。", "ts td"), step=4)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- runtime

def runtime_step():
    f = Fig("deepinfer-runtime-step", 720, 340, "同步调度与零开销异步调度（ZOS）：一步的时间线")
    f.add(text(20, 24, "同步时 GPU 在 post-process 与下一次 schedule 期间空转；ZOS 把 CPU 那段挪到 forward 下面", "ts td"), step=0)
    f.add(text(20, 58, "同步", "ts tb"), step=1)
    f.add(text(76, 63, "CPU", "ts td", "e") + text(76, 95, "GPU", "ts td", "e"), step=1)
    f.add(rect(90, 46, 110, 24, "cw", 2) + text(145, 62, "schedule(N)", "ts tb", "m"), step=1)
    f.add(rect(310, 46, 110, 24, "cp", 2) + text(365, 62, "post(N)", "ts tb", "m"), step=1)
    f.add(rect(200, 46, 110, 24, "c0", 2) + text(255, 62, "CPU 空闲", "ts td", "m"), step=2)
    f.add(rect(200, 78, 240, 24, "ca", 2) + text(320, 94, "forward(N)", "ts tb", "m"), step=1)
    f.add(rect(440, 78, 90, 24, "cb", 2) + text(485, 94, "sample", "ts tb", "m"), step=1)
    f.add(rect(90, 78, 110, 24, "c0", 2) + text(145, 94, "等调度", "ts td", "m"), step=2)
    f.add(rect(530, 78, 110, 24, "c0", 2) + text(585, 94, "等结果", "ts td", "m"), step=2)
    f.add(text(20, 148, "ZOS", "ts tb"), step=3)
    f.add(text(76, 153, "CPU", "ts td", "e") + text(76, 185, "GPU", "ts td", "e"), step=3)
    f.add(rect(90, 136, 220, 24, "cw", 2) + text(200, 152, "schedule(N+1)", "ts tb", "m"), step=3)
    f.add(rect(310, 136, 120, 24, "cp", 2) + text(370, 152, "post(N−1)", "ts tb", "m"), step=4)
    f.add(rect(200, 168, 240, 24, "ca", 2) + text(320, 184, "forward(N)", "ts tb", "m"), step=3)
    f.add(rect(440, 168, 90, 24, "cb", 2) + text(485, 184, "sample(N)", "ts tb", "m"), step=3)
    f.add(rect(90, 168, 110, 24, "c0", 2) + text(145, 184, "硬件空闲", "ts td", "m"), step=3)
    f.add(text(20, 220, "说明：这是把 Q&A 对 DEEPINFER_ZERO_OVERHEAD_SCHEDULING 的文字描述画成的时间线，", "ts td"), step=5)
    f.add(text(20, 240, "横向宽度只是示意，不代表实测毫秒数。", "ts td"), step=5)
    f.add(box(20, 250, 330, 46, "prefill overlap", "ca", sub="in-flight chunk 计入 cached 长度"), step=6)
    f.add(box(370, 250, 330, 46, "最后一块直接进第一步 decode", "ca", sub="sampled token + 占位 draft 走 device 输入"), step=6)
    f.add(text(20, 322, "默认开在 NORMAL / COMPLETION 引擎（engine_type.py 的 default_zero_overhead_scheduling）。", "ts td"), step=7)
    f.save(OUT, anim=True)


def runtime_kernels():
    f = Fig("deepinfer-runtime-kernels", 720, 340, "内核清单：哪一段、谁的实现")
    f.add(text(20, 24, "README 的 5 个外部库 + 自研 TileLang 算子（tilelang_ops/ 下 42 个公共文件，按平台再分 35/34 个）", "ts td"), step=0)
    f.add(text(20, 56, "阶段", "ts tb") + text(120, 56, "算子", "ts tb") + text(600, 56, "归属", "ts tb"), step=1)
    f.add(line(16, 64, 704, 64, "axis"), step=1)
    rows = [("预填 / 解码", "稀疏 MLA 注意力（flash_mla_sparse_fwd / with_kvcache）", "FlashMLA", "cb"),
            ("预填 / 解码", "MoE GEMM、专家分组、FP4/FP8 量化线性层", "DeepGEMM", "ca"),
            ("解码", "EP all-to-all 派发与合并", "DeepEP", "ca"),
            ("解码", "top-k 索引块选择", "DeepSelect", "ca"),
            ("两层融合", "norm+rope+cast+写 KV（prefill / decode 各一套）", "TileLang", "cw"),
            ("采样", "temperature + top-k/top-p + log-softmax + 抽样 + 拒绝", "TileLang", "cw"),
            ("调度", "MTP 变长验证的置信度排序与重映射", "TileLang", "cw"),
            ("状态", "SWA state 读写、压缩窗口累加、跨核 KV 拷贝", "TileLang", "cw"),
            ("视觉", "ViT 注意力、图像 patch 下采样、图像嵌入", "TileLang", "cp"),
            ("重排", "EPLB 专家权重洗牌（NVLink symm_mem / 昇腾 UDMA）", "C++/asc", "cp")]
    for i, (st, op, who, cls) in enumerate(rows):
        y = 84 + i * 25
        if i % 2 == 0:
            f.add(rect(16, y - 13, 688, 24, "c0", 2), step=2)
        f.add(text(24, y + 5, st, "ts td"), step=2)
        f.add(text(115, y + 5, op, "ts"), step=2)
        f.add(rect(596, y - 9, 96, 18, cls, 2), step=2)
        f.add(text(644, y + 5, who, "ts tb", "m"), step=2)
    f.add(text(20, 334, "同位置的文件名一一对应（如 fused_transform.py 两边都有），所以「同一份代码」是源码级复用，不是行为保证。", "ts td"), step=3)
    f.save(OUT, anim=True)


def runtime_determinism():
    f = Fig("deepinfer-runtime-determinism", 720, 340, "确定性是三个开关 + 一个种子共同保证的")
    f.add(text(20, 24, "README 的配方：DEEPINFER_BATCH_INVARIANT=1 + DEEPINFER_ENABLE_MTP_VARLEN=0 + 固定 seq_seed", "ts td"), step=0)
    f.add(box(20, 46, 236, 62, "DEEPINFER_BATCH_INVARIANT=1", "ca",
              sub="deep_gemm/tile_kernels 开确定性算法"), step=1)
    f.add(box(266, 46, 247, 62, "DEEPINFER_ENABLE_MTP_VARLEN=0", "ca",
              sub="固定 5 草稿，验证长度不变"), step=2)
    f.add(box(523, 46, 177, 62, "seq_seed 固定（uint64）", "ca",
              sub="随机数由 (seed, 位置) 决定"), step=3)
    f.add(arrow(138, 112, 320, 140, "det", "i"), step=4)
    f.add(arrow(390, 112, 360, 140, "det", "i"), step=4)
    f.add(arrow(612, 112, 420, 140, "det", "i"), step=4)
    f.add(box(240, 144, 240, 44, "同输入 → 同 token 序列", "ca", sub="跨批组合、跨副本一致"), step=4)
    f.add(frame(20, 206, 330, 112, "批不变关掉了什么（变慢的来源）"), step=5)
    f.add(lines(32, 236, ["· 注意力内核 enable_batch_invariant=True",
                          "· EPLB 重排时 userbuffer 关掉多重归约",
                          "· v41f 的两条融合投影路径被禁用",
                          "· eval 的 --batch-invariant 自注 slower"], "ts td", "", 18), step=5)
    f.add(frame(366, 206, 338, 112, "会破坏确定性的因素"), step=6)
    f.add(lines(378, 236, ["· 不固定 seq_seed（默认取 64 位随机数）",
                           "· 开 MTP 变长：每步验证长度随置信度变",
                           "· 改批组合（不变量没开）",
                           "· 换 checkpoint / 算子 / 并行度"], "ts td", "", 18), step=6)
    f.add(text(20, 334, "测试进仓：tests/models/test_batch_invariant.py（batched 与 single 跑同一 prompt 比对 token 与 logprobs）。", "ts td"), step=7)
    f.save(OUT, anim=True)


def runtime_varlen():
    f = Fig("deepinfer-runtime-varlen", 720, 330, "按并发量比较固定验证与动态验证的平均长度、吞吐变化")
    f.add(text(20, 24, "Q&A 的表（EP64/DP64，Open-PerfectBlend）：固定验证 5 个 vs 置信度动态选取", "ts td"), step=0)
    x0, y0, w, h = 58, 52, 342, 174
    conc = [16, 32, 48, 60, 72, 96]
    fixed_v = [5.0] * 6
    dyn_v = [4.44, 3.65, 3.94, 3.58, 3.24, 3.24]
    gain = [-1.5, 1.6, 3.6, 5.4, 6.7, 11.0]
    f.add(axes(x0, y0, w, h, xticks=[((c-16)/80, str(c)) for c in conc],
               yticks=[(0.0, "0"), (0.5, "2.5"), (1.0, "5.0")]), step=1)
    f.add(text(x0 + w / 2, y0 + h + 38, "并发序列数（seqs/rank）", "ts td", "m"), step=1)
    f.add(polyline([(x0 + (conc[i]-16) / 80 * w, y0 + h - v / 5 * h) for i, v in enumerate(fixed_v)], "va"), step=2)
    f.add(polyline([(x0 + (conc[i]-16) / 80 * w, y0 + h - v / 5 * h) for i, v in enumerate(dyn_v)], "vb"), step=2)
    f.add(text(x0 + w - 6, y0 + 16, "固定 5", "ts td", "e"), step=2)
    f.add(text(x0 + w - 6, y0 + h - 3.24 / 5 * h + 22, "动态长度", "ts td", "e"), step=2)
    for i, g in enumerate(gain):
        bx = 446 + i * 45
        hh = abs(g) / 11 * 110
        f.add(rect(bx, min(208, 208 - g*10), 22, hh, "ca" if g > 0 else "c0", 2), step=3)
        f.add(text(bx + 11, 208 - g*10 + (15 if g<0 else -7), f"{g:+.1f}%", "ts td", "m"), step=3)
        f.add(text(bx + 11, 264, str(conc[i]), "ts td", "m"), step=3)
    f.add(line(436, 208, 704, 208, "axis"), step=3)
    f.add(text(438, 58, "同档并发相对固定方案的吞吐变化", "ts tb"), step=3)
    f.add(lines(20, 294, [
        "每卡并发 60 条时，接受长度 3.30 → 3.21（−2.7%），但每步验证长度 5.00 → 3.58（−28.4%），",
        "反推每步耗时下降 → SPS +8.4% → 吞吐 13730 → 14466 tok/s/rank（+5.4%）。",
    ], "ts td", "", 17), step=4)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- recipe

def recipe_pipeline():
    f = Fig("deepinfer-recipe-pipeline", 720, 300, "请求到响应：DeepInfer 管中间两段，两头归 recipe / 编码器")
    f.add(text(20, 24, "协议请求 → 会话 → 渲染 → 分段编码 →（DeepInfer 推理）→ token 流 → 流式解析 → 响应", "ts td"), step=0)
    stages = [("Chat\nCompletions", "cb"), ("Conversation", "cb"), ("渲染 + 分段", "cw"),
              ("token ids", "cw"), ("DeepInfer", "ca"), ("token 流", "ca"), ("事件流", "cp")]
    x = 16
    for i, (lab, cls) in enumerate(stages):
        w = 84
        f.add(box(x, 46, w, 46, lab, cls, size=11.3, label_cls="ts tb"), step=1)
        if i < len(stages) - 1:
            f.add(arrow(x + w + 2, 69, x + w + 14, 69, "recipe", "i"), step=1)
        x += w + 16
    f.add(bracket(316, 600, 98, "DeepInfer 接收 token ids，返回 token 流", "ln", up=False), step=2)
    f.add(frame(16, 132, 686, 90, "DeepInfer 这一侧的编码来源"), step=3)
    f.add(lines(28, 170, [
        "· 测试与评测：从 checkpoint 目录加载 encoding/encoding.py（eval/common/encoder.py::load_encoder）。",
        "· 生产：deepseek-recipe（Rust 库 + Python 绑定），与官方 API 的处理逻辑对齐，支持 V4 / V4.1 模板。",
        "· 引擎只拿 token ids；tokenizer 用 HF transformers，再按 _apply_release_fixups 钉 BOS/PAD 与图像占位。",
    ], "ts td", "", 18), step=3)
    f.add(lines(20, 244, [
        "边界：DeepInfer 不解析协议、不渲染模板、不做流式 JSON 拼装；recipe 不做推理。",
        "两边的接缝只有一样东西：token ids（以及图像的 token 占位）。所以接缝两端的分词必须完全一致。",
    ], "ts td", "", 18), step=4)
    f.save(OUT, anim=True)


def recipe_injection():
    f = Fig("deepinfer-recipe-injection", 720, 320, "防注入：用户正文里的特殊 token 拼写只能是普通文本")
    f.add(text(20, 24, "同一个用户输入，两条编码路径给出完全不同的 token 序列——差别在是否信任正文里的特殊 token 拼写", "ts td"), step=0)
    f.add(frame(16, 40, 686, 108, "整串编码（added vocabulary 打开，逐字符匹配 special token）"), step=1)
    f.add(chip(28, 68, 220, 30, "用户正文：写得像 </think> 一样", "cw"), step=1)
    f.add(arrow(252, 83, 278, 83, "inj", "i"), step=1)
    f.add(chip(282, 68, 190, 30, "分词器把它当控制 token", "c0"), step=1)
    f.add(arrow(476, 83, 502, 83, "inj", "i"), step=1)
    f.add(chip(506, 68, 184, 30, "模型被提前终止思考", "c0"), step=1)
    f.add(frame(16, 160, 686, 116, "分段编码（recipe 的做法：渲染时记下特殊 token 位置，正文用 base vocabulary）"), step=2)
    f.add(chip(28, 188, 220, 30, "用户正文：同样的 </think> 拼写", "cw"), step=2)
    f.add(arrow(252, 203, 278, 203, "inj", "i"), step=2)
    f.add(chip(282, 188, 194, 30, "普通区用不含 added vocab 的分词", "ca"), step=2)
    f.add(arrow(476, 203, 502, 203, "inj", "i"), step=2)
    f.add(chip(506, 188, 184, 30, "按字面 token 序列编码", "ca"), step=2)
    f.add(text(20, 300, "同一机制也用于输出侧：按 token ID 认结束思考标记与 DSML 标签；模型拼出的同样字符不会被当成控制符。", "ts td"), step=3)
    f.save(OUT, anim=True)


def recipe_template():
    f = Fig("deepinfer-recipe-template", 720, 330, "V4.1 的提示格式与 V4 的三处差异")
    f.add(text(20, 24, "来源：checkpoint 里的 encoding/README.md 与 deepseek-recipe 文档", "ts td"), step=0)
    rows = [("DSML 标签名", "无前导空格", "calls / invoke / parameter 前多一个空格"),
            ("推理档位", "自然语言描述", "数字预算 1–100：low=50、high=75、max=100"),
            ("会话中 system 消息", "不支持", "用 System 特殊 token 承接，行为同 user 消息")]
    for i, (k, a, b) in enumerate(rows):
        y = 44 + i * 48
        f.add(box(16, y, 116, 38, k, "c0", size=11.3, label_cls="ts tb"), step=1)
        f.add(box(140, y, 160, 38, a, "cw", sub="V4", size=11.3, label_cls="ts"), step=1)
        f.add(arrow(304, y + 19, 324, y + 19, "tpl", "a"), step=1)
        f.add(box(328, y, 376, 38, b, "ca", sub="V4.1", size=11.3, label_cls="ts"), step=1)
    f.add(frame(16, 204, 686, 84, "max_tokens 的默认值（recipe 的 resolve_max_tokens）"), step=2)
    f.add(chip(28, 234, 200, 30, "非思考模式：8192", "cb"), step=2)
    f.add(chip(238, 234, 200, 30, "思考模式：65536", "cb"), step=2)
    f.add(chip(448, 234, 240, 30, "思考 + max 档：131072", "cb"), step=2)
    f.add(text(20, 314, "三档默认值都会再被上下文剩余长度压低；prompt + max_tokens 超出上下文时返回错误。", "ts td"), step=3)
    f.save(OUT, anim=True)


def recipe_align():
    f = Fig("deepinfer-recipe-align", 720, 320, "对齐怎么验证：三个检查点，缺一个就会「看起来能跑」")
    f.add(text(20, 24, "分词或模板错一处，输出不会报错——只会慢慢变差。所以要把它变成断言", "ts td"), step=0)
    cards = [("① 分词器", "ca", ["BOS 必须在 id 0", "EOS id 1，PAD id 2", "21 个图像占位 129280–129300",
                                 "encode 空串必须返回 [0]"]),
             ("② 渲染器", "cw", ["模板版本与权重版本绑定", "DSML 标签带前导空格（V4.1）", "effort 数字只在开头、思考模式",
                                 "系统消息用 System 令牌续接"]),
             ("③ 缓存身份", "cp", ["KV 复用判据是三元组", "（部署配置，权重，用户组）", "换权重/块布局/分词器作废",
                                    "官方称没做过格式迁移"])]
    for i, (title, cls, items) in enumerate(cards):
        x = 16 + i * 234
        f.add(frame(x, 44, 222, 176, title, cls), step=1 + i)
        f.add(lines(x + 10, 76, items, "ts td", "", 26), step=1 + i)
    f.add(lines(20, 246, [
        "验证动作：同一段多轮对话，用 encoding/encoding.py 与 deepseek-recipe 各编一次，逐 token 比对；",
        "再让模型输出一轮，两边解析回消息体，比对 reasoning / content / tool_calls 三个字段。",
        "DeepInfer 侧的护栏：get_hf_tokenizer 的 _apply_release_fixups 直接抛错（不静默修）——这是最小的对齐保证。",
    ], "ts td", "", 20), step=4)
    f.add(text(20, 310, "注：recipe 与 encoding.py 的逐 token 等价性本次没有实跑验证（未核实），只核对了文档与断言条件。", "ts td"), step=5)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- vs vllm

def vsvllm_map():
    f = Fig("deepinfer-vs-vllm-map", 720, 350, "模块级对照：vLLM 的东西在 DeepInfer 里变成了什么")
    f.add(text(20, 24, "左：vLLM（main @ 2bf3418，V1 架构）；右：DeepInfer（@ cdd32f0）。中列标出变化性质", "ts td"), step=0)
    f.add(text(20, 54, "vLLM", "ts tb") + text(309, 54, "变化", "ts tb") + text(420, 54, "DeepInfer", "ts tb"), step=1)
    f.add(line(16, 62, 704, 62, "axis"), step=1)
    rows = [("v1/core/sched/scheduler.py（Python）", "去掉前缀哈希", "csrc/engine/scheduler.hpp（C++）", "cw"),
            ("kv_cache_manager.py + block_pool.py", "去掉前缀缓存", "csrc/engine/block_manager.hpp", "cw"),
            ("v1/engine/core.py（EngineCore 进程）", "合并", "engine/llm_engine.py（单进程）", "cw"),
            ("entrypoints/openai/* 等", "未移植", "只有 entrypoints/llm.py", "cp"),
            ("v1/attention/backends/*（多后端注册表）", "只留一条路", "layers/attention_backend.py", "cw"),
            ("layers/quantization/*（多量化方案）", "收窄", "模型内嵌 FP8 + MXFP4", "cw"),
            ("distributed/*、eplb/", "重写+新增", "model_executor/eplb/ + parallel_utils/", "ca"),
            ("v1/sample/sampler.py", "重写", "TileLang fused_sample + random_sampling", "ca"),
            ("v1 spec_decode + adaptive_verification", "两边都有", "models/mtp/dflash.py + varlen 调度", "ca"),
            ("v1/structured_output/*", "沿用思路", "structure_output/（xgrammar 0.2.9）", "c0")]
    for i, (l, chg, r, cls) in enumerate(rows):
        y = 76 + i * 26
        if i % 2 == 0:
            f.add(rect(16, y - 14, 688, 24, "c0", 2), step=2)
        f.add(text(22, y + 4, l, "ts td"), step=2)
        f.add(rect(309, y - 10, 96, 18, cls, 2), step=2)
        f.add(text(357, y + 4, chg, "ts tb", "m"), step=2)
        f.add(text(420, y + 4, r, "ts"), step=2)
    f.add(text(20, 344, "沿用的判据：文件头写着 Derived from vLLM 且类名对得上（如 config / EngineArgs / LLM / SamplingParams）。", "ts td"), step=3)
    f.save(OUT, anim=True)


def vsvllm_capability():
    f = Fig("deepinfer-vs-vllm-capability", 720, 360, "能力对照：哪些是 DeepInfer 有、vLLM 没有，反过来也成立")
    f.add(text(20, 24, "勾 = 有且默认可用，圈 = 有但要自己接，叉 = 没有", "ts td"), step=0)
    f.add(text(20, 58, "能力", "ts tb") + text(430, 58, "DeepInfer", "ts tb") + text(590, 58, "vLLM V1", "ts tb"), step=1)
    f.add(line(16, 66, 704, 66, "axis"), step=1)
    rows = [("V4.1-Flash 模型支持", "唯一支持，其他拒载", "有（deepseek_v41）"),
            ("DSpark + 置信度/自适应验证", "有（varlen 需开）", "有（自适应验证）"),
            ("分页 KV、块表、chunked prefill", "有（块固定 128）", "有（块大小可变）"),
            ("自动前缀缓存（块哈希）", "无（只有显式 fork）", "有"),
            ("OpenAI 兼容服务 + 流式 API", "无", "有"),
            ("MoE EP + EPLB 运行时重排", "有", "有（distributed/eplb）"),
            ("Wide-EP 解码", "有（64 卡单实例）", "靠 TP/EP 组合"),
            ("批不变 / 确定性采样", "有（整数质量采样）", "批不变有，固定点未见"),
            ("SM100 与昇腾 950 同仓构建", "有", "否（Ascend 另仓）"),
            ("硬件面", "仅 SM100 / 昇腾 950", "CUDA / AMD / CPU 等"),
            ("LoRA、多模型热换、KVConnector", "无", "有")]
    for i, (k, a, b) in enumerate(rows):
        y = 86 + i * 24
        if i % 2 == 0:
            f.add(rect(16, y - 13, 688, 22, "c0", 2), step=2)
        f.add(text(24, y + 4, k, "ts td"), step=2)
        f.add(text(450, y + 4, a, "ts tb", "m"), step=2)
        f.add(text(610, y + 4, b, "ts tb", "m"), step=2)
    f.add(text(20, 348, "按 2026-12 两个 main 判断：vLLM main@2bf3418 已内置 V4.1、DSpark、EPLB，差异比早期假设小。", "ts td"), step=3)
    f.save(OUT, anim=True)


def vsvllm_defaults():
    f = Fig("deepinfer-vs-vllm-defaults", 720, 330, "启动参数对照：名字像，默认值不一样")
    f.add(text(20, 24, "名字沿用 vLLM 的 EngineArgs，但默认值与含义要重新看一遍（源码位置写在正文）", "ts td"), step=0)
    f.add(text(20, 56, "参数", "ts tb") + text(226, 56, "DeepInfer", "ts tb") + text(470, 56, "vLLM V1", "ts tb"), step=1)
    f.add(line(16, 64, 704, 64, "axis"), step=1)
    rows = [("并行", "EP/DP/CP + ENP；无 TP/PP", "TP/PP/DP/EP/PCP 都有"),
            ("gpu_memory_utilization", "0.90（examples 用 0.85）", "0.92"),
            ("max_num_seqs", "256", "128"),
            ("block size", "固定 128 token", "默认 64，可被后端改"),
            ("chunked_prefill", "默认 False，examples 开 True", "V1 默认开"),
            ("抢占", "stop_preempted_request 强制 True", "放回等待重算"),
            ("lookahead_tokens", "独立参数，examples 传 1", "无此参数"),
            ("DEEPINFER_USE_NEXTN_DECODE", "默认 5（0 关闭投机）", "按 spec_config 配"),
            ("logprobs / top_logprobs", "logprobs 忽略，top ≤ 1024", "都生效")]
    for i, (k, a, b) in enumerate(rows):
        y = 84 + i * 25
        if i % 2 == 0:
            f.add(rect(16, y - 13, 688, 23, "c0", 2), step=2)
        f.add(text(22, y + 4, k, "ts td"), step=2)
        f.add(text(226, y + 4, a, "ts"), step=2)
        f.add(text(470, y + 4, b, "ts td"), step=2)
    f.add(text(20, 318, "来源：DeepInfer config.py / arg_utils.py 与 vLLM main@2bf3418 的 config/{cache,scheduler}.py。", "ts td"), step=3)
    f.save(OUT, anim=True)


def vsvllm_decision():
    f = Fig("deepinfer-vs-vllm-decision", 720, 320, "选谁：四个问题走完就别犹豫")
    f.add(text(20, 24, "DeepInfer 的价值不是「更快」，而是「这条路径被官方验证过」——其他情况用 vLLM 往往更省事", "ts td"), step=0)
    f.add(box(20, 46, 170, 40, "要跑 V4.1-Flash？", "cw", size=11.3, label_cls="ts tb"), step=1)
    f.add(arrow(192, 66, 232, 66, "dec", "i"), step=1)
    f.add(box(236, 46, 170, 40, "有 SM100 或 950？", "cw", size=11.3, label_cls="ts tb"), step=1)
    f.add(arrow(408, 66, 448, 66, "dec", "i"), step=1)
    f.add(box(452, 46, 170, 40, "只要离线批处理？", "cw", size=11.3, label_cls="ts tb"), step=1)
    f.add(arrow(624, 66, 662, 66, "dec", "i"), step=1)
    f.add(box(548, 116, 152, 40, "DeepInfer", "ca", sub="外面的要自己补"), step=2)
    f.add(box(20, 116, 470, 40, "有一项为否 → 用 vLLM", "cb", sub="任意模型、任意卡、自带 OpenAI 服务与多后端"), step=3)
    f.add(lines(20, 196, [
        "适合 DeepInfer：离线批量推理（评测、合成数据、蒸馏）、在官方同款硬件上复现 V4.1-Flash 精度、",
        "研究 MLA / 稀疏注意力 / EPLB / DSpark 的实现、要 Wide-EP 解码吞吐、要批不变与确定性采样。",
        "不该硬上：要对外提供多模型 OpenAI 兼容服务、没有前缀缓存却要大量复用前缀、非 V4.1 模型、非 SM100/950 硬件。",
    ], "ts td", "", 20), step=4)
    f.add(text(20, 282, "依据：README 的 Supported models / Supported hardware 与 Required for a complete inference service。", "ts td"), step=5)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (overview_scope, overview_production, overview_lineage, overview_scale,
               model_layers, model_kv_record, model_attn_flow, model_ledger,
               hardware_paths, hardware_stack, hardware_build, hardware_ceiling,
               runtime_step, runtime_kernels, runtime_determinism, runtime_varlen,
               recipe_pipeline, recipe_injection, recipe_template, recipe_align,
               vsvllm_map, vsvllm_capability, vsvllm_defaults, vsvllm_decision):
        fn()
        print("✓", fn.__name__)
