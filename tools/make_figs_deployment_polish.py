#!/usr/bin/env python3
"""部署专题「部署前的准备」扩写插图：deploy-planning / model-prep / env-basics。

用法：python tools/make_figs_deployment_polish.py
输出：content/projects/topics/inference-deployment/figs/<页面 id>-*.svg

原有 6 张图由 tools/make_figs_deployment_prepare.py 生成，本脚本不覆盖它们，
只补扩写新增的 7 张（文件名都以页面 id 开头）。
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (Fig, arrow, axes, bar, box, bracket, dot, frame,  # noqa: E402
                           legend, line, lines, text, wrapped)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "inference-deployment" / "figs"


def deploy_planning_budget():
    f = Fig("deploy-planning-budget", 720, 340, "TTFT 与 TPOT 的预算拆解")
    f.add(text(20, 26, "把「800 ms 内看到第一个字、之后每字 ≤ 50 ms」拆成三段：排队、预填充、单次迭代", "tb"), step=0)
    f.add(text(20, 62, "TTFT", "tb"), step=1)
    f.add(bar(70, 48, 140, 26, "排队等待", "cw"), step=1)
    f.add(bar(210, 48, 210, 26, "预填充（分块，可跨多次迭代）", "ca"), step=1)
    f.add(dot(430, 61, "dotc", 5), step=1)
    f.add(text(452, 65, "首 token：TTFT 在这里结束", "ts td"), step=1)
    f.add(text(20, 96, "TTFT = 排队 + 预填充：排队来自 Little 定律，预填充来自提示词长度与 prefill 吞吐。", "ts td"), step=2)
    f.add(text(20, 132, "TPOT", "tb"), step=2)
    f.add(dot(70, 128, "dotc", 4), step=2)
    for i in range(6):
        f.add(bar(84 + i * 82, 117, 70, 22, "1 token", "c0"), step=2)
    f.add(bracket(84, 566, 164, "TPOT = 相邻 token 的时间差 = 一次迭代耗时", up=True), step=3)
    f.add(text(20, 190, "TPOT 的抖动主要来自分块预填充：预填充块塞进同一次迭代，这一次迭代就变长。", "ts td"), step=3)
    f.add(text(20, 224, "动哪个旋钮，动的是哪一段：", "tb"), step=4)
    rows = [
        "· max_num_batched_tokens → 一次迭代塞多少 token，决定预填充块大小与迭代时长",
        "· max_num_seqs → 同批解码的序列数；它抬高 TPOT，也抬高并发上限",
        "· 提示词长度 → 排队里每个请求要占多久预填充时间，也直接推高 KV 占用",
    ]
    for i, r in enumerate(rows):
        f.add(text(30, 252 + i * 24, r, "ts td"), step=4)
    f.save(OUT, anim=True)


def deploy_planning_goodput():
    """数据来自 deploy-planning.md 第五步的模拟输出（五个场景）。"""
    f = Fig("deploy-planning-goodput", 720, 340, "五个场景的吞吐与达标 goodput")
    f.add(text(20, 26, "五个场景的吞吐都不高但差不多，达标 goodput 可以差到零（数据来自本页第五步）", "tb"), step=0)
    x0, y0, W, H = 70, 64, 600, 180
    f.add(axes(x0, y0, W, H, yticks=[(0, "0"), (0.5, "500"), (1.0, "1000")]), step=1)
    data = [("2 QPS · 2k", 479, 479), ("4 QPS · 2k", 794, 794), ("6 QPS · 2k", 962, 962),
            ("2 QPS · 8k", 441, 107), ("4 QPS · 8k", 524, 0)]
    for i, (label, thr, good) in enumerate(data):
        cx = x0 + 58 + i * 118
        for j, (v, cls) in enumerate(((thr, "c0"), (good, "ca"))):
            if v <= 0:
                f.add(text(cx + 50, 238, "0", "ts td", "m"), step=2)
                continue
            h = v * 0.18
            f.add(bar(cx + j * 34, 244 - h, 30, h, "", cls), step=2)
            f.add(text(cx + 15 + j * 34, 244 - h - 6, str(v), "ts td", "m"), step=2)
        f.add(text(cx + 34, 262, label, "ts td", "m"), step=2)
    f.add(legend(70, 320, [("c0", "输出吞吐（token/s）"), ("ca", "达标 goodput（token/s）")], gap=210), step=3)
    f.save(OUT, anim=True)


def deploy_planning_faildomains():
    f = Fig("deploy-planning-faildomains", 720, 344, "故障域与冗余")
    f.add(text(20, 26, "先问「一次故障会带走什么」，再问「冗余买在哪一层」，最后才谈副本数", "tb"), step=0)
    f.add(text(30, 58, "故障域", "ts tb"), step=1)
    f.add(text(176, 58, "一次故障带走什么", "ts tb"), step=1)
    f.add(text(470, 58, "缓解手段", "ts tb"), step=1)
    rows = [
        ("单卡", "cb", "1/N 算力；TP 实例会整体不可用", "备用卡、剔卡重启"),
        ("单机", "cb", "该机上全部实例（TP 跨度越大越疼）", "多副本 N+1、副本跨机架"),
        ("机架/交换机", "cw", "同机架、同交换机的全部实例", "双上联、副本打散"),
        ("机房/区域", "cp", "整个区域的实例同时不可用", "多可用区、入口切换"),
    ]
    for i, (name, cls, impact, remedy) in enumerate(rows):
        y = 70 + i * 48
        f.add(box(20, y, 140, 38, name, cls), step=2 + i)
        f.add(text(176, y + 24, impact, "ts td"), step=2 + i)
        f.add(text(470, y + 24, remedy, "ts td"), step=2 + i)
    f.add(text(20, 290, "独立假设很乐观：同一机架、同固件的两台会一起坏；副本打散到不同机架，上面那个数才成立。", "ts td"), step=6)
    f.add(text(20, 316, "N+1 的账：峰值 4 QPS、单副本 6 QPS → 2 副本 16 卡、利用率 33%；不冗余 1 副本 8 卡、67%。", "ts td"), step=7)
    f.save(OUT, anim=True)


def model_prep_verify():
    f = Fig("model-prep-verify", 720, 344, "权重校验的四道闸门")
    f.add(text(20, 26, "四道闸门只读头部或流式哈希：8B 模型几秒到几十秒，不用把权重读进内存", "tb"), step=0)
    rows = [
        ("① 文件都在", "cb", "抓少一个分片、混进旧的 .bin：model.safetensors.index.json 的 weight_map 里的键，逐个在盘上存在。"),
        ("② 大小对得上", "cb", "抓下载中断：每个分片的字节数要与元数据里的 size 一致（HF 的 sibling.size 就是期望值）。"),
        ("③ 哈希对得上", "cw", "抓被替换或版本错位：本地 sha256 与仓库的 lfs.sha256 比对，不一致就别启动。"),
        ("④ 头部自洽", "ca", "抓结构坏：8 字节头长度 + JSON 头 + 数据区，data_offsets 要连续覆盖数据区、跨度等于 dtype×shape。"),
    ]
    for i, (name, cls, detail) in enumerate(rows):
        y = 46 + i * 70
        f.add(box(20, y, 150, 40, name, cls), step=1 + i)
        f.add(wrapped(186, y + 19, detail, 480, "ts td", "", 15), step=1 + i)
    f.add(text(20, 326, "顺序有讲究：① ② 便宜，③ 最贵也最可信；上线目录至少过到 ③，构建镜像时把 ③ 的结果记进清单。", "ts td"), step=6)
    f.save(OUT, anim=True)


def model_prep_template():
    f = Fig("model-prep-template", 720, 356, "模板不一致的检查链")
    f.add(text(20, 26, "模板错了不报错，只掉质量：把三个来源的渲染结果对齐到 token id 才算查过", "tb"), step=0)
    f.add(box(20, 46, 200, 48, "tokenizer_config.json", "cb", sub="模型仓库自带的模板"), step=1)
    f.add(box(255, 46, 200, 48, "服务端模板", "cw", sub="--chat-template 或默认"), step=2)
    f.add(box(490, 46, 210, 48, "请求里的模板", "cp", sub="--trust-request-chat-template"), step=3)
    f.add(arrow(120, 94, 250, 126, "model-prep-template", "i"), step=4)
    f.add(arrow(355, 94, 360, 126, "model-prep-template", "i"), step=4)
    f.add(arrow(595, 94, 470, 126, "model-prep-template", "i"), step=4)
    f.add(box(150, 128, 420, 44, "逐 token 对比", "ca", sub="/tokenize 的 tokens vs 模型侧 apply_chat_template"), step=4)
    f.add(wrapped(20, 204, "一致：两边 token id 序列完全相同，模板就是对的。不一致：先看是不是少了特殊 token（例如起手的助手标记），"
                           "再看是不是多了 BOS，最后看工具调用片段有没有渲染出来。", 650, "ts td", "", 16), step=5)
    f.add(wrapped(20, 272, "三个开关的默认值（vLLM main，2026-12，cli_args.py:89-98）：--chat-template 默认 None（不覆盖模型自带模板）；"
                           "--trust-request-chat-template 默认 False；--chat-template-content-format 默认 auto。", 650, "ts td", "", 16), step=6)
    f.add(text(20, 336, "查法：/tokenizer_info 看服务端实际生效的模板，/tokenize 看渲染后的 token，再与模型侧对比。", "ts td"), step=7)
    f.save(OUT, anim=True)


def env_basics_triage():
    f = Fig("env-basics-triage", 720, 352, "版本错配的排查顺序")
    f.add(text(20, 26, "从宿主机往下走：哪一步失败，错配就在那一层；第一步报 CUDA 时不要去改框架版本", "tb"), step=0)
    steps = [
        ("① 宿主机看到卡", "nvidia-smi / npu-smi info", "驱动、固件"),
        ("② 容器看到卡", "docker run --entrypoint bash … nvidia-smi -L", "设备映射、容器运行时"),
        ("③ import torch", "python -c \"import torch; print(torch.version.cuda)\"", "torch 与运行时"),
        ("④ 设备可用", "torch.cuda.is_available() / torch.npu.is_available()", "驱动 + 运行时"),
        ("⑤ 分配显存", "torch.zeros(1, device=\"cuda\")", "驱动、内存碎片"),
        ("⑥ 最小推理", "离线跑一个小模型（1 条 prompt）", "框架与内核"),
        ("⑦ 服务启动", "curl /v1/models 与 /health_generate", "端口、模板、参数"),
    ]
    for i, (name, cmd, layer) in enumerate(steps):
        y = 46 + i * 42
        f.add(box(20, y, 150, 32, name, "cb" if i < 3 else "cw"), step=1 + i)
        f.add(text(180, y + 21, cmd, "ts td"), step=1 + i)
        f.add(text(696, y + 21, layer, "ts td", "e"), step=1 + i)
    f.add(text(20, 344, "只有 ⑤ 之后才会碰到算子内核：前四步失败是环境问题，不是模型问题。", "ts td"), step=8)
    f.save(OUT, anim=True)


def env_basics_query():
    f = Fig("env-basics-query", 720, 344, "两条线的官方查询入口")
    f.add(text(20, 26, "从上往下查：框架钉住运行时、运行时要求驱动；每次升级把这几行重新对一遍", "tb"), step=0)
    f.add(frame(20, 44, 340, 132, "NVIDIA 线（vLLM main → CUDA 13.2 这一代）"), step=1)
    f.add(frame(372, 44, 330, 132, "昇腾线（vllm-ascend v0.35.0rc1 这一行）"), step=4)
    nv = [
        "① 框架钉什么：Dockerfile 的 ARG 与 vllm/envs.py",
        "② 驱动下限：CUDA Release Notes 的 Table 3",
        "③ 容器 tag：nvidia/cuda:13.2.1-base-ubuntu24.04",
        "④ torch 轮子：download.pytorch.org/whl 的 cu132 索引",
    ]
    asc = [
        "① 矩阵整行：versioning_policy.md",
        "② 驱动/固件/CANN：华为 Ascend 兼容性查询页",
        "③ CANN 安装包：hiascend.com/cann/download",
        "④ 镜像 tag：quay.io/ascend/vllm-ascend:0.35.0rc1",
    ]
    for i, s in enumerate(nv):
        f.add(text(32, 84 + i * 22, s, "ts td"), step=2)
    for i, s in enumerate(asc):
        f.add(text(384, 84 + i * 22, s, "ts td"), step=5)
    f.add(text(20, 204, "驱动下限（CUDA Toolkit Release Notes，Table 3）：CUDA 13.x → ≥ 580；12.x → ≥ 525；11.x → ≥ 450。", "ts td"), step=7)
    f.add(text(20, 228, "nvidia-smi 打印的 CUDA Version 是驱动能支持的运行时上限，不是你容器里装的运行时（常见说法，以官方说明为准）。", "ts td"), step=7)
    f.add(text(20, 260, "昇腾不要跨行拼：安装文档写明矩阵里的版本是「作为一个兼容组合验证过」的（installation.md:47）。", "ts td"), step=8)
    f.add(text(20, 288, "两边同一条硬规则：换版本就换整行镜像 tag，不要只 pip 升级其中一个组件。", "ts td"), step=8)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (deploy_planning_budget, deploy_planning_goodput, deploy_planning_faildomains,
               model_prep_verify, model_prep_template, env_basics_triage, env_basics_query):
        fn()
        print("✓", fn.__name__)
