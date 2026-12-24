#!/usr/bin/env python3
"""部署专题「部署前的准备」插图：deploy-planning / model-prep / env-basics。

用法：python tools/make_figs_deployment_prepare.py
输出：content/projects/topics/inference-deployment/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (A, Fig, arrow, box, line, lines, text)  # noqa: E402

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "inference-deployment" / "figs"


def deploy_planning_slo():
    f = Fig("deploy-planning-slo", 720, 320, "从业务需求到引擎参数的四层翻译")
    f.add(text(20, 26, "每一层只回答一个问题；上一层没定清楚，下一层只能靠猜", "tb"), step=0)
    layers = [
        ("业务场景", ["对话 / 补全 / 批处理", "用户是谁、容忍多久"], "cb"),
        ("用户可感知", ["首字等多久", "每个字多快", "失败率"], "cw"),
        ("引擎指标", ["TTFT / TPOT / ITL", "并发与吞吐 / goodput"], "ca"),
        ("参数与形态", ["批大小 / 显存预算", "分块预填充 / 副本数"], "cp"),
    ]
    for i, (name, items, cls) in enumerate(layers):
        y = 44 + i * 62
        f.add(box(20, y, 130, 48, name, cls), step=1 + i)
        f.add(lines(168, y + 18, items, "ts td", "", 16), step=1 + i)
        if i:
            f.add(arrow(85, y - 12, 85, y - 2, "deploy-planning-slo", "i"), step=1 + i)
    f.add(text(20, 306, "最常见的返工：跳过第二层直接定参数，上线后才发现用户感知的是首字延迟。", "ts td"), step=5)
    f.save(OUT, anim=True)


def deploy_planning_cost():
    f = Fig("deploy-planning-cost", 720, 330, "成本、延迟与可用性的三角约束")
    f.add(text(20, 26, "三个目标互相挤压：先定哪两个，第三个就由它们决定", "tb"), step=0)
    f.add(box(280, 50, 160, 46, "延迟目标", "ca", sub="TTFT / TPOT / P99"), step=1)
    f.add(box(60, 170, 160, 46, "成本上限", "cb", sub="每百万 token 多少钱"), step=2)
    f.add(box(500, 170, 160, 46, "可用性", "cw", sub="冗余与恢复时间"), step=3)
    f.add(line(300, 96, 180, 170, "lnd") + line(420, 96, 540, 170, "lnd")
          + line(220, 193, 500, 193, "lnd"), step=4)
    f.add(text(360, 240, "三条边上的取舍：压延迟要加卡（成本↑），要可用性要冗余（成本↑），", "ts td", "m"), step=5)
    f.add(text(360, 262, "只压成本就要接受更长的尾延迟或更少的冗余。", "ts td", "m"), step=5)
    f.add(text(20, 306, "部署形态只是这个三角的一个解：自建（可控但贵）、托管（省事但受限）、混合。", "ts td"), step=6)
    f.save(OUT, anim=True)


def model_prep_pipeline():
    f = Fig("model-prep-pipeline", 720, 320, "模型准备的五步流水线")
    steps = [("① 来源", "官方仓库 / 镜像", "cb"), ("② 校验", "哈希与格式", "cb"),
             ("③ 量化", "按显存与延迟决定", "cw"), ("④ 分词器与模板", "必须与训练一致", "ca"),
             ("⑤ 许可证", "商用与分发条款", "cp")]
    for i, (t, s, cls) in enumerate(steps):
        x = 14 + i * 140
        f.add(box(x, 60, 128, 56, t, cls, sub=s), step=1 + i)
        if i:
            f.add(arrow(x - 10, 88, x - 2, 88, "model-prep-pipeline", "i"), step=1 + i)
    f.add(text(20, 150, "第 ④ 步错了不会报错，只会静默掉质量；第 ⑤ 步错了可能上线后才暴露。", "ts td"), step=6)
    f.add(text(20, 174, "第 ③ 步不是必选项：先跑通 fp16 基线，再决定要不要量化。", "ts td"), step=6)
    f.add(text(20, 250, "每一步都要留记录：来源、哈希、量化配置、模板版本、许可证。", "ts td"), step=7)
    f.save(OUT, anim=True)


def model_prep_quantize():
    f = Fig("model-prep-quantize", 720, 320, "什么时候先量化")
    f.add(text(20, 26, "先问显存够不够，再问带宽够不够，最后才问精度能不能接受", "tb"), step=0)
    rows = [
        ("显存装不下", "必须量化或加卡", "fp8 / int4 / 更多卡", "ca"),
        ("装得下但解码慢", "量化有收益", "带宽受限：字节减半，步时间减半", "cb"),
        ("预填充慢", "量化收益小", "算力受限：看 fp8 内核是否可用", "cw"),
        ("精度敏感", "先做基线", "先 fp16 基线，再逐项量化回归", "cp"),
    ]
    for i, (cond, verdict, detail, cls) in enumerate(rows):
        y = 48 + i * 56
        f.add(box(20, y, 150, 42, cond, cls), step=1 + i)
        f.add(box(190, y, 160, 42, verdict, "c0"), step=1 + i)
        f.add(text(366, y + 26, detail, "ts td"), step=1 + i)
    f.add(text(20, 300, "顺序反了会白做：先量化再发现是算力瓶颈，省下的时间又被反量化吃掉。", "ts td"), step=5)
    f.save(OUT, anim=True)


def env_basics_stack():
    f = Fig("env-basics-stack", 720, 330, "环境栈的五层")
    layers = [
        ("驱动与固件", "内核模块、nvidia-smi 可见", "cb"),
        ("CUDA 运行时", "容器基础镜像提供", "cw"),
        ("容器与依赖", "Python、torch、通信库", "c0"),
        ("推理框架", "vLLM / vLLM-Ascend / llama.cpp", "ca"),
        ("模型权重", "挂载或对象存储，不进镜像", "cp"),
    ]
    for i, (name, note, cls) in enumerate(layers):
        y = 44 + i * 52
        f.add(box(20, y, 200, 42, name, cls), step=1 + i)
        f.add(text(240, y + 26, note, "ts td"), step=1 + i)
        if i:
            f.add(arrow(120, y - 10, 120, y - 2, "env-basics-stack", "i"), step=1 + i)
    f.add(text(20, 310, "版本自下而上对齐：上层要求下层，下层不要求上层；错配的症状通常出现在最上层。", "ts td"), step=6)
    f.save(OUT, anim=True)


def env_basics_matrix():
    f = Fig("env-basics-matrix", 720, 320, "版本矩阵怎么查：先定框架，再往下对齐")
    f.add(text(20, 26, "从上往下查：框架要求的运行时版本 → 运行时要求的驱动版本", "tb"), step=0)
    f.add(box(20, 50, 200, 46, "① 框架版本", "ca", sub="如 vLLM main"), step=1)
    f.add(box(260, 50, 200, 46, "② 运行时要求", "cb", sub="源码与镜像里的 CUDA 版本"), step=2)
    f.add(box(500, 50, 200, 46, "③ 驱动要求", "cw", sub="官方兼容表"), step=3)
    f.add(arrow(224, 73, 256, 73, "env-basics-matrix", "i"), step=2)
    f.add(arrow(464, 73, 496, 73, "env-basics-matrix", "i"), step=3)
    f.add(text(20, 130, "vLLM main（2026-12）里的两个线索：", "ts tb"), step=4)
    f.add(text(20, 154, "· vllm/envs.py：VLLM_MAIN_CUDA_VERSION = \"13.2\"", "ts td"), step=4)
    f.add(text(20, 176, "· docker/Dockerfile：ARG CUDA_VERSION=13.2.1（基础镜像 nvidia/cuda:<版本>-base-ubuntu）", "ts td"), step=4)
    f.add(text(20, 210, "症状对照：驱动太旧 → 启动即报 CUDA 错误；torch 与运行时不一致 → import 失败；", "ts td"), step=5)
    f.add(text(20, 232, "镜像里缺算子依赖 → 跑到一半才报错。", "ts td"), step=5)
    f.add(text(20, 290, "版本不要凭记忆：每次升级都从这三层重新对一遍。", "ts td"), step=6)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (deploy_planning_slo, deploy_planning_cost, model_prep_pipeline,
               model_prep_quantize, env_basics_stack, env_basics_matrix):
        fn()
        print("✓", fn.__name__)
