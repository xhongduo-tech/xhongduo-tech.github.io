#!/usr/bin/env python3
"""「实战与选型」组插图：decision-tree / deploy-checklist / troubleshooting / lab。

用法：python tools/make_figs_llm_inference_practice.py
输出：content/projects/topics/llm-inference/figs/<页面 id>-*.svg
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (A, Fig, arrow, axes, box, frame, grid, legend,  # noqa: E402
                           line, lines, text)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "llm-inference" / "figs"


def decision_tree_branches():
    f = Fig("decision-tree-branches", 720, 360, "选型决策树：硬件 → 场景 → 引擎")
    f.add(text(110, 26, "硬件", "ts td", "m") + text(340, 26, "场景", "ts td", "m")
          + text(590, 26, "引擎", "ts td", "m"), step=0)
    rows = [
        ("NVIDIA GPU", "高并发在线服务", "vLLM", "ca"),
        ("NVIDIA GPU", "离线批处理", "vLLM（吞吐优先）", "ca"),
        ("昇腾 NPU", "服务与批处理", "vLLM-Ascend", "cb"),
        ("CPU / 端侧", "单用户、低并发", "llama.cpp", "cw"),
        ("DeepSeek V4.1-Flash", "复现官方内核", "DeepInfer", "cp"),
    ]
    for i, (hw, scene, eng, cls) in enumerate(rows):
        y = 44 + i * 56
        f.add(box(20, y, 180, 42, hw, "c0"), step=1 + i)
        f.add(arrow(204, y + 21, 236, y + 21, "decision-tree-branches", "i"), step=1 + i)
        f.add(box(240, y, 200, 42, scene, "c0"), step=1 + i)
        f.add(arrow(444, y + 21, 476, y + 21, "decision-tree-branches", "a"), step=1 + i)
        f.add(box(480, y, 220, 42, eng, cls), step=1 + i)
    f.add(text(20, 340, "同一条硬件分支下，选哪个引擎取决于并发、延迟目标与运维能力，而不是「哪个更先进」。", "ts td"), step=7)
    f.save(OUT, anim=True)


def decision_tree_map():
    f = Fig("decision-tree-map", 720, 350, "并发规模与运维复杂度的定位图")
    x0, y0, w, h = 70, 40, 600, 220
    f.add(axes(x0, y0, w, h, xticks=[(0.08, "单用户"), (0.5, "中等并发"), (0.92, "高并发")],
               yticks=[(0.1, "低"), (0.55, "中"), (0.92, "高")]), step=0)
    f.add(text(x0 + w / 2, y0 + h + 42, "并发规模", "ts td", "m"), step=0)
    f.add(text(20, 28, "运维复杂度", "ts td"), step=0)
    items = [
        ("llama.cpp", 0.14, 0.18, "cw"),
        ("vLLM", 0.70, 0.42, "ca"),
        ("SGLang", 0.80, 0.62, "cb"),
        ("vLLM-Ascend", 0.55, 0.85, "cb"),
        ("DeepInfer", 0.88, 0.92, "cp"),
    ]
    for i, (name, fx, fy, cls) in enumerate(items):
        cx, cy = x0 + fx * w, y0 + h - fy * h
        f.add(box(cx - 62, cy - 16, 124, 32, name, cls), step=1 + i)
    f.add(text(20, 336, "右下角是「省事但扛不住并发」，左上角是「扛得住但要人管」；你的位置决定引擎。", "ts td"), step=6)
    f.save(OUT, anim=True)


def deploy_checklist_layers():
    f = Fig("deploy-checklist-layers", 720, 340, "上线前检查的四层")
    layers = [
        ("模型", ["权重哈希与来源", "分词器与 chat template", "量化档位与精度基线"], "cb"),
        ("环境", ["驱动 / 运行时版本对应", "镜像内容与体积", "版本矩阵核对"], "cw"),
        ("参数", ["显存预算", "批参数", "分块预填充与抢占"], "ca"),
        ("观测与回滚", ["指标与告警", "压测口径与基线", "回滚脚本与变更记录"], "cp"),
    ]
    for i, (name, items, cls) in enumerate(layers):
        y = 40 + i * 66
        f.add(box(20, y, 130, 54, name, cls), step=1 + i)
        f.add(lines(170, y + 16, items, "ts td", "", 16), step=1 + i)
    f.add(text(20, 320, "四层都过了再上线；任何一层没检查，出问题时你都会怀疑另外三层。", "ts td"), step=5)
    f.save(OUT, anim=True)


def deploy_checklist_order():
    f = Fig("deploy-checklist-order", 720, 320, "调参顺序：显存 → 批 → 延迟目标 → 验证")
    steps = [
        ("① 显存", "gpu_memory_utilization\nmax_model_len", "先让服务起得来"),
        ("② 批", "max_num_seqs\nmax_num_batched_tokens", "再让吞吐上去"),
        ("③ 延迟目标", "分块预填充\n抢占与准入", "再让尾延迟达标"),
        ("④ 验证", "goodput 压测\n回归对比", "确认没有按下葫芦浮起瓢"),
    ]
    for i, (t, params, why) in enumerate(steps):
        x = 14 + i * 176
        f.add(box(x, 50, 164, 84, t, "ca" if i == 3 else "cb", sub=why), step=1 + i)
        f.add(lines(x + 82, 152, params.split("\n"), "ts td", "m", 15), step=1 + i)
        if i:
            f.add(arrow(x - 12, 92, x - 2, 92, "deploy-checklist-order", "i"), step=1 + i)
    f.add(text(20, 200, "每一步只动一类参数，跑一次同样的压测，记录 goodput 与 P99。", "ts td"), step=5)
    f.add(text(20, 224, "反过来调（先压延迟再扩批）几乎总会得到一个「指标都好看但吞吐很低」的配置。", "ts td"), step=5)
    f.add(text(20, 290, "批参数默认值按显存与使用场景分档：vllm/engine/arg_utils.py 的 get_batch_defaults()。", "ts td"), step=6)
    f.save(OUT, anim=True)


def troubleshooting_symptom():
    f = Fig("troubleshooting-symptom", 720, 360, "症状 → 第一怀疑对象 → 排查动作")
    f.add(text(20, 26, "症状", "ts tb") + text(190, 26, "第一怀疑对象", "ts tb")
          + text(430, 26, "排查动作", "ts tb"), step=0)
    rows = [
        ("启动即 OOM", "显存预算", "降显存利用率与 max_model_len"),
        ("运行中 OOM", "并发与抢占", "降 max_num_seqs，看抢占计数"),
        ("吞吐上不去", "批大小 / 内核", "看批大小与注意力后端"),
        ("尾延迟尖峰", "排队与长提示词", "看排队长度与分块预填充"),
        ("输出漂移", "模板 / 量化 / 批不变性", "对齐模板，量精度，开批不变性"),
    ]
    for i, (s, who, act) in enumerate(rows):
        y = 44 + i * 54
        f.add(box(20, y, 160, 40, s, "cb"), step=1 + i)
        f.add(box(190, y, 230, 40, who, "c0"), step=1 + i)
        f.add(text(430, y + 25, act, "ts td"), step=1 + i)
    f.add(text(20, 330, "先定位阶段，再动参数；顺序错了会把两个问题搅在一起。", "ts td"), step=6)
    f.save(OUT, anim=True)


def troubleshooting_oom():
    f = Fig("troubleshooting-oom", 720, 320, "启动期 OOM 与运行期 OOM 的两条排查路径")
    f.add(box(20, 44, 200, 60, "启动期 OOM", "cb", sub="模型加载或 KV 初始化时"), step=0)
    f.add(box(20, 160, 200, 60, "运行期 OOM", "cw", sub="服务已经起来了"), step=1)
    f.add(lines(250, 62, ["权重 + 激活峰值超过预算", "→ 降 gpu_memory_utilization",
                          "→ 降 max_model_len", "→ 换更小的量化档位"], "ts td", "", 18), step=2)
    f.add(lines(250, 178, ["并发或序列长度超预期", "→ 降 max_num_seqs / max_num_active_seqs",
                           "→ 开 KV 量化或换 MLA 模型", "→ 检查是否有请求绕过准入"], "ts td", "", 18), step=3)
    f.add(text(20, 270, "共同点：先用启动日志里的显存数字确认，是「固定开销」还是「随并发增长」的那部分。", "ts td"), step=4)
    f.save(OUT, anim=True)


def lab_paged_kv():
    f = Fig("lab-paged-kv", 720, 320, "分页 KV：逻辑块、块表与物理块池")
    f.add(text(20, 26, "逻辑顺序连续，物理位置可以不连续；块表是唯一的映射", "tb"), step=0)
    f.add(text(20, 58, "请求 A 的逻辑块", "ts tb"), step=1)
    for i in range(4):
        f.add(box(20 + i * 50, 68, 44, 28, f"L{i}", "cb"), step=1)
    f.add(text(20, 118, "请求 B 的逻辑块", "ts tb"), step=2)
    for i in range(2):
        f.add(box(20 + i * 50, 128, 44, 28, f"L{i}", "cw"), step=2)
    f.add(text(250, 58, "块表 A", "ts tb"), step=3)
    f.add(box(250, 68, 170, 28, "7 · 2 · 9 · 4", "c0"), step=3)
    f.add(text(250, 118, "块表 B", "ts tb"), step=4)
    f.add(box(250, 128, 170, 28, "7 · 5", "c0"), step=4)
    f.add(text(460, 58, "物理块池（12 块）", "ts tb"), step=5)

    def cls_fn(r, c):
        idx = r * 6 + c
        if idx == 7:
            return "cw"
        if idx in (2, 9, 4):
            return "ca"
        if idx == 5:
            return "cb"
        return "c0"

    f.add(grid(460, 68, 2, 6, 34, 28, cls_fn, label_fn=lambda r, c: r * 6 + c, gap=4), step=5)
    f.add(text(20, 190, "物理块 7 被两个请求共享（引用计数 2）：谁要写，谁先复制一份。", "ts td"), step=6)
    f.add(text(20, 214, "逻辑块连续，所以注意力内核按块表逐块寻址即可，不需要连续显存。", "ts td"), step=6)
    f.add(text(20, 270, "实验里用 numpy 把这个映射跑一遍，验证按块 gather 与连续存储的结果一致。", "ts td"), step=7)
    f.save(OUT, anim=True)


def lab_continuous_batch():
    f = Fig("lab-continuous-batch", 720, 290, "迭代级组批：每一步重新组批")
    f.add(text(20, 26, "每一步都重新决定「这一步谁上」：完成的退出，等待的补进来", "tb"), step=0)
    plan = [
        ("第 1 步", ["A", "B", "C", "D"], "满批"),
        ("第 2 步", ["A", "B", "C", "D"], "都在跑"),
        ("第 3 步", ["A", "B", "E"], "C、D 结束，E 补入"),
        ("第 4 步", ["A", "B", "E", "F"], "F 补入，回到满批"),
    ]
    colors = {"A": "cb", "B": "cb", "C": "cw", "D": "cw", "E": "ca", "F": "ca"}
    for i, (title, reqs, note) in enumerate(plan):
        x = 20 + i * 176
        f.add(frame(x, 50, 160, 170, title), step=1 + i)
        for k, r in enumerate(reqs):
            f.add(box(x + 12, 78 + k * 30, 136, 24, f"请求 {r}", colors[r]), step=1 + i)
        f.add(text(x + 80, 206, note, "ts td", "m"), step=1 + i)
    f.add(text(20, 250, "静态批在第 3 步会让槽位空着等最长的请求；连续批立刻把 E、F 塞进去。", "ts td"), step=5)
    f.save(OUT, anim=True)


if __name__ == "__main__":
    for fn in (decision_tree_branches, decision_tree_map, deploy_checklist_layers,
               deploy_checklist_order, troubleshooting_symptom, troubleshooting_oom,
               lab_paged_kv, lab_continuous_batch):
        fn()
        print("✓", fn.__name__)
