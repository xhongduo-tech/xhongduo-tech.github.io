#!/usr/bin/env python3
"""部署专题「验收与上线」插图：acceptance / rollout / case-studies。

用法：python tools/make_figs_deployment_accept.py
输出：content/projects/topics/inference-deployment/figs/<页面 id>-*.svg

事实来源（2026-12 的 vllm main，提交 2bf3418）：
  - vllm/benchmarks/lib/utils.py:161（compute_tpot）、:146（summarize_latencies_ms，用 np.percentile）
  - vllm/benchmarks/serve.py:17（--request-rate 默认 inf）、:1882-1925（request-rate/burstiness/probe/warmups）、
    :1903（--probe-request-rate 帮助文本）、:1917（--num-warmups 带 cache_salt）、:738-760（goodput）、:860（request_goodput）
  - vllm/envs.py:101、:667（VLLM_BATCH_INVARIANT 默认 False，注释写 NVIDIA cc >= 9.0）
  - docs/features/batch_invariance.md:22（文档写 NVIDIA cc 8.0+，beta）
  - benchmarks/benchmark_batch_invariance.py（量批不变模式的开销）
  - vllm/benchmarks/datasets/datasets.py:1652（--dataset-name 选项）
  - docs/serving/online_serving/README.md:100-117（/health 与 /health_generate 分工）、:203-207（checkpoint 准备/恢复）
  - /tmp/rs-src/llama.cpp/common/arg.cpp:1556/1680/1843/2530/2628/2903（-t/-c/-fa/-ctk/-np/-ngl）

算例常量（正文与图一致；示例量级，不是实测值）：
  - 8B bf16：权重 15 GiB；32 层、8 个 KV 头、head_dim 128 → 每 token KV 128 KiB
  - KV 池 40 GiB（示例）→ 327 680 token 的 KV 容量
  - H100 SXM 显存带宽量级 3.35 TB/s；每步固定开销 8 ms（示例）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import (  # noqa: E402
    Fig, arrow, axes, badge, bar, box, elbow, frame, legend, line, polyline, rect, text, wrapped,
)

OUT = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics" / "inference-deployment" / "figs"

# 算例常量（与正文代码块一致）
KV_PER_TOKEN = 2 * 32 * 8 * 128 * 2          # 131 072 B = 128 KiB
KV_POOL_BYTES = 40 * 1024**3                  # 40 GiB
KV_CAPACITY_TOKENS = KV_POOL_BYTES // KV_PER_TOKEN   # 327 680


# ---------------------------------------------------------------- acceptance

def acceptance_layers():
    f = Fig("acceptance-layers", 720, 270, "验收三关：正确性 → 性能 → 压测")
    f.add(text(20, 26, "验收分三关，顺序不能换：算错的东西快没有意义，口径错的数字没有意义", "tb"), step=0)
    cols = [
        ("① 正确性", "算得对不对", "cb", "同输入同 seed 比输出；固定评测集比分数；批不变比确定性"),
        ("② 性能", "快不快、稳不稳", "cw", "开环有限速率；goodput 而非峰值吞吐；P99 要有样本量"),
        ("③ 压测", "扛不扛得住真实流量", "cp", "真实长度分布；预热不预热前缀缓存；探测请求测邻居噪声"),
    ]
    for i, (name, sub, cls, note) in enumerate(cols):
        x = 20 + i * 236
        f.add(box(x, 44, 208, 54, name, cls, sub=sub), step=1 + i)
        f.add(wrapped(x, 118, note, 196, "ts td", ""), step=1 + i)
        if i:
            f.add(arrow(x - 24, 71, x - 4, 71, "acceptance-layers", "i"), step=1 + i)
    f.add(rect(16, 162, 688, 36, "ca", 5), step=5)
    f.add(text(28, 185, "三关都过才进灰度；任何一关不过就退回改配置——不许「先上线再看」", "ts", "").replace(' class="ts"', ' class="ts tb"'), step=5)
    f.add(text(20, 228, "验收记录 = 命令 + 全部参数 + 数据与 seed + SLO + 输出 json；能重放才算证据。", "ts td"), step=5)
    f.add(text(20, 252, "阈值不写死：先跑基线两次量出噪声带，再定「差多少算差」。", "ts td"), step=5)
    f.save(OUT, anim=True)


def acceptance_correctness():
    f = Fig("acceptance-correctness", 720, 300, "正确性验收的三条路径：比什么、怎么判")
    f.add(text(20, 26, "正确性验收有三条路径，判据都写成「可复算的差」，而不是「看起来一样」", "tb"), step=0)
    f.add(text(48, 52, "路径", "ts tb"), step=1)
    f.add(text(180, 52, "比什么", "ts tb"), step=1)
    f.add(text(400, 52, "判定写法（阈值来自你的 SLO 与噪声带）", "ts tb"), step=1)
    f.add(line(16, 60, 704, 60, "lnd"), step=1)
    rows = [
        ("输出对齐", "换后端 / 换参数 / 升级引擎",
         "同 prompt、同 seed 贪心解码，比逐 token 前缀一致与首个分歧位置",
         "分歧率 ≤ x%（示例 0.1%），且分歧点落在语义容错窗口之后", "cb"),
        ("精度回归", "换权重 / 量化 / 精度档",
         "固定评测集上的任务分数，与基线在同一张卡上重跑两次的差",
         "Δ 落在重跑噪声带内（示例 ±0.5 分，量级）；不看单题", "cw"),
        ("确定性", "RL rollout / 审计回放",
         "同一条请求在 batch=1 与 batch=N 下是否逐 token 相同",
         "VLLM_BATCH_INVARIANT=1 + 固定 seed；用批不变基准量代价", "cp"),
    ]
    for i, (name, sub, what, judge, cls) in enumerate(rows):
        y = 74 + i * 62
        f.add(badge(30, y + 16, str(i + 1), cls), step=2 + i)
        f.add(text(48, y + 16, name, "tb"), step=2 + i)
        f.add(text(48, y + 33, sub, "ts td"), step=2 + i)
        f.add(wrapped(180, y + 16, what, 206, "ts td", ""), step=2 + i)
        f.add(wrapped(400, y + 16, judge, 296, "ts td", ""), step=2 + i)
    f.add(text(20, 262, "三条路径不是三选一：换运行时先跑输出对齐，换权重先跑精度回归，要回放再加确定性。", "ts td"), step=6)
    f.add(text(20, 284, "阈值不写死：先跑基线两次量出噪声带，再定「差多少算差」。", "ts td"), step=6)
    f.save(OUT, anim=True)


def acceptance_pipeline():
    f = Fig("acceptance-pipeline", 720, 250, "验收流水线：五步，每步一个检查点")
    f.add(text(20, 26, "把一次验收压成一条流水线：口径定了才配跑，跑完必须能重放", "tb"), step=0)
    steps = [
        ("① 定口径", "cb", "开环、有限到达率、固定长度分布与 SLO"),
        ("② 预热", "cb", "--num-warmups 带 cache_salt，不预热前缀缓存"),
        ("③ 主负载", "cw", "--num-prompts ≥ 300 才谈 P99；--request-rate 定速"),
        ("④ 探测", "cw", "--probe-request-rate 绕过并发闸门，测邻居噪声"),
        ("⑤ 判定", "ca", "goodput / P99 / 抢占 → 三道门槛 → 归档"),
    ]
    for i, (name, cls, note) in enumerate(steps):
        x = 16 + i * 142
        f.add(box(x, 44, 126, 44, name, cls), step=1 + i)
        f.add(wrapped(x, 104, note, 118, "ts td", ""), step=1 + i)
        if i:
            f.add(arrow(x - 15, 66, x - 3, 66, "acceptance-pipeline", "i"), step=1 + i)
    f.add(rect(16, 168, 688, 34, "c0", 5), step=7)
    f.add(text(28, 190, "归档：命令 + 全部参数 + dataset 与 seed + SLO + --save-detailed 的 json", "ts td"), step=7)
    f.add(text(20, 232, "没有归档的压测不是证据：下周换个人重跑，复现不出来。", "ts td"), step=7)
    f.save(OUT, anim=True)


def acceptance_samplesize():
    f = Fig("acceptance-samplesize", 720, 300, "要报 P99，样本量得够：n = ln(1−C) / ln(q)")
    f.add(text(20, 26, "以 95% 把握至少打到一个落在该分位以上的样本，需要的请求数", "tb"), step=0)
    f.add(text(20, 48, "n = ln(0.05) / ln(q)，q 是分位；样本不够时「P99」只由一两条请求决定", "ts td"), step=1)
    rows = [("P90", 29), ("P99", 299), ("P99.5", 598), ("P99.9", 2995)]
    scale = 560 / 3000
    for i, (lab, n) in enumerate(rows):
        y = 72 + i * 52
        f.add(text(20, y + 17, lab, "ts tb"), step=2 + i)
        f.add(bar(90, y, n * scale, 24, "", "ca" if i == 1 else "cw"), step=2 + i)
        f.add(text(90 + n * scale + 8, y + 17, str(n), "ts td"), step=2 + i)
    f.add(text(20, 288, "100 条请求里只有一条决定 P99，它有多抖根本看不见。", "ts td"), step=7)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- rollout

def rollout_versions():
    f = Fig("rollout-versions", 720, 280, "变更四元组 → 版本 ID → 回滚的把手")
    f.add(text(20, 26, "一次变更 = 四样东西；把它们合成一个版本 ID，回滚才有对象", "tb"), step=0)
    items = [
        ("① 镜像 digest", "tag 会被覆盖，digest 不会", "cb"),
        ("② 权重哈希", "safetensors 的 sha256，量化前后都记", "cb"),
        ("③ 启动参数", "整条命令或配置文件的内容哈希", "cw"),
        ("④ SLO 与口径", "阈值、数据集、长度分布、到达率", "cw"),
    ]
    for i, (name, sub, cls) in enumerate(items):
        y = 44 + i * 50
        f.add(box(20, y, 300, 42, name, cls, sub=sub), step=1 + i)
        f.add(line(322, y + 21, 366, y + 21, "ln"), step=1 + i)
    f.add(line(366, 65, 366, 215, "ln"), step=5)
    f.add(arrow(366, 128, 416, 128, "rollout-versions", "i"), step=5)
    f.add(box(420, 78, 280, 100, "版本 ID\nsha256(四元组) 前 12 位\n→ v2026-12-24-a", "ca"), step=5)
    f.add(text(20, 240, "发布、灰度、回滚都只引用版本 ID：出事时不用现查「上次是什么」。", "ts td"), step=6)
    f.add(text(20, 262, "两个版本只差一个参数，也必须有不同 ID——否则回滚会退到半路。", "ts td"), step=6)
    f.save(OUT, anim=True)


def rollout_shadow():
    f = Fig("rollout-shadow", 720, 320, "影子流量：用户只看基线，候选只被记录")
    f.add(text(20, 26, "影子流量把真实请求复制一份给候选：用户看到基线返回，候选只用来比对", "tb"), step=0)
    f.add(box(16, 56, 150, 60, "线上入口\n网关 / 路由", "cb"), step=1)
    f.add(box(250, 44, 190, 50, "基线副本", "ca", sub="用户看到它的返回"), step=2)
    f.add(box(250, 134, 190, 50, "候选副本", "cw", sub="返回被丢弃，只记录"), step=3)
    f.add(box(500, 80, 196, 56, "对比器", "cp", sub="差异率 / 延迟 / 错误"), step=4)
    f.add(elbow(168, 76, 246, 69, "rollout-shadow", "i", "ln", first="h"), step=2)
    f.add(elbow(168, 98, 246, 159, "rollout-shadow", "i", "ln", first="h"), step=3)
    f.add(arrow(442, 69, 496, 96, "rollout-shadow", "i"), step=4)
    f.add(arrow(442, 159, 496, 122, "rollout-shadow", "i"), step=4)
    f.add(text(20, 216, "检查点 1：候选的 QPS 与线上一致（复制比例 × 到达率），否则比的是两份不同的流量。", "ts td"), step=5)
    f.add(text(20, 240, "检查点 2：影子跑独立副本，别和基线共享卡——影子会把真实流量的尾延迟拖慢。", "ts td"), step=5)
    f.add(text(20, 264, "检查点 3：对比口径固定：同 prompt、同 seed、贪心解码；记差异率与首个分歧位置。", "ts td"), step=5)
    f.add(text(20, 296, "影子能验「质量与功能」，验不了「尾延迟」：它不背真实用户，压不出真实背压。", "ts td"), step=6)
    f.save(OUT, anim=True)


def rollout_canary():
    f = Fig("rollout-canary", 720, 300, "灰度五档：每档看三个数，过了才放下一档")
    f.add(text(20, 26, "灰度阶梯 1% → 5% → 25% → 50% → 100%：每一档都有观察窗口与放行判据", "tb"), step=0)
    f.add(text(20, 48, "每档只看三个数：5xx 与超时率、P99 延迟、业务回退信号（重试 / 放弃）", "ts td"), step=1)
    stages = [("1%", 26, "≥ 30 min"), ("5%", 40, "≥ 30 min"), ("25%", 68, "≥ 1 h"),
              ("50%", 92, "≥ 2 h"), ("100%", 120, "—")]
    for i, (share, h, win) in enumerate(stages):
        x = 40 + i * 134
        top = 200 - h
        f.add(bar(x, top, 110, h, "", "ca" if i == 0 else "cw"), step=2 + i)
        f.add(text(x + 55, top - 9, share, "ts tb", "m"), step=2 + i)
        f.add(text(x + 55, 222, win, "ts td", "m"), step=2 + i)
        if i:
            f.add(arrow(x - 26, 212, x - 6, 212, "rollout-canary", "i"), step=2 + i)
    f.add(line(24, 200, 700, 200, "axis"), step=2)
    f.add(text(20, 254, "放行：三个数都在阈值内才加档；任一破线 → 停在这一档，按回滚条件处理。", "ts td"), step=8)
    f.add(text(20, 278, "粘性：多轮对话按会话粘同一版本，否则用户会在两版之间来回跳。", "ts td"), step=8)
    f.save(OUT, anim=True)


def rollout_rollback():
    f = Fig("rollout-rollback", 720, 300, "回滚触发：信号、阈值、谁执行")
    f.add(text(20, 26, "回滚条件写成可判定的一行：什么信号、超过多少、持续多久、谁来执行", "tb"), step=0)
    f.add(text(48, 52, "信号", "ts tb"), step=1)
    f.add(text(132, 52, "触发（阈值按你的 SLO 定，下面是写法）", "ts tb"), step=1)
    f.add(text(500, 52, "谁执行", "ts tb"), step=1)
    f.add(line(16, 60, 704, 60, "lnd"), step=1)
    rows = [
        ("错误率", "5xx 与超时占比 > 基线 + 1 个百分点，持续 5 min", "自动：网关按版本摘流", "ca"),
        ("延迟", "P99 TTFT 或 ITL > SLO 的 2 倍，持续 5 min", "自动：回滚到上一版本 ID", "ca"),
        ("健康", "/health_generate 连续 503，或进程 OOM 重启", "自动：摘流重启，不自动换版本", "cw"),
        ("质量", "抽样对比分歧率上升，或人工抽检发现退化", "手动：当班决定，走同一 ID 回滚", "cp"),
    ]
    for i, (name, trig, who, cls) in enumerate(rows):
        y = 72 + i * 52
        f.add(badge(30, y + 14, str(i + 1), cls), step=2 + i)
        f.add(text(48, y + 14, name, "tb"), step=2 + i)
        f.add(wrapped(132, y + 14, trig, 350, "ts td", ""), step=2 + i)
        f.add(wrapped(500, y + 14, who, 190, "ts td", ""), step=2 + i)
    f.add(text(20, 288, "自动回滚要和「先摘流再回滚」配套：带病实例继续接流量，回滚也来不及。", "ts td"), step=7)
    f.save(OUT, anim=True)


def rollout_record():
    f = Fig("rollout-record", 720, 300, "变更记录：一屏之内能回答「改了什么、凭什么、怎么退」")
    f.add(text(20, 26, "变更记录不是审批日志：它要让人在不点开任何历史的情况下复现与回滚", "tb"), step=0)
    f.add(rect(16, 44, 500, 214, "c0", 6), step=1)
    rows = [
        "version:  v2026-12-24-a",
        "change:   kv cache fp8 + max_num_seqs 1024 -> 512",
        "why:      长 prompt 混跑时 ITL 的 P99 破线",
        "evidence: acceptance-2026-12-24.json",
        "slo:      ttft:800 tpot:30",
        "before:   goodput 18.2  p99_itl 46 ms  preempt 0",
        "after:    goodput 21.0  p99_itl 27 ms  preempt 0",
        "rollback: k8s rollout undo deploy/vllm-chat -> v2026-12-20-c",
        "owner:    @alice   approved: @bob",
    ]
    for i, s in enumerate(rows):
        f.add(text(28, 68 + i * 21, s, "ts td"), step=2 + i)
    f.add(wrapped(532, 74, "① 自描述：不点开历史也知道改了什么", 172, "ts td", ""), step=6)
    f.add(wrapped(532, 140, "② 带口径：数字与验收记录用同一份命令跑出来", 172, "ts td", ""), step=6)
    f.add(wrapped(532, 206, "③ 可回滚：回滚命令写在同一行，出事不用现查", 172, "ts td", ""), step=6)
    f.add(text(20, 284, "评审只看三行：change、before/after、rollback；其余是证据。", "ts td"), step=7)
    f.save(OUT, anim=True)


# ---------------------------------------------------------------- case-studies

def case_studies_matrix():
    f = Fig("case-studies-matrix", 720, 350, "四个场景的需求、选型、验收口径对照")
    f.add(text(20, 24, "四个场景不是四套参数，而是四组约束：先看哪个指标被卡住，再定旋钮", "tb"), step=0)
    f.add(text(28, 50, "场景", "ts tb"), step=1)
    f.add(text(132, 50, "需求特征", "ts tb"), step=1)
    f.add(text(284, 50, "关键选型", "ts tb"), step=1)
    f.add(text(492, 50, "验收口径", "ts tb"), step=1)
    f.add(line(16, 58, 704, 58, "lnd"), step=1)
    rows = [
        ("低延迟对话", "TTFT 与 ITL 敏感；输出短；并发中等", "cb",
         "8B bf16、TP=4 或双副本、interactivity、下调 max_num_seqs",
         "goodput(ttft:500 tpot:30)；P99 ITL；抢占=0"),
        ("高吞吐批处理", "不看延迟；单任务大；成本敏感", "ca",
         "throughput 模式、大批、离线档 token 预算、可上量化",
         "离线输出吞吐 + 每百万 token 成本（e2el 宽松）"),
        ("长上下文问答", "输入 32K+；并发低；RAG 前缀共享", "cw",
         "长 max_model_len、KV fp8、前缀缓存、分块预填充",
         "goodput(ttft:5000 tpot:50)；抢占计数；KV 水位"),
        ("端侧助手", "无网、隐私、单用户、内存有限", "cp",
         "llama.cpp、Q4 量化、-ngl 卸载层数、短上下文",
         "tokens/s、首 token、常驻内存上限"),
    ]
    for i, (name, need, cls, pick, slo) in enumerate(rows):
        y = 68 + i * 68
        f.add(badge(30, y + 14, str(i + 1), cls), step=2 + i)
        f.add(text(48, y + 14, name, "tb"), step=2 + i)
        f.add(wrapped(132, y + 14, need, 142, "ts td", ""), step=2 + i)
        f.add(wrapped(284, y + 14, pick, 198, "ts td", ""), step=2 + i)
        f.add(wrapped(492, y + 14, slo, 200, "ts td", ""), step=2 + i)
    f.add(text(20, 338, "图里的数字是示例量级；每个场景的复算代码与判定写法在正文。", "ts td"), step=7)
    f.save(OUT, anim=True)


def case_studies_dialog():
    f = Fig("case-studies-dialog", 720, 300, "低延迟对话的容量算例：KV 与 TPOT 谁先卡住")
    f.add(text(20, 24, "两个上限谁小谁说话：KV 池能装几条，与 TPOT 目标下的单步批量", "tb"), step=0)
    f.add(frame(16, 42, 316, 200, "每 token 的 KV（8B bf16、32 层、8 个 KV 头）"), step=1)
    rows = [
        "KV/token = 2 × 32 层 × 8 头 × 128 维 × 2 B",
        "         = 131 072 B = 128 KiB",
        "1 条请求（1024 入 + 128 出）→ 144 MiB",
        "KV 池 40 GiB = 327 680 token 容量",
        "→ KV 维度下的并发上限 284 条",
        "TPOT 30 ms：单步批量上限 381 → KV 先卡住",
        "TPOT 20 ms：单步批量上限 159 → TPOT 先卡住",
    ]
    for i, s in enumerate(rows):
        f.add(text(28, 82 + i * 21, s, "ts td"), step=2 + i)
    f.add(frame(344, 42, 360, 200, "同一块 KV 池、不同上下文能装几条"), step=4)
    for i, (ln_, n) in enumerate([(1152, 284), (4096, 80), (8192, 40)]):
        y = 88 + i * 52
        f.add(text(356, y + 16, f"{ln_} token", "ts td"), step=5 + i)
        f.add(bar(452, y, n / 284 * 200, 22, "", "ca" if i == 0 else "cw"), step=5 + i)
        f.add(text(460 + n / 284 * 200, y + 16, str(n), "ts td"), step=5 + i)
    f.add(text(20, 278, "同一块 KV 池：上下文翻 8 倍，并发就从 284 掉到 40 条。", "ts td"), step=8)
    f.save(OUT, anim=True)


def case_studies_batch():
    f = Fig("case-studies-batch", 720, 320, "离线批处理：吞吐随批量上升，很快撞上带宽渐近线")
    f.add(text(20, 24, "每步时间 ≈ (权重 + 批量 × 每请求 KV) ÷ (TP × 带宽) + 固定开销；吞吐 = 批量 ÷ 每步时间", "tb"), step=0)
    TP = 8
    W, K, BW, fixed = 15 * 1024**3, 4608 * KV_PER_TOKEN, 3.35e12 * TP, 0.008
    ox, oy, pw, ph, ymax = 74, 56, 600, 180, 48000
    xs = [1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512]
    pts = []
    for b in xs:
        t = (W + b * K) / BW + fixed
        pts.append((ox + (b - 1) / 511 * pw, oy + ph - (b / t) / ymax * ph))
    f.add(axes(ox, oy, pw, ph,
               xticks=[(0, "1"), (0.25, "128"), (0.5, "256"), (0.75, "384"), (1, "512")],
               yticks=[(0, "0"), (0.25, "12k"), (0.5, "24k"), (0.75, "36k"), (1.0, "48k")]), step=1)
    f.add(polyline(pts, "va"), step=2)
    asym = BW / K
    ay = oy + ph - asym / ymax * ph
    f.add(line(ox, ay, ox + pw, ay, "lnd"), step=3)
    f.add(text(ox + pw - 4, ay - 8, "渐近线 = TP × 带宽 ÷ 每请求 KV ≈ 44k token/s", "ts td", "e"), step=3)
    f.add(text(24, 50, "输出\n token/s", "ts td"), step=1)
    f.add(text(ox + pw, 278, "单步批量（条）", "ts td", "e"), step=4)
    f.add(text(20, 302, "批量 512 条比 256 条多 43% 吞吐，单步从 14.4 ms 涨到 20.1 ms。", "ts td"), step=5)
    f.save(OUT, anim=True)


def case_studies_longctx():
    f = Fig("case-studies-longctx", 720, 300, "长上下文：每请求 KV 随长度线性涨，并发上限线性掉")
    f.add(text(20, 24, "KV 池 40 GiB、每 token 128 KiB：上下文翻倍，能同时跑的请求就减半", "tb"), step=0)
    f.add(line(56, 250, 700, 250, "axis"), step=1)
    f.add(line(56, 80, 56, 250, "axis"), step=1)
    scale = 170 / 80
    data = [("4K", 80), ("8K", 40), ("16K", 20), ("32K", 10), ("64K", 5), ("128K", 2)]
    for i, (lab, n) in enumerate(data):
        x = 72 + i * 100
        h = n * scale
        f.add(bar(x, 250 - h, 64, h, "", "ca" if i < 3 else "cw"), step=2 + i)
        f.add(text(x + 32, 250 - h - 8, str(n), "ts td", "m"), step=2 + i)
        f.add(text(x + 32, 270, lab, "ts td", "m"), step=2 + i)
    f.add(text(20, 292, "要 32K 还扛 20 并发：KV 量化到 fp8（每 token 减半）、加卡、或把并发承诺降下来。", "ts td"), step=8)
    f.save(OUT, anim=True)


def case_studies_edge():
    f = Fig("case-studies-edge", 720, 280, "端侧助手的内存账本：权重先吃满，KV 与运行时也要装得下")
    f.add(text(20, 24, "6 GiB 可用内存下两个量化档位的账本（示例量级；复算见正文）", "tb"), step=0)
    f.add(text(16, 80, "6 GiB 可用内存", "ts td"), step=1)
    f.add(legend(20, 58, [("cb", "权重"), ("cw", "KV（4K 上下文）"), ("cp", "运行时与临时"), ("c0", "余量")], gap=150), step=1)
    px = 520 / 6
    bars = [
        ("3B Q4_K_M", 84, 2.0, 0.20, 0.80, "余 3.0 GiB"),
        ("7B Q4_K_M", 140, 4.4, 0.25, 0.90, "余 0.4 GiB"),
    ]
    for i, (name, y, w_, kv, run, rest) in enumerate(bars):
        f.add(rect(100, y, 520, 32, "c0", 3), step=2 + i)
        f.add(text(8, y + 21, name, "ts tb"), step=2 + i)
        f.add(rect(100, y, w_ * px, 32, "cb", 0), step=2 + i)
        f.add(rect(100 + w_ * px, y, kv * px, 32, "cw", 0), step=2 + i)
        f.add(rect(100 + (w_ + kv) * px, y, run * px, 32, "cp", 0), step=2 + i)
        f.add(text(108 + (w_ + kv + run) * px, y + 21, rest, "ts td"), step=2 + i)
    f.add(text(20, 206, "3B 档留出 3 GiB 余量：够放 8K 上下文，或留给系统与其他 App。", "ts td"), step=5)
    f.add(text(20, 228, "7B 档只剩 0.4 GiB：上下文一长就换页，首 token 会抖——这是端侧第一道上限。", "ts td"), step=5)
    f.add(text(20, 250, "运行时与临时开销在不同栈里差别很大：先在你的设备上跑一遍再定档。", "ts td"), step=5)
    f.save(OUT, anim=True)


def main() -> None:
    for fn in (
        acceptance_layers, acceptance_correctness, acceptance_pipeline, acceptance_samplesize,
        rollout_versions, rollout_shadow, rollout_canary, rollout_rollback, rollout_record,
        case_studies_matrix, case_studies_dialog, case_studies_batch, case_studies_longctx,
        case_studies_edge,
    ):
        fn()
    print("插图已写入", OUT)


if __name__ == "__main__":
    main()
