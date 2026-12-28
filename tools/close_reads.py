"""专题精读。与逐段批注共享同一份版本索引和原文阅读器。"""
import json
import re

from papers import ROOT
from reading_math import attach_math

VALUES = ROOT / "content/paper-values.json"
CHECKS = ROOT / "content/reading-checks.psv"
SPOTS = ROOT / "content/reading-spots.json"
LITERAL = re.compile(r"(?<![a-zA-Z0-9.+−–-])[0-9]+[.][0-9]+(?![a-zA-Z0-9.])")

# 来源细分类和论文库主分类粒度不同。明确对应关系，避免按题名猜测。
TOPICS = {
    "基础方法": "强化学习基础 语言模型与困惑度 翻译与早期注意力 任务迁移与文本指标 对抗生成与可逆映射 潜变量与生成评估 词向量与相似度 激活、初始化与正则化 不确定性与覆盖",
    "模型架构": "架构演进与记忆 路由与端侧模型 非自回归语言建模 稀疏与线性注意力 新型架构与深度 层间信息流 位置与长度外推 前馈层与条件计算 归一化与残差 长序列与循环状态 注意力头与解释 稠密与混合专家",
    "预训练": "自监督与迁移 数据配比与规模律 模型报告与开放数据 扩展与训练阶段 预训练语料 训练稳定性 语料与分词 能力与规模 预训练配方对照",
    "对齐与推理": "后训练与异步采样 持续与自主学习 指令对齐与工具 科学与形式验证 持续适应与技能 自我修正与合成数据 采样与解码 参数高效微调 推理计算与监测 指令学习 可验证奖励",
    "系统工程": "轻量推理与剪枝 权重量化 流水线与分布式训练 优化器与协作训练 并行生成与约束 显存与低精度训练 小模型与压缩 推理服务与缓存 批处理与推测生成 通信与算子优化",
    "检索与应用": "上下文学习与提示 长期记忆与协作 代码模型与验证 工具与检索增强 向量检索与嵌入 长文档问答",
    "多模态": "扩散与图像生成 多模态输入与指令 视觉骨干与定位 图像评价与视频 机器人与行动 音频与实时交互 三维与世界模型 跨模态迁移 文档理解与视觉评测 统一多模态 扩散与采样",
    "评测与安全": "安全评测与监督 解释与编辑 知识与推理评测 隐私与公平 评测可靠性 专业任务评测 自动评审与污染 事实性与置信度 方法复查与对照 部署影响与披露 智能体评测 通用语言基准",
}
TRACK = {topic: track for track, names in TOPICS.items() for topic in names.split()}


def load_checks(pending, *, refresh_spots):
    """One editor-selected passage per reading. Never reuse stale coordinates."""
    spots = json.loads(SPOTS.read_text(encoding="utf-8")) if not refresh_spots else {}
    result, texts = {}, set()
    for line_no, line in enumerate(CHECKS.read_text(encoding="utf-8").splitlines(), 1):
        fields = [part.strip() for part in line.split("|")]
        if len(fields) != 5 or not all(fields):
            raise ValueError(f"{CHECKS}:{line_no} 复核稿应有五个非空字段")
        slug, page, cue, title, text = fields
        if slug not in pending or slug in result or title == text or {text, title} & texts:
            raise ValueError(f"{CHECKS}:{line_no} 复核稿重复或缺少对应的专题精读")
        edition = pending[slug]["reading"]
        if not page.isdecimal() or not 1 <= int(page) <= edition["pages"]:
            raise ValueError(f"{slug} 复核页不在原文范围内")
        check = dict(page=int(page), cue=cue, title=title, text=text)
        if not refresh_spots:
            spot = spots.pop(slug, {})
            if (spot.get("sha256"), spot.get("page"), spot.get("cue")) != (
                    edition["sha256"], check["page"], cue):
                raise ValueError(f"{slug} 复核定位缺失或版本过期，请重新生成 {SPOTS.name}")
            box = spot.get("box")
            if (not isinstance(box, list) or len(box) != 4
                    or not all(type(v) in (int, float) and 0 <= v <= 100 for v in box)
                    or min(box[2:]) <= 0 or box[0] + box[2] > 100.001 or box[1] + box[3] > 100.001):
                raise ValueError(f"{slug} 复核定位超出原文页面")
            check["box"] = box
        result[slug] = check
        texts.update((title, text))
    if spots:
        raise ValueError(f"{SPOTS.name} 存在无对应复核稿的定位 {sorted(spots)}")
    if missing := pending.keys() - result.keys():
        raise ValueError(f"以下精读缺少复核稿 {sorted(missing)}")
    return result, texts


def cross_refs(text, reading, current=None):
    """Only literal physical page references are links. Never infer a page from a figure number."""
    refs = list(dict.fromkeys(int(n) for n in re.findall(r"第\s*([0-9]+)\s*页", text)))
    if any(not 1 <= n <= reading["pages"] for n in refs):
        raise ValueError(f"{reading['slug']} 跨页引用超出原文范围 {refs}")
    return [n for n in refs if n != current]


def load_close_reads(sources, *, refresh_spots=False):
    pending = {s["reading"]["slug"]: s for s in sources
               if s.get("reading") and not s.get("guide") and not s.get("withdrawal")}
    lookup = json.loads(VALUES.read_text(encoding="utf-8")) if VALUES.is_file() else {}
    checks, texts = load_checks(pending, refresh_spots=refresh_spots)
    reviews = []
    for file in sorted((ROOT / "content/close-reads").glob("*.psv")):
        for n, line in enumerate(file.read_text(encoding="utf-8").splitlines(), 1):
            fields = [s.strip() for s in line.split("|")]
            if len(fields) != 10 or not all(fields):
                raise ValueError(f"{file}:{n} 专题精读应有十个非空字段")
            slug, question, *parts, quiz, answer = fields
            if slug not in pending:
                raise ValueError(f"{file}:{n} 来源重复、已撤回或无固定原文 {slug}")
            for text in (question, quiz, answer):
                if text in texts:
                    raise ValueError(f"{slug} 标题或自测与已有精读重复")
                texts.add(text)
            source = pending.pop(slug)
            reading = source["reading"]
            if file.stem != TRACK[source["topic"]]:
                raise ValueError(f"{slug} 应归入 {TRACK[source['topic']]} 方向")
            sections = []
            for i, label in enumerate(("方法", "证据", "边界")):
                page, text = parts[2*i:2*i+2]
                if not page.isdecimal() or not 1 <= int(page) <= reading["pages"]:
                    raise ValueError(f"{slug} {label}页码不在原文范围内")
                if text in texts:
                    raise ValueError(f"{slug} {label}与已有精读重复")
                texts.add(text)
                sections.append(dict(label=label, page=int(page), text=text,
                                     refs=cross_refs(text, reading, int(page))))
            # A page change, a different edition or a revised number invalidates an old hit.
            values = lookup.get(slug)
            evidence = sections[1]
            if values and values["page"] == evidence["page"] and values["sha256"] == reading["sha256"]:
                literals = set(LITERAL.findall(evidence["text"]))
                evidence["matches"] = {v: box for v, box in values["matches"].items() if v in literals}
            source.update(guide=question, depth="专题", slug=slug)
            check = checks[slug]
            check["refs"] = cross_refs(check["text"], reading, check["page"])
            summary = parts[1::2] + [check["title"], check["text"]]
            reviews.append(dict(slug=slug, source_id=source["id"], title=source["title"],
                                authors=source["first_author"], chapters=source["chapters"],
                                track=TRACK[source["topic"]], topic=source["topic"],
                                priority=source["priority"], level="拓展", question=question,
                                sections=sections, quiz=quiz, answer=answer,
                                quiz_refs=cross_refs(quiz + " " + answer, reading),
                                check=check, overview_text=" ".join(summary), notes=[]))
    if pending:
        raise ValueError(f"以下可读来源缺少精读稿 {sorted(pending)}")
    attach_math(reviews)
    # arXiv 编号的年月前缀用于展示近期研究，会议与期刊编号另按来源排序。
    return sorted(reviews, key=lambda g: (g["slug"][:4].isdigit() and
                                          g["slug"][5:].isdigit(), g["slug"]), reverse=True)
