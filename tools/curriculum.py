"""大纲解析与排期。

大纲源文件位于 content/curriculum/*.md，格式极简：

    ---
    part: 1
    title: 数学基础
    subtitle: 一句话说明
    ---
    ## 1.1 线性代数 {pace=10}
    > goal: 本章学完你能做到什么
    > lab: 一个 60 分钟内能完成的动手任务
    ### 1.1.1 向量与空间
    - 知识点                (默认耗时 = 章节 pace 分钟)
    - 更重的知识点 ~30      (行尾 ~N 表示单独指定 N 分钟)

知识点 ID = sha1(章节 id + 文本) 的前 8 位：调整顺序不会丢失学习进度，
只有修改措辞才会被视为新条目。
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULT_PACE = 12

CHAPTER_RE = re.compile(r"^##\s+(\S+)\s+(.*?)\s*(?:\{([^}]*)\})?\s*$")
SECTION_RE = re.compile(r"^###\s+(.*?)\s*$")
POINT_RE = re.compile(r"^[-*]\s+(.*?)\s*$")
MINUTES_RE = re.compile(r"\s*~(\d+)$")
QUOTE_RE = re.compile(r"^>\s*(goal|lab|src|verified)\s*[:：]\s*(.*)$", re.I)


@dataclass
class Point:
    id: str
    text: str
    minutes: int
    chapter: "Chapter" = field(repr=False, default=None)
    section: "Section" = field(repr=False, default=None)
    day: int = 0


@dataclass
class Section:
    title: str
    index: int
    points: list = field(default_factory=list)
    chapter: "Chapter" = field(repr=False, default=None)
    note: dict | None = field(repr=False, default=None)   # 这一节的正文（build.py 填充；None = 待撰写）
    pstart: int = 0      # 折合页码（build.py 填充）

    @property
    def label(self) -> str:
        return f"{self.chapter.id}.{self.index}"

    @property
    def slug(self) -> str:
        return f"{self.chapter.slug}/s{self.index}"

    @property
    def minutes(self) -> int:
        return sum(p.minutes for p in self.points)


@dataclass
class Chapter:
    id: str
    title: str
    pace: int
    part: "Part" = field(repr=False, default=None)
    goal: str = ""
    lab: str = ""
    src: str = ""        # Markdown 链接列表：本章内容依据的资料
    verified: str = ""   # 最近一次核对日期（YYYY-MM-DD）
    sections: list = field(default_factory=list)

    @property
    def slug(self) -> str:
        return self.id.replace(".", "-")

    @property
    def points(self) -> list:
        return [p for s in self.sections for p in s.points]

    @property
    def minutes(self) -> int:
        return sum(p.minutes for p in self.points)


@dataclass
class Part:
    no: int
    title: str
    subtitle: str = ""
    chapters: list = field(default_factory=list)

    @property
    def points(self) -> list:
        return [p for c in self.chapters for p in c.points]

    @property
    def minutes(self) -> int:
        return sum(c.minutes for c in self.chapters)


@dataclass
class DayItem:
    chapter: Chapter
    section: Section
    points: list


@dataclass
class Day:
    no: int
    items: list = field(default_factory=list)
    minutes: int = 0
    labs: list = field(default_factory=list)  # [(chapter, lab_text)]

    @property
    def week(self) -> int:
        return (self.no - 1) // 5 + 1

    @property
    def points(self) -> list:
        return [p for it in self.items for p in it.points]

    @property
    def chapters(self) -> list:
        seen, out = set(), []
        for it in self.items:
            if it.chapter.id not in seen:
                seen.add(it.chapter.id)
                out.append(it.chapter)
        return out


def _split_front_matter(text: str):
    if text.startswith("---"):
        _, fm, body = text.split("---", 2)
        return yaml.safe_load(fm) or {}, body
    return {}, text


def _parse_attrs(raw: str | None) -> dict:
    attrs = {}
    for m in re.finditer(r"(\w+)=(\S+)", raw or ""):
        attrs[m.group(1)] = m.group(2)
    return attrs


def load_parts(directory: Path) -> list[Part]:
    parts: list[Part] = []
    seen_ids: set[str] = set()
    for path in sorted(directory.glob("*.md")):
        meta, body = _split_front_matter(path.read_text(encoding="utf-8"))
        no = int(meta["part"])
        existing = next((p for p in parts if p.no == no), None)
        # 同一 Part 可拆成多个文件（如 05-*.md + 05b-*.md），按文件名顺序合并章节
        part = existing or Part(no=no, title=meta["title"], subtitle=meta.get("subtitle", ""))
        chapter: Chapter | None = None
        section: Section | None = None
        for lineno, line in enumerate(body.splitlines(), 1):
            line = line.rstrip()
            if not line.strip():
                continue
            m = CHAPTER_RE.match(line)
            if m:
                attrs = _parse_attrs(m.group(3))
                chapter = Chapter(
                    id=m.group(1), title=m.group(2), part=part,
                    pace=int(attrs.get("pace", DEFAULT_PACE)),
                )
                if chapter.id in seen_ids:
                    raise ValueError(f"{path.name}:{lineno} 重复的章节 id {chapter.id}")
                seen_ids.add(chapter.id)
                part.chapters.append(chapter)
                section = None
                continue
            m = SECTION_RE.match(line)
            if m and chapter:
                section = Section(title=m.group(1), index=len(chapter.sections) + 1, chapter=chapter)
                chapter.sections.append(section)
                continue
            m = QUOTE_RE.match(line)
            if m and chapter:
                setattr(chapter, m.group(1).lower(), m.group(2).strip())
                continue
            m = POINT_RE.match(line)
            if m and chapter:
                if section is None:  # 允许章节下直接写知识点
                    section = Section(title="要点", index=len(chapter.sections) + 1, chapter=chapter)
                    chapter.sections.append(section)
                text, minutes = m.group(1), chapter.pace
                mm = MINUTES_RE.search(text)
                if mm:
                    minutes = int(mm.group(1))
                    text = text[: mm.start()].rstrip()
                pid = hashlib.sha1(f"{chapter.id}|{text}".encode()).hexdigest()[:8]
                section.points.append(Point(id=pid, text=text, minutes=minutes, chapter=chapter, section=section))
                continue
            raise ValueError(f"{path.name}:{lineno} 无法解析: {line!r}")
        if not existing:
            parts.append(part)
    parts.sort(key=lambda p: p.no)

    ids = [p.id for part in parts for p in part.points]
    if len(ids) != len(set(ids)):
        dup = {i for i in ids if ids.count(i) > 1}
        raise ValueError(f"知识点 ID 冲突（同章内文本重复？）: {dup}")
    return parts


def schedule(parts: list[Part], study_minutes: int = 240) -> list[Day]:
    """按顺序把知识点装入「天」。

    规则：顺序装填；若下一节整体能放进一天、但当天剩余容量放不下，
    且当天已用 >= 60%，则提前换天，避免一个小节被生硬切断。
    """
    days: list[Day] = []
    day = Day(no=1)

    def new_day():
        nonlocal day
        days.append(day)
        day = Day(no=len(days) + 1)

    for part in parts:
        for ch in part.chapters:
            for sec in ch.sections:
                remaining = study_minutes - day.minutes
                if (sec.minutes <= study_minutes and sec.minutes > remaining
                        and day.minutes >= study_minutes * 0.6):
                    new_day()
                for p in sec.points:
                    if day.minutes + p.minutes > study_minutes and day.minutes > 0:
                        new_day()
                    if day.items and day.items[-1].section is sec:
                        day.items[-1].points.append(p)
                    else:
                        day.items.append(DayItem(chapter=ch, section=sec, points=[p]))
                    day.minutes += p.minutes
                    p.day = day.no
            if ch.lab:
                # 实验放在该章最后一个知识点所在的那一天
                last = ch.points[-1] if ch.points else None
                if last:
                    day.labs.append((ch, ch.lab))
    if day.items:
        days.append(day)
    return days
