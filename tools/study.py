"""在知识点的末尾排入作者绘制的示意图和三道逐级加深的练习。"""
import math
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path

LEVELS = ("基础", "应用", "进阶")
KINDS = {"flow", "compare", "fork", "merge", "bars", "matrix", "plane", "regions"}
POINT = re.compile(r'<h2 id="(n\d\d)">')
END = re.compile(r'<h2 |<div class="footnote"|<details class="ans"')


@dataclass(frozen=True)
class Study:
    anchor: str
    kind: str
    caption: str
    items: tuple
    tasks: tuple


def read(path: Path, expected):
    def pair(text, separator):
        parts = tuple(x.strip() for x in text.split(separator))
        if len(parts) != 2 or not all(parts):
            raise ValueError(f"{path} 缺少成对的内容 {text}")
        return parts

    records = {}
    for group in re.split(r'\n[ \t]*\n+', path.read_text(encoding="utf-8").strip()):
        lines = group.splitlines()
        if len(lines) != 4:
            raise ValueError(f"{path} 图解后需跟三行问答 {lines[0][:40]}")
        header = [item.strip() for item in lines[0].split('|')]
        if len(header) < 5 or len(header) > 8:
            raise ValueError(f"{path} 每图需 2 到 5 项 {header}")
        anchor, kind, caption, *nodes = header
        if anchor in records or kind not in KINDS or not caption:
            raise ValueError(f"{path} 图解标识重复、类型错误或缺图注 {header}")
        items = tuple(pair(x, '~') for x in nodes)
        tasks = tuple(pair(line, '|') for line in lines[1:])
        if len({q for q, _ in tasks}) != 3:
            raise ValueError(f"{path} {anchor} 题目重复")
        records[anchor] = Study(anchor, kind, caption, items, tasks)
    if list(records) != list(expected):
        raise ValueError(f"{path} 图解与大纲顺序不符，实有 {list(records)}，应有 {expected}")
    return records


def plane(items):
    # 横纵坐标同一尺度，保证斜率、直角和距离不被拉伸。
    vectors = []
    for label, raw in items:
        x, y = map(float, raw.split(','))
        if not all(map(math.isfinite, (x, y))) or (x == 0 and y == 0):
            raise ValueError(f"向量图需要有限的非零向量 {raw}")
        vectors.append((label, x, y))
    left, right = min(0, *(x for _, x, _ in vectors)), max(0, *(x for _, x, _ in vectors))
    low, high = min(0, *(y for _, _, y in vectors)), max(0, *(y for _, _, y in vectors))
    scale = min(302 / (right-left or 1), 144 / (high-low or 1))
    ox, oy = 208 - (left+right)*scale/2, 102 + (high+low)*scale/2
    desc = '，'.join(f'{name} ({xy})' for name, xy in items)
    parts = [f'<svg viewBox="0 0 416 204" role="img" aria-label="{escape(desc)}">',
             f'<path d="M20 {oy} H396 M{ox} 10 V194" stroke="currentColor" opacity=".5"/>',
             f'<text x="{ox-14}" y="{oy+16}">0</text>']
    for i, (name, x, y) in sorted(enumerate(vectors), key=lambda pair: -math.hypot(*pair[1][1:])):
        a, b = ox + x*scale, oy - y*scale
        angle = math.degrees(math.atan2(-y, x))
        parts.append(f'<g class="study-vector v{i}"><path d="M{ox} {b} H{a} V{oy}" fill="none" '
                     f'stroke="currentColor" stroke-dasharray="3 4" opacity=".45"/>'
                     f'<path d="M{ox} {oy} L{a} {b}" stroke="currentColor" stroke-width="2.4"/>'
                     f'<path transform="translate({a} {b}) rotate({angle})" d="M1 0 L-10 -5 V5 Z"/>'
                     f'<text x="{a + (-10 if x < 0 else 10)}" text-anchor="{"end" if x < 0 else "start"}" '
                     f'y="{b + (18 if y < 0 else 1)}">{escape(name)}</text></g>')
    return ''.join(parts) + '</svg>'


def regions(items):
    outlines = {
        'diamond': '<path d="M60 8 L112 60 60 112 8 60 Z"/>',
        'disk': '<circle cx="60" cy="60" r="52"/>',
        'square': '<rect x="8" y="8" width="104" height="104"/>',
    }
    return ''.join(
        f'<div><svg viewBox="0 0 120 120" role="img" aria-label="{escape(title)}">'
        f'<g stroke="currentColor" fill="currentColor" fill-opacity=".09">{outlines[shape]}</g>'
        '<path d="M4 60H116 M60 4V116" stroke="currentColor" opacity=".55"/>'
        '<path d="M101.6 60V28.8H60" fill="none" stroke="currentColor" stroke-dasharray="3 3"/>'
        '<circle cx="101.6" cy="28.8" r="4" fill="var(--acc)"/></svg>'
        f'<b>{escape(title)}</b></div>' for title, shape in items)


def diagram(study):
    kind = study.kind
    def box(pair):
        key, val = map(escape, pair)
        if kind == 'matrix':
            rows = [r.split(',') for r in val.split('/')]
            cols = len(rows[0])
            if not all(len(r) == cols and all(r) for r in rows):
                raise ValueError(f"矩阵各行长度不一致 {val}")
            cells = ''.join(f'<span>{c}</span>' for row in rows for c in row)
            if len(rows) == cols == 1:
                return f'<div class="study-node"><b>{key}</b><span>{val}</span></div>'
            return (f'<div class="study-node"><b>{key}</b><div class="study-grid" '
                    f'aria-label="{val}" style="--cols:{cols}">{cells}</div></div>')
        return f'<div class="study-node"><b>{key}</b><span>{val}</span></div>'

    if kind == 'regions':
        return regions(study.items)
    if kind == 'plane':
        return plane(study.items)
    if kind == 'bars':
        nums = [float(val) for _, val in study.items]
        if any(not math.isfinite(n) or n < 0 for n in nums) or max(nums) == 0:
            raise ValueError(f"无效的条形图数值 {nums}")
        return ''.join(f'<div class="study-bar"><span>{escape(label)}</span><div>'
                       f'<i style="width:{n/max(nums)*100:.4f}%"></i></div><b>{escape(val)}</b></div>'
                       for (label, val), n in zip(study.items, nums))
    nodes = list(map(box, study.items))
    if kind in ('fork', 'merge'):
        fork = kind == 'fork'
        block = nodes.pop(0 if fork else -1)
        branches = '<div class="study-branches">' + ''.join(nodes) + '</div>'
        return block + branches if fork else branches + block
    return ''.join(nodes)


def render(study, label):
    num = int(study.anchor[1:])
    questions = ''.join(
        f'<details class="study-task"><summary><b>{level}</b><span>{escape(question)}</span></summary>'
        f'<div class="study-answer">{escape(answer)}</div></details>'
        for level, (question, answer) in zip(LEVELS, study.tasks)
    )
    return (f'<section class="point-study" id="study-{study.anchor}" aria-label="知识点 {num} 图解和分层练习">'
            f'<figure class="study-figure"><div class="study-plot study-{study.kind}">{diagram(study)}</div>'
            f'<figcaption><b>图解 {escape(label)} · {num:02d}</b>{escape(study.caption)}</figcaption></figure>'
            f'<div class="study-questions">{questions}</div></section>\n')


def annotate(path, body, label):
    marks = list(POINT.finditer(body))
    records = read(path, [m[1] for m in marks])
    parts, start = [], 0
    for mark in marks:
        end = END.search(body, mark.end())
        at = end.start() if end else len(body)
        # 保留章末练习后的承上启下段落，避免把补图排到下一节链接后。
        parts.extend((body[start:at], render(records[mark[1]], label)))
        start = at
    return ''.join(parts) + body[start:]
