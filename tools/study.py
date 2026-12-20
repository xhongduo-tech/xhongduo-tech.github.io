"""在知识点的末尾排入作者绘制的示意图和三道逐级加深的练习。"""
import math
import re
from dataclasses import dataclass
from html import escape
from pathlib import Path

LEVELS = ("基础", "应用", "进阶")
KINDS = {"flow", "compare", "fork", "merge", "bars", "matrix", "plane", "regions", "chart", "counts", "ranges", "bits", "triangle"}
POINT = re.compile(r'<h2 id="(n\d\d)">')
END = re.compile(r'<h2 |<div class="footnote"|<p><strong>(?:练习|章末练习|章末任务)</strong>|<details class="ans"')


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
    scale = min(254 / (right-left or 1), 144 / (high-low or 1))
    ox, oy = 208 - (left+right)*scale/2, 102 + (high+low)*scale/2
    desc = '，'.join(f'{name} ({xy})' for name, xy in items)
    parts = [f'<svg viewBox="0 0 416 204" role="img" aria-label="{escape(desc)}">',
             f'<path d="M20 {oy} H396 M{ox} 10 V194" stroke="currentColor" opacity=".5"/>',
             f'<text x="{ox-14}" y="{oy+16}">0</text>']
    for i, (name, x, y) in sorted(enumerate(vectors), key=lambda pair: -math.hypot(*pair[1][1:])):
        a, b = ox + x*scale, oy - y*scale
        angle = math.degrees(math.atan2(-y, x))
        # 较短向量的上方紧挨另一支箭头时，将标签放在端点下方。
        below = y <= 0 or any(0 < (other_y-y)*scale < 22 and abs(other_x-x)*scale < 80
                              for _, other_x, other_y in vectors)
        parts.append(f'<g class="study-vector v{i}"><path d="M{ox} {b} H{a} V{oy}" fill="none" '
                     f'stroke="currentColor" stroke-dasharray="3 4" opacity=".45"/>'
                     f'<path d="M{ox} {oy} L{a} {b}" stroke="currentColor" stroke-width="2.4"/>'
                     f'<path transform="translate({a} {b}) rotate({angle})" d="M1 0 L-10 -5 V5 Z"/>'
                     f'<text x="{a + (-10 if x < 0 else 10)}" text-anchor="{"end" if x < 0 else "start"}" '
                     f'y="{b + (18 if below else 1)}">{escape(name)}</text></g>')
    return ''.join(parts) + '</svg>'


def triangle(items):
    """平行辅助线与三角形内角。字母和弧线在灰度印刷时也可辨认。"""
    if items != (("左底角", "α"), ("顶角", "γ"), ("右底角", "β")):
        raise ValueError("三角形需按左、顶、右排列三个内角")
    # A=(156,40), B=(60,168), C=(316,168)
    return """<svg viewBox="0 0 380 210" role="img"
        aria-label="过顶点 A 作与底边 BC 平行的直线。直线下方从左到右为角 α、γ、β，两端分别等于底角 B 与 C。">
      <g fill="none" stroke="currentColor" stroke-width="2">
        <path d="M18 40H362" stroke-dasharray="7 4"/>
        <path d="M156 40L60 168H316Z"/>
        <path d="M236 34l9 6-9 6M236 162l9 6-9 6"/>
        <g stroke="var(--acc)" stroke-width="2.5">
          <path d="M126 40A30 30 0 0 0 138 64M90 168A30 30 0 0 0 78 144"/>
          <path d="M186 40A30 30 0 0 1 179.43 58.74M286 168A30 30 0 0 1 292.57 149.26"/>
          <path d="M192 40A36 36 0 0 1 184.11 62.49M280 168A36 36 0 0 1 287.89 145.51"/>
        </g>
        <path d="M141 60A25 25 0 0 0 175.52 55.62"/>
      </g>
      <g text-anchor="middle">
        <text x="156" y="28">A</text><text x="54" y="191">B</text><text x="322" y="191">C</text>
        <text x="114" y="67">α</text><text x="102" y="151">α</text>
        <text x="209" y="64">β</text><text x="263" y="153">β</text>
        <text x="160" y="90">γ</text>
      </g>
    </svg>"""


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


def plot(items):
    """首项为轴名称。后续每项是一列坐标，* 填充到零，! 标点，^ 画离散分布。"""
    (xlabel, ylabel), *series = items
    data = []
    for _, values in series:
        points = []
        for point in values.split('/'):
            x, y = map(float, point.split(','))
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"折线图坐标无效 {point}")
            points.append((x, y))
        data.append(points)
    xs, ys = zip(*(p for s in data for p in s))
    left, right = min(xs), max(xs)
    low, high = min(0, *ys), max(0, *ys)
    if left == right or low == high:
        raise ValueError(f"折线图需要正的坐标跨度 {series}")

    def scale_x(x):
        return round(56 + 310 * (x-left)/(right-left), 2)

    def scale_y(y):
        return round(24 + 140 * (high-y)/(high-low), 2)

    baseline = scale_y(0)
    desc = f'横轴 {xlabel}，纵轴 {ylabel}。' + '。'.join(
        f'{name.lstrip("!*^")} 从 {points[0]} 到 {points[-1]}' for (name, _), points in zip(series, data))
    svg = []
    ticks = {low, high, 0}
    for (name, _), coords in zip(series, data):
        if name.startswith("!"):
            for _, y in coords:
                if all(abs(scale_y(y)-scale_y(t)) > 23 for t in ticks):
                    ticks.add(y)
    for y in sorted(ticks):
        sy = scale_y(y)
        if y and abs(sy-baseline) < 23:
            continue
        svg.append(f'<text x="49" y="{sy+5}" text-anchor="end">{y:g}</text>'
                   f'<path d="M56 {sy}H366" stroke="currentColor" opacity="{.6 if not y else .2}"/>')
    xlabels = {left, right}
    for (name, _), coords in zip(series, data):
        if name.startswith("!"):
            for x, _ in coords:
                if all(abs(scale_x(x)-scale_x(t)) > 7+5.5*(len(f'{x:g}')+len(f'{t:g}')) for t in xlabels):
                    xlabels.add(x)
    if len(xlabels) == 2:
        xlabels.add((left+right)/2)
    # 刻度在坐标轴外侧。为数位和负号预留宽度，尤其要保住小数最前面的零。
    pad = max(0, max(len(f'{t:g}') for t in ticks)*11 + 6 - 49)
    svg.insert(0, f'<svg viewBox="{-pad} 0 {420+pad} 216" role="img" aria-label="{escape(desc)}">')
    for x in sorted(xlabels):
        sx = scale_x(x)
        svg.append(f'<text x="{sx}" y="198" text-anchor="middle">{x:g}</text>'
                   f'<path d="M{sx} 24V164" stroke="currentColor" opacity=".25"/>')
    keys = []
    for i, ((name, _), points) in enumerate(zip(series, data)):
        coords = ' '.join(f'{scale_x(x)},{scale_y(y)}' for x, y in points)
        style = 'study-line dots' if name.startswith('!') else f'study-line l{i}'
        keys.append(f'<span class="{style}">{escape(name.lstrip("!*^"))}</span>')
        svg.append(f'<g class="{style}">')
        if name.startswith('^'):
            for x, y in points:
                sx, sy = scale_x(x), scale_y(y)
                svg.append(f'<path d="M{sx} {baseline}V{sy}" stroke="currentColor" stroke-width="3"/>'
                           f'<circle cx="{sx}" cy="{sy}" r="4" fill="currentColor"><title>{x:g}, {y:g}</title></circle>')
            svg.append('</g>')
            continue
        if name.startswith('*'):
            svg.append(f'<polygon points="{scale_x(points[0][0])},{baseline} {coords} '
                       f'{scale_x(points[-1][0])},{baseline}" fill="currentColor" opacity=".17"/>')
        if name.startswith('!') or len(points) <= 10:
            r = 5 if name.startswith('!') else 2.2
            svg.extend(f'<circle cx="{scale_x(x)}" cy="{scale_y(y)}" r="{r}" fill="currentColor"/>'
                       for x, y in points)
        if not name.startswith('!'):
            if len(points) < 2:
                raise ValueError(f"折线需要至少两个点 {name}")
            svg.append(f'<polyline points="{coords}" stroke-width="2.3" stroke="currentColor" fill="none"/>')
        svg.append('</g>')
    return (f'<div>纵轴 {escape(ylabel)}　横轴 {escape(xlabel)}</div>' +
            ''.join(svg) + '</svg><div class="study-key">' + ''.join(keys) + '</div>')


def counts(items):
    """每个小格代表一个样本，不足一行留空。只统计涂色格作为分子。"""
    units = []
    height = 12 * max(math.ceil(int(raw.split('/')[-1])/10) for _, raw in items)
    for name, raw in items:
        k, n = map(int, raw.split('/'))
        if not 0 <= k <= n <= 100 or not n:
            raise ValueError(f"计数图需要 0 到 100 内的有效计数 {raw}")
        dots = []
        for i in range(n):
            x, y = (i % 10) * 12 + 1, (i // 10) * 12 + 1
            color = "currentColor" if i < k else "none"
            dots.append(f'<rect x="{x}" y="{y}" width="9" height="9" fill="{color}" stroke="currentColor"/>')
        units.append(f'<div><b>{escape(name)}</b><svg aria-hidden="true" viewBox="0 0 120 {height}">'
                     + ''.join(dots) + f'</svg><span>{k} / {n}</span></div>')
    return ''.join(units)


def ranges(items):
    """用相同的线性刻度对齐时间线、数值区间和误差范围。右端空心表示不含。"""
    spans = []
    for name, raw in items:
        lo, hi = map(float, raw.split(','))
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(f"需要递增的区间端点 {raw}")
        spans.append((name, lo, hi))
    a, b = min(lo for _, lo, _ in spans), max(hi for _, _, hi in spans)
    def column(x):
        return round(12 + 376*(x-a)/(b-a), 3)
    guides = sorted({column(x) for _, lo, hi in spans for x in (lo, hi)})
    rows = []
    for name, lo, hi in spans:
        l, r = column(lo), column(hi)
        rows.append(f'<div><b>{escape(name)}</b>　[{lo:g}, {hi:g})</div>'
                    '<svg aria-hidden="true" viewBox="0 0 400 25">'
                    + ''.join(f'<path d="M{x} 1V24" stroke="currentColor" opacity=".35"/>' for x in guides)
                    + f'<path d="M{l} 13H{r}" stroke="currentColor" stroke-width="4"/>'
                    f'<circle cx="{l}" cy="13" r="6" fill="currentColor"/>'
                    f'<circle cx="{r}" cy="13" r="5" fill="var(--wash)" stroke="currentColor" stroke-width="2"/>'
                    '</svg>')
    return ''.join(rows)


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

    if kind == 'bits':
        rows = []
        for name, raw in study.items:
            if not re.fullmatch(r'[01](?:/[01]+){2}', raw) or len(raw) > 18:
                raise ValueError(f"浮点图按符号、指数和小数分三段，至多 16 位 {raw}")
            bits = ''.join(f'<span class="field-{i}">{d}</span>'
                           for i, digits in enumerate(raw.split('/')) for d in digits)
            rows.append(f'<b>{escape(name)}</b><div>{bits}</div>')
        return ''.join(rows)
    if kind == 'ranges':
        return ranges(study.items)
    if kind == 'counts':
        return counts(study.items)
    if kind == 'chart':
        return plot(study.items)
    if kind == 'triangle':
        return triangle(study.items)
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
