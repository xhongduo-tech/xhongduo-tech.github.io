#!/usr/bin/env python3
"""专题研究插图工具库：纯 SVG，颜色只走 CSS 变量（book.css 里 .fig svg .* 的类）。

约定（与全书写作标准一致）：
  - 颜色语义：绿(ca) = 重点/结果，蓝(cb) = 输入/第一个对象，黄(cw) = 第二个对象，紫(cp) = 第三个，灰(c0) = 背景/零
  - 线：ln 实线、lnd 虚线、axis 坐标轴、va/vb/vb2 粗线；箭头 marker 用 a/b/w/i 四种颜色
  - 文字：tb 粗体、td 次要、ta 强调、ts 小号；anchor 用 tc（中）/ te（右）
  - 动画：把元素包进 A(i, ...)，再 save(..., anim=True)；进入视口时按 i 依次出现
  - 宽度不超过 720，文字不小于 11px；一张图只讲一件事

用法：
    from research_figs import Fig, box, arrow, ...
    f = Fig("名字", 720, 300, "图标题")
    f.add(box(...), step=0).add(arrow(...), step=1)
    f.save(OUT)
"""
from __future__ import annotations

from pathlib import Path


def esc(s) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;"))


def tw(s, size: float = 13) -> float:
    """估算文本宽度：中日韩字符按 size，其余按 0.58 × size。"""
    return sum(size if ord(ch) > 0x2E80 else size * 0.58 for ch in str(s))


def text(x, y, s, cls: str = "", anchor: str = "") -> str:
    c = (cls + (" tc" if anchor == "m" else " te" if anchor == "e" else "")).strip()
    return (f'<text x="{x:.1f}" y="{y:.1f}"' + (f' class="{c}"' if c else "") + f">{esc(s)}</text>")


def lines(x, y, rows, cls: str = "", anchor: str = "m", lh: float = 17) -> str:
    """多行文字；y 是第一行的基线。"""
    return "".join(text(x, y + i * lh, r, cls, anchor) for i, r in enumerate(rows))


def wrap(s: str, max_px: float, size: float = 11.5) -> list[str]:
    """按像素宽度折行：中文按 size、西文按 0.58 × size 估算。"""
    rows, cur, cur_w = [], "", 0.0
    for ch in str(s):
        w = size if ord(ch) > 0x2E80 else size * 0.58
        if cur and cur_w + w > max_px:
            rows.append(cur)
            cur, cur_w = "", 0.0
        cur += ch
        cur_w += w
    if cur:
        rows.append(cur)
    return rows


def wrapped(x, y, s, max_px: float, cls: str = "ts td", anchor: str = "m", lh: float = 15) -> str:
    """折行文本块；y 是第一行基线。"""
    return lines(x, y, wrap(s, max_px, 11.5), cls, anchor, lh)


def rect(x, y, w, h, cls: str = "c0", rx: float = 3) -> str:
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" class="{cls}"/>'


def line(x1, y1, x2, y2, cls: str = "ln") -> str:
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}"/>'


def arrow(x1, y1, x2, y2, name: str = "", kind: str = "i", cls: str = "ln") -> str:
    m = f' marker-end="url(#ah-{kind}-{name})"' if name else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" class="{cls}"{m}/>'


def elbow(x1, y1, x2, y2, name: str = "", kind: str = "i", cls: str = "ln", first: str = "h") -> str:
    """直角折线箭头：first='h' 先横后竖，'v' 先竖后横。"""
    mx, my = (x2, y1) if first == "h" else (x1, y2)
    m = f' marker-end="url(#ah-{kind}-{name})"' if name else ""
    return f'<path d="M{x1:.1f} {y1:.1f} L{mx:.1f} {my:.1f} L{x2:.1f} {y2:.1f}" class="{cls}"{m}/>'


def curve(d: str, cls: str = "ln", name: str = "", kind: str = "i") -> str:
    m = f' marker-end="url(#ah-{kind}-{name})"' if name else ""
    return f'<path d="{d}" class="{cls}"{m}/>'


def A(i: int, body: str, cls: str = "") -> str:
    """动画分组：进入视口后第 i 拍出现。"""
    return f'<g class="st{(" " + cls) if cls else ""}" style="--i:{i}">{body}</g>'


def box(x, y, w, h, label: str = "", cls: str = "c0", sub: str | None = None,
        size: float = 13, rx: float = 5, label_cls: str = "tb") -> str:
    """圆角框 + 居中标签（label 里用 \\n 换行）+ 底部小字注释。"""
    out = [rect(x, y, w, h, cls, rx)]
    rows = label.split("\n") if label else []
    lh = size + 4
    block = len(rows) * lh + (14 if sub else 0)
    cy = y + (h - block) / 2 + size - 1
    for i, r in enumerate(rows):
        out.append(text(x + w / 2, cy + i * lh, r, label_cls, "m"))
    if sub:
        out.append(text(x + w / 2, cy + len(rows) * lh + 2, sub, "ts td", "m"))
    return "".join(out)


def badge(x, y, n, cls: str = "ca", r: float = 11) -> str:
    return (f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{cls}"/>'
            f'<text x="{x:.1f}" y="{y + 4.5:.1f}" class="ts tb tc">{esc(n)}</text>')


def grid(x, y, rows, cols, cw, ch, cls_fn=lambda r, c: "c0", label_fn=None, gap: float = 2, lcls: str = "ts") -> str:
    """格子阵列：显存块、矩阵、批次都可以用它画。"""
    out = []
    for r in range(rows):
        for c in range(cols):
            cx, cy = x + c * (cw + gap), y + r * (ch + gap)
            out.append(rect(cx, cy, cw, ch, cls_fn(r, c), 2))
            if label_fn is not None:
                lab = label_fn(r, c)
                if lab is not None:
                    out.append(text(cx + cw / 2, cy + ch / 2 + 4, str(lab), lcls, "m"))
    return "".join(out)


def bar(x, y, w, h, label: str = "", cls: str = "ca", size: float = 12) -> str:
    """横条（时间线、占比条）。label 为空则不写字。"""
    out = [rect(x, y, w, h, cls, 3)]
    if label:
        out.append(text(x + w / 2, y + h / 2 + size * 0.35, label, "ts", "m"))
    return "".join(out)


def legend(x, y, items, gap: float = 120) -> str:
    """横向图例：items = [(cls, 文字), ...]"""
    out = []
    for i, (cls, lab) in enumerate(items):
        lx = x + i * gap
        out.append(rect(lx, y - 10, 12, 12, cls, 2) + text(lx + 18, y, lab, "ts td"))
    return "".join(out)


def bracket(x1, x2, y, label: str, cls: str = "lnd", up: bool = True) -> str:
    """水平括线 + 文字：标一段区间的含义。"""
    d = 6 if up else -6
    return (f'<path d="M{x1:.1f} {y:.1f} L{x1:.1f} {y - d:.1f} L{x2:.1f} {y - d:.1f} L{x2:.1f} {y:.1f}" class="{cls}"/>'
            + text((x1 + x2) / 2, y - d - 4 if up else y - d + 12, label, "ts td", "m"))


def frame(x, y, w, h, title: str = "", cls: str = "c0") -> str:
    """带标题的容器框：把一组元素框起来。"""
    out = [f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="6" class="{cls} ghost"/>']
    if title:
        out.append(text(x + 10, y + 18, title, "ts tb"))
    return "".join(out)


def axes(x, y, w, h, xticks=(), yticks=()) -> str:
    """坐标轴：xticks/yticks = [(0..1 的位置, 文字), ...]"""
    out = [line(x, y + h, x + w, y + h, "axis"), line(x, y, x, y + h, "axis")]
    for fx, lab in xticks:
        out.append(line(x + fx * w, y + h, x + fx * w, y + h + 4, "axis") + text(x + fx * w, y + h + 17, lab, "ts td", "m"))
    for fy, lab in yticks:
        out.append(line(x - 4, y + h - fy * h, x, y + h - fy * h, "axis") + text(x - 8, y + h - fy * h + 4, lab, "ts td", "e"))
    return "".join(out)


def polyline(points, cls: str = "va") -> str:
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline points="{pts}" class="{cls}"/>'


def dot(x, y, cls: str = "dotc", r: float = 5) -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" class="{cls}"/>'


def svg(name: str, w: int, h: int, body: str, title: str, anim: bool = False) -> str:
    defs = "".join(
        f'<marker id="ah-{k}-{name}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" '
        f'orient="auto-start-reverse"><path class="mk-{k}" d="M0 0L10 5L0 10z"/></marker>' for k in "abwi")
    da = ' data-anim="1"' if anim else ""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}"{da} role="img" aria-label="{esc(title)}">'
            f"<defs>{defs}</defs>{body}</svg>\n")


class Fig:
    """一张图的累加器：add(元素, step=动画拍数) → save(目录)。"""

    def __init__(self, name: str, w: int = 720, h: int = 300, title: str = ""):
        self.name, self.w, self.h, self.title = name, w, h, title or name
        self.parts: list[tuple[int | None, str]] = []

    def add(self, body: str, step: int | None = None) -> "Fig":
        self.parts.append((step, body))
        return self

    def save(self, outdir: Path, anim: bool = False) -> Path:
        outdir = Path(outdir)
        outdir.mkdir(parents=True, exist_ok=True)
        # 拍号归一化：手写的 step 常有跳号（如 0,1,2,3,4,6），动画里会空一拍。
        # 这里按出现顺序压成从 0 起的连续整数，元素的出现次序完全不变。
        remap: dict[int, int] = {}
        if anim:
            uniq = sorted({s for s, _ in self.parts if s is not None})
            remap = {s: i for i, s in enumerate(uniq)}
        body = "".join(A(remap.get(s, s), b) if s is not None else b for s, b in self.parts)
        target = outdir / f"{self.name}.svg"
        target.write_text(svg(self.name, self.w, self.h, body, self.title, anim), encoding="utf-8")
        return target
