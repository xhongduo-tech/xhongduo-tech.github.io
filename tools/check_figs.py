#!/usr/bin/env python3
"""专题研究插图体检：引用是否齐全、文字是否越界或重叠。

    python tools/check_figs.py [专题目录 ...]      # 默认检查 content/projects/topics 下全部专题

检查三件事：
  1. 正文里的 {{fig:名字}} 在 figs/ 目录里必须存在同名 svg（缺图会直接让构建失败）
  2. svg 里的文字不能超出 viewBox
  3. svg 里的文字不能互相重叠（按估算宽度判断，报告为警告）
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).resolve().parent.parent
TOPICS = ROOT / "content" / "projects" / "topics"
FIG_RE = re.compile(r"^\{\{fig:([\w-]+)\s*\|", re.M)
NS = "{http://www.w3.org/2000/svg}"


def text_width(s: str, size: float) -> float:
    return sum(size if ord(ch) > 0x2E80 else size * 0.58 for ch in s)


def check_svg(path: Path) -> list[str]:
    problems: list[str] = []
    try:
        root = ElementTree.parse(path).getroot()
    except ElementTree.ParseError as e:
        return [f"{path.name}: XML 解析失败 {e}"]
    vb = root.get("viewBox")
    if not vb:
        return [f"{path.name}: 缺少 viewBox"]
    _, _, w, h = (float(v) for v in vb.split())
    boxes = []
    for t in root.iter(NS + "text"):
        s = "".join(t.itertext())
        if not s.strip():
            continue
        cls = t.get("class") or ""
        size = 11.5 if "ts" in cls.split() else 13.0
        x, y = float(t.get("x", 0)), float(t.get("y", 0))
        width = text_width(s, size)
        if "tc" in cls.split():
            x0 = x - width / 2
        elif "te" in cls.split():
            x0 = x - width
        else:
            x0 = x
        box = (x0, y - size * 0.85, x0 + width, y + size * 0.25, s)
        if box[0] < -2 or box[2] > w + 2 or box[1] < -2 or box[3] > h + 2:
            problems.append(f"{path.name}: 文字越界「{s[:18]}」({box[0]:.0f},{box[1]:.0f})-({box[2]:.0f},{box[3]:.0f}) 画布 {w:.0f}×{h:.0f}")
        boxes.append(box)
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            ox = min(a[2], b[2]) - max(a[0], b[0])
            oy = min(a[3], b[3]) - max(a[1], b[1])
            if ox > 2 and oy > 2:
                area = ox * oy
                small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
                if area > 0.3 * small:
                    problems.append(f"{path.name}: 文字重叠「{a[4][:14]}」×「{b[4][:14]}」")
    return problems


def main() -> None:
    dirs = [Path(a) for a in sys.argv[1:]] or sorted(p for p in TOPICS.iterdir() if p.is_dir())
    errors, warnings, figs = [], [], 0
    for topic in dirs:
        figdir = topic / "figs"
        referenced = set()
        for md in sorted(topic.glob("*.md")):
            for name in FIG_RE.findall(md.read_text(encoding="utf-8")):
                referenced.add(name)
                if not (figdir / f"{name}.svg").exists():
                    errors.append(f"{md.name}: 找不到插图 {name}.svg")
        yml = topic / "topic.yml"
        if yml.exists():
            m = re.search(r"^hero:\s*([\w-]+)", yml.read_text(encoding="utf-8"), re.M)
            if m:
                referenced.add(m.group(1))
        for svg in sorted(figdir.glob("*.svg")) if figdir.exists() else []:
            figs += 1
            for problem in check_svg(svg):
                (errors if "解析失败" in problem or "缺少 viewBox" in problem else warnings).append(problem)
        unused = sorted({p.stem for p in figdir.glob("*.svg")} - referenced) if figdir.exists() else []
        if unused:
            warnings.append(f"{topic.name}: {len(unused)} 张图没有被任何页面引用（{', '.join(unused[:5])}）")
    for w in warnings:
        print("⚠", w)
    for e in errors:
        print("✗", e)
    print(f"检查 {figs} 张图：{len(errors)} 个错误，{len(warnings)} 个警告")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
