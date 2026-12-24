#!/usr/bin/env python3
"""专题索引页的 hero 图：按 topic.yml 画出分组顺序、页数与计划时长。

用法：python tools/make_figs_topic_heroes.py
输出：content/projects/topics/<slug>/figs/topic-map.svg（只给没有 hero 的专题画）
"""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from research_figs import Fig, arrow, box, text, wrap  # noqa: E402

TOPICS = Path(__file__).resolve().parent.parent / "content" / "projects" / "topics"
NAME = "topic-map"
COLS = 3


def draw(slug: str) -> Path:
    tdir = TOPICS / slug
    cfg = yaml.safe_load((tdir / "topic.yml").read_text(encoding="utf-8"))
    groups = cfg["groups"]
    pages = [p for g in groups for p in g["pages"]]
    rows = (len(groups) + COLS - 1) // COLS
    f = Fig(NAME, 720, 62 + rows * 96, f"{cfg['title']}：{len(groups)} 组内容的顺序与篇幅")
    total = sum(p.get("minutes", 0) for p in pages)
    f.add(text(20, 30, f"{cfg['title']} · {len(groups)} 组 · {len(pages)} 页 · 计划约 {total} 分钟", "tb"), step=0)
    for i, g in enumerate(groups):
        r, c = divmod(i, COLS)
        x, y = 20 + c * 235, 50 + r * 96
        n = len(g["pages"])
        mins = sum(p.get("minutes", 0) for p in g["pages"])
        label = "\n".join(wrap(g["title"], 195, 13)[:3])
        cls = "ca" if i == len(groups) - 1 else "cb"
        f.add(box(x, y, 215, 72, label, cls, sub=f"{n} 页 · {mins} 分钟"), step=1 + i)
        if c < COLS - 1 and i + 1 < len(groups):
            f.add(arrow(x + 219, y + 36, x + 231, y + 36, NAME, "i"), step=1 + i)
    return f.save(tdir / "figs", anim=True)


def main() -> int:
    for slug in ("ai-servers", "inference-deployment"):
        print("写出", draw(slug).relative_to(TOPICS.parent.parent))
    return 0


if __name__ == "__main__":
    sys.exit(main())