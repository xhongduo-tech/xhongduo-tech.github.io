"""Rebuild the coverage chart from the second, disjoint split."""
from pathlib import Path
import json
from eval_book_10_3 import GOODS, resolve

root = Path(__file__).resolve().parents[1]
raw = json.loads((root / "docs/experiments/10-15/grouped.json").read_text())
test = [row for row in raw["rows"] if row["group"] == "audit"]
assert len(test) == 377
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 494" style="min-width:0" '
       'role="img" aria-label="统一阈值与分组阈值比较，套装从 39 比 78 提高到 71 比 78，教材由 67 比 67 降到 59 比 67。">']


def text(x, y, msg, size=23):
    svg.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:{size}px">{msg}</text>')


def rect(x, y, w, tone):
    svg.append(f'<rect x="{x}" y="{y}" width="{w:.2f}" height="23" rx="3" class="{tone}"/>')


for i,(label,tone) in enumerate([("统一阈值","cb"),("分组阈值","cw")]):
    rect(28 + 203*i, 18, 35, tone)
    text(128 + 203*i, 38, label)
text(580, 38, "90%")
text(696, 38, "命中 / 题数",20)
for i,name in enumerate(GOODS):
    group = [row for row in test if resolve(row["q"])[2] == name]
    total = len(group)
    y = 65 + 86*i
    text(59,y+36,name,24)
    for j,tone in enumerate(("cb","cw")):
        hits = sum(row["rank"] <= row["sizes"][j] for row in group)
        rect(130, y+31*j, 500*hits/total, tone)
        text(696, y+20+31*j, f"{hits}/{total}")
svg.append('<path class="ln" stroke-dasharray="6 6" d="M580 49V475"/>')
svg.append("</svg>")
out = root / "content/book/10-15/figs/groups.svg"
out.parent.mkdir(exist_ok=True,parents=True)
out.write_text("".join(svg)+"\n",encoding="utf-8")
