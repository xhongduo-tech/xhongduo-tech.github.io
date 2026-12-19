"""Same epochs, two distinct scales. Show the whole visual-prefix fit."""
from pathlib import Path
import json
base=Path(__file__).resolve().parents[1]
data=json.loads((base/"docs/experiments/11-3/prefix.json").read_text())
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 420" style="min-width:0" '
     'role="img" aria-label="前置图像训练损失持续下降。开发集答对数在第 24 轮最高，随后回落。">']


def label(x,y,s):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:20px">{s}</text>')


def pos(i):
    return 99+16*i


for row in [0,1]:
    y=169+196*row
    ticks=(0,1,2,3) if not row else (0,3,6,9)
    series=[r["dev"]["correct"] if row else r["loss"] for r in data["epochs"]]
    h=126/ticks[-1]
    label(216,y-142,("每轮平均训练损失","开发集答对数，共 28 题")[row])
    for tick in ticks:
        yy=y-h*tick
        label(60,yy+6,str(tick))
        out.append(f'<path class="lnd" d="M88 {yy}h648"/>')
    points=" ".join(f"{pos(i)},{y-v*h}" for i,v in enumerate(series))
    out.append(f'<polyline points="{points}" style="fill:none;stroke:currentColor;stroke-width:2.3"/>')
    best=data["best"]-1
    out.append(f'<circle class="cb" cx="{pos(best)}" cy="{y-h*series[best]}" r="7"/>')
    label(pos(best),y-142,"第 24 轮")
for i in (1,8,16,24,32,40):
    label(pos(i-1),404,str(i))
label(46,404,"轮次")
out.append("</svg>")
path=base/"content/book/11-3/figs/fit.svg"
path.parent.mkdir(parents=True,exist_ok=True)
path.write_text("".join(out)+"\n",encoding="utf-8")
