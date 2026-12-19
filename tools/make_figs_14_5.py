"""Compare both stores at each of six checkpoints."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
runs=json.loads((root/"docs/experiments/14-5/stores.json").read_text())["runs"]
assert [r["seed"] for r in runs]==[17,29,43]
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 452" role="img" '
     'aria-label="同一模型在旧店和新店的成绩。只学新店后旧店从三百跌到七，按店切换适配器两边都答对三百次。">']


def label(x,y,text):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:22px">{text}</text>')


label(328,32,"老店 · 满分 300")
label(595,32,"新店 · 满分 300")
for i,(key,title) in enumerate([("old","刚学完老店"),("new","只学新店"),("replay20","复习 20 张"),
                                ("replay100","复习 100 张"),("route","按店切换"),("unrouted","都开适配器")]):
    y=56+65*i
    label(98,y+26,title)
    for j,cls in enumerate(["cb","ca"]):
        score=sum(r["metrics"][key][j]["correct"] for r in runs)
        x=199+267*j
        for color,w in [("c0",180),(cls,0.6*score)]:
            out.append(f'<rect class="{color}" x="{x}" y="{y}" width="{w:.2f}" height="35" rx="4"/>')
        label(x+216,y+26,score)
out.append("</svg>")
p=root/"content/book/14-5/figs/stores.svg"
p.parent.mkdir(parents=True,exist_ok=True)
p.write_text(''.join(out)+'\n')
