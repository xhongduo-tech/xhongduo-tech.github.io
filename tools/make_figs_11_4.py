"""Read the first paired draw for each guidance scale, without choosing a success."""
from pathlib import Path
import json

base=Path(__file__).resolve().parents[1]
rows=json.loads((base/"docs/experiments/11-4/metrics.json").read_text())["rows"]
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 284" role="img" '
     'style="min-width:0" aria-label="同一个起点生成下条更长的图。无引导时方向反了，'
     '强度一时符合条件，二时上条断面不齐，五时两条长短差距更大。">']


def label(x,y,s,sz=22):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:{sz}px">{s}</text>')


for i,record in enumerate(r for r in rows if r["kind"]=="vddim" and r["k"]==4):
    code=record["first"][0]
    assert code==("00fefe0000f0f000","00e0e00000f0f000","0080c00000f0f000","0080800000f8f800")[i]
    label(95+190*i,34,"引导强度 "+str(record["scale"]))
    for j,value in enumerate(f"{int(code,16):064b}"):
        x=16+190*i+20*(j%8)
        y=54+20*(j//8)
        css="cb" if value=="1" else "ln"
        out.append(f'<rect class="{css}" x="{x}" y="{y}" width="18" height="18" '
                   f'style="opacity:{.88 if value=="1" else .23}"/>')
    label(95+190*i,257,("上 7，下 4","上 3，下 4","上条不齐","上 1，下 5")[i])
out.append("</svg>")
path=base/"content/book/11-4/figs/guidance.svg"
path.parent.mkdir(parents=True,exist_ok=True)
path.write_text("".join(out)+"\n",encoding="utf-8")
