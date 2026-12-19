"""Comparison of the two synthesized readings for each of the seven prompts."""
from pathlib import Path
import json
base=Path(__file__).resolve().parents[1]
data=json.loads((base/"docs/experiments/11-6/metrics.json").read_text())["tts"]
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 442" role="img" '
     'style="min-width:0" aria-label="七句话的两种朗读时长。每组第一条是常速，第二条是缩短时长。'
     '七组短时长版本都短一些，但并非都缩短百分之二十八。">']


def txt(x,y,text,sz=20):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:{sz}px">{text}</text>')


txt(270,28,"上条为常速，下条缩短时长")
txt(650,28,"单位为秒")
names=("蓝书","闭馆","地图","数量","箱子","星期","新版")
for j,name in enumerate(names):
    y=59+j*53
    txt(53,y+14,name)
    for i in (0,1):
        row=data[2*j+i]
        sec=row["samples"]/22050
        width=223*sec
        yy=y+22*i
        out.append(f'<rect x="103" y="{yy-9}" width="{width:.2f}" height="17" rx="3" '
                   f'class="{("ca","cb")[i]}"/>')
        txt(141+width,yy+6,f"{sec:.2f}",18)
out.append("</svg>")
d=base/"content/book/11-6/figs"
d.mkdir(parents=True,exist_ok=True)
(d/"duration.svg").write_text("".join(out)+"\n",encoding="utf-8")
