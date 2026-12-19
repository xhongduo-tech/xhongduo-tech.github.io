"""A time-by-position raster from actual generated frames."""
from pathlib import Path
import json
from train_book_11_5 import frames,shuffled
base=Path(__file__).resolve().parents[1]
data=json.loads((base/"docs/experiments/11-5/metrics.json").read_text())
video=data["methods"]["video"]["samples"]["16"]
frame=data["methods"]["frame"]["samples"]["16"]
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 382" style="min-width:0" '
     'role="img" aria-label="每行是一帧，横向为位置。联合模型轨迹向右，在第七帧碰壁后左行。'
     '交换两帧后轨迹交错。逐帧生成的滑块左右跳跃。">']


def txt(x,y,text,sz=20):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:{sz}px">{text}</text>')


for t in range(12):txt(21,78+20*t,t,16)
for j,(code,heading) in enumerate([(video[4],"联合生成"),(shuffled(video)[4],"交换第 4、5 帧"),(frame[0],"独立生成")]):
    base_x=45+239*j
    txt(base_x+108,31,heading)
    for t,line in enumerate(frames(code)):
        for k,b in enumerate(line):
            x=base_x+18*k
            y=63+t*20
            css="ca" if b=="1" else "ln"
            if j==1 and t in (4,5) and b=="1":css="cb"
            out.append(f'<rect class="{css}" x="{x}" y="{y}" width="16" height="18" '
                       f'style="opacity:{.92 if b=="1" else .21}"/>')
    for i in (0,5,11):txt(base_x+9+18*i,327,i,17)
txt(380,370,"每行是一帧，时间向下，轨道位置向右")
out.append("</svg>")
d=base/"content/book/11-5/figs"
d.mkdir(parents=True,exist_ok=True)
(d/"motion.svg").write_text("".join(out).replace("第七帧碰壁","第 7 帧碰壁")+"\n",encoding="utf-8")
