"""Render paths for the two visual interfaces and the measured cart trajectories."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
data=root/"docs/experiments/11-10"
p=root/"content/book/11-10/figs"
p.mkdir(exist_ok=True,parents=True)
obs=json.loads((data/"patches.json").read_text())
assert obs["raw"][2]==49 and obs["llava"]["hidden"]==1024
fig=[]


def start(h,title):
    fig.clear()
    fig.append(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {h}" style="min-width:0" '
               f'role="img" aria-label="{title}">')


def txt(x,y,msg,sz=21):
    fig.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:{sz}px">{msg}</text>')


def save(slug):
    (p/f"{slug}.svg").write_text("".join(fig)+"</svg>\n",encoding="utf-8")


start(603,"同一张 336 像素正方形图片，Gemma 4 Unified 直接合并像素，LLaVA 先经过视觉编码器。")
txt(380,34,"固定 336 × 336 彩图，不再缩放",23)
for x,title,moves in [
        (193,"Gemma 4 Unified",[
            ("切成 16 × 16 小块","441 行 × 768"),
            ("每 3 × 3 块重排成一行","49 行 × 6,912"),
            ("逐行投影，加入二维位置","没有跨行图像注意力"),
            ("归一化与输出投影","49 行 × 3,840"),
            ("进入共享主干","在主干内交换图块信息")]),
        (567,"LLaVA 1.5 · 7B",[
            ("切成 14 × 14 小块","576 行 × 588"),
            ("投影，添汇总项和位置","577 行 × 1,024"),
            ("视觉编码器内交换信息","取倒数第二层，去汇总项"),
            ("两层投影器","576 行 × 4,096"),
            ("进入语言主干","已含其他图块的信息")])]:
    txt(x,85,title,24)
    for i,(a,b) in enumerate(moves):
        y=104+i*99
        color=["c0","c0","cb","c0","ca"][i]
        fig.append(f'<rect class="{color}" x="{x-164}" y="{y}" width="328" height="76" rx="6"/>')
        txt(x,y+30,a)
        txt(x,y+59,b,19)
        if i!=4:fig.append(f'<path class="axis" d="M{x} {y+77}v19l-6 -6m6 6l6 -6"/>')
save("paths")
rows=json.loads((data/"motion.json").read_text())["cases"]
start(413,"小车从 36 出发，连续六次减速或加速。只学过推车的模型在减速时继续匀速，没见过挡板的模型加速时穿墙。")
for left,plan,title,guess in [(10,"brake","连续减速","push_only"),(386,"push","连续加速","varied")]:
    r=next(k for k in rows if k["plan"]==plan and k["x"]==36 and k["v"]==12)
    txt(left+184,33,title,23)
    y=lambda v:285-(v-36)*2.28
    x=lambda i:left+66+45*i
    for v in (36,72,108,129):
        txt(left+28,y(v)+6,v,17)
        fig.append(f'<path class="lnd" d="M{x(0)} {y(v)}H{x(6)}"/>')
    for i in range(7):txt(x(i),315,i,18)
    for key,color,rad in ((guess,"vb",6),("truth","va",4)):
        pts=[(x(i),y(v)) for i,(v,_) in enumerate(r[key])]
        coord=" ".join(f"{a},{b}" for a,b in pts)
        fig.append(f'<polyline points="{coord}" class="{color}"/>')
        for a,b in pts:
            fig.append(f'<circle cx="{a}" cy="{b}" r="{rad}" class="{color}"/>')
    txt(left+191,355,"只见过加速" if plan=="brake" else "见过三种动作，没见过挡板",19)
txt(380,397,"横轴为步数，纵轴为厘米。蓝线为预测，绿线为模拟器实值。",20)
save("roll")
