"""Draw two trajectories from the same four-slot test scene using saved head outputs."""
from pathlib import Path
import json
from train_book_11_8 import cases,trial
base=Path(__file__).resolve().parents[1]
test=json.loads((base/"docs/experiments/11-8/actions.json").read_text())["runs"][0]
assert cases()[140]==(8,0,3,0,"familiar")
command=test["actions"][140]
assert command=="PRLL"
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 526" style="min-width:0" '
     'role="img" aria-label="目标是零号位的红书。起点为一号时，理想策略向左再取，实测策略在一号和二号之间来回。">']


def txt(x,y,t,sz=22):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:{sz}px">{t}</text>')


def cell(x,y,w,h,cls):
    out.append(f'<rect x="{x}" y="{y}" rx="4" width="{w}" height="{h}" class="{cls}"/>')


for j in range(4):
    x=234+136*j
    cell(x-58,32,116,67,"c0")
    txt(x,74,["红书","空","空","蓝书"][j])
    txt(x,132,j)
txt(89,72,"书架")
txt(89,132,"槽位")
txt(89,178,"实测动作")
for j,symbol in enumerate(command):
    txt(234+136*j,178,dict(P="取书",L="向左",R="向右")[symbol])
out.append('<path class="lnd" d="M34 202H726"/>')
for k,(title,policy) in enumerate((("专家","PLLL"),("种子 118",command))):
    seq,ending=trial(policy,0,1)
    txt(91,268+k*128,title)
    x=370
    y=246+k*128
    txt(x,y-9,0,18)
    for t,symbol in enumerate(seq,1):
        nx=x+dict(L=-136,R=136,P=0)[symbol]
        ny=y+18
        out.append(f'<path class="axis" d="M{x} {y}L{nx} {ny}"/>')
        out.append(f'<circle cx="{x}" cy="{y}" r="5" class="cb"/>')
        txt(nx+(18 if nx>370 else -18),ny+5,t,17)
        x,y=nx,ny
    out.append(f'<circle cx="{x}" cy="{y}" r="5" class="ca"/>')
    txt(620,273+k*128,"第 2 步取到" if ending=="goal" else "第 5 步超时",20)
txt(370,506,"折线旁的数字表示动作步数，0 是起点",19)
out.append("</svg>")
path=base/"content/book/11-8/figs/loop.svg"
path.parent.mkdir(exist_ok=True,parents=True)
path.write_text("".join(out)+"\n",encoding="utf-8")
