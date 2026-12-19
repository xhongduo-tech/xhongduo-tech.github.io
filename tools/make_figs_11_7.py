"""Reconstruct a single timestamp intervention from the recorded closed-form cases."""
from pathlib import Path
import json
base=Path(__file__).resolve().parents[1]
cases=json.loads((base/"docs/experiments/11-7/omni.json").read_text())["cases"]
aligned=cases["0"][9]
early=cases["-100"][9]
late=cases["100"][9]
assert [aligned,late]==[[1950,1800,"red","red"],[1950,2000,"red","blue"]]
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 355" style="min-width:0" '
     'role="img" aria-label="读者在一千九百五十毫秒说这，指向红书。记录晚一百毫秒，就会错误配到蓝书。">']


def txt(x,y,t,sz=21):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:{sz}px">{t}</text>')


def at(t):
    return 453+(t-2000)*.66


for left,right,title,cls in [(1600,2000,"手指向红书","c0"),(2000,2400,"手指向蓝书","c0")]:
    out.append(f'<rect x="{at(left)}" y="24" width="{at(right)-at(left)}" height="50" class="{cls}"/>')
    txt(at((left+right)/2),56,title)
for t in range(1600,2401,200):
    x=at(t)
    out.append(f'<path d="M{x} 76V85 M{x} 293V302" class="lnd"/>')
    txt(x,319,t,19)
txt(85,319,"毫秒")
txt(453,346,"相机每 200 毫秒留一帧",18)
for j,(row,delta) in enumerate(((aligned,0),(late,100))):
    y=141+113*j
    a=at(row[0]+delta)
    b=at(row[1])
    txt(86,y,"时钟同步" if not j else "晚记 100 毫秒")
    out.append(f'<path class="axis" d="M{a} {y}H{b}l7 -6m-7 6l7 6"/>')
    out.append(f'<circle cx="{a}" cy="{y}" r="6" class="cb"/>')
    txt(a+11,y-20,f"“这”记在 {row[0]+delta}",20)
    txt(b-10,y+33,f"取 {row[1]} 的帧",19)
out.append("</svg>")
path=base/"content/book/11-7/figs/time.svg"
path.parent.mkdir(exist_ok=True,parents=True)
path.write_text("".join(out)+"\n",encoding="utf-8")
