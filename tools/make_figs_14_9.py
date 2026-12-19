"""Reconcile the trial records before drawing the four repair outcomes."""
from pathlib import Path
import json
from statistics import median
from collections import Counter

root=Path(__file__).resolve().parents[1]
d=root/"docs/experiments/14-9"
trials=json.loads((d/"ledgers.json").read_text())["trials"]
sets=[[r for r in trials if r["grouped"]==v] for v in [False,True]]
sets.append(json.loads((d/"mirror.json").read_text())["trials"])
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 340" role="img" '
     'aria-label="三套考试中重写的净收益为加二、加十、减六。第二套改对十六，改错六。第三套改对零，改错六。">']


def label(x,y,t,size=22):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:{size}px">{t}</text>')


for j,t in enumerate(["考试","初稿对","救回","改错","改后对","净变化"]):
    label([91,245,359,469,581,692][j],40,t)
for i,rows in enumerate(sets):
    assert [r["seed"] for r in rows]==[17,29,43]
    for k in rows[0]["runs"]:
        arms=[r["runs"][k] for r in rows]
        for a in arms:
            assert a["exact"]==a["hits"].count("1")==a["by_slot"][4]
            assert all(v==100 for j,v in enumerate(a["by_slot"]) if j!=4)
            assert len(a["ms"])==11 and a["median_ms"]==median(a["ms"])
        print(i,k,sum(a["exact"] for a in arms),median(a["median_ms"] for a in arms))
    pairs=Counter(a+b for r in rows for a,b in zip(r["runs"]["6"]["hits"],r["runs"]["revise"]["hits"]))
    assert sum(pairs.values())==300
    saved,broken=pairs["01"],pairs["10"]
    was=pairs["11"]+broken
    y=72+i*78
    label(91,y+35,["按原题面","按有序小计","合并交换项"][i])
    for j,t in enumerate([was,saved,broken,was+saved-broken,f'{saved-broken:+d}']):
        x=[245,359,469,581,692][j]
        cls=["c0","ca","cb","c0","c0"][j]
        out.append(f'<rect class="{cls}" x="{x-46}" y="{y}" rx="6" width="92" height="55"/>')
        label(x,y+36,t,25)
label(380,326,"每行 100 张题卡，分别用三个训练初值重考。",20)
out.append("</svg>")
p=root/"content/book/14-9/figs/repair.svg"
p.parent.mkdir(exist_ok=True,parents=True)
p.write_text("".join(out)+"\n")
