"""用每个初始化的最终预测填两张留出卡片表。"""
import argparse
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser()
ap.add_argument("--out",type=Path,default=root/"content/book/14-7/figs/held.svg")
target=ap.parse_args().out
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 446" role="img" '
     'aria-label="固定六层模型，行是图解分，列是练习分。20 张留出卡每张试三个种子，分类全错，回归取整共答对 52 次。">']


def label(x,y,text,size=20):
    out.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:{size}px">{text}</text>')


for j,(exp,head) in enumerate([("small","选类别"),("value","报数后取整")]):
    data=json.loads((root/f"docs/experiments/14-7/{exp}.json").read_text())
    runs=[r["records"][-1] for r in data["runs"] if (r["layers"],r["repeats"])==(6,1)]
    assert len(runs)==3 and all(r["step"]==800 for r in runs)
    hits={(u,v):sum(r["test"]["predictions"][k]==u+2*v for r in runs)
          for k,(u,v) in enumerate(data["test"])}
    assert len(hits)==20 and sum(hits.values())==sum(r["test"]["hits"] for r in runs)
    x=44+j*380
    label(x+156,29,f'{head} · {sum(hits.values())} / 60',24)
    label(x-22,65,"u",21)
    for i in range(10):
        label(x+16+32*i,65,i)
        label(x-22,98+32*i,i)
    for u in range(10):
        for v in range(10):
            left=x+32*v
            top=75+32*u
            n=hits.get((u,v))
            color="c0" if n is None else ("cb" if n==0 else "ca")
            out.append(f'<rect class="{color}" x="{left}" y="{top}" width="29" height="29" rx="4"/>')
            if n is not None:
                label(left+14.5,top+22,n,22)
    label(x+160,428,"练习分 v",22)

target.parent.mkdir(parents=True,exist_ok=True)
target.write_text(''.join(out+["</svg>"])+'\n')
