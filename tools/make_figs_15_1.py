#!/usr/bin/env python3
"""重算 15.1/15.2 两章的图。默认读取本地随书 JSON，可用 --source 传入复跑目录。"""
import argparse
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parents[1]


def label(x,y,t):
    return f'<text x="{x}" y="{y}" class="tc" style="font-size:30px">{t}</text>'


def save(root,chapter,name,height,alt,parts):
    target=root/f"content/book/{chapter}/figs/{name}.svg"
    target.parent.mkdir(exist_ok=True,parents=True)
    svg=(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 {height}" style="min-width:0" '
         f'role="img" aria-label="{alt}">'+"".join(parts)+"</svg>\n")
    target.write_text(svg)


def diagram(record,output):
    trace=record["reviews"]["3"]["trace"]
    assert [r["name"] for r in trace]==["authorize","retrieve","infer","validate","request"]
    p=['<rect class="cb" x="85" y="24" width="550" height="73" rx="16"/>',
       label(360,71,f'第 3 次查询，共 {trace[-1]["us"]:,} 微秒'),
       '<path class="ln" d="M125 97 V366"/>']
    for i,(title,color) in enumerate(zip(["核对权限","查找活动","模型推理","核对答案"],["c0","cw","ca","c0"],strict=True)):
        y=148+72*i
        p.append(f'<path class="ln" d="M125 {y} H195"/>')
        p.append(f'<rect class="{color}" x="195" y="{y-28}" width="388" height="56" rx="8"/>')
        p.append(label(293,y+10,title))
        p.append(label(489,y+10,f'{trace[i]["us"]:,}'))
    p.append(label(360,451,"分段都包含在整次查询内"))
    save(output,"15-1","trace",482,"一条请求的四个子步骤，耗时以微秒计。",p)


def tail(data,output):
    p=[label(360,44,"从快到慢排好的最后十二次查询")]
    rows=[r for r in data["trials"] if r["plan"]=="route"]
    assert len(rows)==3
    ys=sorted(rows[0]["us"])
    assert len(ys)==100 and rows[0]["stats"]["p95_us"]==ys[94] and rows[0]["stats"]["p99_us"]==ys[98]
    for r in data["trials"]:
        s=r["stats"]
        assert s["inputs"]*2+s["outputs"]*8==s["microcredits"]
        assert all(s[f"p{q}_us"]==sorted(r["us"])[q-1] for q in (50,95,99))
    maxus=max(ys)
    for i,t in enumerate(ys[-12:]):
        x=38+54*i
        h=246*t/maxus
        css="ca" if i==6 else "cw" if i==10 else "cb"
        p.append(f'<rect x="{x}" y="{344-max(2,h):.2f}" width="39" height="{max(2,h):.2f}" class="{css}"/>')
        p.append(label(x+19,389,i+89))
    p.extend(['<path class="axis" d="M25 345 H688"/>',
              label(218,149,"第 95 次"),label(218,198,f'{ys[94]/1000:.3f} 毫秒'),
              label(538,83,f'第 99 次 {ys[98]/1000:.3f} 毫秒'),
              label(360,450,"横轴为本轮 100 次请求中的名次")])
    save(output,"15-2","tail",488,"第一次路由试验中，第 95 次仍很快，最后五次耗时显著增加。",p)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path)
    parser.add_argument("--output",type=Path,default=ROOT)
    args=parser.parse_args()
    def source(chapter,name):
        folder=args.source or ROOT/"docs/experiments"/chapter
        return json.loads((folder/name).read_text())
    diagram(source("15-1","release.json"),args.output)
    tail(source("15-2","cost.json"),args.output)
