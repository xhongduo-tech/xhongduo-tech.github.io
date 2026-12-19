"""14.10 复算 20 条任务回放与六个只读观察点。"""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/"docs/experiments/14-10"


def txt(x,y,s,size=30):
    return f'<text class="tc" x="{x}" y="{y}" style="font-size:{size}px">{s}</text>'


def make(data):
    rows=data["results"]["normal"]
    labels=["起始","A1","A1","B1","A2","A1"]
    assert len(rows["none"]["probes"])==len(labels)
    parts=[txt(360,41,"A1 监测题答对数，每次共四题")]
    for n in range(5):
        y=369-69*n
        parts.extend([f'<path class="ln" d="M70 {y}H666"/>',txt(36,y+10,n)])
    for i,key in enumerate(labels):
        parts.append(txt(79+i*115,417,key))
    parts.append(txt(360,463,"横轴为刚处理完的一批任务"))
    for mode,name,css,x in (("family","只按功能","cw",90),("scoped","按店、版和功能","ca",380)):
        series=[r[0] for r in rows[mode]["probes"]]
        assert len(series)==6
        points=" ".join(f"{79+i*115},{369-69*n}" for i,n in enumerate(series))
        parts.append(f'<polyline points="{points}" class="{css}" style="stroke-width:5;fill:none"/>')
        for i,n in enumerate(series):
            parts.append(f'<circle cx="{79+i*115}" cy="{369-69*n}" r="7" class="{css}"/>')
        parts.append(f'<rect x="{x}" y="490" rx="9" width="260" height="58" class="{css}"/>')
        parts.append(txt(x+130,529,name))
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 568" style="min-width:0" '
            'role="img" aria-label="只按功能记忆的 A1 监测成绩在换店后从四题降到零。">'
            +"".join(parts)+"</svg>\n")


if __name__=="__main__":
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT
    path=folder/"content/book/14-10/figs/probes.svg"
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(make(json.loads((SRC/"patches.json").read_text())))
