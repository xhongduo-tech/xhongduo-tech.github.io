"""Proof attempts. Draw the model choices and the predeclared baseline."""
from pathlib import Path
import json

root=Path(__file__).resolve().parents[1]
data=json.loads((root/"docs/experiments/14-6/proofs.json").read_text())
rows=data["tasks"]
assert len(rows)==10
assert all(t["model"]==t["posthoc"] for t in rows)
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 750 349" role="img" '
     'aria-label="十道题第一轮全选 B，失败后全选 D，第二次仍失败的三道题全选 C。通过七题。">']


def label(x,y,z,size=23):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:{size}px">{z}</text>')


for i,row in enumerate(rows):
    x=168+58*i
    label(x,32,i+1)
    for j,key in enumerate(row["model"]):
        y=50+j*60
        good=row["checks"][key]["accepted"]
        cls="ca" if good else "c0"
        out.append(f'<rect x="{x-24}" y="{y}" width="48" height="48" rx="6" class="{cls}"/>')
        label(x,y+32,key)
    for j,k in enumerate(["model","fixed"]):
        ok=row["checks"][row[k][-1]]["accepted"]
        label(x,270+j*54,"过" if ok else "未过",20)
for j,t in enumerate(["题号","第一轮","第二轮","第三轮","模型结果","固定 ABC"]):
    label(72,[32,82,142,202,270,324][j],t,21)
out.append("</svg>")
p=root/"content/book/14-6/figs/proofs.svg"
p.parent.mkdir(exist_ok=True,parents=True)
p.write_text("".join(out)+"\n")
