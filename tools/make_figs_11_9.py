"""Render the first pair of tables and the OCR line break from the recorded experiment."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
row=json.loads((root/"docs/experiments/11-9/forms.json").read_text())["rows"][1]
assert row["id"]=="01-mixed" and row["whole"]["speed"]=="=12"
assert row["truth"]["reference"]=="45" and row["truth"]["distance"]=="108"
parts=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 424" style="min-width:0" '
       'role="img" aria-label="参考与实测两栏，左边 C 是 45 毫米，右边 C 是 108 厘米。右栏下方的公式为 72 除以 6 得 12。">']


def label(x,y,msg,sz=21):
    parts.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:{sz}px">{msg}</text>')


for left,title,t,d,u in ((14,"左栏 · 参考",1,15,"mm"),(397,"右栏 · 实测",3,36,"cm")):
    label(left+174,39,title,24)
    for i in range(4):
        y=60+48*i
        c="ca" if left==397 and i==3 else "c0"
        parts.append(f'<rect x="{left}" y="{y}" width="348" height="48" class="{c}"/>')
        names=("标记","秒","路程","单位") if i==0 else ("ABC"[i-1],i*t,i*d,u)
        for j,s in enumerate(names):label(left+44+86*j,y+31,s)
label(174,317,"只抽文字层")
label(174,367,"看见左栏，漏掉右栏")
label(470,337,"速度")
label(516,337,"=")
label(573,313,"72",25)
label(573,362,"6",25)
parts.append('<path class="ln" d="M540 330H607"/>')
parts.append('<rect x="625" y="304" width="100" height="53" rx="4" class="cb"/>')
label(675,338,"=  12",25)
label(549,404,"整页识别把等号和 12 放在同一项",19)
parts.append("</svg>")
p=root/"content/book/11-9/figs/form.svg"
p.parent.mkdir(exist_ok=True,parents=True)
p.write_text("".join(parts)+"\n",encoding="utf-8")
