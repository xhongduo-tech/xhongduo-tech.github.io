"""Compact comparison of pages 1 and 2 from the same synthetic PDF."""
from pathlib import Path
from make_book_10_14 import SHEETS

out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 290" style="min-width:0" '
     'role="img" aria-label="左页蓝色批次周一退十四册，周五损坏两册。右页橙色批次周一退二十一册，周五损坏三册。">']


def label(x,y,value,size=24):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:{size}px">{value}</text>')


out.append('<path class="lnd" d="M380 15V276"/>')
for i,(_,_,hue,mon,fri,damaged) in enumerate(SHEETS[:2]):
    x=380*i
    css="cb" if hue=="blue" else "cw"
    label(x+190,34,f"第 {i+1} 页 · 校内店教材")
    for y,day,n in [(66,"周一",mon),(118,"周五",fri)]:
        label(x+54,y+22,day)
        out.append(f'<rect class="{css}" x="{x+98}" y="{y}" width="{9*n}" height="29"/>')
        label(x+124+9*n,y+22,n)
    out.append(f'<path class="axis" d="M{x+98} 55v104 M{x+25} 185h330"/>')
    for a,title,n in [(73,"退回",fri),(190,"损坏",damaged),(307,"上架",fri-damaged)]:
        label(x+a,222,title)
        label(x+a,260,n,26)
out.append('</svg>')
file=Path(__file__).resolve().parents[1]/"content/book/10-14/figs/batches.svg"
file.parent.mkdir(exist_ok=True)
file.write_text("".join(out)+"\n",encoding="utf-8")
