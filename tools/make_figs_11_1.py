"""Four 2-by-2 monochrome patches and the two numbers from a shared projection."""
from pathlib import Path
image = [[1,1,1,0],[0,0,0,0],[1,1,0,0],[0,0,0,0]]
out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 346" style="min-width:0" '
     'role="img" aria-label="左上与左下各有两格着色，都得到二和零。右上只有一格，得到一和一。右下全空。">']


def label(x,y,s,sz=24):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:{sz}px">{s}</text>')


label(155,36,"把两根横条切成四块")
label(350,36,"位置")
label(492,36,"按行展开")
label(672,36,"两个读数")
for patch in range(4):
    r,c=divmod(patch,2)
    x,y=27+134*c,65+134*r
    vals=[image[2*r+a][2*c+b] for a in range(2) for b in range(2)]
    for i,n in enumerate(vals):
        a,b=divmod(i,2)
        px=x+58*b
        py=y+58*a
        css="cb" if n else "c0"
        out.append(f'<rect class="{css}" x="{px}" y="{py}" width="58" height="58"/>')
        label(px+29,py+38,n,28)
    row=100+64*patch
    label(350,row,("左上","右上","左下","右下")[patch])
    label(492,row,chr(8194).join(map(str,vals)),26)
    out.append(f'<path class="axis" d="M567 {row-9}h36l-7 -6m7 6l-7 6"/>')
    label(672,row,f"({sum(vals)},  {sum(vals[::2])-sum(vals[1::2])})",26)
    if patch<3:
        out.append(f'<path class="lnd" d="M310 {row+22}h419"/>')
out.append('</svg>')
file=Path(__file__).resolve().parents[1]/"content/book/11-1/figs/patches.svg"
file.parent.mkdir(exist_ok=True)
file.write_text("".join(out)+"\n",encoding="utf-8")
