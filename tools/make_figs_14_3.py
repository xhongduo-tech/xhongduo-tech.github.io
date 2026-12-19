"""Check per-question totals and plot the four equal-symbol strategies."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
runs = json.loads((root/"docs/experiments/14-3/budget.json").read_text())["runs"]
sizes = [6, 12, 24, 48]
assert [r["seed"] for r in runs] == [17,29,43]
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 750 460" style="min-width:0" '
       'role="img" aria-label="同样增加生成预算，逐步搜索和结果评分的总分正确数增长，投票起伏，连续展开降低。">']


def text(x,y,t):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:24px">{t}</text>')


for y in range(0,301,75):
    text(42,399-y,y)
    out.append(f'<path class="lnd" d="M83 {390-y}H724"/>')
for j,n in enumerate(sizes):
    text(105+j*190,425,n)
text(388,455,"每题候选符号数")
for i,(k,css,label) in enumerate([("orm","vb","结果评分"),("prm","va","逐步搜索"),
                                 ("vote","vb2","投票"),("serial","ln","串行展开")]):
    x=22+i*183
    text(x+102,43,label)
    counts=[]
    for n in sizes:
        rows = [r["test"][str(n)] for r in runs]
        for row in rows:
            assert len(row[k+"_hits"]) == 100
            assert row[k+"_hits"].count("1") == row[k][0] >= row[k][1]
            if k in ("vote","orm"):
                assert row[k][0] <= row["pass"] and row[k][1] <= row["any_exact"]
        counts.append(sum(r[k][0] for r in rows))
    print(k, counts)
    coords = [(105+j*190,390-y) for j,y in enumerate(counts)]
    path = " L".join(f"{a} {b}" for a,b in coords)
    dash = ' stroke-dasharray="7 5"' if i in (1,3) else ""
    out.append(f'<path class="{css}" d="M{x} 35h44 M{path}"{dash}/>')
    for a,b in [(x+22,35)]+coords:
        if i%2:
            out.append(f'<rect class="{css}" x="{a-6}" y="{b-6}" width="12" height="12"/>')
        else:
            out.append(f'<circle class="{css}" cx="{a}" cy="{b}" r="7"/>')
out.append('</svg>')
p = root/"content/book/14-3/figs/spend.svg"
p.parent.mkdir(exist_ok=True, parents=True)
p.write_text("".join(out)+"\n")
