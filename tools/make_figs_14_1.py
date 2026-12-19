"""Recalculate three curves and check the position-matched control."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
data = root / "docs/experiments/14-1"
runs = {name: json.loads((data/f"{name}.json").read_text())["rows"]
        for name in ["choices", "stem", "rivals"]}
sizes = [256, 512, 1024, 2048, 4096]
for name, rows in runs.items():
    tasks = ["lookup"] if name == "rivals" else ["lookup", "pair", "trace", "count"]
    assert [row[:4] for row in rows] == [
        [n,t,p,k] for n in sizes for t in tasks for p in range(3) for k in range(4)]
    for row in rows:
        assert row[7][row[5]] == max(row[7])
    for t in tasks:
        group = [r for r in rows if r[1] == t]
        print(name, t, [sum(r[3] == r[5] for r in group if r[0] == n) for n in sizes])
assert [r[:5] for r in runs["rivals"]] == [r[:5] for r in runs["stem"] if r[1] == "lookup"]
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 460" style="min-width:0" '
       'role="img" aria-label="每点十二题。补句查找全部答对，增加其他活动后由九题波动到四题，投票汇总由八题降到四题。">']


def text(x, y, s):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:24px">{s}</text>')


def point(x, y, i):
    if i == 0:
        out.append(f'<rect class="cb" x="{x-8}" y="{y-8}" width="16" height="16"/>')
    elif i == 1:
        out.append(f'<circle class="ca" cx="{x}" cy="{y}" r="10"/>')
    else:
        out.append(f'<path class="cw" d="M{x} {y-10}l10 18h-20Z"/>')


for v in range(0, 13, 3):
    y = 375-23*v
    text(39, y+8, v)
    out.append(f'<path class="lnd" d="M75 {y}H732"/>')
for i, n in enumerate(sizes):
    text(100+i*151, 409, n)
text(400, 448, "输入词元数")
for j, (name, t, legend, line) in enumerate([
        ("stem", "lookup", "单条查找", "vb"), ("rivals", "lookup", "有干扰的查找", "va"),
        ("stem", "count", "投票汇总", "vb2")]):
    point(63+j*247, 42, j)
    text(165+j*247, 50, legend)
    ys = [sum(r[3] == r[5] for r in runs[name] if r[0] == n and r[1] == t) for n in sizes]
    coords = [(100+i*151+(j-1)*9, 375-23*v) for i,v in enumerate(ys)]
    path = " L".join(f"{x} {y}" for x,y in coords)
    out.append(f'<path class="{line}" d="M{path}"/>')
    for x,y in coords:
        point(x, y, j)
out.append('</svg>')
p = root / "content/book/14-1/figs/evidence.svg"
p.parent.mkdir(exist_ok=True)
p.write_text("".join(out)+"\n")
