"""Compute the matched-hit totals and render the two extremes of the model comparison."""
from pathlib import Path
import json

root = Path(__file__).resolve().parents[1]
runs = json.loads((root/"docs/experiments/14-2/recall.json").read_text())["runs"]
sizes = [4, 8, 12, 16, 32]
orders = ["SS", "AA", "SA", "AS"]
assert sorted((r["order"], r["seed"]) for r in runs) == sorted(
    (order, seed) for order in orders for seed in (14, 15, 16))
totals = {o: [0]*5 for o in orders}
for r in runs:
    assert r["parameters"] == 18728
    for i, row in enumerate(r["results"]):
        assert sizes[i] == row["n"] == len(row["by_position"]) == len(row["total"])
        assert sum(row["by_position"]) == row["correct"] and sum(row["total"]) == 2048
        assert row["total"] == runs[0]["results"][i]["total"]
        totals[r["order"]][i] += row["correct"]
print(totals)
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 430" style="min-width:0" '
       'role="img" aria-label="从四条到三十二条记录，双状态层准确率从约百分之五十四降至百分之二十一，双注意力层保持接近满分。">']


def text(x, y, s):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:23px">{s}</text>')


for j, label in enumerate(["双状态层 SS", "双注意力层 AA"]):
    out.append(f'<rect class="{["cb","ca"][j]}" x="{116+300*j}" y="17" width="28" height="28"/>')
    text(240+300*j,39,label)
for i in range(5):
    text(39, 348-65*i, f"{25*i}%")
    out.append(f'<path class="lnd" d="M84 {340-65*i}H694"/>')
for i, size in enumerate(sizes):
    x = 147+i*119
    text(x,376,size)
    for order, delta, css in [("SS", -42, "cb"), ("AA", 3, "ca")]:
        h = round(260*totals[order][i]/6144, 3)
        out.append(f'<rect class="{css}" x="{x+delta}" y="{340-h}" width="39" height="{h}"/>')
text(391,414,"查询前的记录条数")
out.append('</svg>')
p = root / "content/book/14-2/figs/recall.svg"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text("".join(out)+"\n")
