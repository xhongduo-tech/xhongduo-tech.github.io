"""Render a three-pass example directly from the stored denoising trace."""
from pathlib import Path
import json
from statistics import median

root = Path(__file__).resolve().parents[1]
report = json.loads((root/"docs/experiments/14-4/results.json").read_text())
runs = report["runs"]
assert report["parameters"] == 42036 and [r["seed"] for r in runs] == [17,29,43]
for key in ("causal","left","1","2","3","6"):
    rows = [r["metrics"][key] for r in runs]
    for row in rows:
        assert row["median_ms"] == median(row["ms"]) and len(row["ms"]) == 13
        assert row["exact_mask"].count("1") == row["exact"] <= row["total_correct"]
        assert row["by_slot"][4] == row["total_correct"]
    print(key, sum(r["exact"] for r in rows), median(r["median_ms"] for r in rows))
trace = [[36]*6]+runs[0]["pairs"]
assert trace[-1] == runs[0]["gold"]
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 350" style="min-width:0" '
       'role="img" aria-label="先填加号和等号，再填第二个十二和结束标记，最后补上第一个十二和总分二十四。">']
def text(x,y,s,size):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:{size}px">{s}</text>')


for i, row in enumerate(trace):
    assert row.count(36) == 6-2*i
    y = 9+i*86
    text(76, y+43, "开始" if not i else f"第 {i} 轮", 24)
    for j, v in enumerate(row):
        x = 154+j*94
        new = i and trace[i-1][j] == 36
        if i and not new:
            assert trace[i-1][j] == v
        cls = "c0" if v == 36 else "ca" if new else "cb"
        out.append(f'<rect class="{cls}" x="{x}" y="{y}" width="80" height="68" rx="7"/>')
        text(x+40, y+45, {33:"+",34:"=",35:"!",36:"?"}.get(v, str(v)), 30)
out.append("</svg>")
p = root/"content/book/14-4/figs/ledger.svg"
p.parent.mkdir(exist_ok=True, parents=True)
p.write_text("".join(out)+"\n")
