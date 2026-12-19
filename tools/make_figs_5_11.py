"""Rebuild paired means and a figure from the retained training record."""
import json
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]


def aggregate(data):
    result = {}
    for task in ("avg", "last", "time"):
        runs = [r for r in data["runs"] if r["task"] == task]
        assert [r["seed"] for r in runs] == data["seeds"]
        for ix, (size, copies) in enumerate(((64, 8), (512, 8), (512, 1))):
            cases = [r["tests"][ix] for r in runs]
            assert all((c["length"], c["copies"]) == (size, copies) for c in cases)
            assert len(set(c["test_seed"] for c in cases)) == 1
            for metric in ("mae", "vs_full", "tail"):
                values = {k: mean(c[metric][k] for c in cases) for k in cases[0][metric]}
                result[task, size, copies, metric] = values
                print(task, size, copies, metric, " ".join(f"{k}={v:.5f}" for k,v in values.items()))
    return result


def chart(result):
    def text(x, y, s, size=28):
        return f'<text x="{x}" y="{y}" class="tc" style="font-size:{size}px">{s}</text>'
    parts = [text(360, 42, "末次查询，平均绝对误差越小越好", 32)]
    for y, title, color in [(93, "完整头对正确答案", "cw"), (154, "截断头对完整头", "ca")]:
        parts.extend([f'<rect x="142" y="{y-25}" width="35" height="25" rx="5" class="{color}"/>',
                      text(375, y, title)])
    for i,(size, copies) in enumerate(((64, 8), (512, 8), (512, 1))):
        y = 196 + i*121
        parts.extend([text(91, y+34, f"{size} 张"), text(91, y+73, f"命中 {copies}")])
        for j,(metric,key,style) in enumerate((("mae","full","cw"),("vs_full","eight","ca"))):
            value = result["time",size,copies,metric][key]
            t = y+46*j
            parts.extend([f'<path d="M177 {t+16}H537" class="ln"/>',
                          f'<rect x="177" y="{t}" width="{360*value:.4f}" height="32" class="{style}"/>',
                          text(622,t+26,f"{value:.5f}")])
    parts.append(text(360, 581, "时间偏置头，截断保留最高八项", 26))
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 610" style="min-width:0" '
            'role="img" aria-label="从64到512张单，截断始终逼近完整头，完整头的任务误差却变大。">'
            + "".join(parts) + "</svg>\n")


if __name__ == "__main__":
    source = ROOT / "docs/experiments/5-11/rows.json"
    if len(sys.argv) > 2:
        source = Path(sys.argv[2])
    values = aggregate(json.loads(source.read_text()))
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "content/book/5-11/figs"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "errors.svg").write_text(chart(values))
