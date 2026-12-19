"""Plot the single-threaded results saved by eval_book_10_4.py."""
import json
from math import log10
from pathlib import Path

from make_figs_1_1 import svg

ROOT = Path(__file__).resolve().parents[1]


def label(x, y, content, cls="tc"):
    return f'<text x="{x}" y="{y}" class="{cls}" style="font-size:22px">{content}</text>'


def draw():
    rows = json.loads((ROOT / "docs/experiments/10-4/cpu.json").read_text())["results"]
    body = [label(75, 30, "近邻召回率（%）", "tb")]
    for k in range(4):
        y = 55 + 94*k
        body += [f'<path class="lnd" d="M75 {y}h590"/>', label(63, y+7, 100-20*k,"te")]
    body.append('<path class="axis" d="M75 55v282h590"/>')
    for k in range(3):
        x = 160 + k * 200
        body += [f'<path class="lnd" d="M{x} 55v282"/>',label(x,368,10**(k-2))]
    body.append(label(370,404,"P95（毫秒，向右一格增加到十倍）"))
    body.append(label(75,455,"查询进程峰值（MiB）","tb"))
    style = {"Flat":("axis","none"), "IVF":("vb","8 5"),
             "IVF-PQ":("ln","4 5"), "HNSW":("va","none")}
    for i, (name, (cls, dash)) in enumerate(style.items()):
        y = 496 + 42*i
        row = rows[name]
        points = []
        for setting in row["settings"]:
            x = 160 + 200*log10(setting["p95_ms"]*100)
            height = 55 + 470*(1-setting["recall"])
            points.append(f"{x:.1f},{height:.1f}")
            body.append(f'<circle class="{cls}" cx="{x:.1f}" cy="{height:.1f}" r="6" style="stroke-width:4"/>')
        if len(points) > 1:
            body.append(f'<polyline class="{cls}" points="{" ".join(points)}" style="stroke-width:3;stroke-dasharray:{dash}"/>')
        tx, ty = {"Flat":(610,96), "IVF":(124,132), "IVF-PQ":(331,294), "HNSW":(302,32)}[name]
        body.append(label(tx,ty,name,"tc tb"))
        peak = row["search_peak_mib"]
        body += [label(138,y+7,name,"te"), label(675,y+7,peak,"te"),
                 f'<path class="{cls}" d="M155 {y}h{peak*1.38:.1f}" style="stroke-width:15"/>']
    return svg("ann", 720, 648, "".join(body),
               "百万向量，HNSW 在短时间内找回的近邻多，查询进程峰值也最高。").replace(
                   "<svg ", '<svg style="min-width:0" ', 1)


if __name__ == "__main__":
    out = ROOT / "content/book/10-4/figs/ann.svg"
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(draw(),encoding="utf-8")
