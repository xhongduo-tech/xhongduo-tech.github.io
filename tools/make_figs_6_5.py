#!/usr/bin/env python3
"""绘制第 6.5.1 节的三条学习率曲线。步数和峰值比例与正文一致。"""
from math import cos, pi
from pathlib import Path
from make_figs_1_1 import svg


def label(x, y, value, cls="tc"):
    return f'<text x="{x}" y="{y}" style="font-size:24px" class="{cls}">{value}</text>'


def ratio(step, mode):
    if step <= 1000:
        return step / 1000
    if mode == "WSD":
        return 1 - .9 * max(0, step - 46000) / 4000
    u = (step - 1000) / 49000
    if mode == "余弦":
        return .1 + .45 * (1 + cos(pi*u))
    return 1 - .9*u


def draw():
    def xy(t, ratio):
        return 82 + 610*t/50000, 310 - 230*ratio

    body = []
    for r in (0, .1, .5, 1):
        x, y = xy(0, r)
        body.append(f'<path class="lnd" d="M{x} {y}h610"/>')
        if r > 0:
            body.append(label(72, y+7, f"{r:.0%}", "te"))
    for step in (0, 10000, 20000, 30000, 40000, 50000):
        x, y = xy(step, 0)
        body.append(f'<path class="lnd" d="M{x} {y}v-230"/>')
        body.append(label(x, y+30, str(step//10000)))
    body.append(label(387, 376, "更新次数（万步）"))
    body.append('<path class="axis" d="M82 80v230h610"/>')
    for left, mode, cls, dash in [(100,"线性","ln","9 7"),(315,"余弦","vb","4 4"),(528,"WSD","va","none")]:
        style = f'style="stroke-dasharray:{dash};stroke-width:4" class="{cls}"'
        body.append(f'<path {style} d="M{left} 33h60"/>')
        body.append(label(left+112, 41, mode, "tc tb"))
        points = (xy(step,ratio(step, mode)) for step in range(0,50001,250))
        path = " ".join(f"{x:.2f},{y:.2f}" for x,y in points)
        body.append(f'<polyline {style} points="{path}"/>')
    desc = "三条学习率曲线均在第 1000 步升至峰值，第 50000 步降至峰值的 10%。WSD 到第 46000 步后才衰减。"
    return svg("schedule", 740, 395, "".join(body), desc).replace(
        "<svg ", '<svg style="min-width:0" ', 1)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "content/book/6-5/figs/schedule.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(draw(), encoding="utf-8")
