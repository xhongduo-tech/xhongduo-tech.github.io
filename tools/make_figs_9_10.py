#!/usr/bin/env python3
"""9.10.1 单步解码模拟。与正文相同的三套假设，不读设备计时器。"""
from pathlib import Path
from make_figs_1_1 import svg


def label(x, y, content, cls="tc"):
    return f'<text x="{x}" y="{y}" class="{cls}" style="font-size:23px">{content}</text>'


def draw():
    body = []
    settings = [
        ("甲", 8, 12, 1.5, "ln", "10 6", 10),
        ("乙", 4, 14, 1, "vb", "3 5", 6.5),
        ("丙", 2.25, 20, .6, "va", "none", 5),
    ]
    for i, (name, _, _, _, cls, dash, _) in enumerate(settings):
        x = 115 + i*190
        body.append(f'<path class="{cls}" d="M{x} 30h75" style="stroke-width:4;stroke-dasharray:{dash}"/>')
        body.append(label(x+104, 38, name, "tc tb"))

    for top, length, ymax in [(108,64,600), (438,256,150)]:
        body.append(label(62, top-24, f"{length}K  ·  总吞吐（token/s）", "tb"))
        for j in range(4):
            y = top+198-j*66
            body.append(f'<path class="lnd" d="M74 {y}h594"/>')
            body.append(label(62, y+7, j*ymax//3, "te"))
        body.append(f'<path class="axis" d="M74 {top}v198h594"/>')
        for j, n in enumerate((1,2,4,8,16)):
            x = 98+j*135
            body.append(label(x, top+230, n))
        for name, per, fixed, cost, cls, dash, radius in settings:
            points = []
            for j, n in enumerate((1,2,4,8,16)):
                if n*per*length/64 > 36:
                    break
                rate = 1000*n/(fixed+cost*n*length/64)
                x, y = 98+j*135, top+198-198*rate/ymax
                points.append(f'{x},{y:.1f}')
                body.append(f'<circle class="{cls}" cx="{x}" cy="{y:.1f}" r="{radius}" style="stroke-width:3"/>')
            if len(points)>1:
                coords = " ".join(points)
                body.append(f'<polyline class="{cls}" points="{coords}" style="stroke-width:3;stroke-dasharray:{dash}"/>')
    body.append(label(361, 709, "同轮解码人数（向右每格翻倍）"))
    return svg("servingload", 720, 726, "".join(body),
               "模拟总吞吐与并发。64K 时丙可容纳 16 人同轮生成，256K 时只能容纳 4 人。").replace(
                   "<svg ", '<svg style="min-width:0" ', 1)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "content/book/9-10/figs/servingload.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(draw(), encoding="utf-8")
