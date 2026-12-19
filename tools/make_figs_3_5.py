#!/usr/bin/env python3
"""重绘第 3.5.3 节的两弯月牙，NumPy 2.3.5。"""
from pathlib import Path

import numpy as np


def moons():
    t = np.linspace(0, np.pi, 20)
    X = np.column_stack([np.r_[np.cos(t), 1-np.cos(t)],
                         np.r_[np.sin(t), .5-np.sin(t)]])
    X += np.random.RandomState(0).normal(0, .02, X.shape)
    return X


def draw():
    items = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 405" '
             'style="min-width:0" role="img" aria-label="两弯带噪声的月牙，每类 20 点，各留出五个带环的点。">']
    items.append('<path d="M45 232H675M260 18V370" class="axis"/>')
    for i, (u, v) in enumerate(moons()):
        x, y = round(260 + u*193, 2), round(232 - v*193, 2)
        if i < 20:
            items.append(f'<circle cx="{x}" cy="{y}" r="6" class="mk-b"/>')
        else:
            items.append(f'<rect x="{x-6:.2f}" y="{y-6:.2f}" width="12" height="12" class="mk-w"/>')
        if i % 4 == 2:
            items.append(f'<circle cx="{x}" cy="{y}" r="10" class="ln"/>')
    items.append('</svg>\n')
    out = Path(__file__).resolve().parents[1] / "content/book/3-5/figs"
    out.mkdir(parents=True, exist_ok=True)
    (out / "moons.svg").write_text("".join(items), encoding="utf-8")


if __name__ == "__main__":
    draw()
