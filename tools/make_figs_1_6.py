"""1.6.3 四条路径。用 Python 3.12 与 NumPy 2.3.5 生成。"""
from pathlib import Path
from make_figs_1_1 import svg
import numpy as np

def walk(method, start=(0.25, 0.8), lr=0.12, steps=24):
    w = np.array(start, dtype=float)
    m, v = np.zeros(2), np.zeros(2)
    path = [w.copy()]
    for t in range(1, steps+1):
        x, y = w
        g = np.array([x*(x*x-1), 4*y])
        if method == "GD":
            d = g
        elif method == "Momentum":
            m = 0.8*m + g
            d = m
        elif method == "RMSProp":
            v = 0.9*v + 0.1*g*g
            d = g/(np.sqrt(v)+1e-8)
        elif method == "Adam":
            m = 0.9*m + 0.1*g
            v = 0.999*v + 0.001*g*g
            d = (m/(1-0.9**t))/(np.sqrt(v/(1-0.999**t))+1e-8)
        else:
            raise ValueError(method)
        w -= lr*d
        path.append(w.copy())
    return np.array(path)

methods = ("GD", "Momentum", "RMSProp", "Adam")


def draw():
    body = []
    for i, name in enumerate(methods):
        left, top = 37 + 380*(i % 2), 43 + 266*(i//2)

        def xy(x, y):
            return f"{left+219*x:.1f},{top+118*(0.95-y):.1f}"

        def line(points, cls, style=""):
            coords = " ".join(xy(*p) for p in points)
            body.append(f'<polyline class="{cls}" style="{style}" points="{coords}"/>')

        body.append(f'<text class="tc tb" x="{left+155}" y="{top-10}" style="font-size:24px">{name}</text>')
        line([(0, .95), (0, -.72)], "axis")
        line([(0, 0), (1.46, 0)], "axis")
        for level in (.025, .12, .25, .5, 1.0, 1.5):
            xs = np.linspace(0, 1.46, 76)
            v = (level-(xs**2-1)**2/4)/2
            for sign in (1, -1):
                line([(x, sign*np.sqrt(z)) for x, z in zip(xs, v)
                      if z >= 0 and -.72 <= sign*np.sqrt(z) <= .95],
                     "axis", "opacity:.5")
        path = walk(name)
        assert np.all((path >= [0, -.72]) & (path <= [1.46, .95]))
        line(path, "vb", "stroke-width:3")
        for j, pos in enumerate(path[:-1]):
            x, y = xy(*pos).split(",")
            radius = 6 if j == 0 else 2.8
            body.append(f'<circle class="mk-b" cx="{x}" cy="{y}" r="{radius}"/>')
        x, y = xy(1, 0).split(",")
        body.append(f'<circle class="va" cx="{x}" cy="{y}" r="11"/>')
        x, y = xy(*path[-1]).split(",")
        body.append(f'<rect class="mk-a" x="{float(x)-5}" y="{float(y)-5}" width="10" height="10"/>')
        for x, y, t in [(left-16, top+120, "0"), (left+219, top+224, "1"),
                        (left+321, top+137, "x"), (left-16, top+12, "y")]:
            body.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:21px">{t}</text>')
    return svg("steps", 760, 542, "".join(body),
               "同一初值运行 24 步。上排为梯度下降和动量，下排为 RMSProp 和 Adam。")


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "content/book/1-6/figs/steps.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(draw(), encoding="utf-8")
