"""Plot per-epoch losses without rounding the underlying observations."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
history = json.loads((root / "docs/experiments/2-6/metrics.json").read_text())["history"]
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 430" style="min-width:0" '
       'role="img" aria-label="训练损失一路降低，验证损失从第六轮起在零点零六左右波动。">']


def text(x, y, s):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:24px">{s}</text>')


def x(i):
    return 91+56*(i-1)


def y(v):
    return round(350-1080*v, 2)


for i in range(6):
    h = y(i/20)
    text(43, h+8, f'{i/20:.2f}')
    out.append(f'<path class="lnd" d="M80 {h}H734"/>')
for r in history:
    text(x(r["epoch"]), 386, r["epoch"])
text(394, 422, "训练轮次")
for train in (True, False):
    points = [(x(r["epoch"]), y(r["train_loss"] if train else r["validation"]["loss"])) for r in history]
    css = "vb" if train else "va"
    offset = 122 if train else 423
    text(offset+125, 40, "逐批训练损失" if train else "轮末验证损失")
    path = " L".join(f"{a} {b}" for a, b in points)
    out.append(f'<path class="{css}" d="M{path}"/>')
    for a, b in [(offset, 32)] + points:
        if train:
            out.append(f'<rect class="cb" x="{a-8}" y="{b-8}" width="16" height="16"/>')
        else:
            out.append(f'<circle class="ca" cx="{a}" cy="{b}" r="9"/>')
out.append('</svg>')
p = root / "content/book/2-6/figs/loss.svg"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text("".join(out)+"\n")
