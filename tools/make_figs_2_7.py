"""Draw the same half-to-half reduction as the Python example in 2.7.2."""
from pathlib import Path

cells = [3, 1, 4, 2, 5] + [float("-inf")]*3
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 350" style="min-width:0" '
       'role="img" aria-label="五个分数补三个负无穷，三轮取最大值后留下五。">']
y = 32
while cells:
    step = 720 // len(cells)
    half = len(cells)//2
    for i, value in enumerate(cells):
        x = (i+.5)*step
        label = "−∞" if value == float("-inf") else str(value)
        if half:
            other = cells[i-half] if i >= half else cells[i+half]
            css = "vb" if value >= other else "lnd"
            target = (2*(i % half)+1)*step + (12 if i >= half else -12)
            out.append(f'<path class="{css}" d="M{x} {y+24} L{target} {y+70}"/>')
        out.append(f'<text class="tc" x="{x}" y="{y+10}" style="font-size:30px">{label}</text>')
    cells = [max(a, b) for a, b in zip(cells[:half], cells[half:])]
    y += 94
out.append('</svg>')
p = Path(__file__).resolve().parents[1] / "content/book/2-7/figs/maximum.svg"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text("".join(out)+"\n")
