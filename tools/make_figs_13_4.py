"""Plot paired changes after patching the three selected heads in the held-out group."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "docs/experiments/13-4/ioi.json").read_text())["held_out"]
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 582" style="min-width:0" '
       'role="img" aria-label="换名后原收件人全部落后。回填三头后，原收件人先出现的八题全转正，后出现的八题有两题转正。">']


def text(x, y, s, size=24):
    out.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:{size}px">{s}</text>')


def pos(score):
    assert -6.5 < score < 3.5
    return round(516 + 56 * score, 2)


text(370, 34, "原收件人分数 − 原送出者分数", 29)
for n in (-6, -4, -2, 0, 2):
    x = pos(n)
    text(x, 78, n)
    out.append(f'<path class="{"ln" if n == 0 else "lnd"}" d="M{x} 87 V516"/>')
for group in range(2):
    top = 104+218*group
    text(71, top+76, "收件人")
    text(71, top+110, ("先出现", "后出现")[group])
    for j in range(8):
        i = j*2+group
        x, z = [pos(data[k]["scores"][i]) for k in ("swapped", "patched")]
        y = top+25*j
        out.extend([f'<path class="ln" d="M{x} {y} H{z}"/>',
                    f'<rect class="cb" x="{x-8}" y="{y-8}" width="16" height="16"/>',
                    f'<circle class="ca" cx="{z}" cy="{y}" r="9"/>'])
out.append('<rect class="cb" x="146" y="543" width="18" height="18"/>')
text(256, 560, "换名后")
out.append('<circle class="ca" cx="423" cy="552" r="10"/>')
text(537, 560, "回填三头后")
out.append('</svg>')
path = ROOT / "content/book/13-4/figs/paired.svg"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text("".join(out)+"\n")
