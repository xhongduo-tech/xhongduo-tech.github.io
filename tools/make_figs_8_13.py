"""Rank each treatment independently. Each symbol is a training run."""
import argparse
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, default=root/'docs/experiments/8-13/measurements.json')
parser.add_argument('--out', type=Path, default=root/'content/book/8-13/figs/groups.svg')
args = parser.parse_args()
runs = json.loads(args.source.read_text())['trials']
fig = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 430" role="img" '
       'aria-label="64 次训练按末步合格率从低到高排。8 张组没有超过一半的，16 张组有 54 次，32 张组全部超过。">']


def label(x, y, text):
    fig.append(f'<text class="tc" x="{x}" y="{y}" style="font-size:23px">{text}</text>')


for p in (0, .25, .5, .75, 1):
    y = 365 - 294*p
    label(46, y+8, f'{p:.0%}')
    cls = 'lnd' if p == .5 else 'gl'
    fig.append(f'<path class="{cls}" d="M95 {y}H725"/>')
for n in (1, 16, 32, 48, 64):
    x = 95+10*(n-1)
    label(x, 404, n)
    fig.append(f'<path class="gl" d="M{x} 71V365"/>')
for g, x, color in [(8,111,'mk-b'), (16,327,'mk-w'), (32,560,'mk-a')]:
    trial, = [d for d in runs if (d['init'], d['mode'], d['schedule'], d['g']) ==
              ('rare', 'std', 'partial', g)]
    values = sorted(row['path'][-1][0] for row in trial['results'])
    assert len(values) == 64
    label(x+86, 36, f'每组 {g} 张')
    fig.append(f'<circle class="{color}" cx="{x}" cy="28" r="9"/>')
    # Offset close series by 2.5 units each so even identical results remain visible.
    shift = 2.5 if g == 16 else -2.5
    for i, value in enumerate(values):
        fig.append(f'<circle class="{color}" cx="{95+i*10+shift}" cy="{365-294*value:.3f}" r="2.45"/>')
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(''.join(fig+['</svg>'])+'\n')
