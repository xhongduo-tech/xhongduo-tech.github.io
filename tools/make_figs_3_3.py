#!/usr/bin/env python3
"""按第 3.3.1 节的十张小票重建 ROC 点、PR 点和 AP 对应的矩形。"""
from pathlib import Path

from make_figs_1_1 import svg

OUT = Path(__file__).resolve().parents[1] / "content" / "book" / "3-3" / "figs"
LABELS = (0, 1, 0, 0, 1, 0, 0, 0, 0, 0)


def label(x, y, value, cls="tc"):
    return f'<text x="{x}" y="{y}" style="font-size:26px" class="{cls}">{value}</text>'


def points():
    pos = sum(LABELS)
    neg = len(LABELS) - pos
    roc, pr = [(0, 0)], []
    for k in range(1, len(LABELS) + 1):
        tp = sum(LABELS[:k])
        recall = tp / pos
        roc.append(((k - tp) / neg, recall))
        pr.append((recall, tp / k))
    return roc, pr


def plot(left, series, is_pr):
    bottom, width, height = 268, 256, 200

    def xy(x, y):
        return left + width*x, bottom - height*y

    title, xname = ("PR · 精确率", "召回率") if is_pr else ("ROC · 真正率", "假正率")
    body = [label(left + width/2, 37, title, "tb tc")]
    for tick in [0, 0.5, 1]:
        x, y = xy(tick, tick)
        body += [label(x, bottom + 30, tick), label(left - 13, y + 6, tick, "te")]
        for path in [f"M{left} {y}h{width}", f"M{x} {bottom}v-{height}"]:
            body.append(f'<path d="{path}" class="lnd"/>')
    body += [label(left + width/2, bottom + 62, xname),
             f'<path d="M{left} {bottom-height}v{height}h{width}" class="axis"/>']
    if is_pr:
        previous = 0
        for recall, precision in series:
            x, y = xy(previous, precision)
            if recall > previous:
                body.append(f'<rect x="{x}" y="{y}" width="{(recall-previous)*width}" '
                            f'height="{bottom-y}" class="ca"/>')
                body.append(label(x + 64, y - 28, str(precision), "tc ta"))
            previous = recall
    vertices = " ".join(f"{x},{y}" for x, y in (xy(*p) for p in series))
    style = "ln" if is_pr else "va"
    body.append(f'<polyline points="{vertices}" class="{style}"/>')
    for i, point in enumerate(series, 0 if not is_pr else 1):
        x, y = xy(*point)
        if is_pr and i in [2, 5]:
            body.append(f'<circle cx="{x}" cy="{y}" r="10" class="ln"/>')
        body.append(f'<circle cx="{x}" cy="{y}" r="5" class="dotc"/>')
    return "".join(body)


if __name__ == "__main__":
    roc, pr = points()
    body = plot(64, roc, False) + plot(422, pr, True)
    description = "十张试读单的 ROC 与 PR。第二、第五张使召回率增加，精确率分别为 0.5 与 0.4。"
    OUT.mkdir(parents=True, exist_ok=True)
    drawing = svg("roc-pr", 720, 350, body, description)
    # Keep both sets of axes visible in a narrow reader without scrolling.
    drawing = drawing.replace("<svg ", '<svg style="min-width:0" ', 1)
    (OUT / "roc-pr.svg").write_text(drawing, encoding="utf-8")
