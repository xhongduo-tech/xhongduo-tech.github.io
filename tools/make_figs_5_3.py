#!/usr/bin/env python3
"""python tools/make_figs_5_3.py
Python 3.12.16 · CPU，合成书卡，无需下载模型。
python tools/make_figs_5_3.py --plot 只画图，不依赖第三方库。
"""
import argparse
import json
from math import cos, sin
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def audit():
    import torch
    import transformers
    from transformers import LlamaConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding, apply_rotary_pos_emb
    torch.set_num_threads(1)

    def cfg(name):
        args = dict(rope_type=name, rope_theta=10000.)
        if name != "default":
            args["factor"] = 4.
        if name == "yarn":
            args["original_max_position_embeddings"] = 64
        return LlamaConfig(hidden_size=8, num_attention_heads=1, num_key_value_heads=1,
                           max_position_embeddings=256 if name == "yarn" else 64, rope_parameters=args)

    result = dict(torch=str(torch.__version__), transformers=transformers.__version__)
    rates = 10000.**(-torch.arange(4)/4)
    for typ in ["linear", "dynamic", "yarn"]:
        freq, factor = ROPE_INIT_FUNCTIONS[typ](cfg(typ), device="cpu", seq_len=256)
        if typ == "dynamic":
            torch.testing.assert_close(freq, rates*13.**(-torch.arange(4)/3), atol=1e-8, rtol=1e-6)
        elif typ == "linear":
            torch.testing.assert_close(freq, rates/4)
        else:
            torch.testing.assert_close(freq, torch.tensor([1., .0625, .0025, .00025]))
        result[typ] = dict(freq=freq.tolist(), amplitude=factor)

    # 每张卡的两个特征重复四遍。手写版相邻成对，框架版先放全部横坐标。
    x = torch.tensor([[1., 0.], [1., 1.], [0., 1.], [2., 1.]]).repeat(1, 4)
    pos = torch.arange(4)
    def interleaved(data, ids):
        angle = ids[:, None]*rates
        a, b = data[:, ::2], data[:, 1::2]
        return torch.stack([a*angle.cos()-b*angle.sin(), a*angle.sin()+b*angle.cos()], 2).flatten(1)

    def split(data):
        return torch.cat([data[:, ::2], data[:, 1::2]], dim=1)

    def largest(d):
        return float(d.abs().max())

    rotated = interleaved(x, pos)
    hf = LlamaRotaryEmbedding(cfg("default"))
    q = split(x)[None, None]
    c, s = hf(q, pos[None])
    qr, kr = apply_rotary_pos_emb(q, q, c, s)
    torch.testing.assert_close(qr, kr)
    result["layout_max_error"] = largest(split(rotated)-qr[0, 0])

    def scores(q, k):
        return q @ k.T / 8**.5

    full = scores(rotated, rotated)
    shifted = interleaved(x, pos+10)
    result["shift_max_error"] = largest(full-scores(shifted, shifted))
    cache = interleaved(x[:2], pos[:2])
    for key, offset in [("continued", 2), ("restarted", 0)]:
        new = interleaved(x[2:], pos[:2]+offset)
        incremental = scores(new, torch.cat([cache, new]))
        visible = pos[None, :] <= pos[2:, None]
        result[key] = largest((incremental-full[2:])[visible])
    assert max(result[k] for k in ("layout_max_error", "shift_max_error", "continued")) < 1e-5
    assert result["restarted"] > .01
    return result


def draw():
    out = ROOT / "content/book/5-3/figs"
    out.mkdir(parents=True, exist_ok=True)
    parts = []

    def label(x, y, t):
        parts.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:31px">{t}</text>')

    def save(file, height, desc):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 {height}" '
               f'role="img" aria-label="{desc}" style="min-width:0">' + "".join(parts) + '</svg>\n')
        (out/(file+".svg")).write_text(svg, encoding="utf-8")
        parts.clear()

    label(360, 41, "每前进一步，转过四分之一圈")
    for i, x in enumerate((180, 540)):
        y = 236
        parts.append(f'<circle cx="{x}" cy="{y}" r="125" class="lnd" />')
        parts.append(f'<path d="M{x-146} {y}h292M{x} {y-146}v292" class="axis"/>')
        for j, css in enumerate(("vb","va")):
            angle = 90*(i+j)
            parts.append(f'<path d="M{x} {y}h125m-17 -10l17 10 -17 10" class="{css}" '
                         f'transform="rotate({-angle} {x} {y})" style="stroke-width:6"/>')
            a = angle*3.141592653589793/180
            label(x+151*cos(a), y-151*sin(a)+10, ("K","Q")[j])
        label(x, 424, f"键在 {i}，查询在 {i+1}")
    save("turn", 453, "查询与键从同向出发，两次的相对夹角都是九十度。")

    # 每个圆点对应整数距离。折线只帮助沿横轴追踪，不对中间角度取样。
    label(360, 39, "第一对坐标的单位向量点积")
    for n, (name, w, css) in enumerate([("原频率",1.,"vb"),("四倍插值",.25,"va")]):
        y = 186+261*n
        label(360, y-93, name)
        parts.append(f'<path class="axis" d="M83 {y}H688"/>')
        for v in (-1, 0, 1):
            label(37, y-72*v+11, str(v))
            if v:
                parts.append(f'<path class="lnd" d="M83 {y-72*v}H688"/>')
        points = []
        for d in range(33):
            x, z = 83+d*18.75, y-72*cos(d*w)
            points.append(f"{x:.2f},{z:.2f}")
            parts.append(f'<circle class="{css}" cx="{x:.2f}" cy="{z:.2f}" r="3.5"/>')
            if d % 8 == 0:
                label(x, y+112, str(d))
        parts.append(f'<polyline class="{css}" points="{" ".join(points)}" style="stroke-width:3.5"/>')
    label(360, 614, "两个词元相隔的步数")
    save("phase", 638, "第一对坐标转速降为四分之一，附近几个位置的点积更接近。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true")
    if not parser.parse_args().plot:
        result = audit()
        print(result)
        folder = ROOT / "docs/experiments/5-3"
        folder.mkdir(parents=True, exist_ok=True)
        (folder/"rope.json").write_text(json.dumps(result, indent=2)+"\n")
    draw()
