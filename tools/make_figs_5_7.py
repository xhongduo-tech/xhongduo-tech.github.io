#!/usr/bin/env python3
"""第 5.7 章。从 5.8 生成的 play.pt 出发。命令见 docs/experiments/5-8/README.md。"""
import argparse
from dataclasses import replace
from pathlib import Path
import itertools
import json
import math
import statistics
import time

ROOT = Path(__file__).resolve().parents[1]


def convert(base, groups):
    from train_book_5_8 import GPT
    cfg = base.cfg
    model = GPT(replace(cfg, kv=groups))
    weights = base.state_dict()
    for key, values in weights.items():
        if ".attn.k." in key or ".attn.v." in key:
            merged = values.reshape(groups, cfg.heads//groups, cfg.width//cfg.heads, *values.shape[1:])
            weights[key] = merged.mean(1).reshape(-1, *values.shape[1:])
    model.load_state_dict(weights)
    return model.eval()


def checks():
    import torch
    from torch.nn.functional import scaled_dot_product_attention
    from torch.nn.attention import SDPBackend, sdpa_kernel
    torch.manual_seed(57)
    q,k,v = torch.randn(3, 1, 4, 128, 16).unbind()
    scores = q @ k.transpose(-1, -2)/4
    i = torch.arange(128)
    lag = i[:, None]-i[None, :]
    visible = lag>=0
    def explicit(mask):
        return (scores.masked_fill(~mask, -math.inf)).softmax(-1) @ v
    dense = explicit(visible)
    with sdpa_kernel(SDPBackend.MATH):
        math_out = scaled_dot_product_attention(q,k,v,is_causal=True)
    default = scaled_dot_product_attention(q,k,v,is_causal=True)

    # 逐行分块；每块只放 16 个位置，不读因果线右侧，也不合并空块。
    def online(row):
        m = -math.inf
        z, y = 0., 0.
        for start in range(0, row+1, 16):
            stop = min(start+16, row+1)
            x = q[0,0,row] @ k[0,0,start:stop].T/4
            new = max(m,float(x.max()))
            w = (x-new).exp()
            factor = math.exp(m-new)
            z, y = factor*z+w.sum(), factor*y+w @ v[0,0,start:stop]
            m = new
        return y/z
    tiled = torch.stack([online(row) for row in range(128)])
    def error(a,b):
        return float((a-b).abs().max())

    # 小窗口删除若干访问边。相等性只与同一掩码核对。
    window = visible & (lag<8)
    local = explicit(window)
    # 用正值特征比较线性注意力两种写法。
    a, b, c = torch.nn.functional.softplus(q[0,0]), torch.nn.functional.softplus(k[0,0]), v[0,0]
    kernel = (a @ b.T).masked_fill(~visible,0)
    exact = kernel @ c/kernel.sum(-1,keepdim=True)
    s, z, out = 0., 0., []
    for qi,ki,vi in zip(a,b,c,strict=True):
        s, z = s+torch.outer(ki,vi), z+ki
        out.append((qi@s)/(qi@z))
    linear = torch.stack(out)
    result = dict(math_max=error(math_out,dense), default_max=error(default,dense),
                  online_head0_max=error(tiled,dense[0,0]), window_pairs=int(window.sum()),
                  dense_pairs=int(visible.sum()), window_max=error(local,dense),
                  window_sdpa_max=error(local,scaled_dot_product_attention(q,k,v,attn_mask=window)),
                  state_max=error(exact,linear), kernel_vs_softmax_max=error(linear,dense[0,0]))
    for key in ("math_max","default_max","online_head0_max","window_sdpa_max","state_max"):
        assert result[key] < 1e-5
    return result


def experiment(source, work):
    import torch
    from train_book_5_8 import prepare, read_checkpoint, train
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    stream = prepare("play", source, work)
    base, state = read_checkpoint(work/"play.pt")
    assert state["step"] == 1200 and state["stream"] == stream.info and base.cfg.kv == base.cfg.heads
    ids, _ = stream.batch([0], 112, split=1)
    rows, models = {}, {}
    for g in (4,2,1):
        model = convert(base,g)
        hist, _ = train(model, stream, 200, .0004, 10, 57)
        rows[g] = dict(params=sum(x.numel() for x in model.parameters()), history=hist,
                       replay_ms=[])
        models[g] = model.eval()

    with torch.inference_mode():
        prefix = {g:m(ids[:, :96],last=True)[1] for g,m in models.items()}
        def replay(g):
            cache = prefix[g]
            for pos in range(96,112):
                logits, cache = models[g](ids[:,pos:pos+1], cache, last=True)
            return logits, cache
        for g,m in models.items():
            reference = m(ids)[0][:, 96:]
            chunk = m(ids[:, 96:], prefix[g])[0]
            end, cache = replay(g)
            size = sum(x.numel()*x.element_size() for pair in cache for x in pair)
            assert size == 2*2*112*g*16*4
            diff = float((chunk-reference).abs().max())
            last = float((end-reference[:, -1:]).abs().max())
            assert max(diff,last)<1e-4
            rows[g].update(cache_bytes=size, chunk_max=diff, last_max=last)
            for _ in range(2):
                replay(g)
        # 三种模型轮流排在不同位置，同一批查询。仅测模型调用，排除预填充和抽样。
        for order in list(itertools.permutations((4,2,1)))*4:
            for g in order:
                t = time.perf_counter_ns()
                replay(g)
                rows[g]["replay_ms"].append((time.perf_counter_ns()-t)/1e6)
    for row in rows.values():
        row["median_ms"] = statistics.median(row["replay_ms"])
        row["tokens_per_second"] = 16000/row["median_ms"]
    return dict(torch=str(torch.__version__),checks=checks(),groups={str(k):v for k,v in rows.items()})


def plot(data, folder):
    parts = []
    def text(x,y,t):
        parts.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:30px">{t}</text>')
    text(360,42,"112 个位置的键值缓存")
    for i,(key,title) in enumerate([("4","MHA"),("2","GQA"),("1","MQA")]):
        y = 112+i*82
        text(85,y+9,title)
        size = data["groups"][key]["cache_bytes"]//1024
        for j in range(int(key)):
            color = ["ca","cb","cw","cp"][j]
            parts.append(f'<rect class="{color}" x="{165+87*j}" y="{y-22}" width="81" height="44"/>')
        text(610,y+9,f"{size} KiB")
    text(360,364,"每格存一组，各含两层的键和值")
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 396" role="img" '
           'aria-label="保留四个查询头，键值组从四组降到一组，缓存按比例减少。" style="min-width:0">'
           +"".join(parts)+"</svg>\n")
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"cache.svg").write_text(svg)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path, nargs="?")
    p.add_argument("work", type=Path, nargs="?")
    p.add_argument("--plot", action="store_true")
    p.add_argument("--output", type=Path, default=ROOT)
    args = p.parse_args()
    path = args.output/"docs/experiments/5-7/attention.json"
    if args.plot:
        data = json.loads(path.read_text())
    else:
        if not args.work:
            p.error("请提供语料和运行目录")
        data = experiment(args.source, args.work)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(json.dumps(data,indent=2)+"\n")
    plot(data,args.output/"content/book/5-7/figs")
