#!/usr/bin/env python3
"""python tools/make_figs_5_6.py gpt2
沿用第 5.1 章的三个本地文件。Python 3.12.16 · Transformers 5.23.0。
python tools/make_figs_5_6.py --plot 只用标准库和实验记录重画图。
"""
import argparse
from hashlib import file_digest
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/"docs/experiments/5-6/decode.json"


def experiment(folder):
    import torch
    import transformers
    from tokenizers import Tokenizer
    from transformers import GPT2LMHeadModel
    from transformers.generation import logits_process as lp
    from make_figs_5_1 import SHA
    for name, expected in SHA.items():
        with (folder/name).open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError(name)
    torch.set_num_threads(1)
    torch.manual_seed(0)
    model = GPT2LMHeadModel.from_pretrained(folder, local_files_only=True, use_safetensors=True,
                                          attn_implementation="eager").eval()
    tokenizer = Tokenizer.from_file(str(folder/"tokenizer.json"))
    prompt = "A book, a book, a"
    x = torch.tensor([tokenizer.encode(prompt).ids])
    metrics = dict(torch=str(torch.__version__), transformers=transformers.__version__,
                   prompt=prompt, ids=x[0].tolist())
    with torch.inference_mode():
        w = model.transformer.wte.weight
        assert w.data_ptr() == model.lm_head.weight.data_ptr()
        norms = w.norm(dim=1)
        assert norms.min() > 0
        unit_sum = ((w/norms[:, None]).sum(0, dtype=torch.float64)).square().sum()
        metrics["geometry"] = dict(min=float(norms.min()), max=float(norms.max()),
                                   mean=float(norms.mean()), mean_distinct_cos=float(
                                       (unit_sum-len(w))/(len(w)*(len(w)-1))))
        h = model.transformer(x, use_cache=False).last_hidden_state[0]
        targets = x[0, 1:]
        y = h @ w.T
        reference = torch.nn.functional.cross_entropy(y[:-1], targets)
        # 每一个位置的 log 分母由词表分块合并，目标分数直接按行点乘。
        lse = torch.full((len(targets),), -torch.inf)
        for part in w.split(1024):
            lse = torch.logaddexp(lse, torch.logsumexp(h[:-1]@part.T, dim=1))
        chunked = (lse-(h[:-1]*w[targets]).sum(1)).mean()
        metrics["cross_entropy"] = dict(reference=float(reference), chunked=float(chunked))
        assert abs(reference-chunked) < 1e-4

        z = y[-1]
        scale = lp.TemperatureLogitsWarper(0.7)
        k = lp.TopKLogitsWarper(5)
        p = lp.TopPLogitsWarper(0.80)
        minp = lp.MinPLogitsWarper(0.01)
        penalize = lp.RepetitionPenaltyLogitsProcessor(1.10)
        modes = {"base": [], "temp": [scale], "top_k": [k], "top_p": [p], "min_p": [minp],
                 "penalty": [penalize], "hot_min": [lp.TemperatureLogitsWarper(1.5), minp],
                 "cold_min": [scale, minp], "eta": [lp.EtaLogitsWarper(.001)],
                 "typical": [lp.TypicalLogitsWarper(.8)]}
        prob = z.softmax(0)
        def filtered(keep):
            return z.masked_fill(~keep, -torch.inf)
        descending, ix = torch.sort(prob, descending=True)
        cutoff = descending[torch.searchsorted(descending.cumsum(0), .80)]
        rep = z.clone()
        ids = x.unique()
        rep[ids] = torch.where(z[ids] < 0, z[ids]*1.1, z[ids]/1.1)
        manual = {"base": z, "temp": z/.7, "top_k": filtered(z>=z.topk(5).values[-1]),
                  "top_p": filtered(prob>=cutoff), "min_p": filtered(prob>=prob.max()*.01),
                  "penalty": rep}
        rows = {}
        for name, processors in modes.items():
            scores = z.clone()[None]
            for operation in processors:
                scores = operation(x, scores)
            if name in manual:
                torch.testing.assert_close(scores[0], manual[name], rtol=0, atol=1e-5)
            dist = scores[0].softmax(0)
            best = int(dist.argmax())
            g = torch.Generator().manual_seed(0)
            draws = torch.multinomial(dist, 10000, replacement=True, generator=g)
            rows[name] = dict(kept=int(torch.isfinite(scores).sum()), top=tokenizer.decode([best]),
                              maximum=float(dist[best]), book=float(dist[1492]),
                              count_book=int((draws==1492).sum()))
        metrics["modes"] = rows
        metrics["leaders"] = [dict(token=tokenizer.decode([int(i)]), score=float(z[i]),
                                   probability=float(prob[i])) for i in ix[:5]]

        # 同一套参数比较完整前缀与只给新词的六步贪心计算。
        prompt_ids = x.clone()
        stream, cache, errors = [], None, []
        for _ in range(6):
            ref = model(prompt_ids, use_cache=False).logits[:, -1]
            ids = prompt_ids if cache is None else prompt_ids[:, -1:]
            out = model(ids, past_key_values=cache, use_cache=True)
            current = out.logits[:, -1]
            errors.append(float((current-ref).abs().max()))
            next_id = current.argmax(-1, keepdim=True)
            assert torch.equal(next_id, ref.argmax(-1, keepdim=True))
            stream.append(int(next_id[0,0]))
            cache = out.past_key_values
            prompt_ids = torch.cat([prompt_ids, next_id], dim=-1)
            if stream[-1] == model.config.eos_token_id:
                break
        assert max(errors) < .001
        metrics["greedy"] = dict(ids=stream, continuation=tokenizer.decode(stream),
                                 max_errors=errors, cached=cache.get_seq_length())
    return metrics


def plot(data):
    parts = []
    def text(x, y, t):
        parts.append(f'<text x="{x}" y="{y}" class="tc" style="font-size:31px">{t}</text>')

    text(360, 39, "下一词为带空格的 book 的概率")
    for i, (key, title) in enumerate([("base","原分布"), ("temp","温度 0.7"), ("top_k","前 5 项"),
            ("top_p","核 0.8"), ("min_p","相对 1%"), ("penalty","重复 1.1")]):
        row = data['modes'][key]
        y = 97+i*65
        text(89, y+11, title)
        parts.append(f'<rect class="c0" x="185" y="{y-16}" width="360" height="32"/>')
        color = "ca" if i == 0 else "cb"
        parts.append(f'<rect class="{color}" x="185" y="{y-16}" width="{360*row["book"]:.2f}" height="32"/>')
        text(630, y+11, f'{row["book"]:.2%}')
    text(185, 489, "0")
    text(545, 489, "1")
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 514" role="img" '
           'aria-label="在同一条英文前缀上分别改变一项解码规则，观察 book 的条件概率。" style="min-width:0">'
           +"".join(parts)+"</svg>\n")
    folder = ROOT/"content/book/5-6/figs"
    folder.mkdir(parents=True, exist_ok=True)
    (folder/"book.svg").write_text(svg,encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()
    if args.plot:
        result = json.loads(OUT.read_text())
    else:
        if not args.folder:
            parser.error("请提供 GPT-2 目录")
        result = experiment(args.folder)
        OUT.parent.mkdir(exist_ok=True, parents=True)
        OUT.write_text(json.dumps(result,indent=2)+"\n")
    plot(result)
