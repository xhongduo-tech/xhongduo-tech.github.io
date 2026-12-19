"""Conditional short ledger: same-size cached causal vs bidirectional masked Transformer."""
import argparse
import json
from pathlib import Path
import statistics
import time

import torch
from torch import nn
import torch.nn.functional as F

from rlvr_book_8_6 import cases

PLUS, EQ, STOP, MASK = 33, 34, 35, 36
WIDTH = 48


def ledger(x):
    a, i, b, j = x.T
    c = torch.ones_like(i)
    return torch.stack([a*i, c*PLUS, b*j, c*EQ, a*i+b*j, c*STOP], 1)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 3*WIDTH))
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ffn = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 2*WIDTH),
                                 nn.GELU(), nn.Linear(2*WIDTH, WIDTH))

    def forward(self, x, causal, past):
        batch, n, _ = x.shape
        q,k,v = [a.reshape(batch,n,4,-1).transpose(1,2) for a in self.qkv(x).chunk(3, -1)]
        if past is not None:
            assert n == 1 and causal
            k, v = (torch.cat((old, new), 2) for old,new in zip(past, (k,v)))
        out = F.scaled_dot_product_attention(q,k,v,is_causal=causal and past is None)
        x = x + self.out(out.transpose(1,2).reshape(batch,n,WIDTH))
        return x + self.ffn(x), (k,v)


class Ledger(nn.Module):
    def __init__(self, causal):
        super().__init__()
        self.causal = causal
        self.emb = nn.Embedding(MASK+1, WIDTH)
        self.pos = nn.Embedding(10, WIDTH)
        self.blocks = nn.ModuleList([Layer(), Layer()])
        self.head = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, MASK))

    def forward(self, tokens, cache=None):
        offset = 0 if cache is None else cache[0][0].shape[2]
        x = self.emb(tokens)+self.pos(torch.arange(offset, offset+tokens.shape[1]))
        fresh = []
        for i, layer in enumerate(self.blocks):
            x, kv = layer(x, self.causal, None if cache is None else cache[i])
            fresh.append(kv)
        return self.head(x), fresh


def train(x, causal, seed):
    torch.manual_seed(seed)
    model = Ledger(causal)
    optim = torch.optim.AdamW(model.parameters(), lr=.003)
    generator = torch.Generator().manual_seed(seed+100)
    noise = torch.Generator().manual_seed(seed+200)
    gold = ledger(x)
    for step in range(900):
        ids = torch.randint(len(x), (64,), generator=generator)
        q, y = x[ids], gold[ids]
        if causal:
            logits = model(torch.cat((q,y[:,:-1]),1))[0][:,3:]
            loss = F.cross_entropy(logits.flatten(0,1), y.flatten())
        else:
            # Number hidden uniform on 1..6, subset uniform conditional on size.
            m = torch.randint(1,7,(len(ids),1),generator=noise)
            hide = torch.rand(y.shape,generator=noise).argsort(1)<m
            assert torch.equal(hide.sum(1,keepdim=True),m)
            logits = model(torch.cat((q,y.masked_fill(hide,MASK)),1))[0][:,4:]
            errors = F.cross_entropy(logits.transpose(1,2), y, reduction="none")
            loss = ((errors*hide).sum(1)/m[:,0]).mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        optim.step()
    return model.eval()


def autoregressive(model, x, verify=False):
    state = None
    cols = []
    now = x
    for i in range(6):
        logits, state = model(now, state)
        if verify:
            full = model(torch.cat([x]+cols,1))[0]
            torch.testing.assert_close(full[:,-1],logits[:,-1],atol=2e-5,rtol=2e-5)
        now = logits[:,-1].argmax(-1,keepdim=True)
        cols.append(now)
    return torch.cat(cols,1)


def fill(model, q, width, ordered=False, trace=None):
    canvas = torch.full((len(q),6),MASK)
    for _ in range(6//width):
        scores = model(torch.cat((q,canvas),1))[0][:,4:].softmax(-1)
        conf, ids = scores.max(2)
        if ordered:
            conf = -torch.arange(6,dtype=torch.float32).expand_as(conf)
        pick = conf.masked_fill(canvas != MASK, -torch.inf).argsort(1,descending=True)[:,:width]
        canvas.scatter_(1,pick,ids.gather(1,pick))
        if trace is not None:
            trace.append(canvas[0].tolist())
    return canvas


@torch.no_grad()
def evaluate(ar, masked, x):
    gold = ledger(x)
    autoregressive(ar, x, verify=True)
    runs = {"causal": lambda: autoregressive(ar, x),
            "left": lambda: fill(masked,x,1,True)}
    for width in (1,2,3,6):
        runs[str(width)] = lambda w=width: fill(masked,x,w)
    out = {}
    samples = {name: [] for name in runs}
    for name,fn in runs.items():
        pred = fn()
        hit = pred == gold
        exact = hit.all(1)
        valid = (hit[:,[1,3,5]].all(1) & (pred[:,[0,2,4]] < PLUS).all(1))
        out[name] = dict(exact=int(exact.sum()), total_correct=int(hit[:,4].sum()),
                         valid=int(valid.sum()), by_slot=hit.sum(0).tolist(),
                         exact_mask="".join(str(int(z)) for z in exact), first=pred[0].tolist())
    for i in range(13):
        for name in list(runs)[::(-1 if i%2 else 1)]:
            t0 = time.perf_counter()
            for _ in range(5):
                runs[name]()
            samples[name].append((time.perf_counter()-t0)*200)
    for name in runs:
        out[name]["ms"] = [round(t,4) for t in samples[name]]
        out[name]["median_ms"] = statistics.median(out[name]["ms"])
    trace = []
    fill(masked,x,2,trace=trace)
    return dict(metrics=out, prompt=x[0].tolist(), gold=gold[0].tolist(), pairs=trace)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    trainset, test = cases()
    report = dict(torch=str(torch.__version__), runs=[])
    with args.out.open("x") as f:
        for seed in (17,29,43):
            models = [train(trainset, causal, seed) for causal in (True, False)]
            sizes = [sum(p.numel() for p in model.parameters()) for model in models]
            assert sizes[0] == sizes[1]
            report["parameters"] = sizes[0]
            results = evaluate(*models, test)
            report["runs"].append(dict(seed=seed, **results))
            print(seed,{k:(v["exact"],v["median_ms"]) for k,v in results["metrics"].items()},flush=True)
            f.seek(0)
            json.dump(report, f, indent=2)
            f.write("\n")
            f.truncate()
            f.flush()
