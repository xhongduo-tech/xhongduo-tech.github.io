"""14.7 用 u + 2v 给 100 张卡计分。整叠共享 Transformer 块，或只读一遍。
python tools/loop_book_14_7.py --size 100m --out 100m.json
python tools/loop_book_14_7.py --size small --out small.json
CPU，FP32，Python 3.12，PyTorch 2.16.0。训练和评估无需下载。
"""
import argparse
import json
import platform
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from train_book_6_10 import Block

CARDS=[(u,v) for u in range(10) for v in range(10)]
TRAIN=[(u,v) for u,v in CARDS if (u-v)%5!=2]
TEST=[(u,v) for u,v in CARDS if (u-v)%5==2]
assert len(TRAIN)==80 and len(TEST)==20
assert {u+2*v for u,v in TEST}<={u+2*v for u,v in TRAIN}


def examples(pairs):
    q=torch.tensor([[u,v,10] for u,v in pairs])
    y=torch.tensor([u+2*v for u,v in pairs])
    return q,y


class Ledger(nn.Module):
    def __init__(self,d,layers,repeats):
        super().__init__()
        # 先建公共部分，确保相同种子下连较浅模型的输出层也是相同初值。
        self.word=nn.Embedding(11,d)
        self.pos=nn.Embedding(3,d)
        self.norm=nn.LayerNorm(d)
        self.head=nn.Linear(d,28,bias=False)
        self.stack=nn.Sequential(*(Block(d) for _ in range(layers)))
        self.repeats=repeats

    def forward(self,x):
        h=self.word(x)+self.pos(torch.arange(3))
        for _ in range(self.repeats):
            h=self.stack(h)
        return self.head(self.norm(h[:,-1]))


@torch.no_grad()
def evaluate(m,dataset,detail=False):
    q,y=dataset
    logits=m(q)
    pred=logits.argmax(-1)
    out=dict(n=len(y),loss=round(float(F.cross_entropy(logits,y)),6),
             hits=int((pred==y).sum()),mae=round(float((pred-y).abs().float().mean()),6))
    if detail:
        out["predictions"]=pred.tolist()
    return out


def run(seed,d,layers,repeats,steps,lr):
    torch.manual_seed(seed)
    m=Ledger(d,layers,repeats)
    n=sum(p.numel() for p in m.parameters())
    assert n==44*d+layers*(12*d*d+4*d)
    opt=torch.optim.AdamW(m.parameters(),lr=lr,betas=(.9,.95),weight_decay=.1,foreach=False)
    train,test=examples(TRAIN),examples(TEST)
    # 同一种子各条件抽到相同的题目，学习率在同一宽度内相同。
    ids=torch.randint(len(TRAIN),(steps,32),generator=torch.Generator().manual_seed(seed+14700))
    records=[]
    norms=[]
    for t in range(steps+1):
        if t in (0,10,25,50,75,100,200,400,800):
            tr=evaluate(m,train)
            te=evaluate(m,test,True)
            records.append(dict(step=t,train=tr,test=te))
            print(d,seed,layers,repeats,t,tr["hits"],te["hits"],te["mae"],flush=True)
        if t==steps:
            break
        opt.param_groups[0]["lr"]=lr*min(1.,(t+1)/10)
        x,y=[field[ids[t]] for field in train]
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(x),y)
        loss.backward()
        norms.append(float(nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)))
        opt.step()
    return dict(seed=seed,layers=layers,repeats=repeats,params=n,depth=layers*repeats,
                gradient_max=max(norms),gradient_clips=sum(k>1 for k in norms),records=records)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--size",choices=["100m","small"],required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.size=="100m":
        width,blocks,steps,lr,seeds=768,7,100,.0001,(17,)
    else:
        width,blocks,steps,lr,seeds=128,3,800,.001,(17,29,43)
    result=dict(torch=str(torch.__version__),cpu=platform.machine(),python=platform.python_version(),
                width=width,steps=steps,lr=lr,test=TEST,runs=[])
    with args.out.open("x") as f:
        for seed in seeds:
            for layers,repeats in ((blocks,1),(blocks,2),(blocks*2,1),(blocks*2,2)):
                result["runs"].append(run(seed,width,layers,repeats,steps,lr))
                f.seek(0)
                json.dump(result,f,indent=1)
                f.write("\n")
                f.truncate()
                f.flush()
