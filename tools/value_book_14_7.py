"""14.7 追加检查。把 28 类分类的输出头换为一个连续数，最后按最近整数验收。
python tools/value_book_14_7.py --out value.json
同一 PyTorch 环境。先跑过分类，看到观察集的结果后才设计此对照。
"""
from pathlib import Path
import argparse
import json
import torch
from torch import nn
from torch.nn import functional as F

from loop_book_14_7 import Ledger,TRAIN,TEST,examples


@torch.no_grad()
def evaluate(net,data):
    x,y=data
    number=net(x)[:,0]*27
    pred=number.round().long()
    return dict(hits=int((pred==y).sum()),mae=round(float((pred-y).abs().float().mean()),6),
                raw_mae=round(float((number-y).abs().mean()),6),
                predictions=pred.tolist())


def run(seed,layers,repeats):
    torch.manual_seed(seed)
    m=Ledger(128,layers,repeats)
    # 保留原来的首行，其他 27 行不再需要。输入仍为数字词表。
    head=nn.Linear(128,1,bias=False)
    head.load_state_dict({"weight":m.head.weight[:1]})
    m.head=head
    opt=torch.optim.AdamW(m.parameters(),lr=.001,betas=(.9,.95),weight_decay=.1,foreach=False)
    ids=torch.randint(80,(800,32),generator=torch.Generator().manual_seed(seed+14700))
    train,test=examples(TRAIN),examples(TEST)
    records=[]
    for t in range(801):
        if t in (0,100,200,400,800):
            records.append(dict(step=t,train=evaluate(m,train),test=evaluate(m,test)))
        if t==800:
            break
        x,y=[val[ids[t]] for val in train]
        opt.param_groups[0]["lr"]=.001*min(1.,(t+1)/10)
        opt.zero_grad(set_to_none=True)
        loss=F.mse_loss(m(x)[:,0],y/27)
        loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    print(seed,layers,repeats,[(r["step"],r["train"]["hits"],r["test"]["hits"]) for r in records],flush=True)
    return dict(seed=seed,layers=layers,repeats=repeats,params=sum(p.numel() for p in m.parameters()),
                records=records)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    runs=[run(seed,layers,repeats) for seed in (17,29,43)
          for layers,repeats in [(3,2),(6,1)]]
    with args.out.open("x") as f:
        json.dump(dict(torch=str(torch.__version__),test=TEST,runs=runs),f,indent=1)
        f.write("\n")
