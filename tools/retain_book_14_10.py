"""14.10: preserve the old ledger while adapting to a dialogue format. No model files."""
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import random
import sys

import torch
import torch.nn.functional as F
from train_book_8_1 import (Model,splits,configure,dialogue,book_judge,ledger_judge,ce,epoch)

ROOT=Path(__file__).resolve().parents[1]


def run():
    torch.manual_seed(81)
    torch.set_num_threads(1)
    sets=splits()
    toks,d=configure(sets)
    x,y=dialogue(d,sets[0])
    new=dialogue(d,sets[2])
    records=torch.tensor([[d[c] for c in f"{k}图{i}题{j}共{i+j}"]+[4]
                          for k,i,j in product("ABCDEFGHIJKLMNOPQRST",range(5),range(5))])
    base=Model(len(toks))
    optimizer=torch.optim.AdamW(base.parameters(),lr=.004)
    for e in range(40):
        epoch(base,optimizer,(records,records),e)
    def test(m,num):
        m.eval()
        return dict(epoch=num,old=ledger_judge(m,d),new=book_judge(m,new,toks,2))
    start=test(base,0)
    assert start["old"]==100
    rows=[]
    reference=json.loads((ROOT/"docs/experiments/8-1/cpu.json").read_text())
    for lr in (.0002,.002):
        for weight in (0.,.05,.2):
            m=deepcopy(base)
            opt=torch.optim.AdamW(m.parameters(),lr=lr)
            history=[start]
            for ep in range(1,4):
                ids=list(range(len(x)))
                random.Random(81+ep).shuffle(ids)
                rng=torch.Generator().manual_seed(14100+ep)
                m.train()
                for i in range(0,len(ids),64):
                    part=ids[i:i+64]
                    opt.zero_grad(set_to_none=True)
                    loss=ce(m(x[part]),y[part])
                    if weight:
                        old=records[torch.randint(len(records),(len(part),),generator=rng)]
                        aux=F.cross_entropy(m(old[:,:-2])[:,-1],old[:,-2])
                        loss=(1-weight)*loss+weight*aux
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
                    opt.step()
                history.append(test(m,ep))
            if lr==.002 and weight==0:
                assert history[-1]["old"]==reference["answer"]["ledger"]
                assert history[-1]["new"]==reference["answer"]["test"]
            print(lr,weight,[(row["old"],row["new"]["exact"]) for row in history],flush=True)
            rows.append(dict(lr=lr,replay_weight=weight,history=history))
    return dict(torch=str(torch.__version__),old_train=len(records),new_train=len(x),runs=rows)


if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("python tools/retain_book_14_10.py out.json")
    with Path(sys.argv[1]).open("x") as out:
        json.dump(run(),out,indent=2)
        out.write("\n")
