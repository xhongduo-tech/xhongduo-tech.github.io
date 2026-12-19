"""Six-cell ledgers. Compare split, filling order and blind repair with matched training."""
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from mask_book_14_4 import MASK, train, ledger, fill, autoregressive
from stores_book_14_5 import split
from rlvr_book_8_6 import SEEDS


def complete(net,q,plan,entropy=False):
    canvas=torch.full((len(q),6),MASK)
    for count in plan:
        probs=net(torch.cat((q,canvas),1))[0][:,4:].softmax(-1)
        conf,ids=probs.max(-1)
        if entropy:
            conf=(probs*probs.clamp_min(1e-30).log()).sum(-1)
        pick=conf.masked_fill(canvas!=MASK,-torch.inf).argsort(1,descending=True)[:,:count]
        canvas.scatter_(1,pick,ids.gather(1,pick))
    return canvas


def repair(net,q,canvas,known=None):
    # Predict each of three numeric slots without seeing the value under test.
    ix=torch.tensor([0,2,4])
    copies=canvas[:,None,:].repeat(1,3,1)
    copies[:,torch.arange(3),ix]=MASK
    args=torch.cat((q.repeat_interleave(3,dim=0),copies.flatten(0,1)),1)
    scores=net(args)[0][:,4:].softmax(-1).reshape(len(q),3,6,MASK)[:,torch.arange(3),ix]
    match=scores.gather(2,canvas[:,ix,None]).squeeze(-1)
    where=match.argmin(1) if known is None else known
    row=torch.arange(len(q))
    revised=canvas.clone()
    revised[row,ix[where]]=scores[row,where].argmax(-1)
    return revised,where


@torch.inference_mode()
def evaluate(ar,net,q):
    gold=ledger(q)
    autoregressive(ar,q,verify=True)
    runs={"ar":lambda:autoregressive(ar,q)}
    for w in (1,2,3,6):
        runs[str(w)]=lambda w=w:complete(net,q,[w]*(6//w))
        assert torch.equal(runs[str(w)](),fill(net,q,w))
    runs["entropy2"]=lambda:complete(net,q,[2,2,2],True)
    runs["321"]=lambda:complete(net,q,[3,2,1])
    runs["revise"]=lambda:repair(net,q,complete(net,q,[6]))[0]
    results={}
    for k,fn in runs.items():
        pred=fn()
        hit=pred==gold
        results[k]=dict(exact=int(hit.all(1).sum()),by_slot=hit.sum(0).tolist(),
                        hits="".join(str(int(x)) for x in hit.all(1)),ms=[])
    for r in range(11):
        for k in list(runs)[::(-1 if r%2 else 1)]:
            t=time.perf_counter()
            for _ in range(3):
                runs[k]()
            results[k]["ms"].append(round((time.perf_counter()-t)*1000/3,4))
    for row in results.values():
        row["median_ms"]=statistics.median(row["ms"])

    edits=[]
    for j,col in enumerate((0,2,4)):
        corrupt=gold.clone()
        corrupt[:,col]=(corrupt[:,col]+1)%33
        target=torch.full((len(q),),j)
        known,_=repair(net,q,corrupt,target)
        blind,pick=repair(net,q,corrupt)
        exact=(blind==gold).all(1)
        fixes=(known==gold).all(1)
        assert torch.equal(exact,(pick==j)&fixes)
        edits.append(dict(slot=col+1,known=int(fixes.sum()),located=int((pick==j).sum()),
                          blind=int(exact.sum()),locations=pick.bincount(minlength=3).tolist()))
    clean,_=repair(net,q,gold)
    return dict(runs=results,edits=edits,clean_spoiled=int((clean!=gold).any(1).sum()))


if __name__=="__main__":
    torch.set_num_threads(1)
    record=dict(torch=str(torch.__version__),trials=[])
    for seed in SEEDS:
        for grouped in (False,True):
            a,b=split(grouped)
            ar,net=[train(a,causal,seed) for causal in (True,False)]
            row=evaluate(ar,net,b)
            record["trials"].append(dict(seed=seed,grouped=grouped,**row))
            print(seed,grouped,[r["exact"] for r in row["runs"].values()],row["clean_spoiled"],flush=True)
    with Path(sys.argv[1]).open("x") as f:
        json.dump(record,f,indent=2)
        f.write("\n")
