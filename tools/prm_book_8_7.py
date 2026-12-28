"""书卡 D 的过程与结果评卷。CPU PyTorch 2.16.0。
python3.12 tools/prm_book_8_7.py result.json
复用第 8.6 章监督微调后、强化学习前的生成器。把格式固定成 u+v=n!。
"""
import json
from pathlib import Path
import sys
import torch
from torch import nn
import torch.nn.functional as F
import rlvr_book_8_6 as teacher

COUNT=32
MONTE=16
SEEDS=(17,29,43)
STEPS=24


@torch.no_grad()
def write(net,rows,rng,prefix=None):
    # 强制固定分隔符。各整数的提议分布只在 0..32 上重新归一。
    state=net.start(rows)
    prev=torch.full((len(rows),1),teacher.BEGIN)
    parts=[]
    for i,sep in enumerate((teacher.PLUS,teacher.EQ,teacher.END)):
        h,state=net.rnn(net.embed(prev),state)
        probs=net.head(h[:,0])[:,:33].softmax(-1)
        if prefix is not None and prefix.size(1)>i:
            prev=prefix[:,i:i+1]
        else:
            prev=torch.multinomial(probs,1,generator=rng)
        parts.append(prev)
        if i<2:
            _,state=net.rnn(net.embed(prev),state)
            prev=torch.full_like(prev,sep)
    return torch.cat(parts,dim=1)


def labels(q,answers):
    a,x,b,y=q.T
    u,v,n=answers.T
    local=torch.stack([u==a*x,v==b*y,n==u+v],dim=-1)
    return local, n==(a*x+b*y)


def dataset(net,rows,rng,training):
    q=rows.repeat_interleave(COUNT,0)
    answers=write(net,q,rng)
    local,ok=labels(q,answers)
    data={"q":q,"answers":answers,"local":local.float(),"hit":ok.float()}
    if training:
        mc=[]
        for t in (1,2):
            # 即使两个前缀相同，也独立重新抽取后缀。
            counts=[]
            for a,b in zip(q.split(96),answers.split(96)):
                prompt=a.repeat_interleave(MONTE,0)
                prefix=b[:,:t].repeat_interleave(MONTE,0)
                trial=write(net,prompt,rng,prefix)
                assert torch.equal(trial[:,:t],prefix)
                counts.append(labels(prompt,trial)[1].float().view(-1,MONTE).sum(1))
            mc.append(torch.cat(counts)/MONTE)
        data["mc"]=torch.stack([*mc,ok.float()],dim=1)
    return data


class Marker(nn.Module):
    """三个前缀共用一张小网络，未出现的值填零，额外的三格可见标志区分真零。"""
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(10,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,1))
        self.register_buffer("visible",torch.tril(torch.ones(3,3)))

    def forward(self,q,a):
        rows=q[:,None].expand(-1,3,-1)/4.
        visible=self.visible.expand(len(q),-1,-1)
        vals=a[:,None]*visible/16.
        return self.net(torch.cat([rows,vals,visible],-1)).squeeze(-1)


def fit(seed,train,mode):
    torch.manual_seed(seed)
    scorer=Marker()
    opt=torch.optim.AdamW(scorer.parameters(),lr=.004,weight_decay=0)
    n=len(train["q"])
    for _ in range(STEPS):
        for idx in torch.randperm(n).split(128):
            pred=scorer(train["q"][idx],train["answers"][idx])
            if mode=="orm":
                loss=F.binary_cross_entropy_with_logits(pred[:,-1],train["hit"][idx])
            else:
                loss=F.binary_cross_entropy_with_logits(pred,train[mode][idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return scorer


def early_exit(scores, right, valid):
    """冻结每题的候选顺序，仅读前八份的评分来决定是否继续。"""
    row = torch.arange(len(scores))
    first = scores[:, :8].argmax(dim=1)
    last = scores.argmax(dim=1)
    more = scores[row, first].exp() < .5
    selected = torch.where(more, last, first)

    def compare(ok):
        before, after, end = (ok[row, i] for i in (first, selected, last))
        return dict(first8=int(before.sum()), selected=int(after.sum()), all32=int(end.sum()),
                    gained=int((~before & after).sum()), lost=int((before & ~after).sum()),
                    missed=int((~after & end).sum()), spared=int((after & ~end).sum()))

    n = int(more.sum())
    return dict(threshold=.5, continued=n, drafts=len(row)*8+n*(COUNT-8),
                total=compare(right), complete=compare(valid))


def run(sft,rows,holdout,seed):
    rng=torch.Generator().manual_seed(seed+870)
    tr=dataset(sft,rows,rng,True)
    te=dataset(sft,holdout,torch.Generator().manual_seed(seed+871),False)
    models={k:fit(seed+11,tr,k) for k in ("orm","mc","local")}
    with torch.no_grad():
        q=te["q"]
        a=te["answers"]
        right=te["hit"].bool().view(-1,COUNT)
        valid=te["local"].bool().all(1).view(-1,COUNT)
        assert not (valid&~right).any()
        scores={k:v(q,a) for k,v in models.items()}
        rankers={"first":torch.zeros_like(right,dtype=torch.float32)}
        for k,score in scores.items():
            if k!="local":
                rankers[k+"_end"]=score[:,-1].view(-1,COUNT)
            if k!="orm":
                rankers[k+"_product"]=F.logsigmoid(score).sum(-1).view(-1,COUNT)
        stats={}
        totals=a[:,2].view(-1,COUNT)
        for n in (1,4,8,16,32):
            paths=totals[:,:n]
            methods=dict(rankers)
            methods["vote"]=(paths[:,None,:]==paths[:,:,None]).sum(-1)
            methods["perfect_outcome"]=right.float()
            methods["perfect_process"]=valid.float()
            result={}
            for name,score in methods.items():
                chosen=score[:,:n].argmax(dim=1)
                row=torch.arange(len(chosen))
                x=right[row,chosen]
                y=valid[row,chosen]
                result[name]=[int(x.sum()),int(y.sum())]
            stats[str(n)]=result
        audit=[]
        for t in (0,1):
            target=tr["mc"][:,t]
            ok=tr["local"][:,:t+1].bool().all(1)
            audit.append(dict(ok=int(ok.sum()),bad_but_hit=int((~ok&(target>0)).sum()),
                              ok_none=int((ok&(target==0)).sum()),
                              mean=float(target.mean())))
        return dict(seed=seed,nparams=sum(p.numel() for p in models["mc"].parameters()),
                    train_labels=audit,train_outcome=int(tr["hit"].sum()),test_stats=stats,
                    early_exit=early_exit(rankers["local_product"], right, valid))


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train,test=teacher.cases()
    results=[]
    for seed in SEEDS:
        generator=teacher.sft(train,seed)
        row=run(generator,train,test,seed)
        print(seed,row["train_labels"],row["test_stats"]["32"],flush=True)
        results.append(row)
    return dict(torch=str(torch.__version__),n=COUNT,rollouts=MONTE,epochs=STEPS,runs=results)


if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("python3.12 tools/prm_book_8_7.py output.json")
    Path(sys.argv[1]).write_text(json.dumps(main(),indent=2)+"\n")
