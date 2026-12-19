"""书卡的三种裁剪和双线程分段采样。Python 3.12 + PyTorch 2.16.0。
python tools/async_book_8_11.py report.json
"""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import perf_counter
import json
import sys

import torch
from torch.nn import functional as F

import rlvr_book_8_6 as book

SEEDS=(17,29,43)
BATCH=24
GROUP=8
STEPS=60
USES=3
MODE=("grpo","gspo","cispo","lag1","lag2")


def logp(net,q,answers):
    # 固定输出 u+v=n!，只对三个整数作决策。
    sep=torch.tensor([book.PLUS,book.EQ,book.END]).expand_as(answers)
    y=torch.stack([answers,sep],-1).flatten(1)
    x=F.pad(y[:,:-1],(1,0),value=book.BEGIN)
    h,_=net.rnn(net.embed(x),net.start(q))
    return net.head(h[:,::2])[:,:,:33].log_softmax(-1)


def gold(q):
    a,x,b,y=q.T
    return torch.stack([a*x,b*y,a*x+b*y],1)


@torch.no_grad()
def sample(net,q,seed,prefix=None,stop=3,greedy=False):
    g=torch.Generator().manual_seed(seed)
    ans=torch.zeros(len(q),3,dtype=torch.long)
    old=torch.zeros(len(q),3)
    start=0
    if prefix is not None:
        # 用新权重重算状态，保留旧采样动作的真实 logprob。
        ans[:,0]=prefix[0][:,0]
        old[:,0]=prefix[1][:,0]
        start=1
    for j in range(start,stop):
        logs=logp(net,q,ans)[:,j]
        chosen=logs.argmax(1,keepdim=True) if greedy else torch.multinomial(logs.exp(),1,generator=g)
        ans[:,j]=chosen[:,0]
        old[:,j]=logs.gather(1,chosen)[:,0]
    return ans,old


@torch.no_grad()
def check(net,q):
    a,_=sample(net,q,0,greedy=True)
    valid=a==gold(q)
    return dict(total=int(valid[:,2].sum()),all=int(valid.all(1).sum()))


def objective(logs,old,adv,mode):
    gap=logs-old
    if mode=="gspo":
        gap=gap.mean(1,keepdim=True)
    ratio=gap.exp()
    clipped=ratio.clamp(.8,1.2)
    if mode=="cispo":
        # 同界限的教学对照，只截断权重，保留原始 logp 的梯度。
        gain=clipped.detach()*adv*logs
    else:
        gain=torch.minimum(ratio*adv,clipped*adv)
    return -gain.mean(),float((ratio!=clipped).float().mean())


def update(net,opt,q,ans,old,mode):
    valid=ans==gold(q)
    r=(.75*valid[:,2].float()+.25*valid[:,:2].all(1).float()).view(-1,GROUP)
    sd=r.std(1,unbiased=False,keepdim=True)
    adv=((r-r.mean(1,keepdim=True))/sd.clamp_min(1e-6)).reshape(-1,1)
    norms=[]
    outside=[]
    for _ in range(USES):
        opt.zero_grad(set_to_none=True)
        lp=logp(net,q,ans)
        now=lp.gather(2,ans.unsqueeze(-1)).squeeze(-1)
        loss,clip=objective(now,old,adv,mode)
        outside.append(clip)
        loss.backward()
        norms.append(float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)))
        opt.step()
    return dict(reward=float(r.mean()),flat=int((sd==0).sum()),max_norm=max(norms),
                outside=sum(outside)/USES,entropy=float(-(lp.detach().exp()*lp.detach()).sum(2).mean()))


def run(base,train,test,seed,mode):
    net=deepcopy(base)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=0)
    cap=int(mode[-1]) if mode.startswith("lag") else 0
    gen=torch.Generator().manual_seed(8000+seed)
    steps=[train[z].repeat_interleave(GROUP,dim=0)
           for z in torch.randint(len(train),(STEPS,BATCH),generator=gen)]
    trace=[]
    def job(frozen,version,t,early):
        # 每三批有一批提前一个版本抽取首数，其余在本批采样器上完成。
        prefix=None
        age=0
        discarded=0
        if early is not None:
            first_version,prefix=early
            age=t-first_version
            if age>cap:
                prefix=None
                discarded=len(steps[t])
        if prefix is None:
            prefix=sample(frozen,steps[t],seed*10000+t*2,stop=1)
            age=t-version
        ans,old=sample(frozen,steps[t],seed*10000+t*2+1,prefix)
        assert max(age,t-version)<=cap
        future=None
        if cap and t+1<STEPS and (t+1)%3==0:
            future=version,sample(frozen,steps[t+1],seed*10000+(t+1)*2,stop=1)
        return ans,old,age,t-version,discarded,future
    begin=perf_counter()
    if cap:
        # 采样线程只接收冻结副本。训练线程不读取采样器内部状态。
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending=pool.submit(job,deepcopy(net),0,0,None)
            for t,q in enumerate(steps):
                ans,old,age,last,discarded,early=pending.result()
                if t+1<STEPS:
                    pending=pool.submit(job,deepcopy(net),t,t+1,early)
                step=update(net,opt,q,ans,old,"grpo")
                trace.append(dict(first_age=age,last_age=last,discarded=discarded,**step))
    else:
        for t,q in enumerate(steps):
            ans,old,age,last,discarded,_=job(net,t,t,None)
            if t==0:
                repeated=logp(net,q,ans).gather(2,ans.unsqueeze(-1)).squeeze(-1)
                torch.testing.assert_close(old,repeated)
            step=update(net,opt,q,ans,old,mode)
            trace.append(dict(first_age=age,last_age=last,discarded=discarded,**step))
    elapsed=perf_counter()-begin
    return dict(seconds=elapsed,paths_per_second=STEPS*BATCH*GROUP/elapsed,
                result=check(net,test),trace=trace)


def mismatch(net,test):
    with torch.no_grad():
        a,old=sample(net,test,8110)
        lp=logp(net,test,a)
        # 保持权重与历史相同，仅将已算出的 logprob 在接口处改用 BF16 传递。
        raw=lp.gather(2,a.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(raw,old)
        delta=(raw.bfloat16().float()-raw).abs()
        return dict(max_gap=float(delta.max()),mean_gap=float(delta.mean()),
                    max_exact=float((raw-old).abs().max()),changed=int((delta>0).sum()))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train,test=book.cases()
    data=dict(torch=str(torch.__version__),steps=STEPS,prompts=BATCH,group=GROUP,uses=USES,runs=[])
    for seed in SEEDS:
        base=book.sft(train,seed)
        entry=dict(seed=seed,initial=check(base,test),mismatch=mismatch(base,test),modes={})
        for name in MODE:
            result=run(base,train,test,seed,name)
            entry["modes"][name]=result
            print(seed,name,result["result"],round(result["seconds"],3),flush=True)
        data["runs"].append(entry)
    Path(sys.argv[1]).write_text(json.dumps(data,indent=1)+"\n")
