"""书卡助手的可见演算实验。python3.12 tools/rlvr_book_8_6.py result.json
PyTorch 2.16.0 CPU 单线程。合成题面，无外部下载。每个数字整体占一个符号。
"""
import json
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys
import random

import torch
from torch import nn
import torch.nn.functional as F

PLUS, EQ, RETRY, END, BEGIN = range(33,38)
MAXLEN=8
SEEDS=(17,29,43)
GROUP=8
STEPS=160


def cases():
    rows=list(product(range(1,5),range(5),range(1,5),range(5)))
    # 每个题面仅出现一次。交换两项的等价式可能跨集合，测排列组合迁移。
    random.Random(86).shuffle(rows)
    train,check=rows[:300],rows[300:]
    return torch.tensor(train),torch.tensor(check)


def demonstrations(train):
    rows=[]
    targets=[]
    for a,x,b,y in train.tolist():
        u,v=a*x,b*y
        n=u+v
        detail=[u,PLUS,v,EQ,n,END]
        for seq in ([EQ,n,END],detail,[n+1 if n<32 else 31,RETRY]+detail):
            rows.append([a,x,b,y])
            targets.append(seq+[-100]*(MAXLEN-len(seq)))
    return torch.tensor(rows),torch.tensor(targets)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.input=nn.Linear(4,64)
        self.embed=nn.Embedding(BEGIN+1,32)
        self.rnn=nn.GRU(32,64,batch_first=True)
        self.head=nn.Linear(64,END+1)

    def start(self,rows):
        return torch.tanh(self.input(rows.float()/4.)).unsqueeze(0)

    def forward(self,rows,answers):
        begins=torch.full_like(answers[:,:1],BEGIN)
        x=torch.cat([begins,answers[:,:-1].clamp_min(0)],1)
        h,_=self.rnn(self.embed(x),self.start(rows))
        return self.head(h).log_softmax(-1)


@torch.no_grad()
def rollout(m,rows,generator):
    prev=torch.full((len(rows),1),BEGIN)
    state=m.start(rows)
    out=[]
    for _ in range(MAXLEN):
        h,state=m.rnn(m.embed(prev),state)
        probs=m.head(h[:,0]).softmax(-1)
        prev=torch.multinomial(probs,1,generator=generator)
        out.append(prev)
    return torch.cat(out,1)


def audit(rows,answers):
    # 只承认完整三种格式。停止标记之后的格子不用，超长不计分。
    stop=answers==END
    mask=stop.long().cumsum(1)-stop.long()==0
    length=mask.sum(1)
    tok=answers.T
    short=(tok[0]==EQ)&(tok[1]<33)&(tok[2]==END)
    def detailed(i):
        return ((tok[i]<33)&(tok[i+1]==PLUS)&(tok[i+2]<33)&
                (tok[i+3]==EQ)&(tok[i+4]<33)&(tok[i+5]==END))
    long=detailed(0)
    revise=(tok[0]<33)&(tok[1]==RETRY)&detailed(2)
    valid=short|long|revise
    a,x,b,y=rows.T
    u,v=a*x,b*y
    n=u+v
    last=torch.where(short,tok[1],torch.where(long,tok[4],tok[6]))
    right=valid&(last==n)
    work=long|revise
    first=torch.where(long,tok[0],tok[2])
    second=torch.where(long,tok[2],tok[4])
    consistent=work&(first==u)&(second==v)
    events=dict(valid=valid,correct=right,detail=work,steps_ok=consistent,
                correct_with_steps=right&consistent,right_bad_steps=right&work&~consistent,
                revise=revise,fixed=revise&(tok[0]!=n)&right,
                damaged=revise&(tok[0]==n)&~right,overflow=~stop.any(1))
    return mask,events,length


@torch.no_grad()
def evaluate(m,test,seed):
    rows=test.repeat_interleave(GROUP,0)
    gen=torch.Generator().manual_seed(seed+867)
    answer=rollout(m,rows,gen)
    _,events,length=audit(rows,answer)
    p=events["correct"].view(-1,GROUP)
    return dict(n=len(rows),at_least_one=int(p.any(1).sum()),length_sum=int(length.sum()),
                **{k:int(v.sum()) for k,v in events.items()})


def sft(train,seed):
    torch.manual_seed(seed)
    net=Net()
    x,y=demonstrations(train)
    opt=torch.optim.AdamW(net.parameters(),lr=.006,weight_decay=0)
    for _ in range(30):
        for i in torch.randperm(len(x)).split(64):
            opt.zero_grad(set_to_none=True)
            logs=net(x[i],y[i])
            loss=F.nll_loss(logs.flatten(0,1),y[i].flatten(),ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    return net


def run(base,train,test,seed,mode):
    policy=deepcopy(base)
    opt=torch.optim.AdamW(policy.parameters(),lr=.001,weight_decay=0)
    gen=torch.Generator().manual_seed(seed+900)
    curve=[]
    for step in range(1,STEPS+1):
        idx=torch.randint(len(train),(32,),generator=gen)
        rows=train[idx].repeat_interleave(GROUP,dim=0)
        with torch.no_grad():
            a=rollout(policy,rows,gen)
            mask,events,length=audit(rows,a)
            r=events["correct"].float()
            if mode=="work":
                # 按乘积是否分别正确做附加检查，不给单纯写长的轨迹额外奖励。
                r=.75*r+.25*events["steps_ok"].float()
            r=r.reshape(-1,GROUP)
            adv=((r-r.mean(1,keepdim=True))/r.std(1,keepdim=True,unbiased=False).clamp_min(1e-6)).reshape(-1,1)
            old=policy(rows,a).gather(2,a[:,:,None]).squeeze(2)
            ref=base(rows,a)
        for _ in range(2):
            logs=policy(rows,a)
            ratio=(logs.gather(2,a[:,:,None]).squeeze(2)-old).exp()
            gain=torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)
            kl=((logs-ref)*logs.exp()).sum(-1)
            loss=(((-gain+.02*kl)*mask).sum(1)/length).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        if step%20==0:
            curve.append(dict(step=step,**evaluate(policy,test,seed)))
    return curve


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    x,check=cases()
    runs=[]
    for seed in SEEDS:
        net=sft(x,seed)
        initial=dict(step=0,**evaluate(net,check,seed))
        print(seed,"sft",initial,flush=True)
        for mode in ("outcome","work"):
            history=[initial]+run(net,x,check,seed,mode)
            print(seed,mode,history[-1],flush=True)
            runs.append(dict(seed=seed,mode=mode,history=history))
    return dict(torch=str(torch.__version__),parameters=sum(p.numel() for p in net.parameters()),
                train=len(x),monitor=len(check),group_size=GROUP,runs=runs)


if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("python3.12 tools/rlvr_book_8_6.py report.json")
    Path(sys.argv[1]).write_text(json.dumps(main(),indent=2)+"\n")
