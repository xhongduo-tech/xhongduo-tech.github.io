"""教师分科、在线蒸馏、参数平均和四位权重的受控对照。Python 3.12 + PyTorch 2.16.0。
python tools/experts_book_8_12.py teachers.json 180
python tools/experts_book_8_12.py long.json 1200
代码任务只运行固定算术表达式，不解释或执行外部代码。
"""
from copy import deepcopy
from itertools import product
from pathlib import Path
import json
import random
import sys

import torch
from torch import nn
from torch.nn import functional as F

import rlvr_book_8_6 as book

N=24
G=8
STEPS=60
SEEDS=(17,29,43)
OPS=torch.tensor(list(product(range(4),repeat=3)))


def apply(i,x,y):
    return torch.where(i==0,x+y,torch.where(i==1,x-y,torch.where(i==2,x*y,torch.maximum(x,y))))


def execute(ops,inputs):
    a,x,b,y=inputs.T
    l,r,f=[t[:,None] for t in ops.T]
    return apply(f,apply(l,a,x),apply(r,b,y))


def sets():
    train,test=book.cases()
    def arithmetic(q):
        a,x,b,y=q.T
        return F.pad(q.float()/4,(0,3)),torch.stack((a*x,b*y,a*x+b*y),1)
    # 学生看六次调用的返回值，程序顺序为左、右、合并。验证用全部 400 张卡。
    probes=torch.tensor([[1,2,3,1],[2,0,1,4],[4,3,2,1],[1,1,1,3],[3,2,4,0],[2,3,3,4]])
    table=execute(OPS,torch.cat((train,test)))
    values=execute(OPS,probes)
    order=list(range(len(OPS)))
    random.Random(812).shuffle(order)
    def programs(indices):
        x=F.pad(torch.asinh(values[indices].float())/4,(0,1),value=1.)
        return x,OPS[indices]
    return [arithmetic(train),programs(order[:48])],[arithmetic(test),programs(order[48:])],table,values


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.read=nn.Linear(7,64)
        self.embed=nn.Embedding(34,24)
        self.rnn=nn.GRU(24,64,batch_first=True)
        self.head=nn.Linear(64,33)

    def forward(self,x,y,task):
        inputs=F.pad(y[:,:-1],(1,0),value=33)
        state=torch.tanh(self.read(x))[None]
        h,_=self.rnn(self.embed(inputs),state)
        return self.head(h)[:,:,:33 if task==0 else 4].log_softmax(-1)


def fake(w):
    # 每张二维参数表按输出行共享比例，符号码本 -7..7。偏置不量化。
    if w.ndim!=2:
        return w
    scale=w.detach().abs().amax(1,keepdim=True).clamp_min(1e-7)/7
    rounded=(w/scale).round().clamp(-7,7)*scale
    return w+(rounded-w).detach()


def quantized(m,*args):
    return torch.func.functional_call(m,{k:fake(p) for k,p in m.named_parameters()},args)


def mini(pair,rng):
    x,y=pair
    ids=torch.randint(len(x),(N,),generator=rng)
    return x[ids],y[ids]


def learn(m,opt,loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
    opt.step()


def sft(base,train,steps=180,qat=False):
    net=deepcopy(base)
    opt=torch.optim.AdamW(net.parameters(),lr=.005 if steps in (180,1200) else .0005,weight_decay=0)
    gen=torch.Generator().manual_seed(812+steps)
    for i in range(steps):
        task=i%2
        x,y=mini(train[task],gen)
        lp=quantized(net,x,y,task) if qat else net(x,y,task)
        learn(net,opt,-lp.gather(-1,y[:,:,None]).mean())
    return net


@torch.no_grad()
def sample(net,x,task,g=None,quant=False):
    y=torch.zeros(len(x),3,dtype=torch.long)
    for j in range(3):
        lp=quantized(net,x,y,task) if quant else net(x,y,task)
        p=lp[:,j]
        y[:,j]=p.argmax(-1) if g is None else torch.multinomial(p.exp(),1,generator=g)[:,0]
    return y


def verify(answer,gold,task,table):
    if task==0:
        return answer==gold
    def index(ops):
        return ops[:,0]*16+ops[:,1]*4+ops[:,2]
    return table[index(answer)]==table[index(gold)]


def rl(base,train,table,seed,tasks,rounds=STEPS):
    net=deepcopy(base)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=0)
    rng=[torch.Generator().manual_seed(seed*100+i) for i in range(2)]
    for _ in range(rounds):
        for task in tasks:
            g=rng[task]
            x,y=mini(train[task],g)
            x=x.repeat_interleave(G,0)
            ans=sample(net,x,task,g)
            ok=verify(ans,y.repeat_interleave(G,0),task,table)
            reward=ok.float().mean(1).view(-1,G)
            adv=(reward-reward.mean(1,keepdim=True))/reward.std(1,keepdim=True,unbiased=False).clamp_min(1e-6)
            lp=net(x,ans,task).gather(-1,ans[:,:,None]).squeeze(-1)
            learn(net,opt,-(adv.reshape(-1,1)*lp).mean())
    return net


def distill(base,train,teachers,seed,on_policy):
    net=deepcopy(base)
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=0)
    rng=torch.Generator().manual_seed(seed+812)
    for t in range(STEPS*2):
        task=t%2
        teacher=teachers[task]
        x,_=mini(train[task],rng)
        y=sample(net if on_policy else teacher,x,task,rng)
        with torch.no_grad():
            target=teacher(x,y,task)
        lp=net(x,y,task)
        # 反向 KL，在已固定的前缀上枚举所有合法的下一步。
        loss=(lp.exp()*(lp-target)).sum(-1).mean()
        learn(net,opt,loss)
    return net


def merge(teachers):
    net=deepcopy(teachers[0])
    with torch.no_grad():
        for p,q in zip(net.parameters(),teachers[1].parameters()):
            p.lerp_(q,.5)
    return net


def run(seed,train,test,table,sft_steps):
    torch.manual_seed(seed)
    base=sft(Student(),train,sft_steps)
    teachers=[rl(base,train,table,seed,[i]) for i in range(2)]
    both=distill(base,train,teachers,seed,True)
    def score(net,quant=False):
        r=[]
        for task,(x,y) in enumerate(test):
            ans=sample(net,x,task,quant=quant)
            valid=verify(ans,y,task,table)
            r.append(dict(n=len(y),full=int(valid.all(1).sum()),partial=int(valid.sum())))
        return r
    return dict(seed=seed,params=sum(p.numel() for p in base.parameters()),
                start=score(base),math=score(teachers[0]),code=score(teachers[1]),
                mean=score(merge(teachers)),
                mixed=score(rl(base,train,table,seed,[0,1])),
                mixed_double=score(rl(base,train,table,seed,[0,1],2*STEPS)),
                offline=score(distill(base,train,teachers,seed,False)),online=score(both),
                round=score(both,True),sft_round=score(sft(both,train,24),True),
                qat_round=score(sft(both,train,24,True),True))


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train,test,table,values=sets()
    sft_steps=int(sys.argv[2]) if len(sys.argv)>2 else 180
    assert sft_steps in (180,1200)
    report=dict(sft_steps=sft_steps,torch=str(torch.__version__),programs=len(table),
                distinct_probes=len(values.unique(dim=0)),distinct_full=len(table.unique(dim=0)),runs=[])
    for seed in SEEDS:
        row=run(seed,train,test,table,sft_steps)
        print(seed,{k:[i["full"] for i in v] for k,v in row.items() if isinstance(v,list)},flush=True)
        report["runs"].append(row)
    Path(sys.argv[1]).write_text(json.dumps(report,indent=1)+"\n")
