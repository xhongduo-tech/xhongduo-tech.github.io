"""8.5、8.6 的 GSM8K 受限算式实验。仅依赖 CPU PyTorch，无需下载模型。
python3.12 tools/grpo_book_8_5.py gsm8k output.json
数据见 https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data
将 train.jsonl、test.jsonl 置于 gsm8k 目录。脚本只输出聚合统计。
"""
import argparse
from collections import Counter
from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import platform
import re

import torch
from torch import nn
from torch.nn import functional as F

DIGEST = dict(train="17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
              test="3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14")
PAIRS = ((0,1,2),(0,2,1),(1,2,0))
BATCH, GROUP, REUSE, EPOCHS = 48, 16, 2, 8
LR, CLIP = .002, .2
SEEDS = (17,29,43)
VARIANTS = ("grpo","center","penalty","loose")


def rows(path, name):
    buf = (path/(name+".jsonl")).read_bytes()
    assert hashlib.sha256(buf).hexdigest()==DIGEST[name]
    seen = set()
    records = []
    for line in buf.decode().splitlines():
        d=json.loads(line)
        text=d["question"]
        nums = re.findall("[0-9]+",text)
        if len(nums)!=3 or re.search(r"\d[./,:]\d|%|-\d",text):
            continue
        prompt = tuple(re.findall(r"[a-z]+|[0-9]+", text.lower()))
        if prompt in seen:
            continue
        seen.add(prompt)
        expected = Fraction(d["answer"].split("#### ")[-1].strip().replace(",",""))
        records.append((prompt,tuple(map(int,nums)),expected))
    return records


def vocab_for(train):
    counts=Counter(w for prompt,_,_ in train for w in prompt if w.isalpha())
    return {w:i for i,w in enumerate(sorted(k for k,v in counts.items() if v>=4))}


def features(records,vocab):
    # 提供英文词袋和题面数字，不读取解题过程与答案。
    x=torch.zeros(len(records),len(vocab)+9)
    for row,(prompt,nums,_) in enumerate(records):
        for w in prompt:
            if w in vocab:
                x[row,vocab[w]]+=1.
        x[row,:len(vocab)]=F.normalize(x[row,:len(vocab)],dim=0)
        aux=[math.log1p(n)/10 for n in nums]
        for i,j,_ in PAIRS:
            a,b=sorted([nums[i],nums[j]])
            aux.extend([float(nums[i]>nums[j]),float(a!=0 and b%a==0)])
        x[row,-9:]=torch.tensor(aux)
    return x


def ops(a,b):
    return [a+b,a*b,a-b,b-a,a/b if b!=0 else None,b/a if a!=0 else None]


def correct_tables(records):
    # 小环境只允许 3 种配对、6 种首步和 7 种末步。预计算所有终局，训练只读采中项。
    out = []
    for _,nums,expected in records:
        triples=list(map(Fraction,nums))
        triples_out=[]
        for i,j,k in PAIRS:
            first=[]
            for u in ops(triples[i],triples[j]):
                outcomes=[None]*7 if u is None else [u]+ops(u,triples[k])
                first.append([v==expected for v in outcomes])
            triples_out.append(first)
        out.append(triples_out)
    return torch.tensor(out,dtype=torch.float32)


class Policy(nn.Module):
    """先选一对题面数，再选一个运算，最后决定交卷或继续。"""
    def __init__(self,d):
        super().__init__()
        self.inp=nn.Linear(d,48)
        self.pair=nn.Linear(48,3)
        self.hidden=nn.Linear(48,48)
        self.sym=nn.Embedding(3,48)
        self.first=nn.Linear(48,6)
        self.second=nn.Linear(48,7)
        self.op=nn.Embedding(6,48)
        self.next=nn.Linear(48,48)

    def forward(self,x):
        h=torch.tanh(self.inp(x))
        a=self.pair(h).log_softmax(-1)
        h=torch.tanh(self.hidden(h)[:,None,:]+self.sym.weight*.2)
        b=self.first(h).log_softmax(-1)
        h=torch.tanh(self.next(h)[:,:,None,:]+self.op.weight*.2)
        c=self.second(h).log_softmax(-1)
        return a,b,c


def joint(logs):
    a,b,c=logs
    return (a[:,:,None,None]+b[:,:,:,None]+c).exp()


def selected(logs,index):
    row,p,o,s=index
    a,b,c=logs
    return torch.stack([a[row,p],b[row,p,o],c[row,p,o,s]],dim=-1)


def exact_kl(p,q):
    return ((p-q)*p.exp()).sum(-1)


def visited_kl(logs,ref,index):
    a,b,c=[exact_kl(p,q) for p,q in zip(logs,ref)]
    row,p,o,_=index
    return torch.stack([a[row].expand_as(p),b[row,p],c[row,p,o]],dim=-1)


def greedy(logs):
    a,b,c=logs
    row=torch.arange(len(a))
    p=a.argmax(-1)
    o=b[row,p].argmax(-1)
    s=c[row,p,o].argmax(-1)
    return row,p,o,s


@torch.no_grad()
def evaluate(net,batch):
    x,y=batch
    logs=net(x)
    q=joint(logs).double()
    q=q/q.sum(dim=(1,2,3),keepdim=True)
    p=(q*y).sum(dim=(1,2,3))
    assert torch.all(p>=-1e-8) and torch.all(p<=1+1e-8)
    one=greedy(logs)
    greedy_ok=y[one].sum().item()
    two=q[:,:,:,1:].sum(dim=(1,2,3))
    lengths=1+two
    entropy=-(q*q.clamp_min(1e-30).log()).sum(dim=(1,2,3))
    passes={str(k):round(float((1-(1-p)**k).mean()),7) for k in (1,4,16,64,256)}
    return dict(pass_k=passes,greedy=int(greedy_ok),greedy_two=int((one[-1]!=0).sum()),
                ops=round(lengths.mean().item(),7),entropy=round(entropy.mean().item(),7),
                hits_short=round((q[:,:,:,0]*y[:,:,:,0]).sum().item()/len(x),7))


def stats(y):
    short=y[:,:,:,0].flatten(1).any(1)
    long=y[:,:,:,1:].flatten(1).any(1)
    return dict(n=len(y),short_only=int((short&~long).sum()),long_only=int((~short&long).sum()),
                both=int((short&long).sum()),neither=int((~short&~long).sum()),
                hits=int(y.sum().item()))


def run(seed,name,train,dev,test):
    torch.manual_seed(seed)
    x,y=train
    model=Policy(x.size(1))
    ref=deepcopy(model).requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=0)
    order_rng=torch.Generator().manual_seed(seed+100)
    sample_rng=torch.Generator().manual_seed(seed+200)
    history=[dict(dev=evaluate(model,dev))]
    best=history[0]["dev"]["pass_k"]["1"]
    chosen=0
    checkpoint=deepcopy(model)
    for ep in range(1,EPOCHS+1):
        size=hit=group_good=group_bad=clip_count=seen=0
        rawsum=klsum=0.
        for idx in torch.randperm(len(x),generator=order_rng).split(BATCH):
            prompts=x[idx]
            with torch.no_grad():
                old=model(prompts)
                reference=ref(prompts)
                choices=torch.multinomial(joint(old).flatten(1),GROUP,replacement=True,generator=sample_rng)
                row=torch.arange(len(idx))[:,None]
                index=(row,choices//42,choices//7%6,choices%7)
                old_l=selected(old,index)
                rewards=y[idx][index]
                true=rewards
                if name=="penalty":
                    rewards=rewards-.15*(index[-1]!=0).float()
                if name=="loose":
                    # 错误示范：中间值一度等于答案也得分，即使提交的最终值错误。
                    first=y[idx][row,index[1],index[2],0]
                    rewards=torch.maximum(first,rewards)
                adv=rewards-rewards.mean(1,keepdim=True)
                if name!="center":
                    std=rewards.std(1,unbiased=False,keepdim=True)
                    adv=adv/std.clamp_min(1e-6)
                size+=len(idx)
                hit+=int(true.sum())
                rawsum+=float(rewards.sum())
                group_good+=int((true.sum(1)==GROUP).sum())
                group_bad+=int((true.sum(1)==0).sum())
            for step in range(REUSE):
                logs=model(prompts)
                ratio=(selected(logs,index)-old_l).exp()
                if not step:
                    torch.testing.assert_close(ratio,torch.ones_like(ratio))
                else:
                    clip_count+=int(((ratio.detach()-1).abs()>CLIP).sum())
                    seen+=ratio.numel()
                kl=visited_kl(logs,reference,index)
                klsum+=float(kl.detach().sum())
                a=adv[:,:,None]
                gain=torch.minimum(ratio*a,ratio.clamp(1-CLIP,1+CLIP)*a)
                loss=(-gain+.01*kl).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
        epoch=dict(dev=evaluate(model,dev),sampled_hits=hit,groups_all=group_good,groups_none=group_bad,
                   avg_reward=round(rawsum/(size*GROUP),7),out_of_clip=round(clip_count/seen,7),
                   avg_kl=round(klsum/(size*GROUP*3*REUSE),7))
        history.append(epoch)
        score=epoch["dev"]["pass_k"]["1"]
        if score>best:
            best,chosen,checkpoint=score,ep,deepcopy(model)
    return dict(seed=seed,variant=name,history=history,selected=chosen,test=evaluate(checkpoint,test))


def experiment(path):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pool,test=rows(path,"train"),rows(path,"test")
    testkeys={q for q,_,_ in test}
    usable=[item for item in pool if item[0] not in testkeys]
    assert len(usable)>200
    train,dev=usable[:-200],usable[-200:]
    vocab=vocab_for(train)
    tr,va,te=[(features(rows,vocab),correct_tables(rows)) for rows in (train,dev,test)]
    torch.manual_seed(SEEDS[0])
    example=Policy(tr[0].size(1))
    result=dict(torch=str(torch.__version__),python=platform.python_version(),vocab=len(vocab),
                parameters=sum(p.numel() for p in example.parameters()),before_split=len(pool),
                train=stats(tr[1]),dev=stats(va[1]),test=stats(te[1]),initial={},runs=[])
    print(result,flush=True)
    for seed in SEEDS:
        torch.manual_seed(seed)
        model=Policy(tr[0].size(1))
        result["initial"][str(seed)]=evaluate(model,te)
        for name in VARIANTS:
            r=run(seed,name,tr,va,te)
            result["runs"].append(r)
            print(seed,name,r["selected"],r["test"],flush=True)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("gsm8k",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.write_text(json.dumps(experiment(args.gsm8k),indent=2)+"\n")
