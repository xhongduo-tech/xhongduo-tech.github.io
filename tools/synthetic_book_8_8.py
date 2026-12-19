"""书卡助手：从 48 批本地模型候选做拒绝筛选，造一万份样本，对比四种微调。
python3.12 tools/synthetic_book_8_8.py report.json --export lessons.jsonl
保留 raw.json，实跑无需大模型。Python 3.12.16 + torch 2.16.0。
"""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import re

import torch
from torch import nn
from torch.nn import functional as F

from instruct_book_8_8 import MODEL,SEEDS

ROOT=Path(__file__).resolve().parents[1]/"docs/experiments/8-8"
# 单独编写的诊断题。只用于比较这些问法，不能代替真实顾客盲测。
EXAM=[
    ["插图和练习题合计几项","练习题加上图有多少","两类加起来是多少","把题目和插图相加","所有图和习题总共几项"],
    ["插图一共几幅","请只报插图总量","图的个数是多少","书中收录了多少张图","只看图片有几张"],
    ["总共有几道练习题","习题数目是多少","只报题目个数","练习题有几道","给我列出题数"],
    ["哪边占多数","插图与题目谁更多","比较题和图的个数","题多些还是图多些","练习和图哪一类多"]]
OPERATORS=["合计","图数","题数","比较"]
NAMES=["repeat","unfiltered","reviewed","mix"]


def normalize(text):
    return "".join(re.findall("[一-鿿]",text))


def passed_candidates(raw,review):
    assert raw["gguf"]==MODEL and len(raw["rows"])==48
    known={normalize(s) for task in SEEDS for s in task[1:]}
    exam={normalize(s) for task in EXAM for s in task}
    assert len(exam)==20 and not exam&known
    per_task=[[] for _ in SEEDS]
    counts=Counter()
    for sample in raw["rows"]:
        for item in sample["text"].replace("[end of text]","").splitlines():
            if not item.strip():
                continue
            counts["lines"]+=1
            value=normalize(item)
            if "�" in item or len(value)<3 or len(value)>25:
                counts["bad_length_or_encoding"]+=1
            elif value in known:
                counts["repeat_or_seed"]+=1
            elif value in exam:
                counts["held_out"]+=1
            else:
                known.add(value)
                per_task[sample["task"]].append(value)
                counts["survivors"]+=1
    selected=[]
    assert len(review)==4
    for i,task in enumerate(review):
        assert len(task)==len(set(task))==5
        assert all(text in per_task[i] for text in task), (i,task,per_task[i])
        selected.extend((i,text) for text in task)
    return selected,per_task,counts


def execute(action,a,b):
    return [str(a+b),str(a),str(b),"图多" if a>b else "题多" if a<b else "相等"][action]


def expand(questions,pairs):
    return [(a,b,text,task) for task,text in questions for a,b in pairs]


def lessons(samples):
    for a,b,q,k in samples:
        yield dict(card=[a,b],instruction=q,operation=OPERATORS[k],answer=execute(k,a,b))


def tensorize(samples,chars):
    words=[[2+a,27+b,52]+[chars.get(c,1) for c in q] for a,b,q,k in samples]
    pad=max(map(len,words))
    x=torch.tensor([row+[0]*(pad-len(row)) for row in words])
    n=torch.tensor([len(row) for row in words])
    y=torch.tensor([k for a,b,q,k in samples])
    return x,n,y


class Student(nn.Module):
    def __init__(self,size):
        super().__init__()
        self.embedding=nn.Embedding(size,24,padding_idx=0)
        self.gru=nn.GRU(24,32,batch_first=True)
        self.out=nn.Linear(32,4)

    def forward(self,x,n):
        h,_=self.gru(self.embedding(x))
        return self.out(h[torch.arange(len(n)),n-1])


def learn(model,inputs,steps,rate):
    x,n,y=inputs
    opt=torch.optim.AdamW(model.parameters(),lr=rate,weight_decay=0.)
    rng=torch.Generator().manual_seed(88)
    for _ in range(steps):
        order=torch.randperm(len(y),generator=rng)
        for idx in order.split(100):
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(x[idx],n[idx]),y[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()


@torch.no_grad()
def score(model,data,samples):
    x,n,y=data
    guess=model(x,n).argmax(-1)
    cm=torch.bincount(4*y+guess,minlength=16).reshape(4,4)
    by_template=(guess==y).reshape(-1,125).long().sum(1)
    output=sum(execute(k,a,b)==execute(j,a,b) for (a,b,_,k),j in zip(samples,guess.tolist()))
    return dict(n=len(y),correct=int((guess==y).sum()),answers=output,cm=cm.tolist(),by_template=by_template.tolist())


def main(export):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    raw=json.loads((ROOT/"raw.json").read_text(encoding="utf-8"))
    review=json.loads((ROOT/"review.json").read_text(encoding="utf-8"))
    selected,pool,counts=passed_candidates(raw,review)
    seeds=[(i,normalize(s)) for i,row in enumerate(SEEDS) for s in row[1:]]
    proposals=[(i,text) for i,items in enumerate(pool) for text in items[:5]]
    held_out=[(i,normalize(s)) for i,row in enumerate(EXAM) for s in row]
    cards=[(a,b) for a in range(25) for b in range(25)]
    rng=random.Random(88)
    rng.shuffle(cards)
    tr,te=cards[:500],cards[500:]
    initial=expand(seeds,tr)
    augmented=expand(selected,tr)
    assert len(augmented)==len(set(augmented))==10000
    extra=dict(repeat=initial*2+rng.sample(initial,2000),
               unfiltered=expand(proposals,tr),reviewed=augmented,
               mix=initial+rng.sample(initial,1000)+rng.sample(augmented,5000))
    assert all(len(g)==10000 for g in extra.values())
    # 词表仅来自可用训练候选；考试生字共用一个未知字符编号。
    chars={c:53+i for i,c in enumerate(sorted(set("".join(q for group in pool for q in group)+
                                                    "".join(q for _,q in seeds))))}
    exams={"familiar":expand(seeds,te),"novel":expand(held_out,te)}
    content="".join(json.dumps(x,ensure_ascii=False,sort_keys=True)+"\n" for x in lessons(augmented))
    if export:
        export.write_text(content,encoding="utf-8")
    result=dict(torch=str(torch.__version__),template_counts=[len(p) for p in pool],counts=counts,
                digest=hashlib.sha256(content.encode()).hexdigest(),runs=[],characters=len(chars))
    train0=tensorize(initial,chars)
    treatment={k:tensorize(g,chars) for k,g in extra.items()}
    tests={k:tensorize(g,chars) for k,g in exams.items()}
    for seed in (17,29,43):
        torch.manual_seed(seed)
        model=Student(53+len(chars))
        result["parameters"]=sum(p.numel() for p in model.parameters())
        learn(model,train0,2,.005)
        for name in ["start"]+NAMES:
            net=deepcopy(model)
            if name!="start":
                learn(net,treatment[name],1,.003)
            measures={k:score(net,d,exams[k]) for k,d in tests.items()}
            result["runs"].append(dict(seed=seed,group=name,**measures))
            print(seed,name,{k:(v["correct"],v["answers"]) for k,v in measures.items()},flush=True)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--export",type=Path)
    args=p.parse_args()
    args.out.write_text(json.dumps(main(args.export),indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
