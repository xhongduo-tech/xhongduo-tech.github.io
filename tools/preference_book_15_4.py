"""15.4.2: exact replay of the 8.1 SFT arm, plus matched SFT and DPO controls."""
import argparse
from copy import deepcopy
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import random

import torch
from torch.nn import functional as F

from train_book_8_1 import Model, TASKS, QUESTIONS, book_judge, configure, dialogue, epoch, splits, examples

BETA=.1
SEED=81
ROOT=Path(__file__).resolve().parents[1]


def rejected(rows):
    result=deepcopy(rows)
    for row in result:
        ans=row[2]["content"]
        if ans[1].isdigit():
            row[2]["content"]=ans[0]+str((int(ans[1])+1)%(9 if ans[0]=="共" else 5))+ans[2]
        else:
            row[2]["content"]={"图更多":"题更多","题更多":"图更多","一样多":"图更多","无权限":"共0分"}[ans]
        assert row[2]["content"]!=ans
    return result


def logs(m,x):
    # 三个答复字符和一个结束标记，求总对数概率。
    z=m(x)[:,-5:-1].log_softmax(-1)
    return z.gather(-1,x[:,-4:,None]).squeeze(-1).sum(1)


def dpo(m,ref,positive,negative):
    assert torch.equal(positive[:,:-4],negative[:,:-4])
    opt=torch.optim.AdamW(m.parameters(),lr=.0002)
    order=list(range(len(positive)))
    random.Random(85).shuffle(order)
    losses=[]
    for start in range(0,len(order),64):
        idx=order[start:start+64]
        x,y=positive[idx],negative[idx]
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            base=logs(ref,x)-logs(ref,y)
        gain=(logs(m,x)-logs(m,y))-base
        loss=-F.logsigmoid(BETA*gain).mean()
        losses.append(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return losses


@torch.no_grad()
def predictions(net,pair,tokens):
    result=[]
    for batch in pair[0].split(64):
        prompt=batch[:,:-4]
        for _ in range(4):
            prompt=torch.cat([prompt,net(prompt)[:,-1].argmax(-1,keepdim=True)],1)
        result.extend("".join(tokens[t] for t in row) for row in prompt[:,-4:].tolist())
    return result


@torch.no_grad()
def review(folder,duels):
    from transformers import AutoTokenizer,AutoModelForCausalLM
    digest=sha256((folder/"model.safetensors").read_bytes()).hexdigest()
    assert digest=="5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
    tok=AutoTokenizer.from_pretrained(folder,local_files_only=True)
    m=AutoModelForCausalLM.from_pretrained(folder,local_files_only=True,
        use_safetensors=True,dtype=torch.float32,attn_implementation="sdpa").eval()
    ids=[tok.encode(" "+c,add_special_tokens=False) for c in "AB"]
    assert all(len(it)==1 for it in ids)
    for row in duels:
        votes=[]
        for first,second in (("sft","dpo"),("dpo","sft")):
            prompt=("Choose the response identical to the reference. Reply A or B."
                    f"\nReference: {row['gold']}\nA: {row[first]}\nB: {row[second]}")
            x=tok.apply_chat_template([{"role":"user","content":prompt}],tokenize=False,
                                      add_generation_prompt=True)+"Answer:"
            scores=m(**tok(x,return_tensors="pt",add_special_tokens=False),logits_to_keep=1).logits[0,-1]
            votes.append((first,second)[int(scores[[i[0] for i in ids]].argmax())])
        row["votes"]=votes
    return dict(digest=digest,choices=ids,duels=duels)


def paired_wording(nets,tokens,encoder):
    # Same card order, recipient book and task. Only the final phrase changes.
    texts = [examples("WX", [form]) for form in range(3)]
    gold = [row[2]["content"]+"<e>" for row in texts[0]]
    sets = [dialogue(encoder, rows) for rows in texts]
    for pair in sets[1:]:
        assert torch.equal(pair[0][:, :-10], sets[0][0][:, :-10])
        assert torch.equal(pair[0][:, -6:], sets[0][0][:, -6:])
    results = {}
    for name,net in nets.items():
        hits = []
        for batch in sets:
            guesses = predictions(net,batch,tokens)
            hits.append("".join("1" if x==y else "0" for x,y in zip(guesses,gold,strict=True)))
        common = sum(a==b==c=="1" for a,b,c in zip(*hits))
        print(name, [h.count("1") for h in hits], "all three", common)
        for task in range(5):
            print(TASKS[task], [h[task::5].count("1") for h in hits])
        results[name]=hits
    return dict(seed=SEED, books="WX", tasks=TASKS, wordings=QUESTIONS, hits=results)


def run(folder,wording=False):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    sets=splits()
    tokens,d=configure(sets)
    train,dev,test,reword=[dialogue(d,rows) for rows in sets]
    old=json.loads((ROOT/"docs/experiments/8-1/cpu.json").read_text())
    records=torch.tensor([[d[c] for c in f"{k}图{i}题{j}共{i+j}"]+[4]
                         for k,i,j in product("ABCDEFGHIJKLMNOPQRST",range(5),range(5))])
    base=Model(len(tokens))
    opt=torch.optim.AdamW(base.parameters(),lr=.004)
    for e in range(40):
        epoch(base,opt,(records,records),e)
    assert book_judge(base,dev,tokens,2)==old["base_dev"]
    sft=deepcopy(base)
    opt=torch.optim.AdamW(sft.parameters(),lr=.002)
    for e in range(1,4):
        epoch(sft,opt,train,81+e)
        assert book_judge(sft,dev,tokens,2)==old["answer"]["dev"][e-1]
    assert old["answer"]["selected"]==3
    continued=deepcopy(sft)
    epoch(continued,torch.optim.AdamW(continued.parameters(),lr=.0002),train,85)
    pref=deepcopy(sft)
    losses=dpo(pref,sft,train[0],dialogue(d,rejected(sets[0]))[0])
    if wording:
        nets = dict(sft=sft,again=continued,dpo=pref)
        paired = paired_wording(nets,tokens,d)
        prior = json.loads((ROOT/"docs/experiments/15-4/preference.json").read_text())
        for name,net in nets.items():
            test_hits = [int(x==row[2]["content"]+"<e>") for x,row in
                         zip(predictions(net,test,tokens),sets[2],strict=True)]
            assert sum(test_hits) == prior["arms"][name]["test"]["exact"]
            for i in range(2):
                assert list(map(int,paired["hits"][name][i])) == test_hits[i::2]
        return paired
    result=dict(torch=str(torch.__version__),parameters=sum(t.numel() for t in base.parameters()),
                sizes=list(map(len,sets)),beta=BETA,losses=losses,arms={})
    preds={}
    for name,net in (("base",base),("sft",sft),("again",continued),("dpo",pref)):
        result["arms"][name]=dict(test=book_judge(net,test,tokens,2),reword=book_judge(net,reword,tokens,1))
        preds[name]=predictions(net,test,tokens)
        print(name,result["arms"][name],flush=True)
    assert result["arms"]["sft"]["test"]==old["answer"]["test"]
    rows=[]
    for i,row in enumerate(sets[2]):
        gold=row[2]["content"]+"<e>"
        rows.append(dict(idx=i,question=row[1]["content"],gold=gold,**{k:v[i] for k,v in preds.items()}))
    for name in preds:
        assert sum(row[name]==row["gold"] for row in rows)==result["arms"][name]["test"]["exact"]
    changed=[x for x in rows if (x["sft"]==x["gold"])!=(x["dpo"]==x["gold"])]
    result["gains"]=sum(x["dpo"]==x["gold"] for x in changed)
    result["losses_vs_sft"]=len(changed)-result["gains"]
    result["audit"]=random.Random(1542).sample(rows,10)
    chosen=random.Random(1543).sample(changed,min(20,len(changed)))
    result["judge"]=review(folder,deepcopy(chosen))
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_folder",nargs="?",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--wording",action="store_true",help="compare three phrasings on matched cards, without the judge")
    args=parser.parse_args()
    if not args.wording and not args.model_folder:
        parser.error("the judge requires model_folder")
    with args.out.open("x") as out:
        json.dump(run(args.model_folder,args.wording),out,indent=2,ensure_ascii=False)
        out.write("\n")
