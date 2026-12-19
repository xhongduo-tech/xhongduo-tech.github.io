"""微调 SmolLM2-135M-Instruct 的受限填参输出层，CPU 离线实验。

python tools/calls_book_8_9.py model_dir bfcl_data_dir results.json
固定修订与数据下载方法见 docs/experiments/8-9/README.md。
只构造参数对象，不运行 BFCL 中的代码或调用外部服务。
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import re

import torch
from torch import nn
from torch.nn import functional as F
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

REV="6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
LM_REV="12fd25f77366fa6b3b4b768ec3050bf629380bac"
DATA="BFCL_v4_simple_python.json"
HASHES={
    DATA:"82dd63ba502eb2520c6b5d1d9a5c4b590e03ff261565175561f6228a367d1991",
    "possible_answer/"+DATA:"90cd5bc653690ee8e459b5b3f3fc9458606f7f3fcbf795bb51b7dc581f8c86dc",
    "model.safetensors":"5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c",
    "tokenizer.json":"9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c",
}
FIELDS=["figures","exercises","pages","copies","shelves","books","tales","drawings"]
HELD=["maps","notes","photos","questions","stories","charts"]
LETTERS="ABCDEFGH"


def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()


def load_file(folder,name):
    data=(folder/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==HASHES[name]
    return [json.loads(line) for line in data.splitlines()]


def bookstore(held,shuffle):
    """同一批调用分别按声明顺序和非固定顺序陈述参数。"""
    seed=89 if not held else 810
    rng=random.Random(seed)
    layout=random.Random(seed+100)
    rows=[]
    for i in range(144 if not held else 60):
        n=2+i%3
        keys=rng.sample(HELD if held else FIELDS,n)
        values=rng.sample(range(1,99),n)
        order=list(range(n))
        if shuffle:
            layout.shuffle(order)
        words=[f"{keys[j]} = {values[j]}" if i%2 else f"{values[j]} {keys[j]}" for j in order]
        name="record_card" if not held else "check_inventory"
        text=("Record " if not held else "Please check ")+", ".join(words)+"."
        gold={k:[v] for k,v in zip(keys,values)}
        rows.append(dict(id=str(i),question=text,fn=name,keys=keys,
                         types=["integer"]*n,answer={name:gold}))
    return rows


def bfcl(folder):
    raw=load_file(folder,DATA)
    answers={r["id"]:r["ground_truth"] for r in load_file(folder,"possible_answer/"+DATA)}
    assert len(answers)==len(raw)==400
    rows=[]
    for r in raw:
        assert len(r["function"])==1 and len(answers[r["id"]])==1
        f=r["function"][0]
        p=f["parameters"]
        keys=p["required"]
        types=[p["properties"][k]["type"] for k in keys]
        if not keys or not set(types)<={"integer","float"}:
            continue
        rows.append(dict(id=r["id"],question=r["question"][0][0]["content"],fn=f["name"],
                         keys=keys,types=types,answer=answers[r["id"]][0]))
    return rows


def prepare(rows,reverse=False):
    # 一个题目可构成多个槽位问题。候选仅来自用户文本，永远不从答案里抽取。
    prompts=[]
    labels=[]
    indices=[]
    for r in rows:
        text=r["question"]
        nums=re.findall(r"[+-]?[0-9]+(?:\.[0-9]+)?",text)
        if not 1<=len(nums)<=8:
            indices.append(([],[]))
            continue
        if reverse:
            nums=nums[::-1]
        candidates=", ".join(f"{a}={n}" for a,n in zip(LETTERS,nums))
        schema=r["fn"]+"("+", ".join(r["keys"])+")"
        group=[]
        for k in r["keys"]:
            group.append(len(prompts))
            prompt=f"Request: {text}\nFunction: {schema}\nChoices: {candidates}\nWhich letter gives {k}?\nAnswer:"
            prompts.append((prompt,len(nums)))
            # 仅书店教材使用训练标签。考试答案只在输出调用后读取。
            if r["id"].isdigit():
                labels.append(nums.index(str(r["answer"][r["fn"]][k][0])))
        indices.append((group,nums))
    return prompts,labels,indices


@torch.no_grad()
def features(net,tok,prompts):
    chunks=[]
    for i in range(0,len(prompts),12):
        texts=[p[0] for p in prompts[i:i+12]]
        enc=tok(texts,return_tensors="pt",padding=True,add_special_tokens=False)
        states=net.model(**enc,use_cache=False).last_hidden_state
        chunks.append(states[torch.arange(len(texts)),enc.attention_mask.sum(1)-1])
    return torch.cat(chunks)


def score(head,rows,inputs,save=False):
    hidden,mask,_,indexes=inputs
    if head is None:
        # 按参数出现顺序抄数字，缺数字就重复最后一个，不学习。
        choices=[min(i,len(nums)-1) for ix,nums in indexes for i in range(len(ix))]
    else:
        with torch.no_grad():
            choices=head(hidden).masked_fill(mask,-torch.inf).argmax(1).tolist()
    count=dict(total=len(rows),submitted=0,correct=0,slots=0,slots_correct=0,
               optional_block=0,no_numbers=0,type_error=0)
    hits=[]
    reasons=[]
    for r,(ix,nums) in zip(rows,indexes):
        expected=r["answer"][r["fn"]]
        args={}
        count["slots"]+=len(r["keys"])
        if not ix:
            count["no_numbers"]+=1
            reasons.append("no_candidate")
            continue
        for j,k,t in zip(ix,r["keys"],r["types"]):
            v=float(nums[choices[j]])
            if t=="integer":
                if not v.is_integer():
                    continue
                v=int(v)
            args[k]=v
            count["slots_correct"]+=int(v in expected[k])
        if len(args)!=len(r["keys"]):
            count["type_error"]+=1
            reasons.append("type_error")
            continue
        count["submitted"]+=1
        generated={r["fn"]:args}
        if any("" not in allowed for k,allowed in expected.items() if k not in args):
            count["optional_block"]+=1
            reasons.append("missing_option")
        elif all(v in expected[k] for k,v in generated[r["fn"]].items()):
            count["correct"]+=1
            hits.append(r["id"])
            reasons.append("ok")
        else:
            reasons.append("wrong_value")
    count["hits"]=hits
    if save:
        count["decisions"]=reasons
    return count


def fit(head,inputs):
    z,mask,target,_=inputs
    generator=torch.Generator().manual_seed(89)
    opt=torch.optim.AdamW(head.parameters(),lr=0.001,weight_decay=0)
    steps=[]
    for _ in range(10):
        for ix in torch.randperm(len(z),generator=generator).split(24):
            loss=F.cross_entropy(head(z[ix]).masked_fill(mask[ix],-torch.inf),target[ix])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            steps.append(round(F.cross_entropy(head(z).masked_fill(mask,-torch.inf),target).item(),6))
    return steps


def main(model,data):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(89)
    for f in ("model.safetensors","tokenizer.json"):
        assert hashlib.sha256((model/f).read_bytes()).hexdigest()==HASHES[f]
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    net=AutoModelForCausalLM.from_pretrained(model,local_files_only=True,dtype=torch.float32,
                                              attn_implementation="eager").eval().requires_grad_(False)
    ids=[tok.encode(" "+k,add_special_tokens=False) for k in LETTERS]
    assert all(len(x)==1 for x in ids)
    original=nn.Linear(576,8,bias=False)
    with torch.no_grad():
        original.weight.copy_(net.lm_head.weight[[x[0] for x in ids]])
    rows={"ordered":bookstore(False,False),"shuffled":bookstore(False,True),
          "easy":bookstore(True,False),"challenge":bookstore(True,True),"bfcl":bfcl(data)}
    rows["reversed"]=rows["challenge"]
    sets={}
    report=dict(torch=str(torch.__version__),transformers=transformers.__version__,
                bfcl_revision=REV,model_revision=LM_REV,source_hashes=HASHES,
                ids=ids,parameters=original.weight.numel(),datasets={},runs={})
    for k,r in rows.items():
        prompts,labels,indices=prepare(r,k=="reversed")
        mask=torch.arange(8)[None,:]>=torch.tensor([n for _,n in prompts])[:,None]
        sets[k]=features(net,tok,prompts),mask,torch.tensor(labels),indices
        report["datasets"][k]=dict(calls=len(r),questions=len(prompts),digest=digest(prompts))
        print(k,report["datasets"][k],flush=True)
    del net
    report["runs"]["position"]=dict(loss=[],tests={
        k:score(None,r,sets[k],k=="bfcl") for k,r in rows.items()})
    for name in ("initial","ordered","shuffled"):
        head=deepcopy(original)
        loss=[] if name=="initial" else fit(head,sets[name])
        tests={k:score(head,r,sets[k],k=="bfcl") for k,r in rows.items()}
        print(name,[x["correct"] for x in tests.values()],flush=True)
        report["runs"][name]=dict(loss=loss,tests=tests)
    report["bfcl_ids"]=[r["id"] for r in rows["bfcl"]]
    return report


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("model","data","out"):
        ap.add_argument(name,type=Path)
    args=ap.parse_args()
    args.out.write_text(json.dumps(main(args.model,args.data),indent=2)+"\n")
