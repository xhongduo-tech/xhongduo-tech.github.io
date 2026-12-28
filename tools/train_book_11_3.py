"""Frozen CLIP and SmolLM2 with a two-token visual prefix. CPU, local files only."""
import argparse
from collections import Counter
from hashlib import sha256
import io
import json
from pathlib import Path
import re

BASE=Path(__file__).resolve().parents[1]/"docs/experiments/11-3"
COLORS="red blue green brown yellow white black".split()
LEXICON=COLORS+"pink gray grey orange purple".split()
MODEL="5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
VQA="f21976c1b29cc26655613395d51c3e301ffd8c29d43ebfc499bde92657dfd933"
SECOND="494a6dfe7e2f0a7fddaee128b5829f597c48e6309e0b1b5ea6f437f2117b376c"
LLAVA="529d576dc4adb73b1a0d5481aacbc8fdfdf5745a8bce83e8360a924cd9e18c52"


def examples(d):
    # Keep only complete records in a fixed prefix of conversation_58k.json.
    raw=(d/"q58").read_bytes()[:3000001]
    assert sha256(raw).hexdigest()==LLAVA
    pairs=json.loads(raw[:raw.rfind(b"\n  },")+4]+b"]")
    choices={color:[] for color in COLORS}
    for pair in pairs:
        turns=pair["conversations"]
        for q,a in zip(turns[::2],turns[1::2]):
            ask=q["value"].replace("<image>","").strip()
            if "color" not in ask.lower():
                continue
            names=[c for c in LEXICON if re.search(r"\b"+c+r"\b",a["value"].lower())]
            if len(names)!=1:
                continue
            c=names[0]
            if c in COLORS and len(choices[c])<16:
                choices[c].append((pair["id"],ask,c))
            break
    rows=[(ident,question,c,"train" if j<12 else "dev")
          for c in COLORS for j,(ident,question,_) in enumerate(choices[c])]
    assert len(rows)==len({r[0] for r in rows})==112
    return rows


def extract(d,clip,out):
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image,ImageOps
    from eval_book_11_2 import make_models
    _,vision=make_models(clip)

    def prepare(im):
        return ImageOps.pad(im.convert("RGB"),(224,224),method=Image.Resampling.BICUBIC,
                            color=(123,117,104))

    train=examples(d)
    pictures=[]
    hashes=[]
    for ident,_,_,_ in train:
        raw=(d/"imgs"/(ident+".jpg")).read_bytes()
        hashes.append(sha256(raw).hexdigest())
        pictures.append(prepare(Image.open(io.BytesIO(raw))))
    digest=sha256((d/"vqa.pq").read_bytes()).hexdigest()
    assert digest in (VQA,SECOND)
    excluded=set()
    if digest==SECOND:
        source=d/"pilot.pq"
        assert sha256(source.read_bytes()).hexdigest()==VQA
        excluded=set(pq.read_table(source,columns=["image_id"])["image_id"].to_pylist())
    test=[]
    votes=[]
    ids=set()
    for group in pq.ParquetFile(d/"vqa.pq").iter_batches(64):
        for row in group.to_pylist():
            label=row["multiple_choice_answer"]
            ident=row["image_id"]
            question=row["question"]
            if ident in ids or ident in excluded or "color" not in question.lower() or label not in COLORS:
                continue
            ids.add(ident)
            assert ident not in {int(r[0]) for r in train}
            pictures.append(prepare(Image.open(io.BytesIO(row["image"]["bytes"]))))
            test.append((str(row["question_id"]),question,label,"test"))
            assert len(row["answers"])==10
            votes.append([sum(item["answer"].lower().strip()==c for item in row["answers"]) for c in COLORS])
    print("n",len(test),Counter(r[2] for r in test))
    # Keep the held-out corpus out of all training batches, even during ONNX inference.
    x=np.concatenate([vision(pictures[a:b]) for a,b in ((0,112),(112,None))])
    with out.open("xb") as f:
        np.savez(f,rows=train+test,x=x,hashes=hashes,votes=votes,corpus=digest)


def learn(file,model,follow):
    import numpy as np
    import torch
    import transformers
    from torch import nn
    from transformers import AutoTokenizer,AutoModelForCausalLM
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    assert sha256((model/"model.safetensors").read_bytes()).hexdigest()==MODEL
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    llm=AutoModelForCausalLM.from_pretrained(model,local_files_only=True,
                                            dtype=torch.float32,attn_implementation="sdpa")
    llm.eval().requires_grad_(False)
    with np.load(file,allow_pickle=False) as z:
        x=torch.from_numpy(z["x"])
        rows=z["rows"].tolist()
        hashes=z["hashes"].tolist()
        votes=z["votes"].tolist()
        corpus=str(z["corpus"]) if "corpus" in z else VQA
    if follow:
        assert corpus==SECOND
    split=lambda name: torch.tensor([i for i,row in enumerate(rows) if row[-1]==name])
    tr,dev,test=map(split,("train","dev","test"))
    y=torch.tensor([COLORS.index(row[2]) for row in rows])
    x=x-x[tr].mean(0)
    x=nn.functional.normalize(x)*512**.5
    ids=[tok.encode(" "+name,add_special_tokens=False) for name in COLORS]
    assert all(len(idlist)==1 for idlist in ids)
    w=llm.get_output_embeddings().weight[[group[0] for group in ids]]
    prompts=[torch.tensor(tok.encode("Question: "+r[1]+"\nAnswer:",add_special_tokens=False)) for r in rows]
    torch.manual_seed(113)
    mlp=nn.Sequential(nn.Linear(512,128),nn.GELU(),nn.Linear(128,2*576))
    optimizer=torch.optim.AdamW(mlp.parameters(),lr=.003,weight_decay=.01)

    def score(batch,images=None):
        tokens=[prompts[j] for j in batch.tolist()]
        text=nn.utils.rnn.pad_sequence(tokens,batch_first=True,padding_value=tok.pad_token_id or 2)
        emb=llm.get_input_embeddings()(text)
        if images is None:
            inputs=emb
            offset=0
        else:
            visual=.1*mlp(x[images]).view(len(batch),2,576)
            if follow:
                lengths=[len(tok.encode("Question: "+rows[j][1],add_special_tokens=False))
                         for j in batch.tolist()]
                inputs=torch.stack([torch.cat([e[:n],v,e[n:]]) for n,v,e in zip(lengths,visual,emb)])
            else:
                inputs=torch.cat([visual,emb],dim=1)
            offset=2
        hidden=llm.model(inputs_embeds=inputs,use_cache=False).last_hidden_state
        # Causal attention and right padding. Select the last actual prompt token.
        selected=hidden[torch.arange(len(batch)),[len(v)-1+offset for v in tokens]]
        return selected@w.T

    @torch.no_grad()
    def check(index,mode="paired"):
        partner=index.roll(1) if mode=="shuffled" else index
        values=torch.cat([score(a,None if mode=="blind" else b)
                          for a,b in zip(index.split(12),partner.split(12))])
        return dict(n=len(index),correct=int((values.argmax(1)==y[index]).sum()),
                    pred=values.argmax(1).tolist())

    epochs=[]
    best=None
    generator=torch.Generator().manual_seed(113)
    for epoch in range(1,41 if corpus==SECOND else 9):
        total=0
        for batch in tr[torch.randperm(len(tr),generator=generator)].split(12):
            loss=nn.functional.cross_entropy(score(batch,batch),y[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            assert mlp[0].weight.grad is not None
            optimizer.step()
            total+=float(loss.detach())*len(batch)
        result=check(dev)
        epochs.append(dict(epoch=epoch,loss=total/len(tr),dev=result))
        print(epoch,epochs[-1]["loss"],result["correct"],flush=True)
        if best is None or result["correct"]>best[0]:
            best=(result["correct"],epoch,{k:v.clone() for k,v in mlp.state_dict().items()})
    mlp.load_state_dict(best[2])
    tests={name:check(test,name) for name in ["blind","paired","shuffled"]}
    prototypes=torch.stack([x[tr][y[tr]==i].mean(0) for i in range(len(COLORS))])
    prototype=(x[test]@nn.functional.normalize(prototypes).T).argmax(1)
    tests["prototype"]=dict(n=len(test),correct=int((prototype==y[test]).sum()),
                            pred=prototype.tolist())
    return dict(corpus=corpus,follow=follow,torch=str(torch.__version__),transformers=transformers.__version__,
                colors=COLORS,params=sum(v.numel() for v in mlp.parameters()),
                images=[(r[0],r[2],r[3],h) for r,h in zip(rows,hashes)],
                epochs=epochs,best=best[1],test_ids=[rows[j][0] for j in test],
                gold=y[test].tolist(),votes=votes,tests=tests)


def report(data):
    assert data["params"]==513*128+129*1152
    chosen=max(data["epochs"],key=lambda r:r["dev"]["correct"])
    assert data["best"]==chosen["epoch"]
    gold=data["gold"]
    n=len(gold)
    assert n==len(set(data["test_ids"]))==len(data["votes"])
    print("epoch",data["best"],"params",data["params"],"test",n,Counter(gold))
    for name,row in data["tests"].items():
        assert len(row["pred"])==n
        correct=sum(a==b for a,b in zip(gold,row["pred"]))
        assert correct==row["correct"]
        # Exact color strings only. Leave each of the ten voters out once.
        hits=[pair[j] for pair,j in zip(data["votes"],row["pred"])]
        scores=[(c*min(1,(c-1)/3)+(10-c)*min(1,c/3))/10 for c in hits]
        print(name,correct,round(100*correct/n,2),round(sum(scores)*100/n,2),Counter(row["pred"]))
    pair=data["tests"]["paired"]["pred"]
    blind=data["tests"]["blind"]["pred"]
    print("fixed",sum(p==g and b!=g for g,p,b in zip(gold,pair,blind)),
          "lost",sum(p!=g and b==g for g,p,b in zip(gold,pair,blind)))
    shuffled=data["tests"]["shuffled"]["pred"]
    changes=Counter("unchanged" if p==s else "fixed" if p==g else "lost" if s==g
                    else "both_wrong" for p,s,g in zip(pair,shuffled,gold,strict=True))
    assert changes["fixed"]-changes["lost"]==data["tests"]["paired"]["correct"]-data["tests"]["shuffled"]["correct"]
    print("shuffled to paired",dict(changes))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path)
    p.add_argument("--list",action="store_true")
    p.add_argument("--clip",type=Path)
    p.add_argument("--features",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--follow",action="store_true")
    args=p.parse_args()
    if args.list and args.data:
        print("\n".join(r[0] for r in examples(args.data)))
    elif args.data and args.clip and args.features:
        extract(args.data,args.clip,args.features)
    elif args.features and args.model and args.out:
        if args.out.exists():p.error("use a new --out")
        measured=learn(args.features,args.model,args.follow)
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(measured,f,indent=2)
            f.write("\n")
        report(measured)
    elif any(vars(args).values()):p.error("incomplete stage options")
    else:
        for name in ("pilot","prefix","later"):
            print(name)
            report(json.loads((BASE/(name+".json")).read_text()))
