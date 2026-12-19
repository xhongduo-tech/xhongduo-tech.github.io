"""Finite-population calibration of a frozen dense retriever on chapter 10.3's mock shops."""
from pathlib import Path
import json
import argparse
from collections import Counter
from hashlib import sha256
import random
import math
from eval_book_10_3 import REGIONS,SHOPS,GOODS,ALIASES,BGE,CHECK,corpus,key,resolve

ROOT=Path(__file__).resolve().parents[1]
SEED=1015
LEVELS=(80,90,95,99)
SCALE=1_000_000
RECORD=ROOT/"docs/experiments/10-15/calibration.json"


def public():
    blocks=corpus()
    return [(key(i),p) for i,p in enumerate(blocks) if p.shop!=SHOPS[9] and p.revision==4]


def tasks(visible):
    # One class per store and category. The first half of each pair is non-evidence.
    pool=[j for j,(_,p) in enumerate(visible) if p.part==2]
    assert len(pool)==2250
    random.Random(SEED).shuffle(pool)
    for split,ids,style in [
        ("cal",pool[:499],"formal"),
        ("test",pool[499:999],"formal"),
        ("shift",pool[499:999],"casual"),
        ("recal",pool[999:1498],"casual")]:
        for j in ids:
            p=visible[j][1]
            if style=="formal":
                q=p.region+p.shop+"的"+p.goods+"，闭店后保留几小时？"
            else:
                q=p.region+p.shop+"的"+ALIASES[GOODS.index(p.goods)]+"，打烊了，还能替我留多久？"
            yield split,q,j
    for i in range(25):
        yield "unknown","星河区"+SHOPS[i%9]+"的"+GOODS[i//9]+"，闭店后保留几小时？",None
        yield "private",REGIONS[i]+SHOPS[9]+"的教材，闭店后保留几小时？",None


def threshold(scores,percent):
    j=(percent*(len(scores)+1)+99)//100
    return sorted(scores)[j-1] if j<=len(scores) else math.inf


def measure(folder,requests,visible):
    import numpy as np
    import onnxruntime as ort
    import tokenizers
    for name,expected in CHECK.items():
        assert sha256((folder/name).read_bytes()).hexdigest()==expected
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    options.inter_op_num_threads=1
    session=ort.InferenceSession(str(folder/"model_quantized.onnx"),options,
                                 providers=["CPUExecutionProvider"])
    tokenizer=tokenizers.Tokenizer.from_file(str(folder/"tokenizer.json"))
    tokenizer.enable_padding(pad_id=0,pad_token="[PAD]")

    def encode(texts,batch_size):
        rows=[]
        for i in range(0,len(texts),batch_size):
            batch=tokenizer.encode_batch(texts[i:i+batch_size])
            feed={k:np.array([getattr(seq,field) for seq in batch],dtype=np.int64)
                  for k,field in (("input_ids","ids"),("token_type_ids","type_ids"),
                                  ("attention_mask","attention_mask"))}
            row=session.run(None,feed)[0][:,0].copy()
            rows.append(row/np.linalg.norm(row,axis=1,keepdims=True))
        return np.vstack(rows)
    bank=encode([p.title+" "+p.text for _,p in visible],32)
    print("frozen index",bank.shape,flush=True)
    gaps=[]
    rows=[]
    for group,q,gold in requests:
        # No query shares a quantization batch with calibration or test neighbors.
        vector=encode([q],1)[0]
        scores=np.rint((bank@vector)*SCALE).astype(np.int32)
        order=np.argsort(-scores,kind="stable")
        gap=scores[order[0]]-scores[order]
        rank=None if gold is None else int(np.flatnonzero(order==gold)[0])+1
        rows.append(dict(group=group,q=q,gold=gold,rank=rank,
                         target=None if not rank else int(gap[rank-1]),
                         first=order[:3].tolist(),best=int(scores[order[0]]),second=int(gap[1])))
        gaps.append(gap)
        if len(rows)%500==0: print("queries",len(rows),flush=True)
    return rows,gaps,[np.__version__,ort.__version__,tokenizers.__version__]


def run(folder):
    import numpy as np
    visible=public()
    rows,gaps,stack=measure(folder,list(tasks(visible)),visible)
    thresholds=sorted(set(threshold([r["target"] for r in rows if r["group"]==label],level)
                          for label in ("cal","recal") for level in LEVELS))
    for row,gap in zip(rows,gaps):
        row["sizes"]=np.searchsorted(gap,thresholds,side="right").tolist()
    return dict(seed=SEED,revision=BGE,stack=stack,
                docs=len(visible),scale=SCALE,thresholds=thresholds,rows=rows)


def report(data):
    rows=data["rows"]
    assert data["seed"]==SEED and data["revision"]==BGE and data["scale"]==SCALE
    visible=public()
    assert len(visible)==data["docs"]==4500
    for r,task in zip(rows,tasks(visible),strict=True):
        assert (r["group"],r["q"],r["gold"])==task
        assert len(set(r["first"]))==3 and r["sizes"]==sorted(r["sizes"])
        if r["rank"] and r["rank"]<=3:
            assert r["first"][r["rank"]-1]==r["gold"]
        for limit,size in zip(data["thresholds"],r["sizes"],strict=True):
            assert (r["second"]>limit)==(size==1)
            if r["rank"]:assert (r["rank"]<=size)==(r["target"]<=limit)
    def group(name):
        return [r for r in rows if r["group"]==name]
    assert not set(r["gold"] for r in group("cal")) & set(r["gold"] for r in group("test"))
    assert not set(r["gold"] for r in group("recal")) & set(r["gold"] for r in group("shift"))
    assert [r["gold"] for r in group("test")]==[r["gold"] for r in group("shift")]
    print("stack",data["stack"],"rows",Counter(r["group"] for r in rows))
    for calibration,target in [("cal","test"),("cal","shift"),("recal","shift")]:
        cal=group(calibration)
        test=group(target)
        for level in LEVELS:
            k=threshold([r["rank"] for r in cal],level)
            limit=threshold([r["target"] for r in cal],level)
            keyidx=data["thresholds"].index(limit)
            sizes=[r["sizes"][keyidx] for r in test]
            pairs=list(zip(test,sizes))
            print(calibration,target,level,"K",k,sum(r["rank"]<=k for r in test),
                  "limit",limit,"covered",sum(r["rank"]<=n for r,n in pairs),
                  "rows",sum(sizes),"max",max(sizes),"only",
                  sum(r["rank"]==1 and n==1 for r,n in pairs),sizes.count(1),
                  "cut3",sum(r["rank"]<=min(3,n) for r,n in pairs),
                  "defer3",sum(n>3 for n in sizes))
    tau=threshold([r["target"] for r in group("cal")],90)
    for name in ("test","shift","unknown","private"):
        checks=Counter()
        for r in group(name):
            region,shop,item=resolve(r["q"])
            matches=[j for j in r["first"] if
                     (visible[j][1].region,visible[j][1].shop,visible[j][1].goods,visible[j][1].part)
                     ==(region,shop,item,2)]
            checks["singleton"]+=int(r["second"]>tau)
            checks["accepted_by_key"]+=bool(matches)
            checks["wrong_key"]+=bool(matches) and matches[0]!=r["gold"]
            checks["top"]+=r["rank"]==1
        print(name,dict(checks))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.model:
        if not args.out or args.out.exists():parser.error("use a new --out")
        data=run(args.model)
        report(data)
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(data,f,ensure_ascii=False,separators=(",",":"))
            f.write("\n")
    elif args.out:parser.error("--out requires --model")
    else:report(json.loads(RECORD.read_text()))
