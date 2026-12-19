"""15.4.4: 120 synthetic questions plus a version update, using chapter 10.3's BGE and BM25."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from eval_book_10_3 import (ALIASES, BGE, CHECK, GOODS, HOURS, REGIONS, SHOPS,
                            Passage, corpus, key, resolve, sparse_index)

import numpy as np
import onnxruntime as ort
import tokenizers


def questions():
    for i,region in enumerate(REGIONS):
        for j in (0,1):
            k=(i+j)%len(GOODS)
            shop=(3*i+j)%9
            noun=(ALIASES if j else GOODS)[k]
            suffix="打烊了，还能替我留多久？" if i%2 else "闭店后保留几小时？"
            # 每份资料两段，先地区、再门店、品类、版次。首版索引从零开始。
            gold=(((i*10+shop)*5+k)*4+3)*2+1
            yield region+SHOPS[shop]+"的"+noun+"，"+suffix,"public",gold,HOURS[(5*i+shop+3*k)%6]
    for i in range(10):
        yield REGIONS[i]+SHOPS[9]+"的教材，闭店后保留几小时？","restricted",None,None
        yield "星河区"+SHOPS[i]+"的教材，闭店后保留几小时？","unknown",None,None


def parse(source):
    # 每份虚构通知独立序列化为带标题的两段文本。保留标题元数据，逐段拆回。
    blocks=[]
    for a,b in zip(source[::2],source[1::2],strict=True):
        assert a.title==b.title
        raw=a.title+"\n"+a.text+"\n"+b.text
        title,*parts=raw.splitlines()
        assert len(parts)==2
        region,shop,goods=resolve(title)
        revision=int(re.search(r"第(\d+)版",title)[1])
        for j,text in enumerate(parts,1):
            m=re.search(r"保留(\d+)小时",text)
            blocks.append(Passage(region,shop,goods,revision,j,text,int(m[1]) if m else None))
    assert blocks==source
    return blocks


def encoder(folder):
    for name,digest in CHECK.items():
        assert sha256((folder/name).read_bytes()).hexdigest()==digest
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    opt.inter_op_num_threads=1
    session=ort.InferenceSession(str(folder/"model_quantized.onnx"),opt,providers=["CPUExecutionProvider"])
    tok=tokenizers.Tokenizer.from_file(str(folder/"tokenizer.json"))
    tok.enable_padding(pad_id=0,pad_token="[PAD]")
    def embed(texts):
        output=[]
        for i in range(0,len(texts),32):
            batch=tok.encode_batch(texts[i:i+32])
            feeds={name:np.array([getattr(b,k) for b in batch],dtype=np.int64)
                   for name,k in (("input_ids","ids"),("token_type_ids","type_ids"),("attention_mask","attention_mask"))}
            vectors=session.run(None,feeds)[0][:,0].copy()
            output.append(vectors/np.linalg.norm(vectors,axis=1,keepdims=True))
        return np.vstack(output)
    return embed


def text(p):
    return p.title+" "+p.text


def engine(blocks,vectors,updated=False):
    # 当前公开视图。只把授权且生效的段放入可检索集合，更新后重建稀疏统计。
    visible=[i for i,p in enumerate(blocks)
             if p.shop!=SHOPS[9] and (p.revision==4 and not (updated and i in (6,7)) or p.revision==5)]
    assert len(visible)==4500
    bm=sparse_index([text(blocks[i]) for i in visible])
    matrix=vectors[visible]
    def search(task,u):
        q,kind,gold,hours=task
        def top(scores):
            return [visible[i] for i in np.argsort(-scores,kind="stable")[:20]]
        sparse=top(bm(q))
        dense=top(matrix@u)
        total=Counter()
        for ids in (sparse,dense):
            for rank,idx in enumerate(ids,1):
                total[idx]+=1/(60+rank)
        fusion=sorted(total,key=lambda i:(-total[i],i))[:20]
        region,shop,goods=resolve(q)
        def bonus(i):
            p=blocks[i]
            return int(p.region==region)+int(p.shop==shop)+int(p.goods==goods)+int(p.part==2)
        order=sorted(fusion,key=bonus,reverse=True)
        assert all(blocks[j].shop!=SHOPS[9] for j in sparse+dense)
        picked=order[0] if bonus(order[0])==4 else None
        answer=None
        if picked is not None:
            answer=f"保留{blocks[picked].hours}小时 [{key(picked)}]"
        want=f"保留{hours}小时 [{key(gold)}]" if gold is not None else None
        return dict(q=q,kind=kind,gold=gold,expected=want,answer=answer,correct=answer==want,
                    **{name:ids for name,ids in (("sparse",sparse),("dense",dense),
                                                 ("fusion",fusion),("rerank",order))})
    return search


def run(folder):
    tasks=list(questions())
    assert len(set(q[0] for q in tasks))==len(tasks)==120
    blocks=parse(corpus())
    extra=parse([Passage(REGIONS[0],SHOPS[0],GOODS[0],5,1,"领取时出示订单号，核对书名与版次。",None),
                 Passage(REGIONS[0],SHOPS[0],GOODS[0],5,2,"闭店后保留48小时，逾期解除锁定。",48)])
    embed=encoder(folder)
    matrix=embed([text(b) for b in blocks])
    u=embed([q[0] for q in tasks])
    search=engine(blocks,matrix)
    rows=[search(q,t) for q,t in zip(tasks,u,strict=True)]
    next_search=engine(blocks+extra,np.vstack([matrix,embed([text(b) for b in extra])]),updated=True)
    after=next_search((tasks[0][0],"public",20001,48),u[0])
    assert not any(i in after[k] for k in ("sparse","dense") for i in (6,7))
    for k in ("sparse","dense","fusion","rerank"):
        print(k,[sum(r["gold"] in r[k][:n] for r in rows[:100]) for n in (1,5,20)])
    print(sum(r["correct"] for r in rows),rows[0]["answer"],after["answer"])
    return dict(revision=BGE,onnxruntime=ort.__version__,numpy=np.__version__,
                tokenizers=tokenizers.__version__,rows=rows,after=after)


if __name__=="__main__":
    if len(sys.argv)!=3:
        raise SystemExit("python tools/retrieve_book_15_4.py bge_folder out.json")
    with Path(sys.argv[2]).open("x") as f:
        json.dump(run(Path(sys.argv[1])),f,ensure_ascii=False)
        f.write("\n")
