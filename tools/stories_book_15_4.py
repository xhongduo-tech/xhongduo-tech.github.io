"""15.4.1: a short CPU run on two 1 MiB ranges of TinyStories, never loads model files."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import torch
from train_book_5_8 import Config, GPT, ce, optimizer, schedule

VERSION="f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
DIGESTS={"train":"1c00f67921651ecf58c88044983fa9fe93ce4b3a372d2633bfc1d1de9dd3710a",
         "valid":"ae55d9eb37d0e99c6e1051dbeb212f51b6c1d2d98858fccd81f5676bee92a4e7"}
BATCH=4
T=128
STEPS=240
SEED=1541


def prepare(folder):
    splits={}
    for name,digest in DIGESTS.items():
        raw=(folder/f"{name}.txt").read_bytes()
        assert len(raw)==1048576 and sha256(raw).hexdigest()==digest
        # 抛弃两个边缘片段，保留内部非空故事的首次出现。
        parts=raw.split(b"<|endoftext|>")[1:-1]
        splits[name]=list(dict.fromkeys(v.strip() for v in parts if v.strip()))
    dev=set(splits["valid"])
    splits["train"]=[v for v in splits["train"] if v not in dev]
    splits["repeat"]=splits["train"][:8]
    streams={k:torch.tensor(list(b"\n\n".join(v)),dtype=torch.long) for k,v in splits.items()}
    sizes={k:dict(stories=len(splits[k]),bytes=t.numel()) for k,t in streams.items()}
    return streams,sizes


@torch.no_grad()
def validation(model,valid):
    model.eval()
    logits,_=model(valid[:32*T].reshape(32,T))
    return float(ce(logits,valid[1:32*T+1].reshape(32,T)))


def one(streams,width,peak,subset):
    cfg=Config(width=width,heads=width//64,kv=2,layers=13,context=T,dropout=0.,modern=True)
    torch.manual_seed(SEED)
    net=GPT(cfg)
    opt=optimizer(net,peak)
    rng=torch.Generator().manual_seed(SEED+1)
    record=[]
    series=streams[subset]
    for step in range(STEPS+1):
        if step:
            net.train()
            rate=schedule(step,STEPS,peak,20)
            for group in opt.param_groups:
                group["lr"]=rate
            start=torch.randint(len(series)-T,(BATCH,1),generator=rng)
            windows=series[start+torch.arange(T+1)]
            opt.zero_grad(set_to_none=True)
            loss=ce(net(windows[:,:-1])[0],windows[:,1:])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        if step%40==0:
            row=dict(step=step,dev=validation(net,streams["valid"]))
            if step:
                row.update(lr=rate,last_batch_before_update=loss.item())
            print(width,peak,subset,row,flush=True)
            record.append(row)
    prompt=b"Once upon a time,"
    sample=net.generate(prompt,80,temp=.8,seed=0)
    return dict(config=asdict(cfg),parameters=sum(p.numel() for p in net.parameters()),peak=peak,
                subset=subset,history=record,prompt=prompt.decode(),sample=sample.decode(errors="replace"),
                sample_hex=sample.hex())


if __name__=="__main__":
    if len(sys.argv)!=3:
        raise SystemExit("python tools/stories_book_15_4.py folder output.json")
    torch.set_num_threads(1)
    streams,sizes=prepare(Path(sys.argv[1]))
    result=dict(python=platform.python_version(),torch=str(torch.__version__),seed=SEED,
                dataset_version=VERSION,digests=DIGESTS,sizes=sizes,tokens=BATCH*T*STEPS,runs=[])
    with Path(sys.argv[2]).open("x") as dest:
        grid=[(w,p,"train") for w in (128,384) for p in (.0003,.001)]
        for plan in grid+[(128,.001,"repeat")]:
            result["runs"].append(one(streams,*plan))
            dest.seek(0)
            json.dump(result,dest,indent=2)
            dest.write("\n")
            dest.truncate()
            dest.flush()
