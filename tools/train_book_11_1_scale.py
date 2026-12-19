"""Optional follow-up to train_book_11_1. Same validation IDs, 49k training samples,
one seed, separately held-out 9k test samples for the selected model.
"""
import argparse
import json
from pathlib import Path
from hashlib import sha256
from train_book_11_1 import BASE,CONFIGS,EPOCHS,batches,experiment,evaluate,split


def full(archive,test):
    import torch
    data=torch.cat([torch.frombuffer(bytearray(b),dtype=torch.uint8).view(-1,3073)
                    for b in batches(archive,test)])
    ids=torch.stack([torch.where(data[:,0]==i)[0] for i in range(10)]).T.flatten()
    idx=ids[1000:] if test else torch.cat((ids[:4000],ids[5000:]))
    assert len(idx)==(9000 if test else 49000)
    values=torch.empty(len(idx),3,32,32)
    for out,chunk in zip(values.split(1000),idx.split(1000),strict=True):
        out.copy_(data[chunk,1:].reshape(-1,3,32,32))
        out.div_(127.5).sub_(1)
    return values,data[idx,0].long()


def measure(path):
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    source=sha256(path.read_bytes()).hexdigest()
    assert source==json.loads((BASE/"metrics.json").read_text())["source"]
    small,valid=split(path)
    train=full(path,False)
    assert all(torch.equal(a,b[:4000]) for a,b in zip(small,train))
    del small
    runs=[]
    models=[]
    for p,pos in CONFIGS:
        net,row=experiment(train,valid,p,pos,11)
        models.append(net)
        runs.append(row)
    del train
    chosen=max(range(len(runs)),key=lambda i:runs[i]["validation"]["correct"])
    test=evaluate(models[chosen],*full(path,True))
    return dict(torch=str(torch.__version__),source=source,runs=runs,chosen=list(CONFIGS[chosen]),test=test)


def report(data):
    small=json.loads((BASE/"metrics.json").read_text())
    assert small["source"]==data["source"]
    for i,(record,config) in enumerate(zip(data["runs"],CONFIGS,strict=True)):
        a=small["runs"][2*i]
        assert (record["patch"],record["position"])==config and record["seed"]==a["seed"]==11
        result=record["validation"]
        assert len(record["history"])==EPOCHS and record["history"][-1]["val"]==result["correct"]
        assert result["correct"]==sum(r[i] for i,r in enumerate(result["matrix"]))
        print(config,a["validation"]["correct"],result["correct"],record["seconds"])
    chosen=max(range(len(CONFIGS)),key=lambda i:data["runs"][i]["validation"]["correct"])
    assert list(CONFIGS[chosen])==data["chosen"]
    test=data["test"]
    assert test["n"]==9000 and all(sum(r)==900 for r in test["matrix"])
    assert test["correct"]==sum(r[i] for i,r in enumerate(test["matrix"]))
    print(data["chosen"],test["correct"],test["n"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.data:
        if not args.out or args.out.exists():
            p.error("supply new --out")
        data=measure(args.data)
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
    else:
        data=json.loads((BASE/"scale.json").read_text())
    report(data)
