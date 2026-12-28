"""Optional follow-up to train_book_11_1. Same validation IDs, 49k training samples,
one seed, separately held-out 9k test samples for the selected model.
"""
import argparse
import json
from pathlib import Path
from hashlib import sha256
from train_book_11_1 import BASE,CONFIGS,EPOCHS,SEEDS,batches,experiment,evaluate,split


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


def measure(path,*,fresh=False):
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
    if fresh:
        # 全部配置都用相同的 6 组新记录，每组 4000 个位置的标签顺序相同。
        for y in train[1][:4000*EPOCHS].split(4000):
            assert torch.equal(y,train[1][:4000])
        for p,pos in CONFIGS:
            for seed in SEEDS:
                _,row=experiment(train,valid,p,pos,seed,fresh=True)
                del row["seconds"]
                runs.append(row)
        return dict(torch=str(torch.__version__),source=source,runs=runs,
                    records=4000*EPOCHS,steps=63*EPOCHS)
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


def report_fresh(data):
    small=json.loads((BASE/"metrics.json").read_text())
    assert small["source"]==data["source"]
    assert (data["records"],data["steps"])==(24000,378)
    same_start=True
    for old,new in zip(small["runs"],data["runs"],strict=True):
        assert all(old[k]==new[k] for k in ("seed","patch","position","params"))
        # 首轮使用同一批记录，后五轮保留批大小、类序列和更新步数。
        same_start &= old["history"][0]==new["history"][0]
        assert len(new["history"])==EPOCHS
        valid=new["validation"]
        assert valid["correct"]==new["history"][-1]["val"]==sum(r[i] for i,r in enumerate(valid["matrix"]))
        print(new["seed"],new["patch"],new["position"],old["validation"]["correct"],valid["correct"])
    print("八组首轮与存档完全一致",same_start)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path)
    p.add_argument("--out",type=Path)
    p.add_argument("--fresh",action="store_true",help="每轮更换 4000 条，固定 378 步；默认只重放归档")
    args=p.parse_args()
    if args.data:
        if not args.out or args.out.exists():
            p.error("supply new --out")
        data=measure(args.data,fresh=args.fresh)
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
    else:
        if args.out:
            p.error("--out requires --data")
        data=json.loads((BASE/("fresh.json" if args.fresh else "scale.json")).read_text())
    if args.fresh:
        report_fresh(data)
    else:
        report(data)
