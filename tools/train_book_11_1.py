"""Small ViT from random weights. Train eight fixed configurations/runs on CIFAR-10.
Default rechecks a bundled report with the standard library. --data requires PyTorch.
"""
import argparse
from hashlib import sha256,md5
import json
from pathlib import Path
import statistics
import tarfile
import time

BASE=Path(__file__).resolve().parents[1]/"docs/experiments/11-1"
MD5="c32a1d4ab5d03f1284b67883e8d87530"
SEEDS=(11,12)
CONFIGS=((8,False),(8,True),(4,False),(4,True))
EPOCHS=6
WIDTH=32


def batches(archive,test=False):
    names=["test_batch.bin"] if test else [f"data_batch_{i}.bin" for i in range(1,6)]
    with tarfile.open(archive,"r:gz") as tf:
        for name in names:
            with tf.extractfile("cifar-10-batches-bin/"+name) as f:
                raw=f.read()
            assert len(raw)==3073*10000
            yield raw


def split(archive,test=False):
    import torch
    # Read binary records in original order. No pickle or archive extraction to disk.
    data=torch.cat([torch.frombuffer(bytearray(b),dtype=torch.uint8).view(-1,3073)
                    for b in batches(archive,test)])
    ids=[torch.where(data[:,0]==i)[0] for i in range(10)]
    def take(start,n):
        idx=torch.stack([v[start:start+n] for v in ids]).T.flatten()
        x=data[idx,1:].float().reshape(-1,3,32,32)/127.5-1
        return x,data[idx,0].long()
    if test:
        return take(0,100)
    return take(0,400),take(400,100)


def construct(p,use_pos):
    import torch
    from torch import nn
    d=WIDTH
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.ln1=nn.LayerNorm(d)
            self.qkv=nn.Linear(d,3*d)
            self.out=nn.Linear(d,d)
            self.ff=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
        def forward(self,x):
            b,n,_=x.shape
            q,k,v=self.qkv(self.ln1(x)).reshape(b,n,3,4,d//4).permute(2,0,3,1,4)
            a=((q@k.transpose(-2,-1))/(d//4)**.5).softmax(-1)
            x=x+self.out((a@v).transpose(1,2).reshape(b,n,d))
            return x+self.ff(x)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection=nn.Linear(3*p*p,d)
            self.cls=nn.Parameter(torch.randn(1,1,d)*.02)
            self.blocks=nn.Sequential(Block(),Block(),nn.LayerNorm(d))
            self.head=nn.Linear(d,10)
            side=32//p
            # x and y each receive 8 sine/cosine pairs. No learnable position weights.
            coords=torch.arange(side).float()
            freq=10000**(-torch.arange(8).float()/8)
            a=coords[:,None]*freq[None,:]
            table=torch.cat([a.sin(),a.cos()],-1)
            pos=torch.cat([table[:,None].expand(-1,side,-1),
                           table[None,:].expand(side,-1,-1)],-1).reshape(1,-1,d)
            self.register_buffer("pos",pos*(0.25 if use_pos else 0.))
        def encode(self,x,reverse=False):
            b=x.shape[0]
            patches=x.unfold(2,p,p).unfold(3,p,p).permute(0,2,3,1,4,5).reshape(b,-1,3*p*p)
            tokens=self.projection(patches)
            if reverse:
                tokens=tokens.flip(1)
            return self.blocks(torch.cat((self.cls.expand(b,-1,-1),tokens+self.pos),1))[:,0]
        def forward(self,x,reverse=False):
            return self.head(self.encode(x,reverse))
    return Net()


def score(y,guess):
    import torch
    cm=torch.bincount(10*y+guess,minlength=100).reshape(10,10)
    return {"correct":int(cm.diag().sum()),"n":len(y),"matrix":cm.tolist()}


def evaluate(net,x,y):
    import torch
    with torch.no_grad():
        output=torch.cat([net(xs) for xs in x.split(100)])
        return score(y,output.argmax(1))


def experiment(train,valid,p,use_pos,seed,*,fresh=False):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    rng=torch.Generator().manual_seed(seed+100)
    net=construct(p,use_pos)
    optim=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    x,y=train
    width = 4000 if fresh else len(x)
    if fresh and len(x)<EPOCHS*width:
        raise ValueError("每轮换新训练记录需要至少 24000 条")
    history=[]
    start=time.perf_counter()
    for epoch in range(1,EPOCHS+1):
        total=0.
        net.train()
        order=torch.randperm(width,generator=rng)
        if fresh:
            order += (epoch-1)*width
        for index in order.split(64):
            loss=F.cross_entropy(net(x[index]),y[index])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            total+=float(loss.detach())*len(index)
        net.eval()
        result=evaluate(net,*valid)
        history.append(dict(epoch=epoch,train_loss=total/width,val=result["correct"]))
        print(seed,p,use_pos,epoch,result["correct"],round(time.perf_counter()-start,1),flush=True)
    elapsed=round(time.perf_counter()-start,3)
    with torch.no_grad():
        a=valid[0][:100]
        normal,reverse=net(a),net(a,True)
        changed=int((normal.argmax(1)!=reverse.argmax(1)).sum())
        diff=float((normal-reverse).abs().max())
        if not use_pos:
            assert diff<1e-4
    return net,dict(seed=seed,patch=p,position=use_pos,params=sum(t.numel() for t in net.parameters()),
                    history=history,validation=result,seconds=elapsed,
                    reversed_changed=changed,reversed_max_logit_diff=diff)


def probe(net,train,test):
    import torch
    import torch.nn.functional as F
    x,y=train
    query,truth=test
    with torch.no_grad():
        feats=torch.cat([net.encode(batch) for batch in x.split(100)])
        target=torch.cat([net.encode(batch) for batch in query.split(100)])
        sims=F.normalize(target)@F.normalize(feats).T
        knn=y[sims.topk(5,1).indices]
        winners=F.one_hot(knn,10).sum(1).argmax(1)
    torch.manual_seed(42)
    linear=torch.nn.Linear(WIDTH,10)
    optim=torch.optim.AdamW(linear.parameters(),lr=.02)
    for _ in range(80):
        loss=F.cross_entropy(linear(feats),y)
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
    return dict(knn5=score(truth,winners),linear=score(truth,linear(target).argmax(1)))


def choose(rows):
    def accuracy(config):
        return sum(r["validation"]["correct"] for r in rows if (r["patch"],r["position"])==config)
    return max(CONFIGS,key=accuracy)


def run(path):
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    raw=path.read_bytes()
    assert md5(raw).hexdigest()==MD5
    digest=sha256(raw).hexdigest()
    del raw
    train,valid=split(path)
    rows=[]
    models={}
    for config in CONFIGS:
        for seed in SEEDS:
            net,row=experiment(train,valid,*config,seed)
            rows.append(row)
            models[config,seed]=net
    chosen=choose(rows)
    test=split(path,True)
    final=[]
    for seed in SEEDS:
        net=models[chosen,seed]
        final.append(dict(seed=seed,direct=evaluate(net,*test),**probe(net,train,test)))
    return dict(torch=str(torch.__version__),source=digest,runs=rows,chosen=list(chosen),test=final)


def report(data):
    def check(row):
        matrix=row["matrix"]
        assert len(matrix)==10 and all(len(r)==10 and sum(r)==100 for r in matrix)
        assert row["correct"]==sum(r[j] for j,r in enumerate(matrix)) and row["n"]==1000
    runs=data["runs"]
    assert tuple(data["chosen"])==choose(runs)
    assert len(runs)==len(CONFIGS)*len(SEEDS)
    for p,use_pos in CONFIGS:
        group=[r for r in runs if (r["patch"],r["position"])==(p,use_pos)]
        assert [r["seed"] for r in group]==list(SEEDS)
        for r in group:
            check(r["validation"])
            assert r["params"]==(3*p*p+1)*WIDTH+32+2*8544+64+330
            assert len(r["history"])==EPOCHS and r["history"][-1]["val"]==r["validation"]["correct"]
            if not use_pos:
                assert r["reversed_max_logit_diff"]<1e-4
        print(p,use_pos,r["params"],[a["validation"]["correct"] for a in group],
              statistics.mean(a["validation"]["correct"] for a in group),
              "changed",[a["reversed_changed"] for a in group])
    assert [t["seed"] for t in data["test"]]==list(SEEDS)
    print("chosen",data["chosen"])
    for sample in data["test"]:
        for metric in ("direct","knn5","linear"):
            check(sample[metric])
            print(sample["seed"],metric,sample[metric]["correct"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.data:
        if not args.out or args.out.exists():
            parser.error("new --out path required")
        result=run(args.data)
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(result,f,indent=2)
            f.write("\n")
    else:
        result=json.loads((BASE/"metrics.json").read_text())
    report(result)
