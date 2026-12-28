"""Conditional 8x8 bar charts. Train diffusion and flow from scratch, then count all outputs."""
from pathlib import Path
from collections import Counter
import argparse
import json
import statistics
import time

ROOT=Path(__file__).resolve().parents[1]/"docs/experiments/11-4"
N=420
STEPS=64
UPDATES=4000
SCALES=(0,1,2,5)


def chart(top,bottom):
    return tuple(int((r in (1,2) and c<top) or (r in (5,6) and c<bottom))
                 for r in range(8) for c in range(8))


def law():
    return {(a,b):chart(a,b) for a in range(1,8) for b in range(1,8) if a!=b}


def accepted_conditions():
    return {format(int("".join(map(str, bits)), 2), "016x"): int(a>b)
            for (a,b), bits in law().items()}


def measure():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import math
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    patterns=law()
    signal=torch.tensor(list(patterns.values()),dtype=torch.float32)*2-1
    labels=torch.tensor([int(a>b) for a,b in patterns])
    end=torch.linspace(0.,1.,STEPS+1,dtype=torch.float64)
    curve=torch.cos((end+.008)/1.008*math.pi/2)**2
    beta=(1-curve[1:]/curve[:-1]).clamp(max=.999)
    ab=torch.cat([torch.ones(1,dtype=torch.float64),torch.cumprod(1-beta,dim=0)]).float()
    freq=math.pi*torch.arange(1,9).float()
    assert 0<ab[-1]<.00001

    class Predictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.body=nn.Sequential(nn.Linear(64+16+3,128),nn.SiLU(),
                                    nn.Linear(128,128),nn.SiLU(),nn.Linear(128,64))

        def forward(self,x,t,y):
            angles=t[:,None]*freq
            onehot=F.one_hot(y,3).float()
            return self.body(torch.cat([x,angles.sin(),angles.cos(),onehot],dim=1))

    def fit(kind):
        torch.manual_seed(114)
        model=Predictor()
        optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        records=[]
        running=0.
        for i in range(UPDATES):
            idx=torch.randint(len(labels),(128,))
            clean=signal[idx]
            condition=labels[idx].masked_fill(torch.rand(len(idx))<.15,2)
            noise=torch.randn_like(clean)
            if kind!="flow":
                time_index=torch.randint(1,STEPS+1,(len(idx),))
                angle=ab[time_index,None]
                time_point=time_index/STEPS
                sample=angle.sqrt()*clean+(1-angle).sqrt()*noise
                target=noise if kind=="diffusion" else angle.sqrt()*noise-(1-angle).sqrt()*clean
            else:
                time_point=torch.rand(len(idx))
                sample=clean*time_point[:,None]+noise*(1-time_point[:,None])
                target=clean-noise
            loss=F.mse_loss(model(sample,time_point,condition),target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running+=float(loss.detach())
            if (i+1)%500==0:
                records.append(running/500)
                running=0.
        print(kind,records,flush=True)
        return model.eval(),records

    diffusion,dloss=fit("diffusion")
    vnet,vloss=fit("velocity")
    flow,floss=fit("flow")
    y=torch.arange(N)%2
    initial=torch.randn(N,64,generator=torch.Generator().manual_seed(1141))
    cond=torch.cat([y,torch.full_like(y,2)])

    @torch.no_grad()
    def sample(kind,k,scale):
        gen=torch.Generator().manual_seed(1142)
        x=initial.clone()
        net=flow if kind=="flow" else (vnet if kind=="vddim" else diffusion)
        for step in range(k):
            t=STEPS-step*(STEPS//k)
            prev=t-STEPS//k
            when=step/k if kind=="flow" else t/STEPS
            both=net(torch.cat([x,x]),torch.full((2*N,),when),cond)
            conditional,empty=both.chunk(2)
            estimate=empty+scale*(conditional-empty)
            if kind=="flow":
                x=x+estimate/k
                continue
            if kind=="vddim":
                clean=(ab[t].sqrt()*x-(1-ab[t]).sqrt()*estimate).clamp(-1,1)
            else:
                clean=((x-(1-ab[t]).sqrt()*estimate)/ab[t].sqrt()).clamp(-1,1)
            if kind in ("ddim","vddim"):
                # Clipping x0 changes the implied noise; recompute it before the jump.
                eps=(x-ab[t].sqrt()*clean)/(1-ab[t]).sqrt()
                x=ab[prev].sqrt()*clean+(1-ab[prev]).sqrt()*eps
            else:
                assert k==STEPS
                alpha=ab[t]/ab[prev]
                mean=(ab[prev].sqrt()*(1-alpha)*clean+
                      alpha.sqrt()*(1-ab[prev])*x)/(1-ab[t])
                variance=(1-alpha)*(1-ab[prev])/(1-ab[t])
                x=mean if t==1 else mean+variance.sqrt()*torch.randn(x.shape,generator=gen)
        assert torch.isfinite(x).all()
        return x

    rows=[]
    for kind,k in [("ddpm",64),("ddim",64),("ddim",16),("ddim",4),("vddim",16),("vddim",4),("flow",16),("flow",4)]:
        for scale in SCALES:
            x=sample(kind,k,scale)
            times=[]
            for _ in range(5):
                start=time.perf_counter()
                other=sample(kind,k,scale)
                times.append((time.perf_counter()-start)*1000)
                assert torch.equal(other,x)
            bitmaps=["%016x"%int("".join(map(str,row)),2) for row in (x>0).int().tolist()]
            # Aggregate identical bitmaps per condition. Also retain the first 8 paired draws.
            counts=[dict(Counter(bitmaps[i::2])) for i in range(2)]
            valid=accepted_conditions()
            passed="".join("1" if valid.get(code)==i%2 else "0" for i,code in enumerate(bitmaps))
            rows.append(dict(kind=kind,k=k,scale=scale,ms=times,counts=counts,first=bitmaps[:8],
                             passed=passed))
    return dict(torch=str(torch.__version__),n=N,steps=STEPS,updates=UPDATES,
                params=sum(v.numel() for v in flow.parameters()),alpha_bar_end=float(ab[-1]),
                diffusion_loss=dloss,v_loss=vloss,flow_loss=floss,rows=rows)


def metrics(record):
    target=law()
    inverse={v:k for k,v in target.items()}
    right=wrong=0
    histogram={}
    for label,counts in enumerate(record["counts"]):
        assert sum(counts.values())==N//2
        for code,n in counts.items():
            bitmap=tuple(map(int,f"{int(code,16):064b}"))
            if bitmap not in inverse:
                continue
            a,b=inverse[bitmap]
            if int(a>b)!=label:
                wrong+=n
            else:
                right+=n
                histogram[a,b]=n
    # Joint distribution on (condition, bitmap), including all non-target outcomes.
    distance=(sum(abs(histogram.get(k,0)-N//42) for k in target)+N-right)/(2*N)
    return right,wrong,N-right-wrong,len(histogram),distance


def report(data):
    assert data["params"]==84*128+129*128+129*64
    assert data["n"]==N==42*10 and len(data["rows"])==32
    assert len(set(law().values()))==42
    valid=accepted_conditions()
    seen=set()
    for r in data["rows"]:
        key=r["kind"],r["k"],r["scale"]
        assert key not in seen
        seen.add(key)
        for j,code in enumerate(r["first"]):
            assert code in r["counts"][j%2]
        correct,wrong,invalid,coverage,tv=metrics(r)
        if "passed" in r:
            bits=r["passed"]
            assert len(bits)==N and set(bits)<={"0","1"} and bits.count("1")==correct
            for i,counts in enumerate(r["counts"]):
                assert bits[i::2].count("1")==sum(n for code,n in counts.items() if valid.get(code)==i)
            for i,code in enumerate(r["first"]):
                assert (bits[i]=="1")==(valid.get(code)==i%2)
        assert correct+wrong+invalid==N and 0<=tv<=1
        print(*key,correct,wrong,invalid,coverage,round(tv,4),round(statistics.median(r["ms"]),2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.out:
        if args.out.exists(): p.error("new path required")
        data=measure()
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
    else:
        data=json.loads((ROOT/"metrics.json").read_text())
    report(data)
