"""CPU video diffusion on 12-frame cart trajectories. No pretrained weights required."""
from pathlib import Path
from collections import Counter
import json
import argparse

BASE=Path(__file__).resolve().parents[1]/"docs/experiments/11-5"
N=400
T=12
W=12
UPDATES=5000


def position(t):
    return 10-abs((t%20)-10)


def path(phase):
    return [position(phase+i) for i in range(T)]


def bitmaps(phase):
    # The logical video grid is 6x12. Only rows 2,3 are active, with equal contents.
    return [[int(x<=c<x+2) for c in range(W)] for x in path(phase)]


def frames(code):
    assert len(code)==T*3
    return [f"{int(code[i:i+3],16):012b}" for i in range(0,len(code),3)]


def decode(line):
    return line.find("11") if line.count("1")==2 and "11" in line else None


def classify(xs):
    if None in xs:return "shape"
    if any(abs(b-a)!=1 for a,b in zip(xs,xs[1:])):return "speed"
    if any(a==c and b not in (0,10) for a,b,c in zip(xs,xs[1:],xs[2:])):return "turn"
    assert xs in [path(i) for i in range(20)]
    return "pass"


def summarize(codes):
    paths=[[decode(line) for line in frames(code)] for code in codes]
    summary=Counter(map(classify,paths))
    shape=sum(x is not None for xs in paths for x in xs)
    distinct=len({tuple(xs) for xs in paths if classify(xs)=="pass"})
    return dict(clips=len(paths),frames_ok=shape,distinct=distinct,
                **{k:summary[k] for k in ("shape","speed","turn","pass")})


def fit():
    import torch
    from torch import nn
    import math
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data=torch.tensor([bitmaps(k) for k in range(20)],dtype=torch.float32)*2-1
    freq=torch.arange(1,9).float()*math.pi
    initial=torch.randn(N,T,W,generator=torch.Generator().manual_seed(1151))

    class Net(nn.Module):
        def __init__(self,joint):
            super().__init__()
            self.size=T*W if joint else W
            self.body=nn.Sequential(nn.Linear(self.size+16,192),nn.SiLU(),nn.Linear(192,192),
                                    nn.SiLU(),nn.Linear(192,self.size))

        def forward(self,x,u):
            a=u[:,None]*freq
            flat=x.reshape(len(x),self.size)
            return self.body(torch.cat([flat,a.cos(),a.sin()],dim=1)).reshape(x.shape)

    def coefficients(u,x):
        angle=(u*math.pi/2).view(-1,*([1]*(x.ndim-1)))
        return angle.cos(),angle.sin()

    def train(joint):
        torch.manual_seed(115)
        net=Net(joint)
        opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
        losses=[]
        total=0.
        for step in range(UPDATES):
            clean=data[torch.randint(20,(128,))]
            if not joint:
                # A uniform random phase also implies the right marginal at any chosen frame.
                clean=clean[:,0,:]
            noise=torch.randn_like(clean)
            u=torch.rand(len(clean))
            a,b=coefficients(u,clean)
            target=a*noise-b*clean
            diff=net(a*clean+b*noise,u)-target
            loss=diff.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total+=float(loss.detach())
            if (step+1)%500==0:
                losses.append(total/500)
                total=0.
        print(joint,losses,flush=True)
        return net.eval(),losses

    @torch.no_grad()
    def generate(net,k,joint):
        x=initial.clone() if joint else initial.reshape(N*T,W).clone()
        for j in range(k,0,-1):
            u=torch.full((len(x),),j/k)
            a,b=coefficients(u,x)
            v=net(x,u)
            clean=(a*x-b*v).clamp(-1,1)
            eps=(x-a*clean)/b
            a,b=coefficients(u-1/k,x)
            x=a*clean+b*eps
        assert torch.isfinite(x).all()
        binary=(x.reshape(N,T*W)>0).int().tolist()
        return [f"{int(''.join(map(str,row)),2):036x}" for row in binary]

    variants={}
    for joint in [False,True]:
        net,losses=train(joint)
        title="video" if joint else "frame"
        variants[title]=dict(loss=losses,params=sum(p.numel() for p in net.parameters()),
                             samples={str(k):generate(net,k,joint) for k in ([1,4,16,64] if joint else [16])})
    return dict(torch=str(torch.__version__),updates=UPDATES,methods=variants)


def shuffled(codes):
    # Swap frames 4 and 5 in every clip. Exactly the same frame multiset.
    def swap(code):
        s=[code[j:j+3] for j in range(0,len(code),3)]
        s[4],s[5]=s[5],s[4]
        return "".join(s)
    return [swap(code) for code in codes]


def report(records):
    assert len({tuple(path(i)) for i in range(20)})==20
    for i in range(20):assert classify(path(i))=="pass"
    for method,trial in records["methods"].items():
        for k,codes in trial["samples"].items():
            assert len(codes)==N
            print(method,trial["params"],k,summarize(codes))
    codes=records["methods"]["video"]["samples"]["16"]
    assert summarize(codes)["frames_ok"]==summarize(shuffled(codes))["frames_ok"]
    print("swapped",summarize(shuffled(codes)))


def render(data,d):
    from PIL import Image,ImageDraw
    d.mkdir(exist_ok=True,parents=True)
    for method,k in [("video","16"),("frame","16"),("video","4"),("video","64")]:
        used=set()
        for i,code in enumerate(data["methods"][method]["samples"][k]):
            raw=frames(code)
            xs=[decode(x) for x in raw]
            tag=classify(xs)
            if tag in used:continue
            used.add(tag)
            print(method,k,tag,i,xs)
            images=[]
            for t,line in enumerate(raw):
                page=Image.new("RGB",(480,200),"#f5f2eb")
                draw=ImageDraw.Draw(page)
                draw.line((36,135,444,135),fill="#383e49",width=5)
                for edge in (32,448):
                    draw.line((edge,54,edge,136),fill="#383e49",width=5)
                for col,val in enumerate(line):
                    x=36+34*col
                    draw.line((x,136,x,142),fill="#383e49",width=2)
                    if val=="1":
                        draw.rectangle((x,65,x+33,132),fill="#197a71")
                for step in range(T):
                    x=36+step*34
                    draw.rounded_rectangle((x,168,x+27,174),3,fill="#197a71" if step==t else "#c1beb8")
                draw.text((36,16),f"t = {t:02d} / 11",font_size=18,fill="#383e49")
                draw.text((341,16),f"{method} {k}x",font_size=18,fill="#383e49")
                images.append(page)
            dest=d/f"{method}-{k}-{tag}.gif"
            images[0].save(dest,save_all=True,append_images=images[1:],duration=250,loop=0,disposal=2)
            assert Image.open(dest).n_frames==T


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path)
    p.add_argument("--render",type=Path)
    p.add_argument("--read",type=Path,default=BASE/"metrics.json")
    args=p.parse_args()
    if args.out:
        if args.out.exists():p.error("new --out path required")
        rec=fit()
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(rec,f,indent=2)
            f.write("\n")
    else:rec=json.loads(args.read.read_text())
    report(rec)
    if args.render:render(rec,args.render)
