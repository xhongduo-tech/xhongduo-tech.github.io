"""A one-dimensional cart. Fit speed changes and audit six-step predictions under unseen actions."""
import json
from pathlib import Path
import argparse
BASE=Path(__file__).resolve().parents[1]/"docs/experiments/11-10"
LIMIT=108
PLANS={"push":[1]*6,"roll":[0]*6,"brake":[-1]*6,"turn":[-1,-1,0,0,1,1]}


def real(x,v,a):
    u=v+a
    if x+u>=LIMIT:
        return LIMIT,0
    return x+u,u


def fit(actions):
    import numpy as np
    observations=[(v,a,real(12,v,a)[1]) for v in range(6,13) for a in actions]
    rows=[[1,v,a] for v,a,y in observations]
    targets=[y for v,a,y in observations]
    weights,_,rank,_=np.linalg.lstsq(rows,targets,rcond=None)
    return dict(observations=observations,coef=weights.round(8).tolist(),rank=int(rank))


def rollout(model,x,v,plan,wall=False):
    track=[[x,v]]
    for a in PLANS[plan]:
        if model is None:
            x,v=real(x,v,a)
        else:
            b,c,d=model["coef"]
            v=b+c*v+d*a
            x+=v
            if wall and x>=LIMIT:
                x,v=LIMIT,0
        track.append([x,v])
    return track


def experiment():
    # Same number of observations and initial speeds. First log repeats pushes.
    models={"push_only":fit([1,1,1]),"varied":fit([-1,0,1])}
    cases=[]
    for x in (18,36,54,72):
        for v in (6,9,12):
            for plan in PLANS:
                cases.append(dict(x=x,v=v,plan=plan,truth=rollout(None,x,v,plan),
                                  known_wall=rollout(models["varied"],x,v,plan,True),
                                  **{name:rollout(m,x,v,plan) for name,m in models.items()}))
    return dict(fits=models,cases=cases)


def report(data):
    rows=data["cases"]
    print({k:(v["rank"],v["coef"]) for k,v in data["fits"].items()})
    for name in ("push_only","varied","known_wall"):
        for horizon in (1,3,6):
            errors=[abs(r[name][horizon][0]-r["truth"][horizon][0]) for r in rows]
            print(name,horizon,errors.count(0),len(rows),sum(errors)/len(rows))
    print("hit wall",sum(any(x>=LIMIT for x,v in r["truth"]) for r in rows))
    for r in rows:
        if r["x"]==36 and r["v"]==12 and r["plan"] in ("brake","push"):print(r)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.out:
        data=experiment()
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(data,f,separators=(",",":"))
            f.write("\n")
    else:
        data=json.loads((BASE/"motion.json").read_text())
    report(data)
