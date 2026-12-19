"""8.13. Four tests on three complete answers. Python 3.12, standard library."""
import argparse
from itertools import product
import json
from math import comb, exp, log, sqrt
import platform
from pathlib import Path
from random import Random
from statistics import mean

START = (.2, .3, .5)
RARE = (.02, .38, .6)
REWARDS = {"strict":(1.,0.,0.), "loose":(1.,1.,0.), "partial":(1.,.2,0.)}
STEPS, BATCH = 256, 32
SEEDS = tuple(range(101, 165))
LR = .1


def normalize(z):
    e = [exp(x-max(z)) for x in z]
    return tuple(x/sum(e) for x in e)


def dot(x,y):
    return sum(a*b for a,b in zip(x,y,strict=True))


def exact(p,r):
    return tuple(x*(v-dot(p,r)) for x,v in zip(p,r))


def gradient(counts,r,estimator):
    # Returns the average score-function update. The baseline cancels
    # all terms involving -p because these centered advantages sum to 0.
    g = sum(counts)
    avg = dot(counts,r)/g
    if estimator == 'loo':
        denom = g-1
    elif estimator == 'center':
        denom = g
    elif estimator == 'std':
        if len({v for n,v in zip(counts,r) if n}) == 1:
            return (0.,)*3
        denom = sqrt(g*sum(n*(v-avg)**2 for n,v in zip(counts,r)))
    else:
        raise ValueError(estimator)
    return tuple(n*(v-avg)/denom for n,v in zip(counts,r))


def triples(g,p):
    for a in range(g+1):
        for b in range(g-a+1):
            c = g-a-b
            mass = comb(g,a)*comb(g-a,b)*p[0]**a*p[1]**b*p[2]**c
            yield (a,b,c),mass


def moments(p,r,g,name):
    total=inactive=second=0.
    first=[0.]*3
    for counts,w in triples(g,p):
        y=gradient(counts,r,name)
        assert abs(sum(y)) < 1e-11
        total+=w
        inactive+=w*int(not any(y))
        for j in range(3):
            first[j]+=w*y[j]
        second+=w*dot(y,y)
    assert abs(total-1) < 1e-11
    target=exact(p,r)
    if name in ('loo','center'):
        multiplier=1. if name=='loo' else (g-1)/g
        assert all(abs(x*multiplier-y)<1e-11 for x,y in zip(target,first))
    return dict(update=first,trace_variance=second-dot(first,first),
                squared_bias=sum((a-b)**2 for a,b in zip(target,first)),flat=inactive)


def inspect():
    z=list(map(log,START))
    r=REWARDS["partial"]
    h=1e-5
    def probe(j,delta,name):
        v=z.copy()
        v[j]+=delta
        return moments(normalize(v),r,2,name)['update']
    def jac(i,j,name):
        return (probe(j,h,name)[i]-probe(j,-h,name)[i])/(2*h)
    out={}
    for name in ('loo','center','std'):
        out[name]={str(g):moments(START,r,g,name) for g in (2,4,8,16,32)}
        out[name]['mixed']=[jac(0,1,name),jac(1,0,name)]
    out['exact']=exact(START,r)
    out['central_difference']=[(dot(probe_p,r)-dot(probe_m,r))/(2*h)
       for i in range(3) for probe_p,probe_m in [(normalize([x+h*(j==i) for j,x in enumerate(z)]),
                                                   normalize([x-h*(j==i) for j,x in enumerate(z)]))]]
    assert max(abs(a-b) for a,b in zip(out['exact'],out['central_difference']))<1e-10
    return out


def replay(n=20):
    # Only the sampled action's outcome is visible to each estimator.
    actual=REWARDS['strict']
    model=(.8,.1,.1)
    est=dot(START,model)
    truth=dot(START,actual)
    rows=[]
    ratios=tuple(x/y for x,y in zip(START,RARE))
    for counts,w in triples(n,RARE):
        mass=tuple(c*v for c,v in zip(counts,ratios))
        residual=tuple(y-z for y,z in zip(actual,model))
        rows.append((w,dict(
            naive=dot(counts,actual)/n,
            ips=dot(mass,actual)/n,
            capped=dot([c*min(3.,r) for c,r in zip(counts,ratios)],actual)/n,
            normalized=dot(mass,actual)/sum(mass),
            direct=est,
            dr=est+dot(mass,residual)/n,
            ess=sum(mass)**2/sum(c*r*r for c,r in zip(counts,ratios)))))
    assert abs(sum(w for w,_ in rows)-1)<1e-10
    ans={}
    for key in rows[0][1]:
        avg=sum(w*r[key] for w,r in rows)
        stats=dict(mean=avg,sd=sqrt(sum(w*(r[key]-avg)**2 for w,r in rows)))
        if key!='ess':
            stats['rmse']=sqrt(sum(w*(r[key]-truth)**2 for w,r in rows))
        ans[key]=stats
    return ans


def train(start,g,mode,schedule,seed,lr):
    rng=Random(seed)
    z=list(map(log,start))
    hits=[0,0]
    flat=[0,0]
    path=[]
    for t in range(STEPS+1):
        p=normalize(z)
        if t in (0,32,64,128,192,256):
            path.append(p)
        if t==STEPS:
            break
        phase=int(t>=STEPS//2)
        r=REWARDS[schedule] if schedule!='switch' else REWARDS[('loose','strict')[phase]]
        spans=BATCH//g
        delta=[0.]*3
        for _ in range(spans):
            a=b=0
            for _ in range(g):
                u=rng.random()
                if u<p[0]:
                    a+=1
                elif u<p[0]+p[1]:
                    b+=1
            hits[phase]+=a
            update=gradient((a,b,g-a-b),r,mode)
            flat[phase]+=int(not any(update))
            for j in range(3):
                delta[j]+=update[j]/spans
        for j in range(3):
            z[j]+=lr*delta[j]
    return dict(seed=seed,path=path,flat=flat,correct_draws=hits)


def experiment():
    experiments=[]
    for init in ('common','rare'):
        for mode,schedule,g,lr in [('loo','strict',4,LR), ('loo','loose',4,LR),
                                  ('loo','switch',4,LR), ('loo','partial',4,LR),
                                  ('std','strict',4,LR), ('std','loose',4,LR),
                                  ('std','switch',4,LR), ('std','partial',4,LR),
                                  ('std','partial',2,LR), ('std','partial',8,LR),
                                  ('std','partial',16,LR), ('std','partial',32,LR),
                                  ('std','strict',4,LR/2), ('loo','strict',4,2*LR)]:
            start=START if init=='common' else RARE
            results=[train(start,g,mode,schedule,s,lr) for s in SEEDS]
            experiments.append(dict(init=init,mode=mode,schedule=schedule,g=g,lr=lr,results=results))
            print(init,mode,schedule,g,lr,
                  *(round(mean(r['path'][k][0] for r in results),5) for k in (3,5)),
                  round(mean(sum(r['path'][-1][:2]) for r in results),5),flush=True)
    return experiments


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    measurements=inspect()
    replayed=replay()
    runs=experiment()
    output=dict(python=platform.python_version(),starts=[START,RARE],rewards=REWARDS,
                steps=STEPS,batch=BATCH,checkpoints=[0,32,64,128,192,256],
                moments=measurements,replay=replayed,trials=runs)
    with args.out.open("x") as stream:
        json.dump(output,stream,ensure_ascii=False,separators=(',',':'))
        stream.write('\n')
