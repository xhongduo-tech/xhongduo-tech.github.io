"""Two synthetic shops, two scoring rules. Python 3.12, torch, CPU."""
import json
import random
from copy import deepcopy
from pathlib import Path
import sys

import torch
from torch import nn
from rlvr_book_8_6 import cases, SEEDS


def dataset(q, shop):
    a, x, b, y = q.float().T
    u, v = a*x, b*y
    X = torch.stack([u/16, v/16, torch.full_like(u, shop)], dim=1)
    return X, (u+(1+shop)*v)/16


def predict(net, X):
    return net(X).flatten()


def score(net, pair):
    with torch.no_grad():
        X, y = pair
        z = predict(net, X)*16
        return dict(correct=int((z.round()==y*16).sum()), mae=round(float((z-y*16).abs().mean()), 5),
                    first=round(float(z[0]), 4))


def fit(net, pair, steps, lr, prior=None):
    trainable = [p for p in net.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable,lr=lr)
    for _ in range(steps):
        X,y = pair
        loss = (predict(net, X)-y).square().mean()
        if prior:
            for p, old, importance in zip(trainable, *prior):
                loss = loss + 10*(importance*(p-old).square()).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return net


def estimate(net, old):
    # Diagonal Fisher for a unit variance Gaussian, using the output Jacobian.
    params = list(net.parameters())
    diag = [torch.zeros_like(p) for p in params]
    for x in old[0]:
        grads = torch.autograd.grad(net(x).sum(),params)
        for f,g in zip(diag,grads):
            f.add_(g.square()/len(old[0]))
    return [p.detach().clone() for p in params],diag


class Adapter(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.base = deepcopy(net).requires_grad_(False)
        self.down = nn.Linear(3,2,bias=False)
        self.up = nn.Linear(2,32,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.base[2](self.base[1](self.base[0](x)+self.up(self.down(x))))


def split(grouped):
    train, hold = cases()
    def key(row):
        a,x,b,y = row
        return (a*x,b*y)
    if grouped:
        cards = torch.cat([train,hold]).tolist()
        groups = sorted(set(map(key,cards)))
        # First seed yielding 25 groups, 100 cards including the running example.
        random.Random(59).shuffle(groups)
        reserve = set(groups[:25])
        train = torch.tensor([q for q in cards if key(q) not in reserve])
        questions = [q for q in cards if key(q) in reserve]
        questions.sort(key=lambda q:q != [3,4,4,3])
        hold = torch.tensor(questions)
    seen = set(map(key,train.tolist()))
    overlap = sum(key(q) in seen for q in hold.tolist())
    assert len(train)==300 and len(hold)==100 and hold[0].tolist()==[3,4,4,3]
    assert overlap==(0 if grouped else 96)
    return train,hold


def run(seed,grouped):
    torch.manual_seed(seed)
    train, hold = split(grouped)
    old,new = [dataset(train,s) for s in range(2)]
    a,b = [dataset(hold,s) for s in range(2)]
    net = nn.Sequential(nn.Linear(3,32), nn.ReLU(), nn.Linear(32,1))
    fit(net,old,500,0.02)
    metrics = {}
    def record(name,m,n=None):
        metrics[name]=[score(m,a), score(m if n is None else n,b)]
    record("old",net)
    def learn(m, data=new, prior=None):
        return fit(m,data,240,0.01,prior)
    fresh = learn(deepcopy(net))
    record("new",fresh)
    record("ewc",learn(deepcopy(net),prior=estimate(net,old)))
    for count in [20,100,300]:
        mixed=tuple(torch.cat([b_col,a_col[:count]]) for b_col,a_col in zip(new,old))
        record("replay"+str(count),learn(deepcopy(net),mixed))
    adapter = learn(Adapter(net))
    record("route",net,adapter)
    record("unrouted",adapter)
    for step in [0.25,0.5,0.75]:
        combo = deepcopy(net)
        with torch.no_grad():
            for p,q in zip(combo.parameters(),fresh.parameters()):
                p.lerp_(q,step)
        record("merge"+str(step),combo)
    return dict(seed=seed,metrics=metrics)


if __name__=="__main__":
    torch.set_num_threads(1)
    rows=[run(seed,True) for seed in SEEDS]
    baseline=[run(seed,False) for seed in SEEDS]
    for k in rows[0]['metrics']:
        print(k,[[z['correct'] for z in r['metrics'][k]] for r in rows])
    with Path(sys.argv[1]).open('x') as f:
        json.dump(dict(torch=str(torch.__version__),runs=rows,by_card=baseline),f,indent=2)
        f.write('\n')
