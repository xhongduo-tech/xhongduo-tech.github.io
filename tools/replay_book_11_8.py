"""Pair successes, intervention controls, and missed moves on the same evaluation episodes."""
from collections import Counter
from pathlib import Path
import argparse
import json

from train_book_11_8 import ROOT,cases,teacher,trial


def replay(table,i,p,open_loop=False,misses=1):
    _,r,b,c,_=cases()[i]
    target=(r,b)[c]
    planned=p
    actual=p
    history=""
    for step in range(5):
        move=table[i][planned if open_loop else actual]
        history+=move
        if move=="P":
            return history,"goal" if actual==target else "wrong"
        d=1 if move=="R" else -1
        if not 0<=actual+d<4:return history,"edge"
        if step>=misses:actual+=d
        planned+=d
        if open_loop and not 0<=planned<4:return history,"plan_edge"
    return history,"timeout"


def inspect(runs,misses=1):
    groups={}
    for split in ("familiar","new"):
        rows=[]
        for run in runs:
            table=run["actions"]
            paired=Counter()
            nofeedback=Counter()
            feedback=Counter()
            starts=Counter()
            for i,(index,r,b,c,g) in enumerate(cases()):
                if g!=split:continue
                goal=(r,b)[c]
                for p in range(4):
                    normal,ending=trial(table[i],goal,p)
                    if ending=="goal":
                        starts[str(abs(p-goal))]+=1
                    if ending=="goal" and normal[0]!="P":
                        key=replay(table,i,p,True,misses)[1]
                        nofeedback[key]+=1
                        key=replay(table,i,p,False,misses)[1]
                        feedback[key]+=1
                    if c==0:
                        second=trial(table[i+1],b,p)[1]=="goal"
                        paired[str(int(second)+int(ending=="goal"))]+=1
            assert sum(int(key)*value for key,value in paired.items())==sum(starts.values())
            assert sum(feedback.values())==sum(nofeedback.values())
            rows.append(dict(seed=run["seed"],both_colors=paired,goal_by_distance=starts,
                             open_loop=nofeedback,feedback=feedback))
        groups[split]=rows
    return groups


def report(data):
    for split,rows in data.items():
        for k in ("both_colors","goal_by_distance","open_loop","feedback"):
            counts=Counter()
            for r in rows:counts.update(r[k])
            print(split,k,dict(counts),sum(counts.values()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--read",type=Path,default=ROOT/"actions.json")
    p.add_argument("--out",type=Path)
    p.add_argument("--misses",type=int,choices=(1,2,3),default=1,
                   help="consecutive missed steps at the start of each selected route")
    args=p.parse_args()
    if args.out and args.misses!=1:
        p.error("--out is reserved for the archived single-miss experiment")
    data=inspect(json.loads(args.read.read_text())["runs"],args.misses)
    if args.out:
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
    elif args.misses==1:
        assert data==json.loads((ROOT/"paired.json").read_text())
    report(data)
