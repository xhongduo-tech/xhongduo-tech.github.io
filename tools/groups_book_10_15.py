"""Second, disjoint finite-population split after inspecting the first experiment."""
from collections import Counter
from pathlib import Path
import argparse
import json
import random
from calibrate_book_10_15 import (ALIASES, BGE, GOODS, RECORD, SEED, SCALE, measure, public, resolve,
                                 tasks, threshold)


def reserve(visible):
    pool = [j for j,(_,p) in enumerate(visible) if p.part==2]
    random.Random(SEED).shuffle(pool)
    previous = {j for _,_,j in tasks(visible) if j is not None}
    assert len(previous)==1498 and not previous.intersection(pool[1498:])
    for i,j in enumerate(pool[1498:]):
        p=visible[j][1]
        q=p.region+p.shop+"的"+ALIASES[GOODS.index(p.goods)]+"，打烊了，还能替我留多久？"
        yield "tune" if i<375 else "audit",q,j


def limits(rows):
    return {good:threshold([r["target"] for r in rows if r["group"]=="tune"
                            and (good=="all" or resolve(r["q"])[2]==good)],90)
            for good in ["all",*GOODS]}


def run(folder):
    visible=public()
    rows,gaps,stack=measure(folder,list(reserve(visible)),visible)
    cutoff=limits(rows)
    for row,gap in zip(rows,gaps,strict=True):
        name=resolve(row["q"])[2]
        row["sizes"]=[int(gap.searchsorted(cutoff[k],side="right")) for k in ("all",name)]
    return dict(seed=SEED,revision=BGE,scale=SCALE,stack=stack,limits=cutoff,rows=rows)


def report(data):
    visible=public()
    assert data["seed"]==SEED and data["scale"]==SCALE and data["revision"]==BGE
    rows=data["rows"]
    assert len(rows)==752 and limits(rows)==data["limits"]
    lookup={(p.region,p.shop,p.goods):j for j,(_,p) in enumerate(visible) if p.part==2}
    print("unique eligible keys",len(lookup))
    assert len(lookup)==2250
    for r,expected in zip(rows,reserve(visible),strict=True):
        assert (r["group"],r["q"],r["gold"])==expected
        assert lookup[resolve(r["q"])]==r["gold"]
        for k,n in zip(("all",resolve(r["q"])[2]),r["sizes"],strict=True):
            assert (r["target"]<=data["limits"][k])==(r["rank"]<=n)
    for name in ("all",*GOODS):
        group=[r for r in rows if name=="all" or resolve(r["q"])[2]==name]
        test=[r for r in group if r["group"]=="audit"]
        print(name,len(group)-len(test),data["limits"][name],len(test),
              [(sum(r["rank"]<=r["sizes"][i] for r in test),
                sum(r["sizes"][i] for r in test),
                max(r["sizes"][i] for r in test)) for i in range(2)])
    samples=[r for r in rows if r["group"]=="audit"]
    print("changes",dict(Counter(tuple(int(r["rank"]<=n) for n in r["sizes"]) for r in samples)))
    print("known key hits",sum(lookup[resolve(r["q"])]==r["gold"] for r in samples))


def budget(data):
    """固定排序，每问至少读一段。只做事后诊断，不用标签选择上线阈值。"""
    samples=[r for r in data["rows"] if r["group"]=="audit"]
    fixed=oracle=0
    for good in GOODS:
        ranks=sorted(r["rank"] for r in samples if resolve(r["q"])[2]==good)
        n=len(ranks)
        needed=(9*n+9)//10
        depth=ranks[needed-1]
        cost=depth*n
        floor=sum(ranks[:needed])+n-needed
        fixed+=cost
        oracle+=floor
        print(good,"目标",needed,"定长",depth,"实际命中",sum(r<=depth for r in ranks),
              "定长段数",cost,"已知答案时下界",floor)
    print("五类合计",fixed,oracle)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--budget",action="store_true",help="以每类实测命中九成为目标，比较定长与逐题已知名次的段数")
    args=parser.parse_args()
    if args.model:
        if not args.out or args.out.exists():parser.error("use new --out")
        data=run(args.model)
        report(data)
        with args.out.open("x",encoding="utf-8") as f:
            json.dump(data,f,ensure_ascii=False,separators=(",",":"))
            f.write("\n")
    elif args.out:parser.error("--out requires --model")
    else:
        data=json.loads(RECORD.with_name("grouped.json").read_text())
        report(data)
    if args.budget:
        budget(data)
