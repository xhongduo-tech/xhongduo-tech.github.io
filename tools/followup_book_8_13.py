"""Re-evaluate a change in partial credit after inspecting the pilot."""
from pathlib import Path
import sys
import json
from statistics import mean
from gradient_book_8_13 import RARE, REWARDS, LR, train

if __name__ == "__main__":
    REWARDS["reduced"] = (1., .02, 0.)
    data = {}
    for g in (2,16):
        pair=[]
        for seed in range(501,601):
            p,q=[train(RARE,g,'std',mode,seed,LR)['path'] for mode in ('partial','reduced')]
            delta=max(abs(a[0]-b[0]) for a,b in zip(p,q))
            pair.append(dict(seed=seed,old=p[-1][0],new=q[-1][0],gap=delta))
        old=[r["old"] for r in pair]
        new=[r["new"] for r in pair]
        diff=[b-a for a,b in zip(old,new)]
        row=dict(max_gap=max(r["gap"] for r in pair),
                 mean_old=mean(old),mean_new=mean(new),mean_diff=mean(diff),
                 improved=sum(x>1e-10 for x in diff),
                 majority_old=sum(x>.5 for x in old),majority_new=sum(x>.5 for x in new))
        print(g,row)
        data[g]=dict(summary=row,pairs=pair)
    with Path(sys.argv[1]).open("x") as stream:
        json.dump(data,stream,indent=1)
        stream.write("\n")
