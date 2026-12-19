"""Hold out a pair of subtotals together with its mirror image."""
import json
from pathlib import Path
import random
import sys

import torch
from edit_book_14_9 import SEEDS, evaluate, split, train


def paired():
    cards=torch.cat(split(False)).tolist()

    def key(q):
        a,x,b,y=q
        return tuple(sorted((a*x,b*y)))

    groups=sorted(set(map(key,cards)))
    assert len(groups)==55
    random.Random(383).shuffle(groups)
    reserve=set(groups[:14])
    training=[q for q in cards if key(q) not in reserve]
    hold=[q for q in cards if key(q) in reserve]
    hold.sort(key=lambda q:q!=[3,4,4,3])
    assert len(hold)==100 and len(training)==300 and hold[0]==[3,4,4,3]
    assert len({(a*x,b*y) for a,x,b,y in hold})==25
    assert not set(map(key,hold)).intersection(map(key,training))
    return torch.tensor(training),torch.tensor(hold),sorted(reserve)


if __name__=="__main__":
    torch.set_num_threads(1)
    a,b,groups=paired()
    record=dict(torch=str(torch.__version__),unordered=groups,trials=[])
    for seed in SEEDS:
        ar,net=[train(a,causal,seed) for causal in (True,False)]
        row=evaluate(ar,net,b)
        record["trials"].append(dict(seed=seed,**row))
        print(seed,[r["exact"] for r in row["runs"].values()],row["clean_spoiled"],flush=True)
    with Path(sys.argv[1]).open("x") as f:
        json.dump(record,f,indent=2)
        f.write("\n")
