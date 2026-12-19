"""A finite hypothesis test. Select questions without looking at the judge."""
from collections import Counter
from itertools import product
import json
import random
import sys
from pathlib import Path


def answers(u,v):
    return (u+v, u+2*v, min(32,u+2*v), u+min(16,2*v))


def ambiguity(q, rules):
    return max(Counter(answers(*q)[r] for r in rules).values())


def examine(bank, fixed, judge):
    rules = [0,1,2,3]
    steps=[]
    for _ in range(3):
        q = bank[0] if fixed else min(bank, key=lambda q:ambiguity(q,rules))
        bank.remove(q)
        truth = answers(*q)[judge]
        rules = [r for r in rules if answers(*q)[r]==truth]
        steps.append(dict(pair=q,reported=truth,survivors=rules))
        if len(rules)==1:
            break
    # Predeclare lowest index as tie-break. The true receipt always uses rule 1.
    hits=sum(answers(*q)[rules[0]]==answers(*q)[1] for q in audit)
    return dict(steps=steps,rule=rules[0],correct=hits)


if __name__=="__main__":
    points=sorted(set(a*x for a in range(1,5) for x in range(5)))
    questions=list(product(points,repeat=2))
    audit=random.Random(59).sample(questions,25)
    bank=sorted(set(questions)-set(audit),key=lambda x:(x[1],x[0]))
    assert len(bank)==75 and len(audit)==25
    result=dict(audit=audit,easy=examine(bank.copy(),True,1),
                split=examine(bank.copy(),False,1),bad_judge=examine(bank.copy(),False,2))
    with Path(sys.argv[1]).open('x') as f:
        json.dump(result,f,indent=2)
        f.write('\n')
    for k in ('easy','split','bad_judge'):
        print(k,result[k])
