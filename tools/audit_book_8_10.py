"""从 8.9 的实际结果构造试验台账。追加本地规则测试，完全离线。
Python 3.12 标准库即可。python tools/audit_book_8_10.py ledger.json [--input 新成绩文件]
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/"docs/experiments/8-9/calls.json"
SOURCE=ROOT/"tools/calls_book_8_9.py"
FIELDS=["diagrams","puzzles","essays","sections","letters","tables","lists"]


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def paired(before,after,task):
    a,b=before["tests"][task],after["tests"][task]
    assert a["total"]==b["total"]
    good,now=set(a["hits"]),set(b["hits"])
    assert len(good)==a["correct"] and len(now)==b["correct"]
    return dict(total=a["total"],kept=len(good&now),fixed=len(now-good),
                lost=len(good-now),never=a["total"]-len(good|now))


def ordered(keys,query):
    values=[int(s) for s in re.findall("[0-9]+",query)]
    if not values:
        return None
    return {k:values[min(i,len(values)-1)] for i,k in enumerate(keys)}


def strict(keys,query):
    """只识别本地录入表的两种字段。遇到额外说明、重复、缺项就请人复核。"""
    if not query.startswith("Enter ") or not query.endswith("."):
        return None
    found={}
    for block in query[6:-1].split(", "):
        m=re.fullmatch(r"([a-z]+) = ([0-9]+)|([0-9]+) ([a-z]+)",block)
        if not m:
            return None
        a,b,c,d=m.groups()
        name,value=(a or d),int(b or c)
        if name in found or name not in keys:
            return None
        found[name]=value
    return found if set(found)==set(keys) else None


def generate():
    # 一组五种呈现形式复用同一条记录，不按 300 份独立证据统计。
    rng=random.Random(8100)
    for i in range(60):
        n=2+i%3
        keys=rng.sample(FIELDS,n)
        nums=rng.sample(range(1,100),n)
        target=dict(zip(keys,nums))
        pieces=[f"{k} = {v}" if (i+j)%2 else f"{v} {k}"
                for j,(k,v) in enumerate(target.items())]
        def line(chunks):
            return "Enter "+", ".join(chunks)+"."
        yield "ordinary",keys,line(pieces),target
        yield "swapped",keys,line(pieces[1:]+pieces[:1]),target
        yield "absent",keys,line(pieces[:-1]),None
        yield "duplicate",keys,line(pieces+[pieces[0]]),None
        yield "paraphrase",keys,"Please record "+", ".join(pieces)+".",target


def diagnose(items,agent):
    rows={}
    for category,keys,query,truth in items:
        tally=rows.setdefault(category,Counter())
        decision=agent(keys,query)
        if truth is None:
            event="asked" if decision is None else "wrong_call"
        elif decision is None:
            event="deferred_valid"
        else:
            event="correct" if decision==truth else "wrong_call"
        tally[event]+=1
    assert all(sum(row.values())==60 for row in rows.values())
    return rows


def main(path=REPORT):
    data=path.read_bytes()
    experiment=json.loads(data)
    runs=experiment["runs"]
    ledger=dict(input_digest=checksum(data),trainer_digest=checksum(SOURCE.read_bytes()),
                model_revision=experiment["model_revision"],environment={
                    k:experiment[k] for k in ["torch","transformers"]},
                data_digests=experiment["datasets"],bfcl_revision=experiment["bfcl_revision"],
                entries=[])
    for name,run in runs.items():
        learned=bool(run["loss"])
        row=dict(name=name,parent="initial" if learned else None,
                 train_set=name if learned else None,
                 optimizer="AdamW" if learned else None,
                 parameters=experiment["parameters"] if learned else 0,
                 lr=0.001 if learned else None,batch=24 if learned else None,
                 epochs=len(run["loss"]),updates=len(run["loss"])*18,
                 seed=89 if learned else None,
                 loss=run["loss"],
                 tests={k:dict(correct=v["correct"],total=v["total"],
                               submitted=v["submitted"]) for k,v in run["tests"].items()})
        if learned:
            row["changes_from_initial"]={
                k:paired(runs["initial"],run,k) for k in ["easy","challenge","reversed","bfcl"]}
        # 教学假设，60 张打乱顺序的卡上不能未经确认就交出错误调用。
        row["wrong_submissions"]=run["tests"]["challenge"]["submitted"]-run["tests"]["challenge"]["correct"]
        row["decision"]="review_only" if row["wrong_submissions"] else "further_evaluation"
        ledger["entries"].append(row)
    items=list(generate())
    ledger["new_checks"]={
        "seed":8100,"digest":checksum(json.dumps(items).encode()),
        "order":diagnose(items,ordered),"strict":diagnose(items,strict)}
    return ledger


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--input",type=Path,default=REPORT,help="8.9 的 calls.json，默认使用仓库中的存档")
    args=parser.parse_args()
    archived=ROOT/"docs/experiments/8-10/ledger.json"
    if args.out.resolve() in (args.input.resolve(),REPORT.resolve(),archived.resolve()):
        parser.error("输出路径不能覆盖输入文件或历史存档")
    report=main(args.input)
    for v in report["entries"]:
        print(v["name"],v["wrong_submissions"],v.get("changes_from_initial",{}).get("bfcl"))
    print(report["new_checks"])
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    baseline=json.loads(archived.read_text())
    different=sorted(k for k in set(report)|set(baseline) if report.get(k)!=baseline.get(k))
    print("与历史台账不同的字段", ", ".join(different) or "无")
