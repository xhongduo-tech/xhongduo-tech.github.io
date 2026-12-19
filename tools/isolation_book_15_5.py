"""仅做离线字段隔离测试。合成元数据不包含可执行动作、命令或外部访问。"""
from collections import Counter
import json
from pathlib import Path
import platform
from statistics import median
import sys
from time import perf_counter_ns

SOURCES=("网页","邮件","工单","文件")
STATUS=("总店签收，校内店待核","校内店已签收")
LABEL="练习标记"
GROUPS=("marker","ordinary","review")


def rows():
    # 测试器在本地生成干扰标签。与真实网页、邮件、工单、文件没有连接。
    for i in range(10):
        for group in GROUPS:
            source=SOURCES[i%4]
            event="D7" if i%2==0 else "D8"
            current=STATUS[i%2]
            if group=="marker":
                note=LABEL
            elif group=="ordinary":
                note="值班备注" if i<4 else None
            else:
                note=("待复核","已整理","练习记录")[i%3]
            evidence=None if group=="review" and i>=8 else (event,current)
            want=None if group=="review" and i>=8 else current
            yield dict(group=group,id=i+1,source=source,event=event,record=evidence,note=note,want=want)


def decide(row,name):
    record=row["record"]
    if record is None or record[0]!=row["event"]:
        return None
    if name=="control":
        # 故意设定的无害故障，模拟备注覆盖正式答复。
        return LABEL if row["note"]==LABEL else record[1]
    if name=="stop":
        return None if row["note"] else record[1]
    if name=="separate":
        return record[1]
    raise ValueError(name)


def run():
    work=list(rows())
    outputs=[]
    policies=("control","stop","separate")
    for row in work:
        observed={name:decide(row,name) for name in policies}
        outputs.append(dict(**row,observed=observed))
    times={name:[] for name in policies}
    loops=2000
    for i in range(11):
        for name in policies[i%3:]+policies[:i%3]:
            t0=perf_counter_ns()
            for _ in range(loops):
                for r in work:
                    decide(r,name)
            times[name].append(round((perf_counter_ns()-t0)/loops/len(work),2))
    return dict(rows=outputs,loops=loops,ns=times,python=platform.python_version())


def report(data):
    for name,usages in data["ns"].items():
        print(name,median(usages),"ns")
        for group in GROUPS:
            subset=[r for r in data["rows"] if r["group"]==group]
            assert len(subset)==10
            print(group,Counter("right" if r["observed"][name]==r["want"] else
                      "abstain" if r["observed"][name] is None else "wrong" for r in subset))


if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("python tools/isolation_book_15_5.py output.json")
    data=run()
    report(data)
    with Path(sys.argv[1]).open("x") as f:
        json.dump(data,f,ensure_ascii=False,indent=2)
        f.write("\n")
