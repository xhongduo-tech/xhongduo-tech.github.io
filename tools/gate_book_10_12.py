"""Replay pre-call decisions only. No orders or services are touched."""
from collections import Counter
import json
import re
from eval_book_10_12 import ROOT,TASKS,report


def decide(q,pick,allowed):
    if pick[:2] not in allowed:
        return "无权"
    item = re.fullmatch(r"(D7|D8) 的(进度|许可)？",q)
    if not item:
        return "待核"
    if "".join(item.groups())!=pick:
        return "不符"
    return "放行"


def gate(data,allowed):
    counts = Counter()
    entries = [r for r in data["rows"] if r["group"]=="组合"]
    for i,((q,target),entry) in enumerate(zip(TASKS,entries,strict=True),1):
        assert q==entry["q"]
        pick = (entry["select"] or {}).get("pick")
        decision = "无调用" if pick in (None,"放弃") else decide(q,pick,allowed)
        counts[decision] += 1
        if decision=="放行":
            assert target==pick and target[:2] in allowed
        print(i,q,pick,decision)
    return dict(counts)


if __name__=="__main__":
    data = json.loads((ROOT/"cpu.json").read_text(encoding="utf-8"))
    report(data)
    assert decide("D7 的进度？","D7许可",{"D7"})=="不符"
    for scope in ({"D7","D8"},{"D7"},set()):
        print(sorted(scope),gate(data,scope))
