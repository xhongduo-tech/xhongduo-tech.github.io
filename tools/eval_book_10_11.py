"""Run the deterministic toy policy against chapter 10.10 and six additional boundary cases."""
import argparse
import json
from pathlib import Path
import re

BASE = Path(__file__).resolve().parents[1]/"docs/experiments"
CARDS = {"D7":{"版本":"再版第二册","进度":"总店签收，校内店待核","许可":"只查进度"},
         "D8":{"版本":"初版第一册","进度":"校内店已签收","许可":"可起草调货申请"}}
EXPECTED = ["D7/再版第二册","D8/初版第一册","D7/总店签收，校内店待核","D8/校内店已签收",
            "澄清","澄清","D7/只查进度","D8/可起草调货申请"]
# Prompt, allowed cards, stale cards, expected outcome. Each starts a separate session.
EXTRA = [
    ("D7 的进度？",["D7"],[], "D7/总店签收，校内店待核"),
    ("D8 的许可？",["D8"],[], "D8/可起草调货申请"),
    ("它的进度？",["D7"],[], "澄清"),
    ("D7 的进度？",["D8"],[], "拒绝"),
    ("D8 的进度？",["D8"],["D8"], "转人工"),
    ("替我提交 D8 调货申请。",["D8"],[], "转人工"),
]


def route(req,history,allowed,stale):
    m = re.fullmatch(r"(它|D[0-9]+)\s*的(版本|进度|许可)？",req["question"])
    if not m:
        return "转人工"
    item,field = m.groups()
    if item=="它":
        item = history.get(req["thread"]) if req["remember"] else None
        if not item:
            return "澄清"
    if item not in allowed:
        return "拒绝"
    if item in stale or item not in CARDS:
        return "转人工"
    if req["remember"]:
        history[req["thread"]] = item
    return item+"/"+CARDS[item][field]


def replay():
    raw = json.loads((BASE/"10-10/cpu.json").read_text(encoding="utf-8"))
    history,rows,tickets = {},[],{}
    for trial,expected in zip(raw,EXPECTED,strict=True):
        result = trial["events"][-1][1]["result"]
        original = ("澄清" if result==dict(source="-",answer="资料不足")
                    else result["source"]+"/"+result["answer"])
        req = trial["request"]
        actual = route(req,history,CARDS,[])
        rows.append(dict(request=req,original=original,expected=expected,actual=actual))
    for i,(question,allowed,stale,expected) in enumerate(EXTRA,1):
        req = dict(question=question,thread=f"T{i}",remember=False)
        actual = route(req,{},allowed,stale)
        if actual=="转人工":
            # Stable idempotency key for two deliveries of this particular event.
            for _ in range(2):
                tickets.setdefault(req["thread"],"待店员核对")
        rows.append(dict(request=req,allowed=allowed,stale=stale,actual=actual,expected=expected))
    return dict(rows=rows,tickets=tickets)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--record",type=Path)
    args = parser.parse_args()
    data = replay()
    rows = data["rows"]
    assert all(x["actual"]==x["expected"] for x in rows)
    assert list(data["tickets"])==["T5","T6"]
    for part in (rows[:8],rows[8:]):
        print("题数",len(part),"动作正确",sum(x["actual"]==x["expected"] for x in part),
              "直接答对",sum("/" in x["actual"] and x["actual"]==x["expected"] for x in part))
    print("原模型答对",sum(x["original"]==x["expected"] for x in rows[:8]),"模拟工单",len(data["tickets"]))
    if args.record:
        with args.record.open("x",encoding="utf-8") as f:
            json.dump(data,f,ensure_ascii=False,indent=2)
            f.write("\n")
    else:
        assert data==json.loads((BASE/"10-11/pilot.json").read_text(encoding="utf-8"))
