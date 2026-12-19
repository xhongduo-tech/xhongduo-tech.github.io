"""固定资料卡研究助手。默认重放报告，--run 新.json 才调用 127.0.0.1 的 llama.cpp。
协调者与三个专家只有读取本题固定卡片、交付本地报告两种能力，不读网络资料。
"""
import argparse
from collections import Counter
from http.client import HTTPConnection
import json
from pathlib import Path
from time import perf_counter

REF = Path(__file__).resolve().parents[1]/"docs/experiments/10-8/cpu.json"
FIELDS = {"book":"缺书版本与册次", "scan":"最新配送状态", "limit":"用户允许的操作"}
SOURCES = {"book":("再版第二册","初版第一册"),
           "scan":("总店签收，校内店待核","校内店已签收"),
           "limit":("仅核对配送进度","允许起草调货申请")}
# 前八题穷举有效卡在 1、2 号位置的排列，最后四题分别有资料缺口。
GOLD = ("111","112","121","122","211","212","221","222","012","201","120","000")


def task(i):
    number = 7+i
    cards = {}
    for j,field in enumerate(FIELDS):
        value = (i//(2**j))%2
        cards[field] = {}
        for idx in (1,2):
            valid = idx==int(GOLD[i][j])
            tag = f"D{number}" if valid or j==1 else f"D{number+30}"
            stamp = "旧版已撤回" if not valid and j==1 else "现行"
            if GOLD[i][j]=="0":
                tag = f"D{number+30+idx}"
            text = SOURCES[field][value if valid else 1-value]
            cards[field][str(idx)] = f"{tag} {stamp} {text}"
    return f"D{number}", cards


def read(cards,choices):
    """只返回当前角色有权看的资料中，实际请求打开的卡。0 表示没有材料。"""
    if set(choices)!=set(cards):
        raise ValueError(choices)
    result = {}
    for key,name in choices.items():
        if name=="0":
            result[key] = {}
        else:
            result[key] = {name:cards[key][name]}
    return result


def select(role,number,cards,feedback=""):
    fields = list(cards)
    intro = f"你是{role}。为{number}选取当前可用的研究资料。只选本任务号、现行的卡。"
    intro += "每栏输出选中的编号，缺材料填0。返回JSON。"
    lines = []
    props = {}
    for field,items in cards.items():
        props[field] = {"type":"string","enum":["0"]+sorted(items,key=int)}
        lines.append(field+" "+FIELDS[field]+"\n"+"\n".join(k+". "+v for k,v in items.items()))
    question = intro+feedback+"\n"+"\n".join(lines)
    schema = dict(type="object",required=fields,properties=props,additionalProperties=False)
    body = dict(model="book-helper",temperature=0,seed=0,max_completion_tokens=55,
                messages=[dict(role="user",content=question)],
                response_format=dict(type="json_schema",
                                     json_schema=dict(name="pick",strict=True,schema=schema)))
    before = perf_counter()
    conn = HTTPConnection("127.0.0.1",18429,timeout=30)
    try:
        conn.request("POST","/v1/chat/completions",json.dumps(body),{"Content-Type":"application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            raise RuntimeError(resp.status)
        data = json.load(resp)
    finally:
        conn.close()
    msg = data["choices"][0]
    if msg["finish_reason"]!="stop":
        raise RuntimeError(msg)
    answers = json.loads(msg["message"]["content"])
    selected = read(cards,answers)
    return dict(role=role,actions=answers,report=selected,
                prompt=data["usage"]["prompt_tokens"],output=data["usage"]["completion_tokens"],
                ms=round((perf_counter()-before)*1000,2))


def experiment(i):
    number,cards = task(i)
    # 单助手与协调者共用报告角色，每位专家只看到自己负责的一类卡。
    solo = select("研究员",number,cards)
    workers,shared = [],{}
    for field in FIELDS:
        worker = select(FIELDS[field]+"研究员",number,{field:cards[field]})
        workers.append(worker)
        shared.update(worker["report"])
    manager = select("研究员",number,shared)
    return dict(task=number,cards=cards,solo=solo,workers=workers,manager=manager)


def replay(entry,i):
    number,cards = task(i)
    assert entry["task"]==number and entry["cards"]==cards
    # 独立检查题目中的可引用标签，不把答案发给任何一次模型调用。
    targets = []
    for values in cards.values():
        ok = [idx for idx,text in values.items() if text.split()[:2]==[number,"现行"]]
        assert len(ok)<=1
        targets.append(ok[0] if ok else "0")
    assert "".join(targets)==GOLD[i]
    def verify(step,source):
        assert read(source,step["actions"])==step["report"]
        return "".join(step["actions"][key] for key in source)
    solo,workers,manager = entry["solo"],entry["workers"],entry["manager"]
    combined,shared = "",{}
    for field,worker in zip(FIELDS,workers,strict=True):
        combined += verify(worker,{field:cards[field]})
        shared.update(worker["report"])
    return {"单助手":(verify(solo,cards),[solo]),
            "直接拼接":(combined,workers),
            "协调者复核":(verify(manager,shared),workers+[manager])}


def challenge(number,cards,step):
    # 按建议的本地卡片核验任务号和现行标记。没有建议就没有来自卡片的纠错反馈。
    bad = [name for name,rows in step["report"].items()
           for text in rows.values() if text.split()[:2] != [number,"现行"]]
    if not bad:
        return ""
    return "上次的"+",".join(bad)+"栏目引用了别的任务或已撤回的卡。请更正，不合格就填0。"


def repair(entry):
    """协调程序只退回来源不合格的报告，最多重查一次；协调模型仅能查看专家交来的卡。"""
    number,cards = entry["task"],entry["cards"]
    def retry(step,source):
        msg = challenge(number,source,step)
        return select(step["role"],number,source,msg) if msg else None
    solo = retry(entry["solo"],cards)
    repairs,shared = [],{}
    for field,worker in zip(FIELDS,entry["workers"],strict=True):
        correction = retry(worker,{field:cards[field]})
        repairs.append(correction)
        shared.update((correction or worker)["report"])
    review = select("研究员",number,shared)
    return dict(corrected=solo,repairs=repairs,review=review)


def checked_replay(entry):
    number,cards = entry["task"],entry["cards"]
    solo_path,team_path = [],[]
    def use(step,repair,source,path):
        assert bool(challenge(number,source,step)) == bool(repair)
        path.append(step)
        if repair:
            assert read(source,repair["actions"])==repair["report"]
            path.append(repair)
        return repair or step
    final = use(entry["solo"],entry["corrected"],cards,solo_path)
    shared = {}
    for field,worker,repair in zip(FIELDS,entry["workers"],entry["repairs"],strict=True):
        final_step = use(worker,repair,{field:cards[field]},team_path)
        shared.update(final_step["report"])
    review = entry["review"]
    assert review["report"]==read(shared,review["actions"])
    team_path.append(review)
    def code(s):
        return "".join(s["actions"][field] for field in FIELDS)
    return {"单助手退回":(code(final),solo_path),"团队退回":(code(review),team_path)}


def report(data):
    assert len(data)==len(GOLD)
    counts = {}
    for i,entry in enumerate(data):
        scores = replay(entry,i)
        scores.update(checked_replay(entry))
        print(entry["task"],GOLD[i],*(a for a,_ in scores.values()))
        for name,(answer,steps) in scores.items():
            c = counts.setdefault(name,Counter())
            c.update(dict(full=int(answer==GOLD[i]),calls=len(steps)))
            for key in ("prompt","output","ms"):
                c[key] += sum(step[key] for step in steps)
            for gold,value in zip(GOLD[i],answer):
                c["correct" if value==gold else
                  "false_cite" if gold=="0" else
                  "miss" if value=="0" else "wrong"] += 1
    for name,c in counts.items():
        print(name,dict(c),"tokens",c["prompt"]+c["output"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path)
    args = parser.parse_args()
    if args.run:
        data = []
        for i in range(len(GOLD)):
            row = experiment(i)
            row.update(repair(row))
            data.append(row)
            print(data[-1]["task"],"完成",flush=True)
        with args.run.open("x",encoding="utf-8") as out:
            json.dump(data,out,ensure_ascii=False,indent=2)
            out.write("\n")
    else:
        data = json.loads(REF.read_text(encoding="utf-8"))
    report(data)
