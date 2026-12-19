"""第 10.2 章。复算模型答卷，再向本地只读样例工具派发固定请求。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import json
from pathlib import Path
from urllib.request import Request, urlopen
from eval_book_10_1 import CARDS, URL

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs/experiments/10-2/stock-json.json"
SCHEMA = {"type":"object", "properties":{
    "edition":{"type":"string","enum":["再版"]},
    "count":{"type":["integer","null"]}},
    "required":["edition","count"],"additionalProperties":False}


def prompt(card):
    return ("仅按目录快照给出再版册数。只返回一个JSON对象，edition固定写再版，"
            "count写非负整数，没写再版则为null。快照：" + card)


def run():
    rows = []
    for mode in ("提示", "约束"):
        for tag, card, expected in CARDS:
            body = dict(model="book-helper", seed=0, temperature=0, max_completion_tokens=80,
                        messages=[{"role":"user","content":prompt(card)}])
            if mode == "约束":
                body["response_format"] = dict(type="json_schema", json_schema={
                    "name":"stock", "strict":True, "schema":SCHEMA})
            request = Request(URL,json.dumps(body).encode(),{"Content-Type":"application/json"})
            with urlopen(request,timeout=60) as f:
                result = json.load(f)
            item = result["choices"][0]
            rows.append(dict(mode=mode, source=card, answer=item["message"]["content"],
                             finish=item["finish_reason"], usage=result["usage"]))
    return rows


def unique(pairs):
    result = {}
    for k,v in pairs:
        if k in result:
            raise ValueError(k)
        result[k] = v
    return result


def invalid(value):
    raise ValueError(value)


def score(rows):
    assert len(rows) == 2*len(CARDS)
    fenced = [r["answer"] for r in rows if r["mode"] == "提示"]
    strict = [r["answer"] for r in rows if r["mode"] == "约束"]
    same = 0
    for first, second in zip(fenced,strict):
        if first.startswith("```json\n") and first.endswith("\n```"):
            try:
                a, b = (json.loads(s, object_pairs_hook=unique, parse_constant=invalid)
                        for s in (first[8:-4], second))
            except ValueError:
                continue
            same += json.dumps(a,sort_keys=True) == json.dumps(b,sort_keys=True)
    print("只剥去约定围栏后，与约束组相同的对象", same)
    for mode in ("提示", "约束"):
        saved = [r for r in rows if r["mode"] == mode]
        assert len(saved) == len(CARDS)
        count = Counter()
        for row, (_, card, expected) in zip(saved,CARDS):
            assert row["source"] == card
            if row["finish"] != "stop":
                continue
            try:
                obj = json.loads(row["answer"],object_pairs_hook=unique,parse_constant=invalid)
            except ValueError:
                continue
            count["parsed"] += 1
            if not isinstance(obj,dict) or set(obj) != {"edition","count"} or obj["edition"] != "再版":
                continue
            n = obj["count"]
            if n is not None and (type(n) is not int or n < 0):
                continue
            count["valid"] += 1
            count["right"] += ("未知" if n is None else str(n)) == expected
        print(mode, "可读、满足字段要求、数量正确", *(count[k] for k in ("parsed","valid","right")))


# 虚构数据。允许的订单由服务端给当前读者设定。
ALLOWED = frozenset({"R7"})
DATA = {"order":{"edition":"再版","qty":2,"store":"乙"},
        "pickup":{"ready":1}, "arrival":{"due":"周四","qty":1}}
TOOLS = [{"type":"function","function":{"name":name,"description":description,
    "strict":True,"parameters":{"type":"object","properties":{
        "order_id":{"type":"string"}},"required":["order_id"],"additionalProperties":False}}}
    for name,description in [("order","查订单的版次、数量和门店"),
                              ("pickup","查目前已可取的数量"),
                              ("arrival","查预计到店时间和在途数量")]]


def replay_tools():
    log = []
    def dispatch(item):
        call_id, name, args = item
        if name not in DATA:
            return call_id, "没有这种工具", 0
        if (type(args) is not dict or set(args) != {"order_id"}
                or type(args["order_id"]) is not str):
            return call_id, "参数错误", 0
        if args["order_id"] not in ALLOWED:
            return call_id, "不可查询", 0
        for attempt in (1,2):
            try:
                if call_id == "c" and attempt == 1:
                    raise TimeoutError
                return call_id, DATA[name].copy(), attempt
            except TimeoutError:
                if attempt == 2:
                    return call_id, "暂时不可用", attempt

    # 先看订单，再并行查两个独立状态。
    good = {"order_id":"R7"}
    order = dispatch(("a","order",good))
    log.append(order)
    if isinstance(order[1],dict):
        with ThreadPoolExecutor(max_workers=2) as pool:
            log.extend(pool.map(dispatch,[("b","pickup",good),("c","arrival",good)]))
    # 另外三道边界题，分别是参数非法、修正后的新调用、无权限。
    log.append(dispatch(("d","pickup",{"order_id":7})))
    log.append(dispatch(("e","pickup",good)))
    log.append(dispatch(("f","order",{"order_id":"R8"})))
    for line in log:
        print(*line)
    print("候选",len(log),"通过校验",sum(n>0 for _,_,n in log),
          "实际尝试",sum(n for _,_,n in log),
          "成功返回",sum(isinstance(body,dict) for _,body,_ in log))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,help="使用本地模型重跑并另存新文件")
    args = parser.parse_args()
    if args.run:
        if args.run.exists():
            parser.error("请指定新文件")
        records = run()
        with args.run.open("x",encoding="utf-8") as f:
            json.dump(records,f,ensure_ascii=False,indent=2)
            f.write("\n")
    else:
        records = json.loads(REFERENCE.read_text(encoding="utf-8"))
    score(records)
    replay_tools()
