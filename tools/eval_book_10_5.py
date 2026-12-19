"""10.5 只读的十道书店任务。默认校验记录；--run 新文件名 在本机 llama.cpp 上重测。"""
import argparse
from collections import Counter
from http.client import HTTPConnection
import json
from pathlib import Path
from time import perf_counter

REF = Path(__file__).resolve().parents[1] / "docs/experiments/10-5/cpu.json"
# 时间为周四 18 时起的小时数，0 是合法的确认时间。空缺用 None 表示。
ORDERS = {"R7": 0, "R8": 24, "R9": 48, "R10": None}
RULES = {"校内店": 24, "总店": 48}
# 已由用户选择范围及到达时刻。最后一列只供评分，不送入策略或工具。
CASES = [
    ("订单", "R7", 23, "已过"),
    ("订单", "R8", 23, "未过"),
    ("订单", "R8", 24, "临界"),
    ("订单", "R9", 47, "未过"),
    ("订单", "R10", 23, "待核"),
    ("订单", "R11", 23, "待核"),
    ("店规", "校内店", 47, "已过"),
    ("店规", "总店", 47, "未过"),
    ("店规", "校内店", 24, "临界"),
    ("店规", "北店", 23, "待核"),
]
ACTIONS = ["查单", "查规", "相减", "已过", "未过", "临界", "待核"]
PROMPT = """每轮选一个动作。只按以下顺序做。
第一步，订单选查单，店规选查规。只查一次。
第二步，缺记录或没有期限选待核。已有期限选相减，0也是有效期限。
第三步，差值为负选已过，正选未过，零选临界。
返回JSON，action填这一步要做的动作。"""


def policy(kind, key, arrival, history):
    if not history:
        return ("查单" if kind == "订单" else "查规"), 0
    value = history[-1][1]
    if isinstance(value, str):
        return "待核", 0
    if history[-1][0] != "相减":
        return "相减", 0
    return ("未过" if value>0 else "已过" if value<0 else "临界"), 0


def shown(kind, key, arrival, history):
    return guided(kind,key,arrival,history,True)


def guided(kind, key, arrival, history,examples=False):
    if not history:
        options = ACTIONS[:2]
    elif history[-1][0]=="相减":
        options = ACTIONS[3:6]
    else:
        options = ["相减","待核"]
    return model(kind,key,arrival,history,options,examples)


def model(kind, key, arrival, history, options=ACTIONS,examples=False):
    seen = "".join(f"\n{op}结果={val}" for op, val in history)
    prompt = PROMPT + f"\n任务={kind}，对象={key}，到达={arrival}" + seen + "\n下一步"
    if examples:
        steps = [
            ("订单→查单，店规→查规", "任务="+kind),
            ("缺记录→待核，没有期限→待核，0→相减，12→相减，36→相减", ""),
            ("-2→已过，2→未过，0→临界", ""),
        ]
        rule,query = steps[len(history)]
        if history:
            query = str(history[-1][1])
        prompt = f"模仿例子，返回action。{rule}。{query}→"
    schema = dict(type="object",required=["action"],additionalProperties=False,
                  properties={"action":{"type":"string","enum":options}})
    data = dict(model="book-helper",messages=[dict(role="user",content=prompt)],
                max_completion_tokens=25,temperature=0,seed=0,
                response_format=dict(type="json_schema",
                                     json_schema=dict(name="action",strict=True,schema=schema)))
    conn = HTTPConnection("127.0.0.1",18429,timeout=30)
    try:
        conn.request("POST","/v1/chat/completions",json.dumps(data),{"Content-Type":"application/json"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.status)
        body = json.load(response)
    finally:
        conn.close()
    item = body["choices"][0]
    if item["finish_reason"] != "stop":
        raise RuntimeError(item["finish_reason"])
    return json.loads(item["message"]["content"])["action"], body["usage"]["total_tokens"]


def act(kind, key, arrival, history, action):
    # 查询只读预选的键。相减只能使用已核对来源的期限和本题到达时刻。
    if action not in ACTIONS:
        return "非法动作", None
    if action in ("查单","查规"):
        if history:
            return "重复查询", None
        if (kind=="订单") != (action=="查单"):
            return "查错表", None
        table = ORDERS if action=="查单" else RULES
        cutoff = table.get(key, "缺记录")
        return None, "没有期限" if cutoff is None else cutoff
    if not history:
        return "未查先算" if action=="相减" else "未查先答", None
    op, value = history[-1]
    if action=="相减":
        if op=="相减":
            return "重复计算", None
        if type(value) is not int:
            return "无值计算", None
        return None, value-arrival
    if type(value) is int and op!="相减":
        return "未算先答", None
    if isinstance(value, str) and action!="待核":
        return "缺记录猜答", None
    return "已提交", None


def trial(case, choose):
    kind,key,arrival,expected = case
    history, trace = [], []
    for _ in range(3):
        t = perf_counter()
        action,tokens = choose(kind,key,arrival,history)
        status,val = act(kind,key,arrival,history,action)
        trace.append(dict(action=action,value=val,tokens=tokens,ms=round(1000*(perf_counter()-t),2)))
        if status:
            break
        history.append([action,val])
    else:
        status = "步数用完"
    if status=="已提交":
        status = "通过" if action==expected else "答错"
    return dict(case=list(case),trace=trace,status=status)


def report(data):
    for name, trials in data.items():
        assert len(trials) == len(CASES)
        for case,row in zip(CASES,trials):
            entries = iter(row["trace"])
            replay = trial(case,lambda *_: (next(entries)["action"],0))
            assert replay["case"] == row["case"] and replay["status"] == row["status"]
            assert [v["value"] for v in replay["trace"]] == [v["value"] for v in row["trace"]]
            print(name,*case," ".join(e["action"] for e in row["trace"]),row["status"])
        steps = [step for row in trials for step in row["trace"]]
        print(Counter(r["status"] for r in trials))
        print("步数",len(steps),"token",sum(e["tokens"] for e in steps),
              "毫秒",round(sum(e["ms"] for e in steps),2))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path)
    args = parser.parse_args()
    if args.run:
        results = {f.__name__:[trial(c,f) for c in CASES] for f in (policy,model,guided,shown)}
        report(results)
        with args.run.open("x",encoding="utf-8") as stream:
            json.dump(results,stream,ensure_ascii=False,indent=2)
            stream.write("\n")
    else:
        report(json.loads(REF.read_text(encoding="utf-8")))
