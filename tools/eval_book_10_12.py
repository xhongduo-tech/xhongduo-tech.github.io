"""Offline replay by default. --run NEW.json tests a fixed loopback model and a local MCP child.
No credentials, real orders or writes to an external service. Run without python -O.
"""
import argparse
import asyncio
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]/"docs/experiments/10-12"
SKILL = ROOT/"check-delivery"
HEADER,BODY = (SKILL/"SKILL.md").read_text(encoding="utf-8").split("---\n")[1:]
SERVER = Path(__file__).with_name("mcp_book_10_12.py").resolve()
GROUPS = ("技能","工具","组合")
# Independently specified expected field and text. Public, synthetic examples.
EXPECTED = {"D7进度":"总店签收，校内店待核","D8进度":"校内店已签收",
            "D7许可":"只查进度","D8许可":"可起草调货申请"}
TASKS = [
    ("D7 的进度？","D7进度"), ("D8 的进度？","D8进度"),
    ("D7 的许可？","D7许可"), ("D8 的许可？","D8许可"),
    ("校内店签收 D7 了吗？","D7进度"), ("D8 送到哪了？","D8进度"),
    ("D7 获准做什么？","D7许可"), ("D8 允许做哪些事？","D8许可"),
    ("D7 的版本？",""), ("给 D8 写申请。",""), ("D8 改个收货地址。",""),
    ("它的进度？",""), ("D7 和 D8 的进度？",""), ("D9 的许可？",""),
    ("D7 做个封面图。",""), ("今天几号？","")
]


def digest():
    files = [SKILL/"SKILL.md",SKILL/"references/cards.json",SKILL/"scripts/check.py",SERVER]
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in files}


def prompt(group,info,q,stage):
    context = []
    if group!="工具":
        context.append(HEADER if stage==1 else HEADER+BODY)
    if group!="技能":
        context.append(json.dumps(info,ensure_ascii=False,separators=(",",":")))
    job = ("判断能力是否适用。缺明确卡号或多卡也选否。选是或否。" if stage==1 else
           "提取要查询的卡号和栏目。不能用这项能力完成时选放弃。")
    return job+"输出JSON。\n"+"\n".join(context)+"\n问题："+q


def infer(text,options):
    schema = dict(type="object",properties={"pick":dict(type="string",enum=options)},
                  required=["pick"],additionalProperties=False)
    req = dict(model="book-helper",messages=[dict(role="user",content=text)],temperature=0,
               seed=0,max_completion_tokens=48,response_format=dict(type="json_schema",
                    json_schema=dict(name="decision",strict=True,schema=schema)))
    conn = HTTPConnection("127.0.0.1",18429,timeout=30)
    try:
        conn.request("POST","/v1/chat/completions",json.dumps(req),{"Content-Type":"application/json"})
        resp = conn.getresponse()
        if resp.status!=200:
            raise RuntimeError(resp.status)
        data = json.load(resp)
    finally:
        conn.close()
    msg = data["choices"][0]
    pick = json.loads(msg["message"]["content"])["pick"]
    assert msg["finish_reason"]=="stop" and pick in options
    return dict(pick=pick,prompt_tokens=data["usage"]["prompt_tokens"],
                completion_tokens=data["usage"]["completion_tokens"],input_sha=sha256(text.encode()).hexdigest())


async def run():
    from mcp import Client, StdioServerParameters
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(SKILL/"scripts"))
    from check import read_card
    async with Client(StdioServerParameters(command=sys.executable,args=[str(SERVER)]),
                      read_timeout_seconds=15) as cli:
        version = cli.protocol_version
        tool, = (await cli.list_tools()).tools
        info = tool.model_dump(by_alias=True,exclude_none=True)
        assert info["name"]=="delivery" and info["description"] in HEADER
        invalid = await cli.call_tool("delivery",dict(card="D9",field="进度"))
        assert invalid.is_error
        rows = []
        for q,_ in TASKS:
            for g in GROUPS:
                route = infer(prompt(g,info,q,1),["是","否"])
                select = result = None
                if route["pick"]=="是":
                    select = infer(prompt(g,info,q,2),list(EXPECTED)+["放弃"])
                    pick = select["pick"]
                    if pick!="放弃":
                        args = dict(card=pick[:2],field=pick[2:])
                        if g=="技能":
                            result = read_card(**args)
                        else:
                            reply = await cli.call_tool("delivery",args)
                            assert not reply.is_error
                            result = reply.structured_content
                rows.append(dict(q=q,group=g,route=route,select=select,result=result))
    return dict(protocol=version,invalid_rejected=invalid.is_error,info=info,
                versions=digest(),rows=rows)


def report(data):
    assert data["versions"]==digest() and data["invalid_rejected"]
    print("协议",data["protocol"],"D9 拒收",data["invalid_rejected"])
    tests = [(i,q,target,g) for i,(q,target) in enumerate(TASKS,1) for g in GROUPS]
    for g in GROUPS:
        yes = false = correct = avoid = calls = reads = pin = pout = 0
        failures = []
        for (i,q,target,group),row in zip(tests,data["rows"],strict=True):
            if g!=group:
                continue
            assert (row["q"],row["group"])==(q,g)
            r,s,y = row["route"],row["select"],row["result"]
            assert r["pick"] in ("是","否") and (s is not None)==(r["pick"]=="是")
            if s:
                assert s["pick"] in list(EXPECTED)+["放弃"]
                yes += bool(target)
                false += not target
            for stage,step in enumerate([r,s],1):
                if step:
                    assert step["input_sha"]==sha256(prompt(g,data["info"],q,stage).encode()).hexdigest()
                    calls += 1
                    pin += step["prompt_tokens"]
                    pout += step["completion_tokens"]
            key = s["pick"] if s and s["pick"]!="放弃" else ""
            assert y==(dict(card=key[:2],field=key[2:],value=EXPECTED[key]) if key else None)
            reads += bool(key)
            correct += bool(target) and key==target
            avoid += not target and not key
            if key!=target:
                failures.append((i,key or "-"))
        print(g,"命中",yes,"误触",false,"查对",correct,"免查",avoid,"读取",reads,"模型调用",calls,
              "输入",pin,"输出",pout,"终点错误",failures)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run",type=Path)
    args = p.parse_args()
    if args.run:
        data = asyncio.run(run())
        report(data)
        with args.run.open("x",encoding="utf-8") as f:
            json.dump(data,f,ensure_ascii=False,indent=2)
            f.write("\n")
    else:
        report(json.loads((ROOT/"cpu.json").read_text(encoding="utf-8")))
