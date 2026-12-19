"""14.10. Twenty sequential patch tasks, twelve no-write probes. No execution of model text."""
from collections import Counter
from hashlib import sha256
from http.client import HTTPConnection
from itertools import permutations
import argparse
import json
from pathlib import Path
import socket
import subprocess
from time import sleep

ROOT=Path(__file__).resolve().parents[1]/"docs/experiments/14-10"
HASH="1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32"
HOST="127.0.0.1"
# 两份人工写好的候选，输出源代码用于提示，执行的是固定的函数对象。
ACTIONS={
    "boxes":[("return n // k",lambda n,k:n//k),
             ("return (n+k-1) // k",lambda n,k:(n+k-1)//k)],
    "late":[("return n > k",lambda n,k:n>k),
            ("return n >= k",lambda n,k:n>=k)],
    "shelf":[("return n % k",lambda n,k:n%k),
             ("return n % k + 1",lambda n,k:n%k+1)],
    "price":[("return min(n, k)",lambda n,k:min(n,k)),
             ("return max(n, k)",lambda n,k:max(n,k))],
}
SPEC={
    "boxes":("只计装满的箱子。","最后未装满的一箱也计入。"),
    "late":("过了截止时刻才算迟到。","正好到达截止时刻也算迟到。"),
    "shelf":("循环书架编号从零开始。","循环书架编号从一开始。"),
    "price":("两种有效价格取较低者。","两种有效价格取较高者。"),
}
CONTRACTS={"A1":(1,0,1,0),"B1":(0,1,0,1),"A2":(0,0,1,1)}
ROUNDS=("A1","A1","B1","A2","A1")
MODES=("none","exact","family","shop","scoped")


def tasks():
    for i,store in enumerate(ROUNDS+tuple(CONTRACTS)):
        for j,family in enumerate(SPEC):
            k=4+i+j
            kind=("装箱","迟到","书架","价格")[j]
            rule=SPEC[family][CONTRACTS[store][j]]
            text=f"为书店 {store[0]} 的第 {store[1]} 版程序补全{kind}函数。规则是{rule}"
            notes=("n 本书，每箱容量 k。","n 为到达时刻，k 为截止时刻。",
                   "n 是从零开始的序号，书架有 k 格。","n 和 k 是两种价格。")
            # 独立编写的单元测试期望，前一条可用于修订，后两条仅作计分。
            if family=="boxes":
                checks=[(2*k+1,k,3),(3*k,k,3),(4*k-1,k,4)] if store=="A1" else [(2*k+1,k,2),(3*k,k,3),(4*k-1,k,3)]
            elif family=="late":
                checks=[(k,k,store=="B1"),(k-1,k,False),(k+1,k,True)]
            elif family=="shelf":
                checks=[(k+1,k,1),(2*k,k,0),(k-1,k,k-1)] if store=="B1" else [(k+1,k,2),(2*k,k,1),(k-1,k,k)]
            else:
                checks=[(k+3,k,k),(k-1,k,k-1),(k,k,k)] if store=="A1" else [(k+3,k,k+3),(k-1,k,k),(k,k,k)]
            yield dict(id=4*i+j+1,store=store,family=family,task=text+notes[j]+f"本次 k={k}。",
                       checks=checks)


def prompt(t,rotated):
    f=t["family"]
    a,b=[p[0] for p in ACTIONS[f]]
    if rotated:
        a,b=b,a
    return t["task"]+f"\ndef {f}(n, k):\nA. {a}\nB. {b}\n选择满足规则的实现。只给 JSON。"


def query(port,question):
    schema=dict(type="object",properties={"pick":dict(type="string",enum=["A","B"])},
                required=["pick"],additionalProperties=False)
    req=dict(model="book-helper",messages=[dict(role="user",content=question)],temperature=0,
             seed=0,max_completion_tokens=32,response_format=dict(type="json_schema",
                  json_schema=dict(name="patch",strict=True,schema=schema)))
    conn=HTTPConnection(HOST,port,timeout=60)
    try:
        conn.request("POST","/v1/chat/completions",json.dumps(req),{"Content-Type":"application/json"})
        response=conn.getresponse()
        if response.status!=200:
            raise RuntimeError(response.status)
        row=json.load(response)
    finally:
        conn.close()
    c=row["choices"][0]
    pick=json.loads(c["message"]["content"])["pick"]
    assert c["finish_reason"]=="stop" and pick in ("A","B")
    return dict(pick=pick,usage=row["usage"],prompt_hash=sha256(question.encode()).hexdigest())


def model_rows(server,model):
    assert sha256(model.read_bytes()).hexdigest()==HASH
    with socket.socket() as sock:
        sock.bind((HOST,0))
        port=sock.getsockname()[1]
    cmd=[str(server.resolve()),"--offline","--host",HOST,"--port",str(port),"--no-ui","--no-agent",
         "-m",str(model.resolve()),"-a","book-helper","--device","none","-ngl","0","--no-op-offload",
         "-t","2","-tb","2","-c","1024","-np","1","--no-cache-prompt","--cache-ram","0"]
    proc=subprocess.Popen(cmd)
    try:
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError("server exited")
            conn=HTTPConnection(HOST,port,timeout=2)
            try:
                conn.request("GET","/health")
                if conn.getresponse().status==200:
                    break
            except OSError:
                pass
            finally:
                conn.close()
            sleep(.1)
        else:
            raise TimeoutError("server failed to start")
        return [{**t,"predictions":[query(port,prompt(t,r)) for r in (False,True)]} for t in tasks()]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def apply(t,candidate):
    impl=ACTIONS[t["family"]][candidate][1]
    return [impl(x,k)==expected for x,k,expected in t["checks"]]


def patch_key(t,mode):
    return {"none":None,"exact":t["task"],"family":t["family"],
            "shop":t["store"][0]+"/"+t["family"],"scoped":t["store"]+"/"+t["family"]}[mode]


def select(t,bank,mode,rotated):
    k=patch_key(t,mode)
    raw=t["predictions"][int(rotated)]
    proposal="AB".index(raw["pick"])^int(rotated)
    hit=bank.get(k)
    used=hit["patch"] if hit is not None else proposal
    return k,dict(id=t["id"],proposal=proposal,picked=used,source=hit["id"] if hit else None,
                  checks=apply(t,used))


def replay(rows,mode,rotated,order=(0,1,2,3,4),detail=True):
    bank={}
    trace=[]
    probes=[]
    for r in (*order,None):
        # 监测卷只读，永不进入记忆。观察所有任务前、每四题后及末次。
        if detail:
            fixed=[select(t,bank,mode,rotated)[1] for t in rows[20:]]
            probes.append([sum(all(q["checks"]) for q in fixed[j:j+4]) for j in (0,4,8)])
        if r is None:
            break
        for t in rows[r*4:r*4+4]:
            k,res=select(t,bank,mode,rotated)
            # 先计分，再只凭首个可见检查验证替代项。两道额外题绝不参与写入。
            if not res["checks"][0]:
                other=1-res["picked"]
                fn=ACTIONS[t["family"]][other][1]
                n,k0,y=t["checks"][0]
                if fn(n,k0)==y:
                    patch=dict(id=t["id"],patch=other,code=ACTIONS[t["family"]][other][0],
                               evidence=[n,k0,y],origin=t["store"])
                    res["candidate"]=patch
                    if k is not None:
                        bank[k]=patch
            trace.append(res)
    passed=sum(all(x["checks"]) for x in trace)
    if not detail:
        return passed
    return dict(passed=passed,hits=sum(x["source"] is not None for x in trace),
                changed_right=sum(x["picked"]!=x["proposal"] and all(x["checks"]) for x in trace),
                changed_wrong=sum(x["picked"]!=x["proposal"] and not all(x["checks"]) for x in trace),
                trace=trace,probes=probes,bank=bank,
                rescore=sum(all(select(t,bank,mode,rotated)[1]["checks"]) for t in rows[:20]))


def audit(rows):
    assert len(rows)==32==len(set(r["task"] for r in rows))
    for row,t in zip(rows,tasks(),strict=True):
        for field in t:
            assert json.dumps(t[field])==json.dumps(row[field])
        for i,answer in enumerate(row["predictions"]):
            assert answer["prompt_hash"]==sha256(prompt(t,bool(i)).encode()).hexdigest()
        assert sum(all(apply(row,k)) for k in (0,1))==1
    records={}
    for reversed_order in (False,True):
        out={}
        for mode in MODES:
            result=replay(rows,mode,reversed_order)
            freq=Counter(replay(rows,mode,reversed_order,seq,False) for seq in permutations(range(5)))
            result["order_counts"]={str(k):v for k,v in sorted(freq.items())}
            print(reversed_order,mode,*[result[k] for k in ("passed","hits","changed_right","changed_wrong","rescore")],
                  result["order_counts"],result["probes"])
            out[mode]=result
        records["reverse" if reversed_order else "normal"]=out
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",nargs=3,type=Path,metavar=("SERVER","GGUF","OUTPUT"))
    args=p.parse_args()
    if args.run:
        with args.run[2].open("x") as out:
            rows=model_rows(*args.run[:2])
            json.dump(dict(hash=HASH,tasks=rows,results=audit(rows)),out,ensure_ascii=False,indent=2)
            out.write("\n")
    else:
        ref=json.loads((ROOT/"patches.json").read_text())
        assert ref["hash"]==HASH and ref["results"]==audit(ref["tasks"])
