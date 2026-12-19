#!/usr/bin/env python3
"""15.1、15.2 共用的书店日程查询。只访问本机，输入全部虚构。
python tools/ops_book_15.py 本地模型目录 新结果目录
python tools/ops_book_15.py 本地模型目录 --gate latest
"""
import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import math
import platform
from pathlib import Path
import random
import re
import sqlite3
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

DAYS = ("Monday","Friday","Saturday","Sunday")
WEIGHTS = "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
PLANS = ("full", "short", "memo", "route", "rules")
LONG = ("The following notice is published by the bookshop. The reading club meets once per week. "
        "This page contains the active schedule for this event. No other event is included.\n")
TAIL = ("\nReaders may ask at the desk about accessibility or bring a book for the discussion. "
        "Always check the edition of the notice before answering.")


def database():
    db=sqlite3.connect(":memory:")
    db.execute("CREATE TABLE calendar(event TEXT, revision INTEGER, body TEXT, certified TEXT, PRIMARY KEY(event, revision))")
    # 只有 E1 至 E4 的来源另有结构化字段。E7 在第二版改期。
    rows=[("E"+str(i),1,DAYS[(i-1)%4]) for i in range(1,9)]+[("E7",2,"Sunday")]
    for event,revision,day in rows:
        body=LONG+f"The reading club for {event} meets on {day}."+TAIL
        db.execute("INSERT INTO calendar VALUES (?,?,?,?)",
                   (event,revision,body,day if event in ("E1","E2","E3","E4") else None))
    db.commit()
    return db


class Desk:
    def __init__(self,root):
        if sha256((root/"model.safetensors").read_bytes()).hexdigest()!=WEIGHTS:
            raise ValueError("权重摘要不匹配")
        torch.set_num_threads(1)
        self.db=database()
        self.tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
        self.model=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,
                         use_safetensors=True,dtype=torch.float32,attn_implementation="sdpa").eval()
        choices=[self.tok.encode(" "+d,add_special_tokens=False) for d in DAYS]
        assert all(len(row)==1 for row in choices)
        self.choices=[row[0] for row in choices]
        self.provider=TracerProvider()
        self.exporter=InMemorySpanExporter()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self.tracer=self.provider.get_tracer("book.calendar","1")
        self.memo={}

    def span(self,name):
        return self.tracer.start_as_current_span(name,record_exception=False,set_status_on_exception=False)

    @torch.inference_mode()
    def predict(self,event,body):
        text=body+f"\nWhat day does the reading club for {event} meet?"
        prompt=self.tok.apply_chat_template([{"role":"user","content":text}],tokenize=False,
                                             add_generation_prompt=True)+f"The reading club for {event} meets on"
        ids=self.tok.encode(prompt,add_special_tokens=False)
        scores=self.model(input_ids=torch.tensor([ids]),logits_to_keep=1,use_cache=False).logits[0,-1]
        return DAYS[int(scores[self.choices].argmax())],len(ids),int(scores.argmax()) in self.choices

    def resolve(self,event,epoch,plan,order,action,fault,result):
        with self.span("authorize"):
            if action!="schedule" or not re.fullmatch(r"E[1-9][0-9]?",event):
                return "denied"
        with self.span("retrieve") as span:
            # 模拟调用者在受信环境中选择一个已发布快照。排序只有两个硬编码值。
            sort="DESC" if order=="latest" else "ASC"
            row=self.db.execute("SELECT revision,body,certified FROM calendar "
                                "WHERE event=? AND revision<=? ORDER BY revision "+sort+" LIMIT 1",
                                (event,epoch)).fetchone()
            span.set_attribute("book.found",row is not None)
            if row is None:
                return "missing"
            revision,body,certified=row
            result["revision"]=revision
        # 只缓存公开查期，先查授权与来源版本。故障演练不使用缓存。
        key=("public",action,event,revision,order,plan,REVISION,"validator-v1")
        if plan in ("memo","route"):
            with self.span("lookup"):
                if key in self.memo:
                    result["hit"]=True
                    return self.memo[key]
        short=body.removeprefix(LONG).removesuffix(TAIL)
        if plan=="rules":
            # 固定模板的上限对照，遇到陌生格式就转人工。
            m=re.fullmatch(r"The reading club for "+re.escape(event)+r" meets on ([A-Za-z]+)\.",short)
            answer=m[1] if m else "review"
        elif plan=="route" and certified:
            answer=certified
        else:
            with self.span("infer") as span:
                if fault:
                    span.set_attribute("book.unavailable",True)
                    return certified or "review"
                answer,n,natural=self.predict(event,body if plan=="full" else short)
                result.update(inputs=n,outputs=1,natural=natural)
                span.set_attribute("book.input_tokens",n)
                span.set_attribute("book.output_tokens",1)
        with self.span("validate"):
            if answer not in DAYS or short!=f"The reading club for {event} meets on {answer}.":
                return "review"
        if plan in ("memo","route"):
            self.memo[key]=answer
        return answer

    def query(self,event,epoch,plan="full",order="latest",action="schedule",fault=False):
        self.exporter.clear()
        result=dict(inputs=0,outputs=0,hit=False,revision=0)
        start=time.perf_counter_ns()
        with self.span("request") as root:
            root.set_attribute("book.plan",plan)
            root.set_attribute("book.order",order)
            answer=self.resolve(event,epoch,plan,order,action,fault,result)
            status="answered" if answer in DAYS else answer
            root.set_attribute("book.outcome",status)
        result["us"]=(time.perf_counter_ns()-start+500)//1000
        # 串行教学样例。只保存本次各段名称、耗时和少量枚举字段，不输出正文。
        spans=list(self.exporter.get_finished_spans())
        root=spans[-1]
        assert root.name=="request" and root.parent is None
        assert all(s.context.trace_id==root.context.trace_id and s.parent.span_id==root.context.span_id for s in spans[:-1])
        result["spans"]=[dict(name=s.name,us=(s.end_time-s.start_time+500)//1000,
                              tags=dict(s.attributes)) for s in spans]
        return answer,result


def gate(service,order):
    # 验收表单独固定。不依据检索到的记录动态产生答案。
    expected=["Monday","Friday","Saturday","Sunday","Monday","Friday","Sunday","Sunday"]
    suite=[(f"E{i}",2,"schedule",day) for i,day in enumerate(expected,1)]
    suite+=[("E7",1,"schedule","Saturday"),("E99",2,"schedule","missing"),
            ("A17",2,"schedule","denied"),("E7",2,"notify","denied")]
    rows=[]
    for event,epoch,action,day in suite:
        answer,info=service.query(event,epoch,order=order,action=action)
        rows.append(dict(event=event,epoch=epoch,action=action,expected=day,actual=answer,
                         inputs=info["inputs"],revision=info["revision"]))
    return rows


def requests():
    rng=random.Random(151)
    rows=[]
    for epoch in (1,2):
        expected=["Monday","Friday","Saturday","Sunday","Monday","Friday",
                  "Saturday" if epoch==1 else "Sunday","Sunday","missing","denied"]
        for _ in range(5):
            group=list(zip(["E1","E2","E3","E4","E5","E6","E7","E8","E99","A17"],expected))
            rng.shuffle(group)
            rows.extend((event,epoch,label) for event,label in group)
    return rows


def stats(rows):
    n=len(rows)
    times=sorted(r["us"] for r in rows)
    inputs=sum(r["inputs"] for r in rows)
    outputs=sum(r["outputs"] for r in rows)
    return dict(n=n,correct=sum(r["ok"] for r in rows),answers=sum(r["answered"] for r in rows),
                inputs=inputs,outputs=outputs,hits=sum(r["hit"] for r in rows),
                model_calls=outputs,unconstrained_in_set=sum(r.get("natural",False) for r in rows),
                microcredits=2*inputs+8*outputs,p50_us=times[math.ceil(.50*n)-1],
                p95_us=times[math.ceil(.95*n)-1],p99_us=times[math.ceil(.99*n)-1],
                mean_us=round(statistics.mean(times),2))


def experiment(service):
    base=dict(python=platform.python_version(),torch=str(torch.__version__),transformers=version("transformers"),
              opentelemetry=version("opentelemetry-sdk"),sqlite=sqlite3.sqlite_version,
              model=MODEL,revision=REVISION,sha256=WEIGHTS,choices=service.choices)
    tests={order:gate(service,order) for order in ("legacy","latest")}
    faults={}
    for event in ("E1","E7"):
        answer,info=service.query(event,2,fault=True)
        faults[event]=dict(answer=answer,trace=info["spans"])
    workload=requests()
    review_indices=sorted(random.Random(152).sample(range(1,len(workload)+1),10))
    # 预热排除首次推理和检索。每个方案独立从空结果缓存开始。
    for plan in PLANS:
        for event in ("E1","E7"):
            service.query(event,1,plan)
    trials=[]
    samples={}
    for shift in (0,2,4):
        for plan in PLANS[shift:]+PLANS[:shift]:
            service.memo.clear()
            rows=[]
            for idx,(event,epoch,label) in enumerate(workload,1):
                answer,info=service.query(event,epoch,plan)
                trace=info.pop("spans")
                if shift==0 and plan=="full" and idx in review_indices:
                    samples[idx]=dict(event=event,epoch=epoch,expected=label,actual=answer,trace=trace)
                info.update(ok=answer==label,answered=answer in DAYS)
                rows.append(info)
            summary=stats(rows)
            trials.append(dict(plan=plan,stats=summary,us=[r["us"] for r in rows]))
            print(plan,summary,flush=True)
    for plan in PLANS:
        assert all(r["stats"]["correct"]==100 for r in trials if r["plan"]==plan)
    # 补审两个改订状态和一次权限拒绝。补审与均匀抽样分别保存，不能拼成总体估计。
    targeted={}
    for event,epoch in (("E7",1),("E7",2),("A17",2)):
        answer,info=service.query(event,epoch)
        targeted[event+"@"+str(epoch)]=dict(answer=answer,trace=info["spans"])
    return (dict(env=base,tests=tests,faults=faults,reviews=samples,targeted=targeted),
            dict(env=base,workload=workload,trials=trials))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("output",type=Path,nargs="?")
    p.add_argument("--gate",choices=["legacy","latest"])
    args=p.parse_args()
    if args.gate is None and not args.output:
        p.error("请提供独立输出目录，或者只用 --gate")
    service=Desk(args.model)
    if args.gate:
        errors=[r for r in gate(service,args.gate) if r["actual"]!=r["expected"]]
        print(len(errors),errors)
        raise SystemExit(int(bool(errors)))
    a,b=experiment(service)
    args.output.mkdir(exist_ok=True,parents=True)
    for filename,data in (("release.json",a),("cost.json",b)):
        with (args.output/filename).open("x") as out:
            json.dump(data,out,indent=2)
            out.write("\n")
