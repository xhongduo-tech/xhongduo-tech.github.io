"""Local stream and memory checks. Default mode replays recorded observations."""
import argparse
from contextlib import contextmanager
from http.client import HTTPConnection
import json
from pathlib import Path
import socket
import tempfile
from threading import Thread
from time import perf_counter,sleep

REF = Path(__file__).resolve().parents[1]/"docs/experiments/10-10/cpu.json"
# Thread, question, save+retrieve permission, intended source, answer, expected count of prior turns
TASKS = [
    ("甲","D7 的版本？",True,"D7","再版第二册",0),
    ("乙","D8 的版本？",True,"D8","初版第一册",0),
    ("甲","它的进度？",True,"D7","总店签收，校内店待核",1),
    ("乙","它的进度？",True,"D8","校内店已签收",1),
    ("丙","它的许可？",True,"-","资料不足",0),
    ("甲","它的许可？",False,"-","资料不足",0),
    ("甲","它的许可？",True,"D7","只查进度",2),
    ("乙","它的许可？",True,"D8","可起草调货申请",2),
]
FACTS = {"D7":{"再版第二册","总店签收，校内店待核","只查进度"},
         "D8":{"初版第一册","校内店已签收","可起草调货申请"},"-":{"资料不足"}}


@contextmanager
def serve(file):
    import uvicorn
    from chat_book_10_10 import make_app
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        server = uvicorn.Server(uvicorn.Config(make_app(file),log_level="warning"))
        th = Thread(target=server.run,kwargs={"sockets":[sock]},daemon=True)
        th.start()
        try:
            for _ in range(200):
                if server.started:
                    break
                sleep(.05)
            assert server.started
            yield sock.getsockname()[1]
        finally:
            server.should_exit = True
            th.join(timeout=10)
            assert not th.is_alive()


def history(port,thread):
    from urllib.parse import quote
    c = HTTPConnection("127.0.0.1",port,timeout=5)
    try:
        c.request("GET","/history/"+quote(thread))
        r = c.getresponse()
        assert r.status==200
        return json.load(r)
    finally:
        c.close()


def run_one(port,row):
    thread,q,keep,*_ = row
    args = dict(thread=thread,question=q,remember=keep)
    c = HTTPConnection("127.0.0.1",port,timeout=36)
    before = history(port,thread)
    start = perf_counter()
    try:
        c.request("POST","/chat",json.dumps(args),{"Content-Type":"application/json"})
        r = c.getresponse()
        assert r.status==200 and r.getheader("Content-Type").startswith("text/event-stream")
        fields,events = {},[]
        for buf in r:
            line = buf.decode().rstrip("\r\n")
            if line.startswith(":"):
                continue
            if line:
                name,val = line.split(": ",1)
                fields[name] = val
            elif fields:
                events.append([fields["event"],json.loads(fields["data"]),
                               round(1000*(perf_counter()-start),2)])
                fields.clear()
    finally:
        c.close()
    after = history(port,thread)
    return dict(request=args,events=events,before=before,after=after)


def measure():
    runs = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"history.db"
        for stage in (TASKS[:2],TASKS[2:]):
            with serve(path) as port:
                runs.extend(run_one(port,t) for t in stage)
    return runs


def report(records):
    from statistics import median
    channels = {}
    correct,matched = 0,0
    for task,trial in zip(TASKS,records,strict=True):
        name,q,keep,source,expected,prior = task
        assert trial["request"]==dict(thread=name,question=q,remember=keep)
        assert channels.get(name,[])==trial["before"]
        events = trial["events"]
        assert events[0][:2]==["start",{"turns":prior}] and events[-1][0]=="done"
        assert all(e[0]=="draft" for e in events[1:-1])
        done = events[-1][1]
        answer = done["result"]
        assert json.loads("".join(e[1] for e in events[1:-1]))==answer
        assert done["saved"]==keep
        if keep:
            saved = trial["after"]
            assert saved[-2]==dict(role="user",content=q)
            assert saved[-1]["role"]=="assistant" and json.loads(saved[-1]["content"])==answer
            assert saved[:-2]==trial["before"][-2:]
            channels[name] = saved
        else:
            assert trial["before"]==trial["after"]
        agree = answer["answer"] in FACTS[answer["source"]]
        ok = answer==dict(answer=expected,source=source)
        matched += agree
        correct += ok
        print(name,q,keep,prior,answer,agree,ok,events[0][2],events[1][2],events[-1][2])
    print("条目相符",matched,"回答与来源正确",correct)
    print("中位数", [median(t["events"][i][2] for t in records) for i in (0,1,-1)])
    chinese = [next((ms for tag,part,ms in t["events"] if tag=="draft"
                    and any("一"<=ch<="龥" for ch in part)),None) for t in records]
    print("首次中文",chinese,"中位数",median(chinese) if None not in chinese else "有转义或缺项")
    print("token",sum(t["events"][-1][1]["tokens"] for t in records))


def offline_check():
    """For illustration, run only after the local model server has stopped."""
    with tempfile.TemporaryDirectory() as tmp:
        with serve(Path(tmp)/"history.db") as port:
            row = run_one(port,TASKS[0])
            assert row["events"][-1][0]=="failed" and row["before"]==row["after"]==[]
            print(row)
            return row


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path)
    parser.add_argument("--offline-check",action="store_true")
    args = parser.parse_args()
    if args.run:
        if args.offline_check:
            rows = offline_check()
        else:
            rows = measure()
            report(rows)
        with args.run.open("x",encoding="utf-8") as output:
            json.dump(rows,output,ensure_ascii=False,indent=2)
            output.write("\n")
    else:
        report(json.loads(REF.read_text(encoding="utf-8")))
        offline = json.loads(REF.with_name("offline.json").read_text(encoding="utf-8"))
        assert [e[0] for e in offline["events"]] == ["start","failed"]
        assert offline["before"]==offline["after"]==[]
        print("模型离线，未写入",offline["events"])
