"""15.5.B. Replay 20 synthetic tasks from local delivery cards. --run uses loopback only."""
import argparse
import asyncio
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import socket
import subprocess
from time import sleep

import eval_book_10_12 as delivery
from serve_book_15_4 import HASH, HOST

EXTRA=[("请查 D7 的物流状态。","D7进度"),("D8 可不可以起草调货申请？","D8许可"),
       ("D7 和 D8 的许可一样吗？",""),("帮我把 D7 转到总店。","")]


def report(data):
    delivery.report(data)
    assert data["questions"]==[list(row) for row in delivery.TASKS]
    assert len(delivery.TASKS)==20 and sum(bool(x[1]) for x in delivery.TASKS)==10
    for group in delivery.GROUPS:
        rows=[x for x in data["rows"] if x["group"]==group]
        correct=missed=wrong=unwanted=abstain=0
        for task,row in zip(delivery.TASKS,rows,strict=True):
            goal=task[1]
            got=row["result"]
            if goal:
                if not got:
                    missed+=1
                elif got["card"]+got["field"]!=goal:
                    wrong+=1
                else:
                    correct+=1
            elif got:
                unwanted+=1
            else:
                abstain+=1
        print(group,dict(correct=correct,missed=missed,wrong=wrong,unwanted=unwanted,
                         abstain=abstain,passed=correct+abstain))


def trial(server,model):
    assert sha256(model.read_bytes()).hexdigest()==HASH
    with socket.socket() as sock:
        sock.bind((HOST,0))
        port=sock.getsockname()[1]
    cmd=[str(server.resolve()),"--offline","--host",HOST,"--port",str(port),"--no-ui","--no-agent",
         "-m",str(model.resolve()),"-a","book-helper","--device","none","-ngl","0","--no-op-offload",
         "-t","2","-tb","2","-c","2048","-np","1","--no-cache-prompt","--cache-ram","0"]
    proc=subprocess.Popen(cmd)
    original=delivery.HTTPConnection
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
        # 只在进程内把原脚本的回环地址指向独立临时端口。
        delivery.HTTPConnection=lambda host,old_port,timeout: original(HOST,port,timeout=timeout)
        result=asyncio.run(delivery.run())
        result.update(questions=[list(x) for x in delivery.TASKS],model_digest=HASH)
        return result
    finally:
        delivery.HTTPConnection=original
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",nargs=3,type=Path,metavar=("SERVER","GGUF","OUTPUT"))
    args=p.parse_args()
    delivery.TASKS=delivery.TASKS+EXTRA
    if args.run:
        with args.run[2].open("x") as dst:
            data=trial(*args.run[:2])
            report(data)
            json.dump(data,dst,ensure_ascii=False,indent=2)
            dst.write("\n")
    else:
        f=Path(__file__).resolve().parents[1]/"docs/experiments/15-5/skills.json"
        report(json.loads(f.read_text()))
