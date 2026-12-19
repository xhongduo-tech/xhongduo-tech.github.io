"""15.4.6: isolated loopback llama.cpp SSE measurement. No GPU, external requests or tool execution."""
import argparse
from hashlib import sha256
from http.client import HTTPConnection
import json
from pathlib import Path
import socket
import subprocess
from time import perf_counter_ns,sleep

HASH="74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db"
HOST="127.0.0.1"
N=32


def issue(port,index,cache):
    q=("Use only the following schedule. Repeat the requested row and give a short explanation.\n"
       +"".join(f"Reading group E{i} has {i+2} seats.\n" for i in range(1,N+1))
       +f"How many seats does reading group E{index} have?")
    body=dict(model="book-helper",temperature=0,seed=0,max_completion_tokens=12,
              stream=True,stream_options={"include_usage":True},cache_prompt=cache,
              messages=[dict(role="user",content=q)])
    payload=json.dumps(body)
    conn=HTTPConnection(HOST,port,timeout=45)
    start=perf_counter_ns()
    first=usage=reason=None
    parts=[]
    try:
        conn.request("POST","/v1/chat/completions",payload,{"Content-Type":"application/json"})
        resp=conn.getresponse()
        if resp.status!=200:
            raise RuntimeError(resp.status)
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            if line[5:].strip()==b"[DONE]":
                break
            obj=json.loads(line[5:])
            usage=obj.get("usage") or usage
            for pick in obj["choices"]:
                text=pick["delta"].get("content")
                if text:
                    if first is None:
                        first=perf_counter_ns()
                    parts.append(text)
                reason=pick["finish_reason"] or reason
        else:
            raise RuntimeError("stream incomplete")
        end=perf_counter_ns()
    finally:
        conn.close()
    assert usage and first and reason
    count=usage["completion_tokens"]
    return dict(index=index,cache=cache,usage=usage,reason=reason,answer="".join(parts),
                ttft_us=round((first-start)/1000),elapsed_us=round((end-start)/1000),
                tpot_us=round((end-first)/1000/(count-1)) if count>1 else None)


def run(server,model):
    assert sha256(model.read_bytes()).hexdigest()==HASH
    with socket.socket() as sock:
        sock.bind((HOST,0))
        port=sock.getsockname()[1]
    cmd=[str(server.resolve()),"--offline","--host",HOST,"--port",str(port),"--no-ui","--no-agent",
         "-m",str(model.resolve()),"-a","book-helper","--device","none","-ngl","0","--no-op-offload",
         "-t","2","-tb","2","-c","1024","-np","1","--cache-prompt","--cache-ram","0"]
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
        issue(port,N,False)
        phases=[]
        for enabled in [False,True,True,False]:
            start=perf_counter_ns()
            rows=[issue(port,i,enabled) for i in range(1,N+1)]
            span_us=round((perf_counter_ns()-start)/1000)
            phases.append(dict(enabled=enabled,span_us=span_us,rows=rows))
            print(enabled,span_us,rows[0],flush=True)
        return dict(model=HASH,phases=phases)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("server","model","out"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    with args.out.open("x") as dst:
        json.dump(run(args.server,args.model),dst,ensure_ascii=False,indent=2)
        dst.write("\n")
