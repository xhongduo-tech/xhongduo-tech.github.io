"""Ask a local constrained selector once. Validate only fixed tactics with Lean."""
import argparse
from http.client import HTTPConnection
import json
from pathlib import Path
import tempfile

from prove_book_14_6 import TACTICS, THEOREMS, check

KEYS = "".join(TACTICS)


def select(port, question, order):
    choices="\n".join(f"{label}. {TACTICS[k]}" for label,k in zip(KEYS,order))
    prompt=("Which one Lean 4 tactic proves this theorem? Choose just a letter.\n"
            f"theorem receipt {question} := by\n  ?\n{choices}")
    args=dict(model="book-helper",messages=[dict(role="user",content=prompt)],
              temperature=0,max_tokens=1,seed=17,grammar="root ::= ["+KEYS+"]")
    conn=HTTPConnection("127.0.0.1",port,timeout=60)
    try:
        conn.request("POST","/v1/chat/completions",json.dumps(args),{"Content-Type":"application/json"})
        response=conn.getresponse()
        data=json.load(response)
        assert response.status==200,data
        letter=data["choices"][0]["message"]["content"]
        assert letter in TACTICS
        return letter
    finally:
        conn.close()


def run(args, path):
    saved=json.loads(args.replay.read_text()) if args.replay else None
    rows=[]
    checks={}
    for i,statement in enumerate(THEOREMS):
        for j in range(10):
            order=KEYS[j:]+KEYS[:j]
            order_of_arms=["full","blank"] if (i+j)%2==0 else ["blank","full"]
            arms={}
            for name in order_of_arms:
                target=statement if name=="full" else "[hidden]"
                if saved:
                    letter=saved["rows"][i*10+j][name]["label"]
                else:
                    letter=select(args.port,target,order)
                assert letter in TACTICS
                k=order[KEYS.index(letter)]
                key=f"{i+1}-{k}"
                if key not in checks:
                    checks[key]=check(args.lean,path,statement,k)
                arms[name]=dict(label=letter,tactic=k,ok=checks[key]["accepted"])
            rows.append(dict(id=i+1,shift=j,**arms))
        print(i+1,[(name,sum(row[name]["ok"] for row in rows[-10:])) for name in ("full","blank")],flush=True)
    return dict(rows=rows,checks=checks)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("lean",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--port",type=int,default=18429)
    p.add_argument("--replay",type=Path)
    args=p.parse_args()
    args.lean=args.lean.resolve()
    with tempfile.TemporaryDirectory() as d:
        result=run(args,Path(d)/"Receipt.lean")
    with args.out.open("x") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
        f.write("\n")
