"""A bounded Lean 4 proof search. Only allowlisted tactics reach Lean."""
import argparse
import json
from http.client import HTTPConnection
from pathlib import Path
import subprocess
import tempfile

TACTICS = dict(A="rfl", B="decide", C="simp", D="omega", E="assumption",
               F="exact Nat.add_comm _ _", G="exact Nat.mul_comm _ _",
               H="constructor <;> assumption", I="exact h.symm", J="exact h.1")
THEOREMS = [
    ": 12 + 2 * 12 = (36 : Nat)",
    "(u : Nat) : u + 0 = u",
    "(u : Nat) : 0 + u = u",
    "(u v : Nat) : u + 2 * (v + 1) = u + 2 * v + 2",
    "(u v : Nat) (h : u + 2 * v ≤ 32) : u ≤ 32",
    "(u v : Nat) : u * v = v * u",
    "(u v : Nat) (h : u = v) : v = u",
    "(P Q : Prop) (h : P ∧ Q) : P",
    "(P Q : Prop) (h : P) (k : Q) : P ∧ Q",
    "(P Q : Prop) (h : P) : P",
]
CONTROLS = [": 9 + 2 * 16 ≤ (32 : Nat)",": 9 + 2 * 16 = (41 : Nat)"]


def check(lean,path,statement,option):
    tactic=TACTICS[option]
    src=f"theorem receipt {statement} := by\n  {tactic}\n#print axioms receipt\n"
    path.write_text(src)
    proc=subprocess.run([lean,path.name],cwd=path.parent,timeout=20,text=True,capture_output=True)
    out=(proc.stdout+proc.stderr).strip()
    ok=proc.returncode==0 and "sorryAx" not in out and "error:" not in out and "axioms" in out
    return dict(option=option,tactic=tactic,accepted=ok,message=out)


def choose(port,statement,tried):
    remaining=[key for key in TACTICS if key not in tried]
    choices="\n".join(f"{k}. {TACTICS[k]}" for k in remaining)
    prompt=("Which one Lean 4 tactic proves this theorem? Choose just a letter.\n"
            f"theorem receipt {statement} := by\n  ?\n{choices}")
    args=dict(model="book-helper",messages=[dict(role="user",content=prompt)],
              temperature=0,max_tokens=1,seed=17,grammar="root ::= ["+"".join(remaining)+"]")
    conn=HTTPConnection("127.0.0.1",port,timeout=60)
    try:
        conn.request("POST","/v1/chat/completions",json.dumps(args),{"Content-Type":"application/json"})
        response=conn.getresponse()
        data=json.load(response)
        assert response.status==200,data
        choice=data["choices"][0]["message"]["content"]
        assert choice in remaining
        return choice
    finally:
        conn.close()


def run(a,path):
    saved=json.loads(a.replay.read_text()) if a.replay else None
    result=[]
    for i,statement in enumerate(THEOREMS):
        attempts={}
        def test(key):
            if key not in attempts:
                attempts[key]=check(a.lean,path,statement,key)
            return attempts[key]["accepted"]
        tried=[]
        for j in range(3):
            opt=saved["tasks"][i]["model"][j] if saved else choose(a.port,statement,tried)
            assert opt in TACTICS and opt not in tried
            tried.append(opt)
            if test(opt):
                break
        fixed=[]
        for k in "ABC":
            fixed.append(k)
            if test(k):
                break
        # A post-hoc check for a constant choice order, not an independent baseline.
        repeat=[]
        for k in "BDC":
            repeat.append(k)
            if test(k):
                break
        repair=None
        if not test(tried[-1]):
            repair=next((k for k in TACTICS if test(k)),None)
        print(i+1,tried,test(tried[-1]),fixed,test(fixed[-1]),repeat,repair,flush=True)
        result.append(dict(statement=statement,model=tried,fixed=fixed,
                           posthoc=repeat,repair=repair,checks=attempts))
    controls=[dict(statement=s,**check(a.lean,path,s,"B")) for s in CONTROLS]
    assert [x["accepted"] for x in controls]==[False,True]
    return dict(lean=subprocess.check_output([a.lean,"--version"],text=True).strip(),
                tactics=TACTICS,tasks=result,controls=controls)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("lean",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--port",type=int,default=18429)
    p.add_argument("--replay",type=Path)
    args=p.parse_args()
    args.lean=args.lean.resolve()
    with tempfile.TemporaryDirectory() as d:
        report=run(args,Path(d)/"Receipt.lean")
    with args.out.open('x') as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
        f.write('\n')
