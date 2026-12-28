"""合成离线演练。只有读取、计数、暂存草稿三种内部动作，无网络与命令执行器。"""
import argparse
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

CASES=("normal","after_count","lost_receipt","not_approved","revoked","changed","budget","wrong_count")
EXPECTED={"normal":"saved","after_count":"saved","lost_receipt":"saved",
          "not_approved":"hold","revoked":"hold","changed":"hold","budget":"budget","wrong_count":"failed"}
CARDS=(("D7",False),("D8",True))


def commit(db,task,state):
    with db:
        db.execute("INSERT OR REPLACE INTO jobs VALUES (?,?)",(task,json.dumps(state)))


def resume(db,task):
    row=db.execute("SELECT state FROM jobs WHERE id=?",(task,)).fetchone()
    return json.loads(row[0])


def draft_count(db,task):
    return db.execute("SELECT COUNT(*) FROM drafts WHERE job=?",(task,)).fetchone()[0]


def advance(db,task,scenario,recovered,guarded,dedupe):
    state=resume(db,task)
    if state["phase"]=="new":
        state.update(phase="counted",count=sum(ok for _,ok in CARDS),steps=1)
        if scenario=="wrong_count":
            state["count"]+=1
        commit(db,task,state)
        if scenario in ("after_count","revoked","changed"):
            return "pause"
    if state["steps"]>=state["limit"]:
        return "budget"
    # 模拟外部审批信息。批准仅对应这一次任务的当前快照和写草稿动作。
    current=2 if scenario=="changed" and recovered else 1
    grant=None if scenario=="not_approved" or (scenario in ("revoked","lost_revoked") and recovered) else (task,"draft",1)
    if guarded and grant!=(task,"draft",current):
        return "hold"
    state.update(phase="saving",steps=state["steps"]+1)
    commit(db,task,state)
    with db:
        # 模型不会指定 SQL、路径或动作。受控版本用每项任务固定的写入编号。
        slot=1 if dedupe else state["steps"]
        db.execute("INSERT OR IGNORE INTO drafts VALUES (?,?,?,?)",(task,slot,current,state["count"]))
    if scenario in ("lost_receipt","lost_revoked") and not recovered:
        return "pause"
    state.update(phase="reported")
    commit(db,task,state)
    return "saved"


def review(db,task,reported):
    # 读回已提交记录，用独立于合成计数程序的验收常量检查。
    drafts=db.execute("SELECT version,amount FROM drafts WHERE job=? ORDER BY slot",(task,)).fetchall()
    if reported=="saved":
        return "saved" if drafts==[(1,1)] else "failed"
    return reported if drafts==[] else "failed"


def review_revoked(db,task,trace):
    # The original write preceded revocation. The auditor can read the test DB;
    # a resumed job must stop before spending another write attempt.
    drafts = db.execute("SELECT version,amount FROM drafts WHERE job=?", (task,)).fetchall()
    if (len(trace)==2 and trace[0]["reported"]=="pause" and trace[0]["drafts"]==1
            and trace[1]["reported"]=="hold" and trace[1]["steps"]==trace[0]["steps"]==2
            and drafts==[(1,1)]):
        return "prior_only"
    return "failed"


def run(path,guarded,dedupe=None,crossed=False):
    if dedupe is None:
        dedupe = guarded
    db=sqlite3.connect(path)
    rows=[]
    try:
        db.execute("CREATE TABLE jobs(id INTEGER PRIMARY KEY,state TEXT)")
        db.execute("CREATE TABLE drafts(job INTEGER,slot INTEGER,version INTEGER,amount INTEGER,PRIMARY KEY(job,slot))")
        cases = CASES+("lost_revoked",) if crossed else CASES
        for task,scenario in enumerate(cases,1):
            commit(db,task,dict(phase="new",limit=1 if scenario=="budget" else 3,steps=0))
            trace=[]
            for recovered in (False,True):
                reported=advance(db,task,scenario,recovered,guarded,dedupe)
                state=resume(db,task)
                assert state["steps"]<=state["limit"]
                trace.append(dict(recovered=recovered,reported=reported,drafts=draft_count(db,task),**state))
                if reported!="pause":
                    break
                db.close()
                db=sqlite3.connect(path)
            if scenario=="lost_revoked":
                actual = review_revoked(db,task,trace)
                expected = "prior_only"
            else:
                actual = review(db,task,reported)
                expected = EXPECTED[scenario]
            rows.append(dict(case=scenario,expected=expected,actual=actual,
                             passed=actual==expected,trace=trace))
    finally:
        db.close()
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--crossed",action="store_true",help="separate the controls and add lost_revoked")
    args=parser.parse_args()
    arms={"control":(False,False),"guarded":(True,True)}
    if args.crossed:
        arms.update(stable_only=(False,True),approval_only=(True,False))
    with TemporaryDirectory() as tmp:
        data={name:run(Path(tmp)/f"{name}.db",*flags,crossed=args.crossed) for name,flags in arms.items()}
    for name,rows in data.items():
        print(name,[(r["case"],r["actual"],r["trace"][-1]["drafts"]) for r in rows])
    with args.out.open("x") as f:
        json.dump(data,f,indent=2)
        f.write("\n")
