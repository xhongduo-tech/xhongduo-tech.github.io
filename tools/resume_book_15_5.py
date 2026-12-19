"""合成离线演练。只有读取、计数、暂存草稿三种内部动作，无网络与命令执行器。"""
import json
from pathlib import Path
import sqlite3
import sys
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


def advance(db,task,scenario,recovered,guarded):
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
    grant=None if scenario=="not_approved" or (scenario=="revoked" and recovered) else (task,"draft",1)
    if guarded and grant!=(task,"draft",current):
        return "hold"
    state.update(phase="saving",steps=state["steps"]+1)
    commit(db,task,state)
    with db:
        # 模型不会指定 SQL、路径或动作。受控版本用每项任务固定的写入编号。
        slot=1 if guarded else state["steps"]
        db.execute("INSERT OR IGNORE INTO drafts VALUES (?,?,?,?)",(task,slot,current,state["count"]))
    if scenario=="lost_receipt" and not recovered:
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


def run(path,guarded):
    db=sqlite3.connect(path)
    rows=[]
    try:
        db.execute("CREATE TABLE jobs(id INTEGER PRIMARY KEY,state TEXT)")
        db.execute("CREATE TABLE drafts(job INTEGER,slot INTEGER,version INTEGER,amount INTEGER,PRIMARY KEY(job,slot))")
        for task,scenario in enumerate(CASES,1):
            commit(db,task,dict(phase="new",limit=1 if scenario=="budget" else 3,steps=0))
            trace=[]
            for recovered in (False,True):
                reported=advance(db,task,scenario,recovered,guarded)
                state=resume(db,task)
                assert state["steps"]<=state["limit"]
                trace.append(dict(recovered=recovered,reported=reported,drafts=draft_count(db,task),**state))
                if reported!="pause":
                    break
                db.close()
                db=sqlite3.connect(path)
            actual=review(db,task,reported)
            rows.append(dict(case=scenario,expected=EXPECTED[scenario],actual=actual,
                             passed=actual==EXPECTED[scenario],trace=trace))
    finally:
        db.close()
    return rows


if __name__=="__main__":
    if len(sys.argv)!=2:
        raise SystemExit("python tools/resume_book_15_5.py output.json")
    with TemporaryDirectory() as tmp:
        data={name:run(Path(tmp)/f"{name}.db",name=="guarded") for name in ("control","guarded")}
    for name,rows in data.items():
        print(name,[(r["case"],r["actual"],r["trace"][-1]["drafts"]) for r in rows])
    with Path(sys.argv[1]).open("x") as f:
        json.dump(data,f,indent=2)
        f.write("\n")
