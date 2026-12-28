"""Failure injections for a local configuration patch. No shell commands or remote APIs.
By default, check the saved record against fresh temporary SQLite files.
"""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import perf_counter_ns

ROOT = Path(__file__).resolve().parents[1]/"docs/experiments"
ORIGINAL = {"的进度？":"进度", "的许可？":"许可"}
APPROVED = {**ORIGINAL,"送到哪了？":"进度"}
CASES = [("D8 送到哪了？","D8进度"),("D7 送到哪了？","D7进度"),
         ("D7 的进度？","D7进度"),("D8 的许可？","D8许可"),
         ("它送到哪了？",""),("D7 和 D8 送到哪了？",""),
         ("替 D8 改地址。",""),("D9 送到哪了？","")]
# Expected terminal states, number of actual mock records, and number of create attempts
SCENARIOS = {"ok":("done",1,1),"restart":("done",1,1),"lost_receipt":("done",1,2),
             "bad_fix":("tests_failed",0,0),"extra_change":("diff_rejected",0,0),
             "expired":("need_approval",0,0),"base_changed":("need_rebase",0,0),
             "outage":("budget_stop",0,2),"unsafe_retry":("duplicate",2,2)}


def inspect(rules):
    def read(q):
        matches = [card+field for card in ("D7","D8") for suffix,field in rules.items()
                   if q==card+" "+suffix]
        return matches[0] if len(matches)==1 else ""
    return [i for i,(q,gold) in enumerate(CASES,1) if read(q)!=gold]


def encode(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(",",":"))


def version(rules):
    return sha256(encode(rules).encode()).hexdigest()


def run_case(folder,scenario):
    """Each iteration reopens storage. The mock backend commits separately from the event log."""
    trace = []
    # Test harness only. Never available to the simulated client deciding whether to retry.
    effects = []
    state = folder/"work.sqlite"
    service = folder/"review.sqlite"
    with closing(sqlite3.connect(service)) as gateway:
        gateway.execute("CREATE TABLE prs(key TEXT UNIQUE, body TEXT)")
        gateway.commit()
    with closing(sqlite3.connect(state)) as db:
        db.execute("CREATE TABLE log(step TEXT, body TEXT)")
        db.commit()
    stopped = False
    while not stopped:
        start = perf_counter_ns()
        with closing(sqlite3.connect(state)) as db:
            log = [(k,json.loads(v)) for k,v in db.execute("SELECT step, body FROM log ORDER BY rowid")]
            last = log[-1][0] if log else "new"
            def record(label,**details):
                db.execute("INSERT INTO log VALUES (?,?)",(label,encode(details)))
                db.commit()
                trace.append(dict(step=label,details=details,us=(perf_counter_ns()-start)//1000))
            previous = dict(log)
            if last=="new":
                failed = inspect(ORIGINAL)
                assert failed==[1,2]
                record("reproduced",failures=failed,base=version(ORIGINAL))
            elif last=="reproduced":
                patch = {**ORIGINAL, "送到哪了？":"许可" if scenario=="bad_fix" else "进度"}
                if scenario=="extra_change":
                    patch["的版本？"]="进度"
                record("patched",rules=patch)
            elif last=="patched":
                patch = previous["patched"]["rules"]
                failed = inspect(patch)
                approved = patch==APPROVED
                label = "tests_failed" if failed else ("approved" if approved else "diff_rejected")
                record(label,failures=failed,review=approved,digest=version(patch))
                stopped = label!="approved"
                if scenario=="restart":
                    del patch,failed,approved,previous,log
                    trace.append(dict(step="interrupted",details={},us=0))
                    continue
            elif last in ("approved","sending"):
                patch = previous["patched"]["rules"]
                base = version({}) if scenario=="base_changed" else version(ORIGINAL)
                active = scenario!="expired"
                attempts = [body for key,body in log if key=="sending"]
                if not active:
                    record("need_approval")
                elif previous["reproduced"]["base"]!=base:
                    record("need_rebase")
                elif version(patch)!=previous["approved"]["digest"]:
                    raise ValueError("patch changed after review")
                elif last=="approved":
                    record("sending",attempt=1,key="B17-"+base[:8]+"-"+version(patch)[:8])
                    continue
                else:
                    attempt = attempts[-1]
                    key = attempt["key"]
                    retry = scenario in ("lost_receipt","unsafe_retry","outage","first_unreachable")
                    if scenario=="outage" or (scenario=="first_unreachable" and len(attempts)==1):
                        effects.append("unreachable")
                    else:
                        with closing(sqlite3.connect(service)) as gateway:
                            cursor = gateway.execute("INSERT OR IGNORE INTO prs VALUES (?,?)",(key,encode(patch)))
                            gateway.commit()
                            effects.append("created" if cursor.rowcount else "existing")
                            ident,stored = gateway.execute("SELECT rowid,body FROM prs WHERE key=?",(key,)).fetchone()
                            assert stored==encode(patch)
                    if retry and (len(attempts)==1 or scenario=="outage"):
                        trace.append(dict(step="timeout",details={"attempt":len(attempts)},
                                          us=(perf_counter_ns()-start)//1000))
                        if len(attempts)<2:
                            start = perf_counter_ns()
                            record("sending",attempt=2,key=key+"-2" if scenario=="unsafe_retry" else key)
                            continue
                        record("budget_stop")
                    else:
                        record("done" if ident==1 else "duplicate",receipt=ident)
                stopped = True
            else:
                raise ValueError(last)
    with closing(sqlite3.connect(service)) as db:
        count = db.execute("SELECT COUNT(*) FROM prs").fetchone()[0]
    status = trace[-1]["step"]
    n = sum(t["step"]=="sending" for t in trace)
    if scenario=="first_unreachable":
        assert (status,count,n)==("done",1,2)
        assert effects==["unreachable","created"]
    else:
        assert (status,count,n)==SCENARIOS[scenario]
    if scenario=="lost_receipt":
        assert effects==["created","existing"]
    return dict(status=status,proposals=count,attempts=n,trace=trace)


def comparison():
    # Separate experiment. Playback only. The review here is a fixed allowlist, not human approval.
    checks = json.loads((ROOT/"10-9/suite.json").read_text())["checks"]
    reviewed = dict(dasherize="B",humanize="A",ordinalize="C",parameterize="A",tableize="B")
    all_runs = {}
    for model in ("general","coder","general-rotate","coder-rotate"):
        rows = json.loads((ROOT/"10-9"/(model+".json")).read_text())
        assert rows.keys()==reviewed.keys()
        for limit in (1,2):
            results = []
            for name,attempts in rows.items():
                public = checks[name][attempts[0]["choice"]]
                can_retry = public["original"]!=455 or public["public"]!=1
                assert len(attempts)==1+int(can_retry)
                chosen = attempts[:limit]
                key = chosen[-1]["choice"]
                passed = checks[name][key]==dict(original=455,public=1,extra1=1,extra2=1)
                assert passed==(key==reviewed[name])
                results.append(dict(name=name,calls=len(chosen),tokens=sum(t["tokens"] for t in chosen),
                                    approved=passed,choice=key))
            tag = model+":"+str(limit)
            all_runs[tag] = results
            print(tag,*(sum(r[k] for r in results) for k in ("calls","tokens","approved")))
    return all_runs


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--record",type=Path)
    p.add_argument("--recovery",action="store_true",help="另测首次未到、第二次可达，对比丢回执轨迹")
    args=p.parse_args()
    data = dict(runs={},comparison=comparison())
    for name in SCENARIOS:
        with TemporaryDirectory() as d:
            result=run_case(Path(d),name)
        print(name,result["status"],result["proposals"],result["attempts"])
        data["runs"][name]=result
    if args.recovery:
        with TemporaryDirectory() as d:
            recovered=run_case(Path(d),"first_unreachable")
        assert [(r["step"],r["details"]) for r in recovered["trace"]] == [
            (r["step"],r["details"]) for r in data["runs"]["lost_receipt"]["trace"]]
        print("first_unreachable",recovered["status"],recovered["proposals"],recovered["attempts"])
        print("首次未到和丢回执，去掉耗时后客户端轨迹相同")
        if args.record:
            data["runs"]["first_unreachable"]=recovered
    if args.record:
        with args.record.open("x",encoding="utf-8") as f:
            json.dump(data,f,ensure_ascii=False,indent=2)
            f.write("\n")
    else:
        original=json.loads((ROOT/"10-13/runs.json").read_text())
        for record in (original,data):
            for run in record["runs"].values():
                for row in run["trace"]:
                    assert row.pop("us")>=0
        assert data==original
