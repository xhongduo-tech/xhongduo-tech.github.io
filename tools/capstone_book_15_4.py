"""15.4. Replay the six public records using only Python 3.12's standard library."""
from collections import Counter
from pathlib import Path
from statistics import mean, median
from math import ceil, comb
import json
import sys

def audit(folder):
    def load(name):
        return json.loads((folder/f"{name}.json").read_text())

    stories=load("stories")
    for row in stories["runs"]:
        c=row["config"]
        w=c["width"]
        m=8*ceil(w/3)
        assert row["parameters"]==257*w+c["layers"]*(2*w+2*w*w+2*w*128+3*w*m)
        assert bytes.fromhex(row["sample_hex"]).decode(errors="replace")==row["sample"]
        print("GPT",w,row["peak"],row["subset"],row["parameters"],
              [round(r["dev"],4) for r in row["history"]])

    prefs=load("preference")
    for k,record in prefs["arms"].items():
        print(k,record["test"]["exact"],record["reword"]["exact"])
        for r in record.values():
            assert r["exact"]==sum(r[t] for t in ("sum","figures","exercises","compare","delete"))
    assert prefs["arms"]["sft"]["test"]["exact"]+prefs["gains"]-prefs["losses_vs_sft"]==prefs["arms"]["dpo"]["test"]["exact"]
    duels=prefs["judge"]["duels"]
    print("duels",len(duels),"same",sum(r["votes"][0]==r["votes"][1] for r in duels))
    for ix in (0,1):
        print("correct",sum(r[r["votes"][ix]]==r["gold"] for r in duels))

    for run in load("ledger")["runs"]:
        for item in run["history"]:
            h=item["hist"]
            assert sum(h)==100 and sum(i*c for i,c in enumerate(h))==item["correct"]
            for k in (1,2,4,8):
                score=sum(c*(1-comb(8-i,k)/comb(8,k)) for i,c in enumerate(h))/100
                assert abs(score-item["pass_at"][str(k)])<1e-10
        for item in (run["history"][0],run["history"][-1]):
            print(run["seed"],run["mode"],item["step"],item["correct"],item["at_least_one"],
                  round(item["length_sum"]/item["n"],4),
                  *[round(item[k],4) for k in ("entropy","kl","reward_work")],
                  item["right_bad_steps"],item["detail"])

    rag=load("rag")
    allowed=[r for r in rag["rows"] if r["kind"]=="public"]
    for name in ("sparse","dense","fusion","rerank"):
        print(name,[sum(r["gold"] in r[name][:n] for r in allowed) for n in (1,5,20)])
        assert not any((i//40)%10==9 for row in rag["rows"] for i in row[name])
    for row in rag["rows"]+[rag["after"]]:
        assert row["correct"]==(row["answer"]==row["expected"])
    print("RAG",Counter((r["kind"],r["correct"]) for r in rag["rows"]))
    print("answer",allowed[0]["answer"],rag["after"]["answer"])
    print("first mismatch",next((r["q"],r["gold"],r["fusion"][0]) for r in allowed
                                if r["gold"]!=r["fusion"][0]))

    agent=load("agent")
    for label in ("before","after"):
        data=agent[label]
        assert all(r["correct"]==(r["expected"]==r["observed"]) for r in data)
        print(label,sum(r["correct"] for r in data),Counter(k for r in data for k in r["calls"]),
              Counter(r["variant"] for r in data if not r["correct"]))

    stages=load("serve")["phases"]
    print("changed",[[r["answer"] for r in rows] for rows in zip(*(s["rows"] for s in stages),strict=True)
                     if len(set(r["answer"] for r in rows))>1])
    for enabled in (False,True):
        phases=[s for s in stages if s["enabled"]==enabled]
        rows=[r for s in phases for r in s["rows"]]
        assert len(rows)==64
        assert all(r["elapsed_us"]>=r["ttft_us"] and r["tpot_us"] is not None for r in rows)
        print("cache",enabled,Counter(r["usage"]["prompt_tokens_details"]["cached_tokens"] for r in rows),
              "input",sum(r["usage"]["prompt_tokens"] for r in rows),
              "out",sum(r["usage"]["completion_tokens"] for r in rows))
        print("span",sum(r["span_us"] for r in phases),"QPS",len(rows)*1e6/sum(r["span_us"] for r in phases))
        for metric in ("ttft_us","tpot_us","elapsed_us"):
            times=sorted(r[metric] for r in rows)
            print(metric,median(times),times[ceil(.95*len(times))-1],times[ceil(.99*len(times))-1])
        def ok(r):
            i=r["index"]
            return r["answer"]==f"Reading group E{i} has {i+2} seats." and r["reason"]=="stop"
        print("exact",sum(ok(r) for r in rows),"stopped",sum(r["reason"]=="stop" for r in rows),
              "under 250ms",sum(r["elapsed_us"]<=250000 for r in rows),
              "both",sum(ok(r) and r["elapsed_us"]<=250000 for r in rows))


if __name__=="__main__":
    default=Path(__file__).resolve().parents[1]/"docs/experiments/15-4"
    audit(Path(sys.argv[1]) if len(sys.argv)>1 else default)
