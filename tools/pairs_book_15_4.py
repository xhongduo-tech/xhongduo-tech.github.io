"""Recount book examples by source instead of treating every row as an independent case."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
import json
from eval_book_10_14 import questions

BASE = Path(__file__).resolve().parents[1] / "docs" / "experiments"


def load(item):
    return json.loads((BASE / item).with_suffix(".json").read_text(encoding="utf-8"))


def pages():
    groups = defaultdict(dict)
    for row, (q, kind, page, gold) in zip(load("10-14/cpu")["rows"], questions(), strict=True):
        assert (row["q"],row["kind"]) == (q,kind)
        for label, r in row["routes"].items():
            assert kind not in groups[label, page]
            groups[label, page][kind] = int(r["rank"][0] == page and r["answer"] == gold)
    for label in ("text", "vision", "pooled", "agent", "intent", "color"):
        totals = Counter()
        for p in range(1,13):
            row = groups[label,p]
            totals[row["bar"],row["cell"]] += 1
        print(label,"both, bar only, cell only, neither",
              *(totals[pair] for pair in ((1,1),(1,0),(0,1),(0,0))))


def speech():
    groups = defaultdict(list)
    for row in load("11-6/metrics")["asr"]:
        assert row["clean"]["ref"] == row["noise"]["ref"]
        groups[row["id"].rsplit("-",1)[0]].append(row)
        groups["total"].append(row)
    for label,rows in sorted(groups.items()):
        n = sum(row["clean"]["ref"] for row in rows)
        print(label,len(rows),"clips",n,"words")
        for form in ("clean","noise"):
            errors = [r[form]["edits"][0] for r in rows]
            clip_mean = mean(e/r[form]["ref"] for r,e in zip(rows,errors))
            print(form,sum(errors),f"{sum(errors)/n:.2%}",f"{clip_mean:.2%}",errors.count(0))


def ledgers():
    trials = load("14-9/mirror")["trials"]
    for mode in ("1","6","revise"):
        masks = [t["runs"][mode]["hits"] for t in trials]
        assert len(masks)==3 and all(len(m)==100 for m in masks)
        counts = Counter(sum(map(int,bits)) for bits in zip(*masks))
        assert sum(j*n for j,n in counts.items()) == sum(t["runs"][mode]["exact"] for t in trials)
        print(mode,"0, 1, 2, 3 seeds correct",*(counts[j] for j in range(4)))


def latency():
    data = load("15-2/cost")
    for trial in data["trials"]:
        if trial["plan"] != "route":
            continue
        durations = trial["us"]
        assert len(durations)==100
        print("route microseconds",sorted(durations)[94],sorted(durations)[-5:])
        dated = sorted(t for (_, _, expected), t in zip(data["workload"], durations, strict=True)
                       if expected not in {"missing", "denied"})
        assert len(dated) == 80
        print("date-only p95 us", dated[75], "within 10 ms", sum(t <= 10_000 for t in dated))
    episodes = defaultdict(list)
    for phase in load("15-4/serve")["phases"]:
        for row in phase["rows"]:
            i = row["index"]
            correct = row["answer"]==f"Reading group E{i} has {i+2} seats." and row["reason"]=="stop"
            episodes[phase["enabled"],i].append((correct,row["elapsed_us"]))
    for enabled in (False,True):
        for budget in (100_000,150_000,250_000,500_000):
            both = Counter()
            for i in range(1,33):
                pair = episodes[enabled,i]
                assert len(pair)==2
                both[sum(ok and elapsed<=budget for ok,elapsed in pair)] += 1
            print("cache",enabled,"deadline us",budget,"0,1,2 passes",*(both[j] for j in range(3)))


def fusion_depth():
    rows = load("15-4/rag")["rows"]
    public = [r for r in rows if r["kind"] == "public"]
    assert len(public) == 100 and len(rows) == 120
    assert all(r["gold"] is None and r["answer"] is None for r in rows if r["kind"] != "public")
    ranks = Counter(r["fusion"].index(r["gold"]) + 1 for r in public)
    print("ranks of evidence", sorted(ranks.items()))
    for k in (1, 2, 3, 20):
        print("depth", k, "pairs", len(rows)*k, "evidence present", sum(n for i,n in ranks.items() if i<=k))
    for alias in ("成套的书", "图画书"):
        group = [r for r in public if alias in r["q"]]
        print(alias, "missed at first", sum(r["fusion"][0]!=r["gold"] for r in group), "out of", len(group))


if __name__ == "__main__":
    pages()
    speech()
    ledgers()
    latency()
    fusion_depth()
