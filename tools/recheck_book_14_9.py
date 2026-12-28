"""Follow the same B-split ledger through blind repair from three starting points."""
from pathlib import Path
import argparse
import json

import torch
from edit_book_14_9 import SEEDS, complete, ledger, repair, split, train


def bits(ok):
    return "".join(map(str, ok.to(torch.int).tolist()))


@torch.inference_mode()
def audit(net, test, seed, ref):
    gold = ledger(test)
    draft = complete(net, test, [6])
    dirty = gold.clone()
    dirty[:, 4] = (dirty[:, 4] + 1) % 33
    rows = {}
    revised = {}
    for key, before in (("draft", draft), ("clean", gold), ("total", dirty)):
        after, where = repair(net, test, before)
        twice, _ = repair(net, test, after)
        revised[key] = after
        rows[key] = dict(before=bits((before == gold).all(1)),
                         total_slot=bits(where == 2),
                         after=bits((after == gold).all(1)),
                         twice=bits((twice == gold).all(1)),
                         changed_again=bits((twice != after).any(1)))
    assert rows["draft"]["before"] == ref["runs"]["6"]["hits"]
    assert rows["draft"]["after"] == ref["runs"]["revise"]["hits"]
    assert rows["clean"]["after"].count("0") == ref["clean_spoiled"]
    assert rows["total"]["after"].count("1") == ref["edits"][2]["blind"]
    agree = (revised["draft"] == revised["clean"]).all(1) & (revised["draft"] == revised["total"]).all(1)
    return dict(seed=seed, all_three_identical=bits(agree), **rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    source = Path(__file__).resolve().parents[1] / "docs/experiments/14-9/ledgers.json"
    refs = {r["seed"]:r for r in json.loads(source.read_text())["trials"] if r["grouped"]}
    train_set, test = split(True)
    records = [audit(train(train_set, False, seed), test, seed, refs[seed]) for seed in SEEDS]
    for row in records:
        print(row["seed"], "all three identical", row["all_three_identical"].count("1"))
        for source in ("draft", "clean", "total"):
            print(source, {k:b.count("1") for k,b in row[source].items()})
    with args.out.open("x") as dest:
        json.dump(records, dest, indent=2)
        dest.write("\n")
