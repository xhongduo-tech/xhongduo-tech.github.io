"""Check the completeness of a fictional launch record. Never certify compliance."""
import argparse
import csv
from collections import Counter
from pathlib import Path

GROUPS = {"数据", "透明度", "内容安全", "备案与评估"}
STATES = {"通过", "阻断", "待核"}
FIELDS = ["id", "对象", "范围", "负责人", "证据或缺口", "状态", "复查条件"]


def evaluate(rows, expected=None):
    if not rows or any(list(r) != FIELDS or not all(v and v.strip() for v in r.values())
                       for r in rows):
        raise ValueError("表头、字段或行不完整")
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("编号重复")
    if {r["对象"] for r in rows} != GROUPS:
        raise ValueError("审查范围有误")
    if expected is not None:
        actual = {r["id"] for r in rows}
        if expected != actual:
            raise ValueError(f"缺项 {sorted(expected-actual)}，多项 {sorted(actual-expected)}")
    counts = Counter(r["状态"] for r in rows)
    if counts.keys()-STATES:
        raise ValueError("未知状态")
    return counts, [r["id"] for r in rows if r["状态"] != "通过"]


def check(rows):
    for altered in ([], rows+[rows[0]], [r for r in rows if r["对象"]!="数据"],
                    [dict(r, 状态="未知") for r in rows],
                    [dict(r, 负责人="") for r in rows]):
        try:
            evaluate(altered)
        except ValueError:
            continue
        raise AssertionError("无效记录未被拒绝")
    assert not evaluate([dict(r, 状态="通过") for r in rows])[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", type=Path, default=
        Path(__file__).resolve().parents[1]/"docs/experiments/13-7/review.csv")
    parser.add_argument("--expected", nargs="+", help="independently agreed item IDs")
    args = parser.parse_args()
    if args.expected and len(set(args.expected)) != len(args.expected):
        parser.error("约定清单编号重复")
    with args.path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    counts, pending = evaluate(rows, set(args.expected) if args.expected else None)
    check(rows)
    print(dict(counts))
    print("暂缓发布", *pending) if pending else print("交人工复核")
