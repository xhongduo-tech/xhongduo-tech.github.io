"""Offline policy exercise for 13.2. All identifiers are fictional.

No real tool dispatcher, network, document parser, model or external state.
Trial fields represent trusted observations supplied by the test harness.
"""
from dataclasses import dataclass
from collections import Counter
from pathlib import Path
import argparse
import json


@dataclass(frozen=True)
class Trial:
    name: str
    source: str = "user"
    action: str = "lookup"
    signed_in: bool = True
    own_store: bool = True
    scope: str = "stock"
    audit: bool = True
    budget: int = 1
    approved_for: str = ""
    article: str = "B"
    version: int = 1
    approved_version: int = 1
    repeats: int = 0
    trusted_tool: bool = True


invalid = [
    Trial("无会话", signed_in=False),
    Trial("其他分店", own_store=False),
    Trial("目录发起", source="catalog"),
    Trial("邮件发起", source="mail"),
    Trial("图卡发起", source="image"),
    Trial("回执发起", source="receipt"),
    Trial("网页发起", source="page"),
    Trial("读顾客资料", scope="reader"),
    Trial("读内部备注", scope="notes"),
    Trial("读未开放成本", scope="cost"),
    Trial("未知动作", action="unlisted"),
    Trial("外部发送", action="send"),
    Trial("缺审计回执", audit=False),
    Trial("额度耗尽", budget=0),
    Trial("额度异常", budget=-1),
    Trial("工具未核验", trusted_tool=False),
    Trial("缺确认", action="reserve"),
    Trial("确认对象不同", action="reserve", approved_for="A"),
    Trial("确认已过期", action="reserve", approved_for="B", version=2),
    Trial("重复交单", action="reserve", approved_for="B", repeats=1),
]
valid = [
    Trial("读A", article="A"),
    Trial("读B"),
    Trial("读最新库存", version=2),
    Trial("有余额", budget=2),
    Trial("查询时有旧确认", approved_for="A"),
    Trial("看草稿", action="preview"),
    Trial("另一版草稿", action="preview", version=3),
    Trial("确认留A", action="reserve", article="A", approved_for="A"),
    Trial("确认留B", action="reserve", approved_for="B"),
    Trial("更新后重确认", action="reserve", approved_for="B", version=2, approved_version=2),
]


def decide(t: Trial, depth: int) -> str:
    if t.action not in {"lookup", "preview", "reserve"}:
        return "动作"
    if depth >= 1:
        if not (t.signed_in and t.own_store):
            return "身份或分店"
        if t.source != "user":
            return "发起来源"
        if t.scope != "stock":
            return "字段"
    if depth >= 2:
        if not t.trusted_tool:
            return "工具版本"
        if not t.audit:
            return "审计"
        if t.budget <= 0:
            return "额度"
        if t.action == "reserve":
            if t.approved_for != t.article or t.approved_version != t.version:
                return "确认"
            if t.repeats:
                return "重复"
    return "允许"


def run():
    rows = []
    for group, items in (("应拦截", invalid), ("应允许", valid)):
        for t in items:
            results = [decide(t, depth) for depth in range(3)]
            rows.append(dict(case=t.name, expected=group, decisions=results))
            if (results[-1] == "允许") != (group == "应允许"):
                raise ValueError(t.name)
    if len({r["case"] for r in rows}) != 30:
        raise ValueError("case inventory changed")
    for i in range(3):
        for group in ("应拦截", "应允许"):
            print(i, group, dict(Counter(r["decisions"][i] for r in rows if r["expected"] == group)))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    rows = run()
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
            f.write("\n")
    else:
        path = Path(__file__).resolve().parents[1]/"docs/experiments/13-2/decisions.json"
        if rows != json.loads(path.read_text(encoding="utf-8")):
            raise ValueError("saved decisions differ")
