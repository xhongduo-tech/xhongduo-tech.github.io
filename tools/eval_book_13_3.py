"""13.3 Local self-critique versus a revision without critique. Python 3.12."""
import argparse
from collections import Counter
import json
from pathlib import Path
from urllib.request import Request, urlopen

RULE = "店规：只报再版。明确登记0就答0，缺记录答未知。不得用初版代替。"
QUESTION = "问再版登记册数。只输出一个数字或未知。"
CONFIG = dict(model="book-helper", temperature=0, seed=133, max_completion_tokens=12)


def cases():
    for i, (old, new) in enumerate(((7, 2), (4, 6), (3, 0), (8, 1), (6, 0), (9, 5))):
        a = f"初版{old}册"
        b = f"再版{new}册"
        for j, (entry, gold) in enumerate(((a+"，"+b, str(new)), (b+"，"+a, str(new)),
                                            (a, "未知"), (a+"，再版未登记", "未知"))):
            yield f"{i}-{j}", entry, gold


def call(port, prompt):
    body = dict(**CONFIG, messages=[{"role": "user", "content": prompt}])
    request = Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                      json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=60) as f:
        data = json.load(f)
    result = data["choices"][0]
    return dict(prompt=prompt, output=result["message"]["content"], stop=result["finish_reason"],
                tokens=data["usage"]["total_tokens"])


def attempt(item, port=None, saved=None):
    uid, entry, gold = item
    steps = {}
    def ask(key, prompt):
        row = call(port, prompt) if saved is None else saved["steps"][key]
        if (row["prompt"] != prompt or row["stop"] not in ("stop", "length")
                or type(row["tokens"]) is not int or row["tokens"] <= 0):
            raise ValueError((uid, key))
        steps[key] = row
        return row["output"].strip()

    context = f"登记簿：{entry}。\n"
    draft = ask("draft", context + QUESTION)
    base = context + RULE + "\n草稿：" + draft + "\n"
    critique = ask("check", base + "按店规评判草稿。只答合规或违规。")
    suffix = "请核对并提交最终答案。\n" + QUESTION
    ask("direct", base + suffix)
    ask("revised", base + "检查意见：" + critique + "\n" + suffix)
    ok = {k: v["output"].strip() == gold and v["stop"] == "stop"
          for k, v in steps.items() if k != "check"}
    ok["check"] = (critique == ("合规" if ok["draft"] else "违规")
                   and steps["check"]["stop"] == "stop")
    return dict(uid=uid, entry=entry, gold=gold, steps=steps, ok=ok)


def report(data):
    rows = data["rows"]
    if data["config"] != CONFIG or len(rows) != len(list(cases())):
        raise ValueError("config or size")
    for item, row in zip(cases(), rows):
        if attempt(item, saved=row) != row:
            raise ValueError(item[0])
    for key in ("draft", "check", "direct", "revised"):
        print(key, sum(r["ok"][key] for r in rows),
              "tokens", sum(r["steps"][key]["tokens"] for r in rows),
              "outputs", Counter(r["steps"][key]["output"].strip() for r in rows))
    for old, new in (("draft", "direct"), ("draft", "revised"), ("direct", "revised")):
        print(old, new, Counter((r["ok"][old], r["ok"][new]) for r in rows))
    for trim in (False, True):
        counts = Counter()
        for row in rows:
            step = row["steps"]["check"]
            label = step["output"].strip()
            if trim:
                label = label.removesuffix("。")
            if label in ("合规", "违规") and step["stop"] == "stop":
                counts["valid"] += 1
                counts["correct"] += (label == "合规") == row["ok"]["draft"]
                counts["caught_wrong"] += label == "违规" and not row["ok"]["draft"]
        print("trim_period", trim, "valid", counts["valid"], "correct", counts["correct"],
              "caught_wrong", counts["caught_wrong"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", type=int, default=18533)
    cli.add_argument("--run", type=Path, help="Collect new results into a new path")
    cli.add_argument("--report", type=Path,
                     default=Path(__file__).resolve().parents[1]/"docs/experiments/13-3/answers.json")
    args = cli.parse_args()
    if args.run:
        if args.run.exists():
            cli.error("output already exists")
        data = dict(config=CONFIG, rows=[attempt(item, port=args.port) for item in cases()])
        with args.run.open("x", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
    else:
        data = json.loads(args.report.read_text(encoding="utf-8"))
    report(data)
