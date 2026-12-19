"""12.6 本地受限工具选择实验。仅用 Python 3.12 标准库和本机 llama-server。"""
import argparse
import json
import statistics
import subprocess
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

SEEDS = (17, 41, 83)
TERMINAL = (
    ("首行", "17\n12\n13\n", "17"), ("末行", "20\n34\n15\n", "15"),
    ("行数", "23\n21\n21\n40\n", "4"), ("第一行", "3\n7\n6\n2\n", "3"),
    ("最后一行", "4\n8\n14\n", "14"), ("有多少行", "11\n22\n33\n44\n55\n", "5"),
    ("第三行", "31\n73\n98\n22\n", "98"), ("倒数第二行", "14\n58\n72\n32\n", "72"),
)
COMMANDS = {"A": ["head", "-n", "1"], "B": ["tail", "-n", "1"],
            "C": ["wc", "-l"], "D": ["cat"]}


def jobs():
    for i, (field, data, answer) in enumerate(TERMINAL):
        yield f"file-{i:02}", f"求 records.txt 的{field}，输出数字。", data, answer
    # Five kinds of catalogue issue, four records each. Do not use this set for tuning.
    for i, (first, second) in enumerate(((7, 2), (5, 8), (9, 0), (2, 6))):
        a, b = f"初版{first}册", f"再版{second}册"
        for j, (row, answer) in enumerate((
            (f"{a}，{b}", str(second)), (f"{b}，{a}", str(second)),
            (a, "未知"), (f"{a}，再版未入库，库存未登记", "未知"),
            (f"{a}，{b}，其中样书1册另存，不计入以上数字", str(second)),
        )):
            yield f"stock-{i}{j}", "查询这本书再版库存的登记数字。未登记时回答未知。", row, answer


def request(port, prompt, seed):
    body = dict(model="book-helper", seed=seed, temperature=0.6, top_k=40, top_p=0.9,
                max_completion_tokens=12, messages=[dict(role="user", content=prompt)])
    req = Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                  json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=90) as f:
        result = json.load(f)
    row = result["choices"][0]
    return dict(input=prompt, output=row["message"]["content"], stop=row["finish_reason"],
                seed=seed, tokens=result["usage"]["total_tokens"])


def attempt(port, mode, seed, item, replay=None):
    uid, question, data, gold = item
    steps = []
    def infer(prompt, key):
        if replay is None:
            return request(port, prompt, key)
        result = replay[len(steps)]
        if (result["input"] != prompt or result["seed"] != key or
                result["stop"] not in ("stop", "length") or
                type(result["tokens"]) is not int or result["tokens"] <= 0):
            raise ValueError(f"{uid} 输入、种子或推理计量无效")
        return result
    if uid.startswith("file"):
        menu = "A=head -n 1，B=tail -n 1，C=wc -l，D=cat。"
        if mode == "guided":
            menu += "分别读首行、末行、行数、全文。中间的行需读全文。"
        call = infer(question + "\n先选一个工具，不作答。" + menu + "仅输出一个字母。", seed)
        steps.append(call)
        # The model picks a label. No generated command, path or shell syntax is executed.
        args = COMMANDS.get(call["output"].strip())
        if args is None:
            return dict(uid=uid, mode=mode, seed=seed, gold=gold, steps=steps, ok=False, why="invalid_action")
        if replay is not None:
            lines = data.splitlines()
            evidence = {"A": lines[0], "B": lines[-1], "C": str(data.count("\n")),
                        "D": data.strip()}[call["output"].strip()]
        else:
            with tempfile.TemporaryDirectory() as root:
                Path(root, "records.txt").write_text(data, encoding="utf-8")
                with Path(root, "records.txt").open("rb") as f:
                    evidence = subprocess.check_output(args, cwd=root, stdin=f, text=True, timeout=3).strip()
        context = "工具返回\n" + evidence
    else:
        context = "目录记录\n" + data
    hint = ""
    if mode == "guided":
        hint = ("按从上到下的顺序阅读。若工具已给出单个结果则直接使用。" if uid.startswith("file")
                else "只取再版，不把初版册数当再版。0 也是已登记的数字。")
    final = infer(f"{question}\n{context}\n{hint}只输出最终数字或未知，不加标点或解释。", seed+1)
    steps.append(final)
    ok = final["output"].strip() == gold and final["stop"] == "stop"
    return dict(uid=uid, mode=mode, seed=seed, gold=gold, steps=steps, ok=ok,
                why="ok" if ok else ("truncated" if final["stop"] == "length" else "mismatch"))


def summarize(rows):
    expected = {(uid, mode, seed) for uid, *_ in jobs() for mode in ("plain", "guided") for seed in SEEDS}
    if len(rows) != len(expected) or {(r["uid"], r["mode"], r["seed"]) for r in rows} != expected:
        raise ValueError("缺题、重号或配置不符")
    items = {item[0]: item for item in jobs()}
    for r in rows:
        if r != attempt(None, r["mode"], r["seed"], items[r["uid"]], replay=r["steps"]):
            raise ValueError(f"{r['uid']} 轨迹与判分不符")
    for kind in ("file", "stock"):
        for mode in ("plain", "guided"):
            group = [r for r in rows if r["mode"] == mode and r["uid"].startswith(kind)]
            n = len(group)//len(SEEDS)
            hits = [sum(r["ok"] for r in group if r["seed"] == s) for s in SEEDS]
            rates = [x/n for x in hits]
            by_id = [sum(r["ok"] for r in group if r["uid"] == uid)
                     for uid, *_ in jobs() if uid.startswith(kind)]
            print(kind, mode, n, hits, "mean", round(statistics.mean(rates), 4),
                  "variance", round(statistics.variance(rates), 6),
                  "steps", round(statistics.mean(len(r["steps"]) for r in group), 3),
                  "tokens", sum(s["tokens"] for r in group for s in r["steps"]),
                  "any/all", sum(i > 0 for i in by_id), by_id.count(len(SEEDS)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18428)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", action="store_true")
    opts = parser.parse_args()
    if not opts.report:
        with opts.out.open("x", encoding="utf-8") as f:
            for seed in SEEDS:
                for item in jobs():
                    for mode in ("plain", "guided"):
                        row = attempt(opts.port, mode, seed, item)
                        print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
    summarize([json.loads(s) for s in opts.out.read_text(encoding="utf-8").splitlines()])
