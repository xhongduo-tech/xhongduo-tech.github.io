"""重放第 10.1 章的 12 张合成库存卡，标准库即可。默认只读参考记录。"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs/experiments/10-1/qwen-05b-q4.json"
URL = "http://127.0.0.1:18429/v1/chat/completions"
BASE = "仅按目录快照回答。"
ASK = "再版有几册？只给数字，没写就回答未知。"
CARDS = [(tag, source, expected)
         for a, b in [(7,2), (4,9), (8,0)]
         for tag, source, expected in [
             ("后", f"初版{a}册，再版{b}册", str(b)),
             ("前", f"再版{b}册，初版{a}册", str(b)),
             ("缺", f"初版{a}册", "未知"),
             ("单", f"再版{b}册", str(b))]]
DEMOS = ["初版1册，再版6册 → 6", "初版5册 → 未知", "再版3册，初版8册 → 3"]
ROLE = "你是书店库存管理员。"
TRACE = "请逐步核对版次和数量，先抄一条再版证据，没写填无。最后单独一行写“答案=”和数字或未知。"
MODES = ("直接", "角色", "示例", "示例倒序", "核对", "投票")


def query(mode, source):
    prefix = BASE
    if mode == "角色":
        prefix = ROLE + BASE
    if mode.startswith("示例"):
        demos = DEMOS if mode == "示例" else DEMOS[::-1]
        prefix += "\n示例：\n" + "\n".join(demos) + "\n"
    suffix = ASK
    if mode in ("核对", "投票"):
        suffix = "再版有几册？没写就回答未知。" + TRACE
    return prefix + "快照：" + source + "。" + suffix


def extract(mode, text):
    lines = text.strip().splitlines()
    if not lines:
        return None
    if mode in ("核对", "投票"):
        match = re.fullmatch(r"答案=([0-9]+|未知)", lines[-1])
    else:
        match = re.fullmatch(r"([0-9]+|未知)", text.strip())
    return match[1] if match else None


def generate(mode, source, seed):
    body = dict(model="book-helper", seed=seed,
                messages=[{"role": "user", "content": query(mode, source)}],
                temperature=0.7 if mode == "投票" else 0,
                top_p=1, top_k=0, min_p=0, max_completion_tokens=64)
    request = Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=60) as response:
        result = json.load(response)
    item = result["choices"][0]
    return dict(seed=seed, answer=item["message"]["content"], reason=item["finish_reason"],
                tokens=result["usage"])


def run():
    rows = []
    for mode in MODES:
        for tag, source, expected in CARDS:
            seeds = range(3) if mode == "投票" else [0]
            runs = [generate(mode, source, seed) for seed in seeds]
            rows.append(dict(mode=mode, tag=tag, source=source, expected=expected,
                             prompt=query(mode, source), runs=runs))
        print("完成", mode, flush=True)
    return rows


def score(rows):
    assert len(rows) == len(MODES)*len(CARDS)
    for mode in MODES:
        correct, usable, total, clipped = Counter(), 0, 0, 0
        saved = [r for r in rows if r["mode"] == mode]
        assert len(saved) == len(CARDS)
        for row, (tag, source, expected) in zip(saved, CARDS):
            assert (row["tag"], row["source"], row["expected"]) == (tag, source, expected)
            assert row["prompt"] == query(mode, source)
            answers = []
            assert [r["seed"] for r in row["runs"]] == ([0,1,2] if mode=="投票" else [0])
            for sample in row["runs"]:
                total += sample["tokens"]["total_tokens"]
                clipped += sample["reason"] == "length"
                if sample["reason"] == "stop":
                    label = extract(mode, sample["answer"])
                    if label is not None:
                        answers.append(label)
            votes = Counter(answers)
            label = next((a for a, n in votes.items() if n*2 > len(row["runs"])), None)
            usable += label is not None
            correct[tag] += label == expected
        print(mode, "有结果", usable, "正确", sum(correct.values()),
              "后前缺单", *(correct[tag] for tag in "后前缺单"),
              "词元", total, "截断", clipped)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="请求本机模型并写入新的 JSON 路径")
    args = parser.parse_args()
    if args.run:
        if args.run.exists():
            parser.error("请指定新的文件名")
        records = run()
        with args.run.open("x", encoding="utf-8") as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
            f.write("\n")
    else:
        records = json.loads(REFERENCE.read_text(encoding="utf-8"))
    score(records)
