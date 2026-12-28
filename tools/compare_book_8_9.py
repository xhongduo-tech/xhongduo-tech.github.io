"""8.9.2 的配对实验。固定题集与训练流程，比较选整单和按字段重组的理想上限。

运行方式见 docs/experiments/8-9/README.md。只读取本地模型与数据，不执行调用。
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

import calls_book_8_9 as trial


def inputs(net, tok, rows):
    prompts, labels, indices = trial.prepare(rows)
    mask = torch.arange(8)[None, :] >= torch.tensor([n for _, n in prompts])[:, None]
    return trial.features(net, tok, prompts), mask, torch.tensor(labels), indices


def summarize(rows, indices, choices):
    """类型或候选不合法时拒绝该字段。允许从一张未提交的单中取出可用字段。"""
    fields = Counter()
    outcomes = {(True, True): "both", (True, False): "position_only",
                (False, True): "ordered_only", (False, False): "neither"}
    calls = {k: [] for k in ("position", "ordered", "choose_call", "choose_slot", "all_numbers")}
    rescued = []
    for row, (ix, numbers) in zip(rows, indices, strict=True):
        expected = row["answer"][row["fn"]]
        # 两条规则都不填可选字段，即使重组也不改变这个约束。
        optional_ok = all("" in allowed for key, allowed in expected.items() if key not in row["keys"])
        slots = []
        for j, (key, typ) in enumerate(zip(row["keys"], row["types"], strict=True)):
            valid = {k for k, text in enumerate(numbers)
                     if (typ != "integer" or float(text).is_integer()) and float(text) in expected[key]}
            position = min(j, len(numbers)-1) in valid
            ordered = bool(ix) and choices[ix[j]] in valid
            slots.append((position, ordered, bool(valid)))
            fields[outcomes[position, ordered]] += 1
        a, b = (all(slot[k] for slot in slots) for k in (0, 1))
        mixed = all(x or y for x, y, _ in slots)
        full = all(z for _, _, z in slots)
        if not optional_ok:
            continue
        for name, ok in zip(calls, (a, b, a or b, mixed, full), strict=True):
            if ok:
                calls[name].append(row["id"])
        if mixed and not (a or b):
            rescued.append(dict(id=row["id"], position=[int(x) for x, _, _ in slots],
                                ordered=[int(y) for _, y, _ in slots]))
    return dict(fields=dict(fields), correct={k: len(v) for k, v in calls.items()},
                hit_ids=calls, recombined=rescued)


def main(model, data, *, confidence=False):
    baseline = json.loads((Path(__file__).resolve().parents[1]/"docs/experiments/8-9/calls.json").read_text())
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(89)
    for name in ("model.safetensors", "tokenizer.json"):
        if hashlib.sha256((model/name).read_bytes()).hexdigest() != trial.HASHES[name]:
            raise ValueError(name)
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    net = AutoModelForCausalLM.from_pretrained(
        model, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).eval().requires_grad_(False)
    ids = [tok.encode(" "+k, add_special_tokens=False) for k in trial.LETTERS]
    assert ids == baseline["ids"]
    head = nn.Linear(576, 8, bias=False)
    with torch.no_grad():
        head.weight.copy_(net.lm_head.weight[[x[0] for x in ids]])
    train = inputs(net, tok, trial.bookstore(False, False))
    rows = trial.bfcl(data)
    test = inputs(net, tok, rows)
    del net
    losses = trial.fit(head, train)
    if losses != baseline["runs"]["ordered"]["loss"]:
        raise ValueError("每轮损失与顺序教材存档不一致，请核对模型与运行环境")
    with torch.no_grad():
        logits = head(test[0]).masked_fill(test[1], -torch.inf)
        choices = logits.argmax(1).tolist()
        if confidence:
            # 一个候选时归一化分数恒为 1。先锁定选择，不用测试答案挑阈值或字段。
            cutoff = .80
            scores = logits.softmax(1).amax(1).tolist()
            mixed = choices.copy()
            multiple = high = changes = 0
            for ix, numbers in test[3]:
                for j, t in enumerate(ix):
                    base = min(j, len(numbers)-1)
                    multiple += len(numbers) > 1
                    if scores[t] < cutoff:
                        mixed[t] = base
                    elif len(numbers) > 1:
                        high += 1
                        changes += float(numbers[mixed[t]]) != float(numbers[base])
    result = summarize(rows, test[3], choices)
    for name, method in [("position", None), ("ordered", head)]:
        stored = baseline["runs"][name]["tests"]["bfcl"]
        assert trial.score(method, rows, test, save=True) == stored
        assert result["hit_ids"][name] == stored["hits"]
        assert result["fields"]["both"] + result["fields"][name+"_only"] == stored["slots_correct"]
    assert sum(result["fields"].values()) == 212
    if confidence:
        gated = summarize(rows, test[3], mixed)
        before = set(result["hit_ids"]["position"])
        after = set(gated["hit_ids"]["ordered"])
        result["gate"] = dict(threshold=cutoff, multiple=multiple, high=high, changes=changes,
                              correct=len(after), gained=sorted(after-before), lost=sorted(before-after))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--confidence", action="store_true", help="在输出中附上按候选分数选择的对照")
    args = ap.parse_args()
    result = main(args.model, args.data, confidence=args.confidence)
    if args.confidence:
        print(result["gate"])
    print(result["fields"], result["correct"], result["recombined"])
    args.out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
