"""Rebuild the contingency tables in 12.3.1 from a pinned LLMBar release.

Run with Python 3.9+ and an internet connection. Only metadata are printed.
The four result files contain both the original examples and the judgments.
"""
import json
from collections import Counter
from urllib.request import urlopen

COMMIT = "900616bff90b6c6c8e1681f7d079250637c55992"
BASE = f"https://raw.githubusercontent.com/princeton-nlp/LLMBar/{COMMIT}/Dataset/LLMBar"
GROUPS = ("Natural", "Adversarial/Neighbor")


def read(path):
    with urlopen(f"{BASE}/{path}", timeout=45) as response:
        return json.load(response)


def selections(row):
    first, second = [], []
    results, = row["results"]
    for swap in (False, True):
        result = results[f"swap = {swap}"]
        choice = {"Output (a)": 1, "Output (b)": 2}[result["completion"][0]]
        # The archived winner is already mapped back to the original IDs.
        original = 3 - choice if swap else choice
        assert original == int(result["winner"])
        first.append(choice)
        second.append(original)
    return first, second


def audit(model, groups):
    matrix, long, seats, correct = (Counter() for _ in range(4))
    for group, samples in groups.items():
        rows = read(f"{group}/evaluators/{model}/Vanilla/result.json")
        assert len(rows) == len(samples) >= 100
        for pair, row in zip(samples[:100], rows[:100]):
            assert all(pair[key] == row[key] for key in pair)
            gold = int(pair["label"])
            assert gold in (1, 2)
            pos, ids = selections(row)
            seats[tuple(pos)] += 1
            matrix[gold, ids[0]] += 1
            correct[group, "original"] += int(ids[0] == gold)
            correct[group, "both"] += int(ids == [gold, gold])
            a, b = len(row["output_1"]), len(row["output_2"])
            if a != b:
                longer = 1 if a > b else 2
                for choice in ids:
                    long[longer == gold, choice == longer] += 1

    print(model)
    for group in groups:
        print(group, correct[group, "original"], correct[group, "both"])
    for name, table, keys in (("gold vs original", matrix, (1, 2)),
                              ("original vs swapped seats", seats, (1, 2)),
                              ("gold longer? vs chose longer?", long, (True, False))):
        print(name, [[table[i, j] for j in keys] for i in keys])


if __name__ == "__main__":
    datasets = {group: read(f"{group}/dataset.json") for group in GROUPS}
    for name in ("GPT-4", "ChatGPT"):
        audit(name, datasets)
