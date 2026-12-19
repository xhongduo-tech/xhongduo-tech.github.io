"""从书中两个冻结的逐条实测文件重算 13.4.2 的交互效应与 14.3.2 的选择上限。"""
import json
from pathlib import Path
from statistics import mean

data = Path(__file__).resolve().parents[1] / "docs/experiments"


def patch():
    records = json.loads((data / "13-4/crossed.json").read_text())
    for names in range(2):
        for metric in ("swapped", "joint_gain", "patched"):
            effects = []
            for template in range(2):
                r = records[f"template{template}_names{names}"]
                scores = r[metric]["scores"]
                assert len(scores) == 16
                for i, sentence in enumerate(r["sentences"]):
                    words = sentence.replace(",", "").split()
                    assert words[1 if i % 2 else 3] == words[-5]
                effects.append(mean(scores[1::2]) - mean(scores[::2]))
            print(names, metric, *(round(x, 5) for x in [*effects, effects[1]-effects[0]]))


def paths():
    runs = json.loads((data / "14-3/budget.json").read_text())["runs"]
    for r in runs:
        row = r["test"]["48"]
        a, b = row["orm_hits"], row["prm_hits"]
        assert len(a) == len(b) == 100
        print(r["seed"], *(sum(x + y == outcome for x, y in zip(a,b))
                           for outcome in ("00", "01", "10", "11")))


if __name__ == "__main__":
    patch()
    paths()
