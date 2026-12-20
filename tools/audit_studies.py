"""逐点核对配图与三档练习。默认报告进度，--complete 同时要求全书覆盖。"""
import argparse
import collections
import re
from pathlib import Path

from curriculum import load_parts
from study import read, render

ROOT = Path(__file__).resolve().parents[1] / "content"


def audit(complete=False):
    errors, expected, done = [], set(), set()
    sources = {}
    counts = collections.Counter()
    total = present = 0
    for part in load_parts(ROOT / "curriculum"):
        for chapter in part.chapters:
            for sec in chapter.sections:
                path = ROOT / "book" / chapter.slug / f"{sec.index}.study"
                expected.add(path)
                ids = [f"n{n:02d}" for n in range(1, len(sec.points)+1)]
                total += len(ids)
                if not path.exists():
                    if complete:
                        errors.append(f"{sec.label} 缺 {len(ids)} 组图解和习题")
                    continue
                text = path.with_suffix('.md').read_text(encoding='utf-8')
                if re.findall(r"^## .*? \{#(n\d\d)\}$", text, re.M) != ids:
                    errors.append(f"{sec.label} 正文与大纲不对应")
                records = read(path, ids)
                for key, study in records.items():
                    label = f"{sec.label}#{key}"
                    render(study, sec.label)
                    counts[study.kind] += 1
                    for item in (study.caption, (study.kind, study.items),
                                 *(question for question, _ in study.tasks)):
                        if item in sources:
                            errors.append(f"{label} 和 {sources[item]} 图文或练习重复")
                        sources[item] = label
                    present += 1
                done.add(path)
    for extra in set((ROOT / "book").glob("*/*.study")) - expected:
        errors.append(f"{extra} 找不到对应正文")
    print(f"图练齐备 {len(done)}/{len(expected)} 节，{present}/{total} 个知识点，"
          f"{present*3} 道带解练习。尚缺 {total-present} 组。")
    print(dict(counts))
    if errors:
        raise SystemExit('\n'.join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--complete", action="store_true")
    audit(parser.parse_args().complete)
