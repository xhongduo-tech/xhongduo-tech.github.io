"""逐行统计预先用空白隔开的词。"""

from collections import Counter
from collections.abc import Iterable


def top_words(lines: Iterable[str], *, k: int = 3) -> list[tuple[str, int]]:
    """按频次降序取前 k 个词。并列时保留首次出现顺序。"""
    if k < 1:
        raise ValueError("k 必须为正整数")
    counts: Counter[str] = Counter()
    for line in lines:
        counts.update(word.casefold() for word in line.split())
    return counts.most_common(k)
