"""比较同一对字段、同样数量的对象，用两种创建顺序检查重复性。"""

import gc
import json
import platform
import tracemalloc
from dataclasses import dataclass


@dataclass
class Plain:
    word: str
    count: int


@dataclass(slots=True)
class Slotted:
    word: str
    count: int


def kept_bytes(cls, n):
    gc.collect()
    tracemalloc.start()
    try:
        cards = [cls("再版", 3) for _ in range(n)]
        size, _ = tracemalloc.get_traced_memory()
        assert len(cards) == n
        return size
    finally:
        tracemalloc.stop()


def main():
    n = 1_000_000
    runs = []
    for cls in (Plain, Slotted, Slotted, Plain):
        cls("再版", 3)
        runs.append({"kind": cls.__name__, "bytes": kept_bytes(cls, n)})
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "implementation": platform.python_implementation(),
                "system": platform.system(),
                "machine": platform.machine(),
                "count": n,
                "runs": runs,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
