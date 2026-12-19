"""Compare complete word counts on identical inputs. Python 3.12+, no packages."""

import json
import platform
import statistics
import timeit
import tracemalloc
from collections import Counter


def scans(words: list[str]) -> dict[str, int]:
    # dict.fromkeys preserves insertion order. Each subsequent count scans all words.
    return {word: words.count(word) for word in dict.fromkeys(words)}


def one_pass(words: list[str]) -> dict[str, int]:
    return Counter(words)


def run() -> None:
    rows = []
    for n, kinds in [(2000, 2000), (4000, 4000), (8000, 8000), (8000, 8)]:
        words = [f"w{i % kinds:04}" for i in range(n)]
        if scans(words) != one_pass(words):
            raise ValueError("counts differ")
        for fn in (scans, one_pass):
            times = timeit.repeat(
                lambda fn=fn, words=words: fn(words), number=1, repeat=5
            )
            tracemalloc.start()
            out = fn(words)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            assert len(out) == kinds and sum(out.values()) == n
            rows.append(
                {
                    "n": n,
                    "kinds": kinds,
                    "method": fn.__name__,
                    "seconds": times,
                    "median_ms": round(statistics.median(times) * 1000, 4),
                    "peak_bytes": peak,
                }
            )
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "os": platform.system(),
                "arch": platform.machine(),
                "results": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    run()
