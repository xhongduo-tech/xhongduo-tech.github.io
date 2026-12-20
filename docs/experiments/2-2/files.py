"""对照同样的 1024 条记录，比较逐文件读取与按 64 条分片读取。"""
import json
import platform
import statistics
import tempfile
from pathlib import Path
from time import perf_counter_ns


def read_trial(paths, expected):
    t0 = perf_counter_ns()
    data = b"".join(path.read_bytes() for path in paths)
    t1 = perf_counter_ns()
    lines = data.decode("utf-8").splitlines(keepends=True)
    t2 = perf_counter_ns()
    assert lines == expected
    return [(t1 - t0) / 1e6, (t2 - t1) / 1e6]


def main():
    rows = [f"{i:04d} 再版 " + "x" * 1011 + "\n" for i in range(1024)]
    assert all(len(line.encode()) == 1024 for line in rows)
    results = {}
    with tempfile.TemporaryDirectory() as name:
        groups = {}
        for per_file in (1, 64):
            paths = []
            for i in range(0, len(rows), per_file):
                path = Path(name) / f"{per_file}-{i}.txt"
                path.write_bytes("".join(rows[i : i + per_file]).encode())
                paths.append(path)
            groups[len(paths)] = paths
            results[len(paths)] = []
        for turn in range(11):
            for key in ((1024, 16) if turn % 2 == 0 else (16, 1024)):
                results[key].append(read_trial(groups[key], rows))
    report = {
        "platform": platform.system(),
        "cpu": platform.machine(),
        "python": platform.python_version(),
        "ms_by_file_count": results,
        "columns": ["open_read_join", "decode_split"],
        "median_after_first": {
            key: [statistics.median(col) for col in zip(*times[1:])]
            for key, times in results.items()
        },
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
