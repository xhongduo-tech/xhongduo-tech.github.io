"""用新进程分别测量短训练和长训练。运行时保留断言。"""
import json
import platform
import resource
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]


def trial(name, rounds):
    sys.path.insert(0, str(ROOT / "tools"))
    from train_book_2_4 import full, indexed, catalogue

    table, digest = catalogue()
    old = json.loads(Path(__file__).with_name("timing.json").read_text())
    assert old['sha256'] == digest
    run = {'full': full, 'indexed': indexed}[name]
    start = perf_counter()
    trace, words, visits = run(table, rounds)
    elapsed = perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "linux":
        peak *= 1024
    assert [list(row) for row in trace] == old['trace'][:rounds]
    assert len(words) == old['types']
    return dict(method=name, steps=rounds, seconds=elapsed, peak_bytes=peak, visits=visits)


if __name__ == '__main__':
    if sys.platform not in ('linux', 'darwin'):
        raise SystemExit("这里只对 Linux、macOS 换算 ru_maxrss 单位")
    if len(sys.argv) == 3:
        print(json.dumps(trial(sys.argv[1], int(sys.argv[2]))))
    else:
        trials = []
        for steps in (1, 96):
            for i in range(3):
                for method in ('full', 'indexed')[::(-1)**i]:
                    raw = subprocess.check_output([sys.executable, __file__, method, str(steps)])
                    trials.append(json.loads(raw))
        print(json.dumps(dict(system=platform.system(), machine=platform.machine(),
                              python=platform.python_version(), trials=trials), indent=2))
