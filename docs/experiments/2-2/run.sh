#!/usr/bin/env bash
# Run in an isolated Linux guest. The load generator exits after four seconds.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="../2-1"
umask 077
printf 'START\n'
uname -rm
python3 --version
printf 'bash %s\n' "$BASH_VERSION"
ps --version
ss -V
lscpu | grep -E 'Architecture|CPU\(s\)|Thread|Core|Socket|L[123]|NUMA'
if command -v nvidia-smi >/dev/null; then
    nvidia-smi topo -m
else
    echo 'nvidia-smi unavailable'
fi
ss -ltn
python3 -u - <<'PY' &
from time import monotonic, process_time
from measure import scans, one_pass

words = [f"w{i:04}" for i in range(4000)]
expected = one_pass(words)
n = 0
t, cpu = monotonic(), process_time()
while monotonic() - t < 4:
    if scans(words) != expected:
        raise ValueError("counts differ")
    n += 1
print("passes", n, "wall_s", round(monotonic()-t, 3),
      "cpu_s", round(process_time()-cpu, 3))
PY
worker=$!
sleep 0.25
ps -p "$worker" -o pid,ppid,stat,rss,comm
top -b -d 1 -n 2 -p "$worker"
iostat 1 2
wait "$worker"
python3 -m measure | jq -Mc '.results[] | [.n, .kinds, .method, .median_ms, .peak_bytes]'
printf 'END\n'
