"""Measure process launch to a complete record, and curl's own HTTP clocks."""
import json
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter_ns

from report import LINES


def probe(path):
    stream = path.endswith("/events")
    args = ["curl", "-q", "--noproxy", "*", "-fsSN", "--http1.1",
            "--max-time", "5", "-w", "\nCLOCK %{time_starttransfer} %{time_total}\n",
            "http://127.0.0.1:18523/" + path]
    start = perf_counter_ns()
    lines, times, fields, done = [], [], {}, False
    with subprocess.Popen(args, stdout=subprocess.PIPE) as process:
        for buf in process.stdout:
            ms = round((perf_counter_ns() - start) / 1e6, 3)
            line = buf.decode().rstrip("\r\n")
            if line.startswith("CLOCK "):
                _, hdr, total = line.split()
            elif not stream:
                lines.extend(json.loads(line))
                times.append(ms)
            elif line:
                k, v = line.split(": ", 1)
                fields[k] = v
            elif fields:
                if fields["event"] == "row":
                    lines.append(json.loads(fields["data"]))
                    times.append(ms)
                    assert int(fields["id"]) == len(lines)
                else:
                    assert fields["event"] == "done" and int(fields["data"]) == len(lines)
                    done = True
                fields.clear()
        assert process.wait() == 0
    assert tuple(lines) == LINES and done == stream
    return dict(path=path, header_ms=round(float(hdr)*1000, 3),
                http_ms=round(float(total)*1000, 3), first_ms=times[0],
                last_ms=times[-1], readable_ms=times)


def report(rows):
    for name in ("report", "report/events"):
        samples = [row for row in rows if row["path"] == name]
        print(name, len(samples))
        for key in ("header_ms", "http_ms", "first_ms", "last_ms"):
            print(key, median(row[key] for row in samples))


if __name__ == "__main__":
    paths = ("report", "report/events")
    for name in paths:
        probe(name)
    rows = [probe(name) for i in range(21) for name in paths[::(-1)**i]]
    with Path("times.json").open("x", encoding="utf-8") as fp:
        json.dump(rows, fp, indent=2)
        fp.write("\n")
    report(rows)
