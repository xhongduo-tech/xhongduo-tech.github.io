"""CPU-only padding study. Trace is for diagnosis, not timing."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.profiler import profile, ProfilerActivity, record_function


def run(folder):
    torch.manual_seed(26)
    torch.set_num_threads(1)
    examples = [torch.randn(n, 128) for n in [1, 8, 2, 7]]
    weight = torch.randn(128, 256)
    pairs = {"given": [(0, 1), (2, 3)], "bucket": [(0, 2), (3, 1)]}

    def pack(mode):
        return [pad_sequence([examples[i], examples[j]], batch_first=True)
                for i, j in pairs[mode]]

    batches = {k: pack(k) for k in pairs}

    def forward(x):
        return (x @ weight).relu()

    # The eager backend tests graph capture only, not Inductor performance.
    captured = torch.compile(forward, backend="eager", fullgraph=True)
    for key in pairs:
        for ids, x in zip(pairs[key], batches[key]):
            y = forward(x)
            torch.testing.assert_close(captured(x), y)
            for row, i in enumerate(ids):
                torch.testing.assert_close(y[row, :len(examples[i])], forward(examples[i]))
    cases = {f"{k}_{name}": (lambda k=k, include=include: [forward(x) for x in
             (pack(k) if include else batches[k])])
             for k in pairs for name, include in [("compute", False), ("total", True)]}
    for f in cases.values():
        for _ in range(20):
            f()
    samples = {k: [] for k in cases}
    keys = list(cases)
    for i in range(12):
        for k in keys[i % 4:] + keys[:i % 4]:
            start = perf_counter_ns()
            for _ in range(400):
                cases[k]()
            samples[k].append((perf_counter_ns()-start)/400000)
    result = dict(torch=str(torch.__version__), iterations=400, times_us=samples,
                  medians_us={k: median(s) for k, s in samples.items()})
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True,
                 profile_memory=True) as prof:
        for mode in pairs:
            with record_function("pack_"+mode):
                batch = pack(mode)
            with record_function("forward_"+mode):
                for x in batch:
                    forward(x)
    result["mm"] = [e.input_shapes for e in prof.events() if e.name == "aten::mm"]
    assert len(result["mm"]) == 4
    folder.mkdir()
    prof.export_chrome_trace(str(folder/"trace.json"))
    (folder/"times.json").write_text(json.dumps(result, indent=2)+"\n")
    print(result["medians_us"], result["mm"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("new_dir", type=Path)
    run(p.parse_args().new_dir)
