"""7.2：同一小型解码器的三种 CPU 精度对照。与 train_book_6_10.py 放在同一目录。
Python 3.12，PyTorch 2.16.0，在 macOS/Linux 上运行。
"""
import json
import platform
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path


def run(mode):
    import torch
    from train_book_6_10 import TRAIN, VALID, Decoder, records, evaluate, loss_for

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    model = Decoder(128, 3)
    train = records(TRAIN)
    batches = train[torch.randint(len(train), (40, 32), generator=torch.Generator().manual_seed(123))]
    assert set(TRAIN).isdisjoint(VALID)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, betas=(.9,.95),
                           weight_decay=.1, foreach=False)
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[mode]
    scaler = torch.amp.GradScaler("cpu", enabled=mode=="fp16", init_scale=1024.)
    values, times, skipped = [], [], 0

    for i, batch in enumerate(batches):
        start = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cpu", dtype=dtype, enabled=mode!="fp32"):
            logits = model(batch[:, :-1])
            loss = loss_for(logits, batch)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skipped += scaler.get_scale() < before
        times.append(1000*(time.perf_counter()-start))
        values.append(round(loss.item(), 6))

    # 模型无 Dropout。使用 FP32 的共同条件评估三套主权重。
    result = evaluate(model.eval())
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    unit = 2**20 if sys.platform == "darwin" else 1024
    return dict(mode=mode, torch=str(torch.__version__), python=platform.python_version(),
                machine=platform.machine(), os=platform.system(), seed=0, prompt_seed=123,
                params=sum(w.numel() for w in model.parameters()),
                logits_dtype=str(logits.dtype), loss_dtype=str(loss.dtype),
                final_scale=scaler.get_scale(), skipped=skipped,
                median_ms=round(statistics.median(times[5:]),3), peak_rss_MiB=round(peak/unit,2),
                step_ms=[round(t,5) for t in times], train_losses=values, **result)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--worker":
        print(json.dumps(run(sys.argv[2])))
    elif len(sys.argv) == 2 and sys.platform in ("darwin","linux"):
        rows = []
        for mode in ("fp32","fp16","bf16"):
            output = subprocess.check_output([sys.executable, __file__, "--worker", mode])
            row = json.loads(output)
            print(mode, row["median_ms"], row["peak_rss_MiB"], row["seen"], row["held_out"],
                  "跳过", row["skipped"], flush=True)
            rows.append(row)
        Path(sys.argv[1]).write_text(json.dumps(rows,indent=2)+"\n", encoding="utf-8")
    else:
        raise SystemExit("python3.12 tools/train_book_7_2.py result.json  （macOS 或 Linux）")
