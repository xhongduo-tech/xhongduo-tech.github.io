"""14.2.3 同一张登记表换位，比较目标移到末尾与只动旁项。

在仓库根目录运行 python3.12 tools/position_book_14_2.py /tmp/position.json
输入为本地 recall.json 和固定随机流，无网络请求。输出文件须尚不存在。
存档使用 PyTorch 2.16.0、CPU、FP32、单线程。若重训不能还原原测试
计数则中止，避免把两组不同权重当成同一模型来比较。
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
import recall_book_14_2 as task


N = 32
TEST_SEED = 142032
BATCH = 128
BATCHES = 16


def table(before, after, target):
    """下标 0、1、2、3 依次表示都错、改对、改错、都对。"""
    index = 2 * (before == target).long() + (after == target).long()
    return torch.bincount(index, minlength=4).tolist()


@torch.no_grad()
def compare(model):
    rng = torch.Generator().manual_seed(TEST_SEED)
    swaps = []
    for i in (0, 1):
        order = list(range(N + 1))
        order[i], order[N - 1] = order[N - 1], order[i]
        swaps.append(order)

    batches = []
    for _ in range(BATCHES):
        k, v, _, _ = task.sample(rng, BATCH, N)
        # 保留原来的 32 条登记，只把末位问题改成问第一条。
        k[:, -1] = k[:, 0]
        target = v[:, 0]
        last = v[:, N - 1]
        front = model(k, v).argmax(-1)
        variants = []
        for position, order in zip((N - 1, 0), swaps):
            keys, values = k[:, order], v[:, order]
            assert torch.equal(keys[:, position], keys[:, -1])
            assert torch.equal(values[:, position], target)
            assert torch.equal(keys[:, -1], k[:, -1])
            variants.append(model(keys, values).argmax(-1))
        batches.append(torch.stack([target, last, front, *variants], 1))

    target, last, front, back, control = torch.cat(batches).T
    same = last == target
    return dict(move_target=table(front, back, target),
                move_other=table(front, control, target),
                same_badge=table(front[same], back[same], target[same]),
                copy_last=table(last, target, target))


def rerun(ref):
    ordinary = task.evaluate
    paired = {}

    def evaluate(model, n):
        result = ordinary(model, n)
        if n == N:
            paired.update(compare(model))
        return result

    with patch.object(task, "evaluate", evaluate):
        run = task.run(ref["seed"], "SS")
    if run["results"] != ref["results"]:
        raise RuntimeError("重训后的 SS 未还原存档测试结果，请检查环境")
    return dict(seed=ref["seed"], **paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("请指定尚不存在的输出文件")
    torch.set_num_threads(1)
    source = Path(__file__).resolve().parents[1] / "docs/experiments/14-2/recall.json"
    refs = json.loads(source.read_text())["runs"]
    records = [rerun(r) for r in refs if r["order"] == "SS"]
    assert [r["seed"] for r in records] == [14, 15, 16]
    result = dict(torch=str(torch.__version__), test_seed=TEST_SEED, n=N,
                  batch=BATCH, batches=BATCHES,
                  columns=["both_wrong", "fixed", "broken", "both_right"],
                  runs=records)
    with args.out.open("x") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
