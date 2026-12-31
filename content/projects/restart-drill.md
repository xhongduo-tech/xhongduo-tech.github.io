---
title: 杀掉一个训练进程，接班者会从哪一批继续
date: 2026-12-26
status: done
summary: 在单机两个 CPU 进程上执行线性回归、梯度归约、异步存档和故障恢复，与不间断训练逐项比对权重、动量和样本顺序。
stack: [Python, PyTorch, Gloo]
tags: [分布式训练, 恢复, DCP, 故障注入]
chapters: ["7.3", "7.7", "7.9"]
ran: Python 3.12.16 · PyTorch 2.8.0 · CPU Gloo
lab:
  predict:
    question: "每步两个进程合计处理 16 条样本。第 60 步故障，从第 50 步存档恢复，要重放多少条？"
    choices: ["160 条", "320 条"]
    answer: 0
    explain: "回退 10 步，合计 160 条。恢复后两个进程分别从编号 800 和 801 开始，不能从故障时的游标继续。"
  order: 8
  topic: ai-servers
  related: elastic-restart
  minutes: 40
  source: "1806.03377"
---

## 把预期结果写在重启之前

两个进程每步各取八条样本。偶数编号分给 rank 0，奇数分给 rank 1。第 40 步完成后保存，第 60 步完成后故意让一个进程退出。若只有第 40 步存档可用，重启后应从全局编号 640 开始，重新执行二十步，最后回到第 100 步。

下载脚本后，直接运行 `python restart-drill.py` 可以只用标准库核对这个计划。改变 `--steps`、`--snap` 和 `--fault`，检查各进程的第一批编号。步号表示已完成更新次数，样本编号从零开始。预演不创建工作进程，也不测试检查点。

<div data-bench="restart-drill"></div>

## 运行真正的双进程作业

在有 PyTorch 2.8.0 和 CPU Gloo 的环境里执行下列命令。实验在 macOS 上将 Gloo 绑定到本机回环接口 lo0，Linux 常见名称为 lo。请按本机实际接口设置。使用普通 Python 运行，不开启会去掉断言的优化模式。

```bash
python -m pip install torch==2.8.0
GLOO_SOCKET_IFNAME=lo0 python restart-drill.py --live
GLOO_SOCKET_IFNAME=lo0 python restart-drill.py --live --load 1 --save 8 --repeat 3
```

每轮先运行不中断的对照，再运行故障组。故障组等本次存档完成，两个进程各自把已读样本记到临时目录。rank 1 以指定状态退出，父进程回收自己启动的另一名工作者，再启动两个新进程。脚本不会连接现有训练集群。临时目录退出时自动清理。

模型有十六个权重，输入用同一个随机种子生成，目标是每行第一列。两名工作者分别计算半平方损失的局部平均梯度，做一次求和归约再除以二。更新时保留上一步动量的八成，学习率为 0.05。每步的局部样本数相同，因而两份平均梯度可以等权合并。

`--load 1` 让每次更新多一次 1 MiB 的浮点缓冲归约。`--save 8` 在检查点中附加一份 8 MiB 的复制状态，恢复后核验其值。这两项参数只增加工作量，不参与模型计算。训练和 DCP 分别使用进程组，避免后台存档集合通信和前台梯度归约使用同一组的不同调用顺序。

## 读懂脚本的三个时间

正常吞吐从两个工作者同步后进入循环计到最后一道屏障，分子为全局样本数，包含这一次存档。等待时间取两个工作者中从等待保存结果到通过屏障的较长一段。它包含彼此等待，不能读成纯磁盘写入时长。恢复时间从父进程检测到故障起，计到新进程均完成第一次更新为止，含回收、解释器启动、通信初始化和读回。

下方固定输出对应标准库预演。开启 `--live` 后会另行打印本机测量值。只有断言全部通过，脚本才输出“状态与顺序通过”。为看清这一步，试着在自己的副本里把读回后的动量清零，检查能否捕获最终结果偏差。

```python
import argparse, json, os, subprocess, sys, tempfile, time
from pathlib import Path
clock = time.perf_counter

def ids(step, rank):
    return list(range(step*16 + rank, (step+1)*16, 2))

def worker(cfg):
    import torch as t
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from datetime import timedelta
    folder = Path(cfg.root)
    rank = cfg.rank
    t.set_num_threads(1)
    t.manual_seed(19)
    dist.init_process_group("gloo", init_method=folder.joinpath(
        "meet" + str(cfg.start)).as_uri(), rank=rank, world_size=2,
        timeout=timedelta(seconds=45))
    saving = dist.new_group()
    x = t.randn(16 * cfg.steps, 16, dtype=t.float64)
    w = t.zeros(16, dtype=t.float64)
    state = dict(weight=w, velocity=t.zeros_like(w), cursor=t.zeros(1, dtype=t.long))
    if cfg.save:
        state["extra"] = t.full((262144*cfg.save,), 0. if cfg.start else 9.)
    buf = t.ones(262144 * cfg.load)
    if cfg.start:
        dcp.load(state, checkpoint_id=folder/"snap", process_group=saving)
        assert state["cursor"].item() == cfg.start
        if cfg.save:
            assert state["extra"].eq(9.).all()
    history, future, times = [], None, {}
    dist.barrier()
    times["ready"] = clock()
    for s in range(cfg.start, cfg.steps):
        batch = ids(s, rank)
        a = x[batch]
        grad = a.T @ (a @ w - a[:, 0]) / len(batch)
        dist.all_reduce(grad)
        if cfg.load:
            buf.fill_(rank)
            dist.all_reduce(buf)
        state["velocity"].mul_(.8).add_(grad / 2)
        w.add_(state["velocity"], alpha=-.05)
        state["cursor"].fill_(s+1)
        history.append(batch)
        if s+1 == cfg.snap:
            times["submit"] = clock()
            future = dcp.async_save(state, checkpoint_id=folder/"snap",
                                    process_group=saving)
        if s+1 == cfg.fault and not cfg.start:
            times["wait"] = clock()
            future.result()
            dist.barrier()
            times["safe"] = clock()
            if cfg.crash:
                (folder/f"pre-{rank}").write_text(json.dumps(history))
                dist.barrier()
                if rank == 1:
                    os._exit(17)
                time.sleep(60)
        if s == cfg.start:
            times["first"] = clock()
    dist.barrier()
    times["done"] = clock()
    out = [history, w.tolist(), state["velocity"].tolist(), times]
    (folder/f"post-{rank}").write_text(json.dumps(out))
    dist.destroy_process_group()

def execute(cfg, crash):
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        def launch(start):
            children = []
            try:
                for rank in range(2):
                    cmd = [sys.executable, __file__, *sys.argv[1:],
                           "--root", name, "--rank", str(rank), "--start", str(start)]
                    children.append(subprocess.Popen(cmd + ["--crash"] * int(crash)))
                status = children[1].wait(timeout=100)
                if crash and not start:
                    if status != 17:
                        raise RuntimeError(status)
                    return clock()
                if status or children[0].wait(timeout=30):
                    raise RuntimeError("worker failed")
            finally:
                for proc in children:
                    if proc.poll() is None:
                        proc.terminate()
                    proc.wait(timeout=15)
        detected = launch(0)
        if crash:
            launch(cfg.snap)
        ends = []
        for r in range(2):
            hist, weights, velocity, timing = json.loads((root/f"post-{r}").read_text())
            expected = [ids(i, r) for i in range(cfg.steps)]
            if crash:
                prev = json.loads((root/f"pre-{r}").read_text())
                assert prev == expected[:cfg.fault]
                assert hist == expected[cfg.snap:]
            else:
                assert hist == expected
            ends.append((weights, velocity, timing))
        assert ends[0][:2] == ends[1][:2]
        tail = max(q[2]["first" if crash else "done"] for q in ends)
        if crash:
            stat = (tail - detected) * 1000
        else:
            stat = cfg.steps * 16 / (tail - min(q[2]["ready"] for q in ends))
        wait = 0 if crash else max(e[2]["safe"] - e[2]["wait"] for e in ends)
        return ends[0][:2], round(stat, 2), round(1000 * wait, 2)

p = argparse.ArgumentParser()
for key, default in dict(steps=100, snap=40, fault=60, load=0, save=0,
                         repeat=1, rank=-1, start=0).items():
    p.add_argument("--" + key, type=int, default=default)
p.add_argument("--root")
p.add_argument("--live", action="store_true")
p.add_argument("--crash", action="store_true")
cfg = p.parse_args()
if not (0 < cfg.snap < cfg.fault < cfg.steps <= 10000 and
        0 <= cfg.load <= 16 and 0 <= cfg.save <= 64 and 1 <= cfg.repeat <= 10):
    p.error("check steps, snapshot, fault, load and repeat")
if cfg.rank >= 0:
    worker(cfg)
elif cfg.live:
    for trial in range(cfg.repeat):
        a, throughput, wait = execute(cfg, False)
        b, recovery, _ = execute(cfg, True)
        assert a == b
        print(cfg.load, cfg.save, "样本/秒", throughput, "等待毫秒", wait,
              "恢复毫秒", recovery, "状态与顺序通过", flush=True)
else:
    print("单进程预演", cfg.steps * 16, "个样本")
    print("重复更新", cfg.fault - cfg.snap, "步")
    for r in range(2):
        print("rank", r, "恢复首批", ids(cfg.snap, r))
```
```output
单进程预演 1600 个样本
重复更新 20 步
rank 0 恢复首批 [640, 642, 644, 646, 648, 650, 652, 654]
rank 1 恢复首批 [641, 643, 645, 647, 649, 651, 653, 655]
```

## 对照本机记录

在 Apple M5 Max 单机上，我们按两档归约和两档存档负载各跑五次。[通信与存档联测]({{base}}/project/ai-servers/checkpoint-contention/)给出每轮记录及汇总，[从故障到恢复]({{base}}/project/ai-servers/elastic-restart/)区分首次更新和追平原有进度。部分 PyTorch 版本可能额外打印日志，核验时请看进程退出码和断言。

本实验没有改变世界大小，没有运行实际大模型，也没有让两台物理机断开。它验证的是两个本机进程丢失后能否从同一份 DCP 存档继续。把应用迁移到多机前，仍要验证共享存储可见性、重新会合、通信超时与跨机样本重新分配。
