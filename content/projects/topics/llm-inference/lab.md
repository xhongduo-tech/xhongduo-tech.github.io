---
title: 最小可运行实验
summary: 用纯 NumPy 复现分页 KV 的块表与按块寻址、连续批处理的迭代级组批，并复算本专题的四个关键数字。
points:
  - 用纯 NumPy 复现批处理与分页 KV 的核心行为
  - 复算本专题的关键数字
  - 把它接到真实引擎上的下一步
src: "[vLLM KV cache 管理源码](https://github.com/vllm-project/vllm/tree/main/vllm/v1/core) · [vLLM 调度器源码](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/sched/scheduler.py) · [PagedAttention 论文](https://dl.acm.org/doi/10.1145/3600006.3613165)"
verified: 2026-12-23
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [llm-inference/paged-attention, llm-inference/scheduler, llm-inference/memory-ledger, llm-inference/history]
tags: [实验, NumPy, 分页 KV, 连续批处理, 复算]
---

这一页的四个实验都不依赖 GPU，也不依赖任何推理框架：只用 NumPy 把本专题最核心的两个机制跑一遍（分页 KV 的块表、连续批处理的组批），再看同一份到达序列下静态批与连续批的吞吐差距，最后把关键数字复算一次。跑完你应该能回答三个问题——分页 KV 为什么不影响计算结果、连续批处理到底省在哪里、以及这套玩具模型怎么对回 vLLM 的源码。

## 实验一：分页 KV 的块表与按块寻址

{{fig:lab-paged-kv|分页 KV 的三件套：请求的逻辑块、块表、物理块池；物理块 7 被两个请求共享，靠引用计数管理。}}

目标：验证「逻辑连续、物理不连续」的 KV 存储算出来的结果与连续存储**完全一致**，并演示共享前缀的引用计数。

```python
import numpy as np

BLOCK, HEADS, DIM = 4, 2, 4          # 每块 4 个 token、2 个头、头维 4
NUM_BLOCKS = 12
rng = np.random.default_rng(0)
K = rng.normal(size=(NUM_BLOCKS, BLOCK, HEADS, DIM)).astype(np.float32)
V = rng.normal(size=(NUM_BLOCKS, BLOCK, HEADS, DIM)).astype(np.float32)


class BlockTable:
    """最小分页 KV：空闲块列表 + 引用计数。"""

    def __init__(self):
        self.free = list(range(NUM_BLOCKS))
        self.refcount = {}

    def alloc(self):
        b = self.free.pop()
        self.refcount[b] = 1
        return b

    def share(self, b):
        self.refcount[b] += 1
        return b

    def release(self, b):
        self.refcount[b] -= 1
        if self.refcount[b] == 0:
            self.free.append(b)


def write_kv(block_ids, k, v):
    """按块表把 token 的 K/V 写进物理块；最后一块没写满的部分留零（内部碎片）。"""
    for i, b in enumerate(block_ids):
        ks, vs = k[i * BLOCK:(i + 1) * BLOCK], v[i * BLOCK:(i + 1) * BLOCK]
        K[b] = 0
        V[b] = 0
        K[b][:len(ks)] = ks
        V[b][:len(vs)] = vs


def gather_kv(block_ids, n_tokens):
    """按块表把 KV 拼回逻辑顺序——注意力内核就是这样寻址的。"""
    k = np.concatenate([K[b] for b in block_ids], axis=0)[:n_tokens]
    v = np.concatenate([V[b] for b in block_ids], axis=0)[:n_tokens]
    return k, v


table = BlockTable()
n_a = 10                                     # 请求 A：10 个 token → 3 块（最后一块没满）
a_blocks = [table.alloc() for _ in range(3)]
k_a = rng.normal(size=(n_a, HEADS, DIM)).astype(np.float32)
v_a = rng.normal(size=(n_a, HEADS, DIM)).astype(np.float32)
write_kv(a_blocks, k_a, v_a)

# 请求 B：前 4 个 token 与 A 相同（共享前缀），后 4 个是自己的
shared = table.share(a_blocks[0])
b_own = table.alloc()
b_blocks = [shared, b_own]
k_new = rng.normal(size=(BLOCK, HEADS, DIM)).astype(np.float32)
v_new = rng.normal(size=(BLOCK, HEADS, DIM)).astype(np.float32)
write_kv([b_own], k_new, v_new)              # 只写自己的块，不碰共享块
k_b = np.concatenate([k_a[:BLOCK], k_new], axis=0)
v_b = np.concatenate([v_a[:BLOCK], v_new], axis=0)

ka, va = gather_kv(a_blocks, n_a)
kb, vb = gather_kv(b_blocks, 2 * BLOCK)
print(f"块表 A：{a_blocks}；块表 B：{b_blocks}")
print(f"A 按块 gather 与连续存储一致：{np.allclose(ka, k_a) and np.allclose(va, v_a)}")
print(f"B 按块 gather 与连续存储一致：{np.allclose(kb, k_b) and np.allclose(vb, v_b)}")
print(f"共享块 {shared} 的引用计数：{table.refcount[shared]}")

for b in a_blocks + b_blocks:
    table.release(b)
print(f"全部释放后空闲块：{len(table.free)}/{NUM_BLOCKS}")
```

```output
块表 A：[11, 10, 9]；块表 B：[11, 8]
A 按块 gather 与连续存储一致：True
B 按块 gather 与连续存储一致：True
共享块 11 的引用计数：2
全部释放后空闲块：12/12
```

三件事值得注意：块表是**唯一**的映射，注意力内核只需要按块表逐块寻址；共享前缀只读不写，引用计数归零才真正回收；最后一块没写满的部分就是内部碎片。

## 实验二：连续批处理与分块预填充

{{fig:lab-continuous-batch|迭代级组批：每一步重新决定谁上；完成的请求立刻退出，等待的请求立刻补入。}}

目标：把调度器最核心的两条规则写出来——每步重新组批、预填充按 token 预算分块——并和静态批对比总步数。

```python
def simulate(requests, max_seqs=4, token_budget=64):
    """最小调度器：每步重新组批；预算先给解码（各 1 token），剩下的公平分给预填充块。"""
    waiting = list(requests)                 # [(id, 提示词长度, 输出长度)]
    running = {}                             # id -> {"prefill": 剩余预填充, "left": 剩余解码}
    step, finished = 0, {}
    while waiting or running:
        step += 1
        while waiting and len(running) < max_seqs:
            rid, p, o = waiting.pop(0)
            running[rid] = {"prefill": p, "left": o}
        budget = token_budget
        for rid, r in running.items():
            if r["prefill"] == 0 and r["left"] > 0:
                r["left"] -= 1
                budget -= 1
                if r["left"] == 0:
                    finished[rid] = step
        todo = [r for r in running.values() if r["prefill"] > 0]
        while budget > 0 and todo:
            share = max(1, budget // len(todo))
            for r in todo:
                if budget <= 0:
                    break
                take = min(r["prefill"], share)
                r["prefill"] -= take
                budget -= take
            todo = [r for r in todo if r["prefill"] > 0]
        for rid in [k for k, r in running.items() if r["prefill"] == 0 and r["left"] == 0]:
            del running[rid]
    return step, finished


def simulate_static(requests, max_seqs=4):
    """静态批：拼满才开工，整批一起结束（按最长提示词 + 最长输出计）。"""
    total = 0
    for i in range(0, len(requests), max_seqs):
        batch = requests[i:i + max_seqs]
        total += max(p for _, p, _ in batch) + max(o for _, _, o in batch)
    return total


requests = [("A", 200, 30), ("B", 60, 120), ("C", 400, 20),
            ("D", 80, 60), ("E", 150, 90), ("F", 40, 40)]
steps, finished = simulate(requests)
print(f"连续批 + 分块预填充：{steps} 步")
print("各请求完成步：" + "，".join(f"{k}={v}" for k, v in sorted(finished.items())))
print(f"静态批：{simulate_static(requests)} 步")
```

```output
连续批 + 分块预填充：125 步
各请求完成步：A=39，B=124，C=32，D=65，E=125，F=80
静态批：760 步
```

把 `token_budget` 调小（比如 16）再跑一次，你会看到预填充被切得更碎、请求之间更公平，但总步数变多——这就是分块预填充的取舍：它用吞吐换尾延迟。

## 实验三：带到达过程的吞吐对比——静态批 vs 连续批

实验二比的是「任务量固定」时的步数。真实负载里请求陆续到达、长短不一，那才是静态批真正吃亏的地方：它要等槽位全空再凑一批，然后整批等最长的那个跑完。

这次把时间推进、到达过程与指标都放进模拟：请求按泊松过程到达（指数间隔），输出长度在 16–128 token 之间均匀分布，服务端 8 个槽位，每步 30 ms（固定步长，量级估计），忽略预填充耗时。随机种子固定，任何人重跑结果都一样。

{{fig:lab-batch-throughput|实验三的结果：同一份到达序列，连续批的输出吞吐 249.8 tok/s、静态批 161.4 tok/s；平均延迟从 13.27 s 降到 4.10 s，P95 从 24.92 s 降到 6.86 s。}}

```python
import numpy as np

N, SLOTS, RATE, T_STEP = 120, 8, 4.0, 0.03    # 120 个请求、8 个槽位、4 req/s、每步 30 ms
rng = np.random.default_rng(20261224)
arrival_s = np.cumsum(rng.exponential(1.0 / RATE, size=N))   # 泊松到达（指数间隔）
out_len = rng.integers(16, 129, size=N)                      # 输出长度 16–128 token


def simulate(mode, slots=SLOTS, step_s=T_STEP):
    """只模拟解码：每步每个在跑的请求各出 1 个 token（提示词预填充耗时忽略）。"""
    t, nxt, steps, busy = 0.0, 0, 0, 0
    waiting, running, finish = [], {}, np.zeros(N)
    while nxt < N or running or waiting:
        steps += 1
        while nxt < N and arrival_s[nxt] <= t:       # 把已到达的请求放进等待队列
            waiting.append(nxt)
            nxt += 1
        if mode == "static":
            # 静态批：槽位全空并且凑够一批（或已无新请求）才开工，整批一起跑
            if not running and (len(waiting) >= slots or (nxt == N and waiting)):
                for _ in range(min(slots, len(waiting))):
                    i = waiting.pop(0)
                    running[i] = int(out_len[i])
        else:
            # 连续批：每一步用等待队列把空槽补满
            while waiting and len(running) < slots:
                i = waiting.pop(0)
                running[i] = int(out_len[i])
        busy += len(running)
        for i in list(running):
            running[i] -= 1
            if running[i] == 0:
                finish[i] = t + step_s
                running.pop(i)
        t += step_s
    return steps, finish, busy


for mode in ("static", "continuous"):
    steps, finish, busy = simulate(mode)
    span = finish.max() - arrival_s[0]
    lat = finish - arrival_s
    print(f"{mode:10s} 步数 {steps:5d}｜吞吐 {out_len.sum() / span:6.1f} tok/s｜"
          f"平均延迟 {lat.mean():5.2f} s｜P95 {np.percentile(lat, 95):5.2f} s｜"
          f"槽位利用率 {busy / (SLOTS * steps):.0%}")
```

```output
static     步数  1822｜吞吐  161.4 tok/s｜平均延迟 13.27 s｜P95 24.92 s｜槽位利用率 60%
continuous 步数  1184｜吞吐  249.8 tok/s｜平均延迟  4.10 s｜P95  6.86 s｜槽位利用率 92%
```

三个数分别说明什么：

1. **吞吐** = 输出 token 总数 ÷（最后完成时刻 − 第一个到达时刻）。静态批 161.4 tok/s、连续批 249.8 tok/s，**+55%**——多出来的不是算力，是原本空转的槽位。
2. **槽位利用率** = 忙的 token·槽位 ÷（槽位数 × 步数）：59.9% → 92.1%（输出里取整显示为 60% 与 92%）。静态批把时间花在「等最长的请求跑完」，连续批把空槽立刻补掉。
3. **延迟**：平均 13.27 s → 4.10 s（÷3.2），P95 24.92 s → 6.86 s（÷3.6）。同一份到达序列，4 req/s 的突发被静态批的「批边界」放大成了排队。

改 `RATE` 能看出负载对收益的影响（同一份种子，上面三个数的口径不变）：

- `RATE=1.0`（低负载）：两种调度的吞吐几乎相同（74.0 vs 74.7 tok/s），槽位利用率都只有 27% 左右——槽位本来就常空，静态批的「等」不显眼，平均延迟 5.38 s vs 2.20 s。
- `RATE=4.0`（默认）：161.4 vs 249.8 tok/s，平均延迟 13.27 s vs 4.10 s。
- `RATE=8.0`（过载）：163.6 vs 256.0 tok/s，平均延迟 19.62 s vs 10.34 s。

结论：**连续批处理的吞吐收益来自「把空槽填上」，所以它随负载上升而出现**；低负载时两种调度几乎一样。

（模拟的简化：忽略预填充、每步固定 30 ms、输出长度均匀分布。真实引擎里每步时间随批大小与 token 数变化，新请求进批还要吃 token 预算——实验二模拟了预算这一半。）

## 实验四：复算本专题的四个关键数字

```python
# ① KV cache 每 token 字节数：32 层、8 个 KV 头、头维 128、fp16
kv_per_token = 2 * 32 * 8 * 128 * 2
# ② 并发上限：80 GiB 卡、8B fp16 权重 14.9 GiB、激活 6 GiB、预留 8 GiB、每请求 4096 token
kv_pool_gib = 80 - 14.9 - 6 - 8
per_req_gib = kv_per_token * 4096 / 1024 ** 3
# ③ 单流解码时间下限：16 GB 权重 ÷ 3.35 TB/s
decode_ms = 8e9 * 2 / 3.35e12 * 1000
# ④ Roofline 拐点：989 TFLOPS ÷ 3.35 TB/s
ridge = 989e12 / 3.35e12

print(f"① 每 token KV：{kv_per_token / 1024:.0f} KiB")
print(f"② 留给 KV {kv_pool_gib:.1f} GiB，每请求 {per_req_gib:.2f} GiB → 并发上限 {int(kv_pool_gib // per_req_gib)}")
print(f"③ 单流解码下限：{decode_ms:.1f} ms/token（约 {1000 / decode_ms:.0f} token/s）")
print(f"④ 拐点：{ridge:.0f} FLOP/byte（解码批 1 的强度只有 1）")
```

```output
① 每 token KV：128 KiB
② 留给 KV 51.1 GiB，每请求 0.50 GiB → 并发上限 102
③ 单流解码下限：4.8 ms/token（约 209 token/s）
④ 拐点：295 FLOP/byte（解码批 1 的强度只有 1）
```

## 接到真实引擎上

{{fig:lab-to-engine|从实验到源码：块表、按块寻址、调度器、数字复算分别对应哪个文件、真实实现多了什么。}}

| 实验里的东西 | 真实实现 | 多了什么 |
| --- | --- | --- |
| 实验一 块表 + 引用计数 | `vllm/v1/core/block_pool.py`、`kv_cache_manager.py` | 链式块哈希、free queue 的 LRU 淘汰、块表只追加 |
| 实验一 `gather_kv` | 注意力后端的 `block_table` 寻址 | 分页内核、混批与变长索引 |
| 实验一/二的共享块 | 写时复制 + 引用计数 | 共享块只读；V1 用「只追加」换掉回改 |
| 实验二的 `simulate` | `vllm/v1/core/sched/scheduler.py` | 抢占（只重算，V1 不再换出到 CPU）、准入闸门、watermark、投机 draft 槽位 |
| 实验三 的到达与槽位 | 连续批处理 + `max_num_seqs`、`max_num_batched_tokens` | token 预算、分块预填充、异步调度 |
| 实验四 的数字 | `vllm/config/cache.py`、`vllm/engine/arg_utils.py` | 按卡分档的默认值、启动时的显存实测 |

按这个顺序往下走，每一步都能验证：

1. **把实验一的分配器换成真实实现**：读 `BlockPool` 的分配与回收（`vllm/v1/core/block_pool.py`），确认「块表是唯一映射」这一点没变——没有一行代码按序列长度预留连续显存。
2. **给实验二换上真实调度器的规则**：照 `scheduler.py` 的 `schedule()` 加两条——先给 running 算预算，再给 waiting 切 chunk；把 `token_budget` 换成 `max_num_batched_tokens`，看分块预填充怎么改 ITL 的尾部。
3. **用真实压测验证假设**：改 `max_num_batched_tokens` 前后各跑一次 `vllm bench serve`（同一数据集、同一并发、同一 `--goodput` SLO），比较 P99 ITL 与 goodput；口径见 [部署清单]({{base}}/project/llm-inference/deploy-checklist/)。
4. **要逐位回归**就开批不变性：`VLLM_BATCH_INVARIANT=1`（要求 NVIDIA GPU 计算能力 ≥ 9.0，见 [常见故障与排查]({{base}}/project/llm-inference/troubleshooting/)）。

值得先做玩具实验的原因很实际：真实引擎上一次「改参数—压测」要几分钟，这里改一行调度规则、跑一次不到一秒。先在小模型上看清因果，再回引擎上确认。

## 常见误区

1. **以为分页会改变数值结果。** 不会：块表只是换了个存放位置，算出来的注意力完全一样。
2. **以为共享前缀可以随便写。** 共享块是只读的；要写就复制一份（写时复制）。
3. **以为分块预填充是免费的。** 切得越碎越公平，但每一步的固定开销会摊薄吞吐。
4. **把示例数字当成实测。** 这里的数字是按公式算出来的量级，真实引擎还有通信、调度与内核开销。

下一步：回到 [专题地图]({{base}}/project/llm-inference/map/) 按你的需要挑一条路线重读，或者进入 [推理算法部署实战]({{base}}/project/inference-deployment/deploy-planning/)。
