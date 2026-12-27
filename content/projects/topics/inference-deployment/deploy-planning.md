---
title: 需求与约束：延迟、吞吐、成本与可用性
summary: 部署前先定四个数：并发、TTFT、TPOT、成本上限；再把它们翻译成验收标准，否则后面每一步都在返工。
points:
  - 把业务需求翻译成推理指标
  - 成本与可用性目标
  - 部署形态的初步选择
src: "[vLLM 官方文档](https://docs.vllm.ai/) · [vLLM 基准工具](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) · 容量规划参考见本站「算力服务器」专题的 sizing 页 · [vLLM 分块预填充](https://docs.vllm.ai/en/latest/configuration/optimization/) · [vLLM 压测参数](https://docs.vllm.ai/en/latest/cli/bench/serve/)"
verified: 2026-12-23
updated: 2026-12-27
math: true
ran: Python 3.12
see_also: [ai-servers/sizing, inference-deployment/acceptance, llm-inference/decision-tree, llm-inference/metrics, inference-deployment/nvidia-tuning, ai-servers/cluster-scheduling, inference-deployment/case-studies, inference-deployment/cloud-k8s]
tags: [需求, SLA, 成本, 可用性, 容量]
---

## 为什么这一页在最前面

部署失败最常见的原因不是技术，而是**需求没定清楚**：没有人说清楚「多快算够快」，于是每个人心里都有一个不同的目标，调参变成来回拉扯。

这一页要产出四个数：**并发、TTFT、TPOT、成本上限**。把它们写成可复测的条件，才能比较不同的部署方案。

## 第一步：把业务需求翻译成推理指标

{{fig:deploy-planning-slo|从业务场景到引擎参数的四层翻译：每层只回答一个问题，跳过任何一层都会返工。}}

翻译时必须问清三件事：

1. **长度分布。** 提示词与输出的长度分布，而不是平均值。长提示词会拉高预填充与 KV，短输出会让吞吐看起来很好。
2. **并发的峰值与均值。** 按峰值设计会浪费成本，按均值设计会在高峰崩掉；先明确你选哪个。
3. **可用性目标。** 允许多少比例的请求失败？故障后多久恢复？

!!! hint "用户感知的是首字延迟，不是吞吐"
    交互式场景里用户只会说「慢」。要区分是首字慢（排队与预填充）还是每个字慢（解码），两者的解法完全不同。指标口径见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)。

## 第二步：把 TTFT 和 TPOT 拆成时间预算

{{fig:deploy-planning-budget|从进引擎到首个 token，要经历等待和预填充。此后每个间隔都可能不同，TPOT 对这些间隔取平均。}}

- **首包慢**。入口处理、排队、预填充、返回链路都可能延长 TTFT。先用同一请求的入队和首次采样时间戳拆分。若长提示词几乎都命中缓存，原始输入长度不能直接代表本轮计算量。
- **后续生成慢**。在一次只生成一个 token 的简单路径中，每请求的 TPOT 近似为多次迭代的平均间隔。单个间隔可能混入分块预填充、调度等待和传输开销。若用户反馈中间停顿，应同时查最大可见间隔，见[指标与 SLA]({{base}}/project/llm-inference/metrics/)。

| 配置项 | 约束 | 实测时要看什么 |
| --- | --- | --- |
| `max_num_batched_tokens` | 单次迭代的 token 预算 | 增大预填充块会否拖长已有请求的下一次输出 |
| `max_num_seqs` | 一次迭代可处理的序列数 | 上限放宽后，有多少序列真的在同批运行 |
| `max_model_len` | 支持的最大序列长度 | 最长请求能否通过准入，有多少 KV 位置可用 |

先记录部署版本和启动日志中的实际取值。下文[分块预填充](https://docs.vllm.ai/en/latest/configuration/optimization/)模拟固定为 8192 个 token、64 条序列，便于检查边界。真实默认值与硬件和引擎版本有关。

!!! warning "检查不可达的目标"
    在没有前缀复用的条件下，若预填充上限为每秒 20000 个 token，处理 8000 个至少要 400 ms。此时调度器即便不排队也达不到 300 ms。改变提示词、缓存命中或模型吞吐后再判断。

## 第三步：成本与可用性

{{fig:deploy-planning-cost|成本、延迟与可用性的三角约束：先定两个，第三个由它们决定。}}

成本的口径要统一成「每百万 token 多少钱」，并且用 goodput（达标的那部分吞吐）而不是峰值吞吐来算：

$$\text{每百万 token 成本} = \frac{\text{卡数} \times \text{单卡每小时价格}}{\text{goodput（token/s）} \times 3600} \times 10^6$$

代入第五步的数算一遍：8 卡 × 2.5 美元/小时（示例价格）÷（962 token/s × 3600）≈ 5.8 美元/百万 token；达标吞吐只剩 479 token/s 时，同一台机器变成 11.6 美元——卡没变贵，是达标的 token 少了一半。

可用性要落到两个具体数字上：冗余方式（多副本还是多机）与恢复时间目标。前者决定成本，后者决定架构（要不要会话亲和、要不要 KV 缓存服务）。

## 第四步：先算显存并发，再算服务能力

某个单卡副本能同时放下 182 条请求，每秒能接 182 条吗？显存槽位的单位是「条」，处理速率的单位是「条/秒」。要把两者联系起来，至少还要知道请求占用槽位的时长。即使内存足够，计算与带宽也会限制可持续的到达率。

下例假设可用于运行时的总量是 80 GiB，扣除权重、激活和预留后，按每 token 128 KiB 分配 KV。假定已有单副本在对应负载下的稳定达标速率和平均驻留时间。这里使用**假设输入**，不代表某张卡的实测性能。

```python
from math import ceil

def plan(qps, prompt, output, active_s, pass_rate, target=.8):
    pool = 80 - 14.9 - 6 - 8
    kv_gib = (prompt + output) * 128 / 2**20
    slots = int(pool // kv_gib)
    if slots < 1:
        raise ValueError("单请求放不下，要先改并行或上下文配置")
    # 只计算占用 KV 的时间，不把外部排队时间混进来
    active = qps * active_s
    by_memory = ceil(active / slots)
    by_service = ceil(qps / (target * pass_rate))
    return slots, active, by_memory, by_service, max(by_memory, by_service)

for arrival in (2, 20):
    print(plan(arrival, 2000, 300, 4.0, 6))
print(plan(20, 32000, 500, 9.0, 1))
```

```output
(182, 8.0, 1, 1, 1)
(182, 80.0, 1, 5, 5)
(12, 180.0, 15, 25, 25)
```

五列依次是单副本显存槽位、全系统平均活跃数、显存需要的副本数、按达标容量保留 20% 余量所需的副本数，以及两者的较大值。第二行的 80 条活跃请求从内存看能放在一张卡里，但按每副本每秒 6 条、计划使用八成服务能力，至少要 5 个副本。第三行的服务能力和驻留时长也随输入形状变化，不能直接套用短请求的数据。

使用平均活跃数要求系统在稳定区间，输入速率与长期完成速率相符。若队列持续上涨，不能拿过载阶段的驻留时间作稳定估计。这里也未处理负载不均与整机接管，详见[容量规划]({{base}}/project/ai-servers/sizing/)。

## 第五步：用一段可复算的模拟核对目标

上一个算例只回答「装不装得下」。要回答的是「这个配置下 TTFT P95 会不会破 800 ms、TPOT P95 会不会破 50 ms」——花钱压测之前，先让一个最小模型把队排一遍：

- 一次迭代的总预算 = `max_num_batched_tokens`；活跃序列各占 1 个 token 解码，剩下的按 FIFO 给排队请求做预填充；
- 为了演示充分重叠的乐观边界，假设迭代耗时取解码和预填充两者较大值，预填充完成的请求在本轮末尾出第一个 token；
- 到达是泊松过程，长度在均值 ±50% 内均匀浮动，固定种子可复现。

```python
import random


def simulate(qps, n_req, prompt_mean, out_mean, seed=0, max_num_seqs=64, token_budget=8192,
             prefill_rate=20000.0, decode_base_ms=12.0, decode_ms_per_seq=0.25):
    if not (1 <= max_num_seqs <= token_budget and n_req and qps > 0
            and prompt_mean >= 2 and out_mean >= 2 and prefill_rate > 0):
        raise ValueError("检查序列、token 预算或生成长度")
    rng = random.Random(seed)
    t, arrivals = 0.0, []
    for _ in range(n_req):
        t += rng.expovariate(qps)
        arrivals.append((t, int(prompt_mean * rng.uniform(0.5, 1.5)),
                         int(out_mean * rng.uniform(0.5, 1.5))))
    queue, active, done, i_arr, now = [], [], [], 0, 0.0
    while len(done) < n_req:
        while i_arr < n_req and arrivals[i_arr][0] <= now:
            a, p, o = arrivals[i_arr]
            queue.append({"arrive": a, "left": p, "out_left": o, "out": o,
                          "first": None, "last": None})
            i_arr += 1
        budget = token_budget - len(active)          # 解码每个序列占 1 个 token 预算
        prefilled = 0
        free = max_num_seqs - len(active)
        for req in queue[:free]:                     # 只给本轮有槽位的请求做预填充
            take = min(req["left"], max(budget, 0))
            req["left"] -= take
            budget -= take
            prefilled += take
        assert prefilled + len(active) <= token_budget
        dec_ms = decode_base_ms + decode_ms_per_seq * len(active) if active else 0.0
        step_ms = max(dec_ms, prefilled / prefill_rate * 1000)
        if step_ms <= 0:                             # 空闲：跳到下一次到达
            assert i_arr < n_req and not active and not queue
            now = arrivals[i_arr][0]
            continue
        now += step_ms / 1000
        for req in active:                           # 解码：各出 1 个 token
            req["first"] = req["first"] or now
            req["last"] = now
            req["out_left"] -= 1
        fresh = [r for r in queue if r["left"] == 0][:free]
        for req in fresh:                            # 预填充完的在本轮末尾出第一个 token
            queue.remove(req)
            req["first"] = req["last"] = now
            req["out_left"] -= 1
        done += [r for r in active + fresh if r["out_left"] <= 0]
        active = [r for r in active + fresh if r["out_left"] > 0]
        assert len(active) <= max_num_seqs
    ttft = sorted((r["first"] - r["arrive"]) * 1000 for r in done)
    def gap(r):
        return (r["last"] - r["first"]) * 1000 / (r["out"] - 1)
    tpot = sorted(gap(r) for r in done if r["out"] > 1)
    span = max(r["last"] for r in done)
    def ok(r):
        return ((r["first"] - r["arrive"]) * 1000 <= 800
                and (r["out"] == 1 or gap(r) <= 50))
    from math import ceil
    total = sum(r["out"] for r in done)
    good = sum(r["out"] for r in done if ok(r))
    p95 = lambda xs: xs[ceil(.95 * len(xs)) - 1] if xs else None
    return p95(ttft), p95(tpot), total / span, good / span, good / total

for qps, p, o in [(2, 2000, 300), (4, 2000, 300), (6, 2000, 300), (2, 8000, 300), (4, 8000, 300)]:
    t95, tp95, thr, good, ratio = simulate(qps, 60, p, o)
    print(f"QPS {qps}、提示词 ~{p}、输出 ~{o}：TTFT P95 {t95:4.0f} ms，TPOT P95 {tp95:4.1f} ms，"
          f"吞吐 {thr:4.0f} tok/s，达标 goodput {good:4.0f} tok/s（{ratio:3.0%}）")
```

```output
QPS 2、提示词 ~2000、输出 ~300：TTFT P95  201 ms，TPOT P95 19.7 ms，吞吐  479 tok/s，达标 goodput  479 tok/s（100%）
QPS 4、提示词 ~2000、输出 ~300：TTFT P95  261 ms，TPOT P95 26.7 ms，吞吐  794 tok/s，达标 goodput  794 tok/s（100%）
QPS 6、提示词 ~2000、输出 ~300：TTFT P95  398 ms，TPOT P95 35.9 ms，吞吐  962 tok/s，达标 goodput  962 tok/s（100%）
QPS 2、提示词 ~8000、输出 ~300：TTFT P95 2288 ms，TPOT P95 56.6 ms，吞吐  441 tok/s，达标 goodput  107 tok/s（24%）
QPS 4、提示词 ~8000、输出 ~300：TTFT P95 8824 ms，TPOT P95 107.8 ms，吞吐  524 tok/s，达标 goodput    0 tok/s（ 0%）
```

每组 60 条合成请求，P95 取排序后第 57 条，包含突发到达和末尾排空。短提示词从 2 增至 6 QPS，首包 P95 从 201 增至 398 ms。这个小样本全通过，不能据此推断极少见的失败率。

把平均输入长度改为 8000 时，2 QPS 的首包 P95 已达 2288 ms。吞吐仍有 441 token/s，满足两个目标的输出只剩 107 token/s。这里的 24% 按输出长度加权，未必有 24% 的请求通过。再检查 4 QPS 这一行：仅提示词的平均需求就有每秒 32000 token，超过设定的 20000 token/s。有限输入停止后队列终于排空，持续加压时却无法达到稳态。

可再把 `max_num_seqs` 降为 1、将单个提示词加长到超过单轮预算，观察正在解码的请求是否还会被新提示词拖慢。此时新请求必须等待已有请求释放槽位。若仍允许它提前完成预填充，就等于让未获准运行的序列提前使用了算力。

{{fig:deploy-planning-goodput|同一份模拟的五个场景：前一根是输出吞吐，后一根是达标 goodput。长提示词把两者拉开，最右一组直接归零。}}

<details class="deep" markdown="1">
<summary>这段模拟哪里不像真实引擎？（用之前先知道边界）</summary>

- **没有 attention 随长度变慢**：解码步耗时用 `decode_base_ms + 0.25 × 序列数` 粗估，无法预测其他模型、长度和硬件组合下的真实 TPOT。
- **没有前缀缓存、抢占、投机解码**：前缀命中可能节省工作量，抢占重算则可能使同一条请求更慢。两者不能用一个固定比例抵消。

</details>

## 第六步：可用性与故障域落到部署形态

「要 99.9%」不落到故障域上等于没说：既不知道坏一张卡会怎样，也不知道坏了谁顶上。

{{fig:deploy-planning-faildomains|四个故障域各带走什么、冗余买在哪一层。同一机架上的两台不是独立故障，这是「两台副本」最常见的误算。}}

把两件事分开算：

1. **能白掉多少台机器（冗余）。** 按故障域决定多留几台，这就是 N+1。注意 TP 把多张卡绑成一个实例：`--tensor-parallel-size 8` 坏 1 张卡就整体不可用，故障域从「卡」变成「机」。
2. **故障后多久恢复（恢复时间目标）。** 它决定要不要会话亲和、KV 缓存服务与预热池。冷启动算例见 [环境基础]({{base}}/project/inference-deployment/env-basics/)（权重 140 GiB 约 658 s）；恢复目标比冷启动还短，就只能靠常驻副本。

```python
from math import ceil


def all_down(p_single, replicas):
    """假设每台机器故障相互独立：r 台同时不可用的概率（乐观假设）。"""
    return (1 - p_single) ** replicas


P = 0.99          # 示例：单机月可用性 99%，约等于每月 7.2 小时不可用
for r in (1, 2, 3):
    down = all_down(P, r)
    print(f"{r} 台 × 单机 99%：同时不可用 {down:.6f} → 可用性 {1 - down:.6f}，"
          f"每月 {down * 30 * 24 * 60:8.2f} 分钟")


def replicas_for(peak_qps, cap_per_replica, tolerate_failed=1):
    """N+1：按峰值容量取副本数，再多留 tolerate_failed 台扛故障。"""
    return ceil(peak_qps / cap_per_replica) + tolerate_failed


r = replicas_for(4, 6)                     # 峰值 4 QPS、单副本 6 QPS
print(f"N+1 需 {r} 副本、{r * 8} 卡，稳态利用率 {4 / (r * 6):3.0%}")
```

```output
1 台 × 单机 99%：同时不可用 0.010000 → 可用性 0.990000，每月   432.00 分钟
2 台 × 单机 99%：同时不可用 0.000100 → 可用性 0.999900，每月     4.32 分钟
3 台 × 单机 99%：同时不可用 0.000001 → 可用性 0.999999，每月     0.04 分钟
N+1 需 2 副本、16 卡，稳态利用率 33%
```

怎么读：单机月可用性 99%（示例）→ 1 台每月不可用约 432 分钟；两台「独立」同时故障是 0.01 的平方，折合每月 4.32 分钟——**前提是两台不同机架、不共用电源、不同时升级固件**。同批次同镜像的机器会一起坏，把「2 副本」直接当 99.99% 是最常见的自欺。N+1 同理：单副本 8 卡在 6 QPS 满足 SLO，扛峰值 4 QPS 且允许宕一台要 2 副本 16 卡、利用率只剩 33%——冗余的成本就是利用率。

## 第七步：把目标写成验收标准

需求最后要落成一句可以被机器判断的话，例如：

- 峰值 20 QPS、提示词 2000±500、输出 300±100 时，TTFT P95 ≤ 800 ms、TPOT P95 ≤ 50 ms、错误率 ≤ 0.1%；
- 用 `vllm bench serve --goodput ttft:800 tpot:50` 压测，`Request goodput (req/s)` 不低于 X req/s。工具只给请求口径（`vllm/benchmarks/serve.py:1371-1376` 的 `good_completed / dur_s`），要 token/s 口径就自己用达标请求的输出 token 折算。

有了这句话，验收页的压测才有意义（见 [验收测试]({{base}}/project/inference-deployment/acceptance/)）。

## 部署形态的初步选择

| 形态 | 适合 | 代价 |
| --- | --- | --- |
| 自建（自购或租用裸金属） | 负载稳定、需要深度调优或合规要求 | 运维成本高 |
| 托管推理服务 | 负载波动大、团队不想管基础设施 | 单价高、可控性差 |
| 混合 | 峰值用托管、基线用自建 | 两套运维，路由复杂 |

## 常见误区

1. **只给平均长度。** 容量按最坏情况设计，平均值会让高峰崩掉。
2. **把「快」当成一个指标。** TTFT 与 TPOT 必须分开定目标。
3. **用峰值吞吐算成本。** 达标的那部分才算收益。
4. **忘了可用性。** 单副本部署在故障时就是 100% 不可用。
5. **忘了给冗余算钱，也没写「降级」。** 高峰限流还是直接失败、允许宕几台，要在需求阶段定。
6. **把模拟当压测。** 第五步那段代码只回答「目标有没有余量」，验收数据必须来自真实压测。

下一步：[模型准备]({{base}}/project/inference-deployment/model-prep/) 把权重、量化、分词器与许可证这几件事做完。
