---
title: 需求与约束：延迟、吞吐、成本与可用性
summary: 部署前先定四个数：并发、TTFT、TPOT、成本上限；再把它们翻译成验收标准，否则后面每一步都在返工。
points:
  - 把业务需求翻译成推理指标
  - 成本与可用性目标
  - 部署形态的初步选择
src: "[vLLM 官方文档](https://docs.vllm.ai/) · [vLLM 基准工具](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) · 容量规划参考见本站「算力服务器」专题的 sizing 页"
verified: 2026-12-23
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [ai-servers/sizing, inference-deployment/acceptance, llm-inference/decision-tree, llm-inference/metrics, inference-deployment/nvidia-tuning, ai-servers/cluster-scheduling, inference-deployment/case-studies, inference-deployment/cloud-k8s]
tags: [需求, SLA, 成本, 可用性, 容量]
---

## 为什么这一页在最前面

部署失败最常见的原因不是技术，而是**需求没定清楚**：没有人说清楚「多快算够快」，于是每个人心里都有一个不同的目标，调参变成来回拉扯。

这一页要产出四个数：**并发、TTFT、TPOT、成本上限**。有了它们，后面的选型、参数、验收都有唯一答案。

## 第一步：把业务需求翻译成推理指标

{{fig:deploy-planning-slo|从业务场景到引擎参数的四层翻译：每层只回答一个问题，跳过任何一层都会返工。}}

翻译时必须问清三件事：

1. **长度分布。** 提示词与输出的长度分布，而不是平均值。长提示词会拉高预填充与 KV，短输出会让吞吐看起来很好。
2. **并发的峰值与均值。** 按峰值设计会浪费成本，按均值设计会在高峰崩掉；先明确你选哪个。
3. **可用性目标。** 允许多少比例的请求失败？故障后多久恢复？

!!! hint "用户感知的是首字延迟，不是吞吐"
    交互式场景里用户只会说「慢」。要区分是首字慢（排队与预填充）还是每个字慢（解码），两者的解法完全不同。指标口径见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)。

## 第二步：把 TTFT 和 TPOT 拆成时间预算

{{fig:deploy-planning-budget|把两个延迟目标拆成三段：TTFT 由排队与预填充组成，TPOT 是一次迭代的耗时；每个旋钮只动其中一段。}}

两个指标不是一回事，拆开之后才知道该调哪里：

- **TTFT = 排队 + 预填充。** 排队来自「同时有多少请求在等」，预填充来自「提示词有多少 token」：QPS 不变、提示词从 2K 到 8K，预填充时间翻四倍，排队也跟着涨。
- **TPOT = 一次迭代的耗时。** 迭代里既要给活跃序列各解码 1 个 token，又要塞进一块预填充，耗时取两者中更慢的那个（口径见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)）。

控制这三段的参数与默认值（vLLM main，2026-12，H100 类在线场景）：

| 参数 | 默认 | 动它会改变哪一段 |
| --- | --- | --- |
| `max_num_batched_tokens` | 8192（离线 16384） | 一次迭代能塞多少 token；预填充块越大，迭代越长 |
| `max_num_seqs` | 1024 | 同批解码的序列数；抬高 TPOT，也抬高并发上限 |
| `max_model_len` | 从模型配置推导 | 单请求的上下文上界；直接决定 KV 与预填充时间 |

前两个默认值来自 `EngineArgs.get_batch_defaults()` 的分档逻辑（`vllm/engine/arg_utils.py:3133`；`vllm/config/scheduler.py:41-43` 的常数只是测试兜底）；`max_model_len` 不在这个函数里，它由 ModelConfig 按模型配置推导（`vllm/config/model.py:288`、`:920`）。分档条件与判读方式在 [单机部署]({{base}}/project/inference-deployment/nvidia-single/) 里逐行讲过。**先在你的环境验证**：这些数字随版本与卡型变化，读你装的那一版源码里这两处即可。

!!! warning "把 TTFT 目标定得比一次预填充还短"
    TTFT 的下限是一条请求的预填充时间：提示词 8000 token、prefill 按 20000 token/s（示例量级）算就要 400 ms；目标写 300 ms 时任何调度都救不了。

## 第三步：成本与可用性

{{fig:deploy-planning-cost|成本、延迟与可用性的三角约束：先定两个，第三个由它们决定。}}

成本的口径要统一成「每百万 token 多少钱」，并且用 goodput（达标的那部分吞吐）而不是峰值吞吐来算：

$$\text{每百万 token 成本} = \frac{\text{卡数} \times \text{单卡每小时价格}}{\text{goodput（token/s）} \times 3600} \times 10^6$$

代入第五步的数算一遍：8 卡 × 2.5 美元/小时（示例价格）÷（962 token/s × 3600）≈ 5.8 美元/百万 token；达标吞吐只剩 479 token/s 时，同一台机器变成 11.6 美元——卡没变贵，是达标的 token 少了一半。

可用性要落到两个具体数字上：冗余方式（多副本还是多机）与恢复时间目标。前者决定成本，后者决定架构（要不要会话亲和、要不要 KV 缓存服务）。

## 第四步：从目标 QPS 反推卡数

下面这段代码把「目标 QPS + 长度分布」翻译成并发与卡数，数字是**量级示例**（预填充按 3000 token/s、单流解码按 200 token/s 估，真实值以你的压测为准）：

```python
def plan(qps, prompt_len, output_len, kv_per_token=131072, card_gib=80,
         weights_gib=14.9, act_gib=6, reserve_gib=8, util=0.6):
    """从目标 QPS 反推并发与卡数（量级示例）。"""
    per_req_gib = kv_per_token * (prompt_len + output_len) / 1024**3
    kv_pool = card_gib - weights_gib - act_gib - reserve_gib
    max_conc = int(kv_pool // per_req_gib)              # 单卡并发上限
    gpu_sec = prompt_len / 3000 + output_len / 200     # 每请求占用 GPU 的时间
    conc_needed = qps * gpu_sec                        # Little 定律
    cards = max(1, int(conc_needed / max_conc / util + 0.999))
    return per_req_gib, max_conc, conc_needed, cards


for qps, p, o in [(2, 2000, 300), (20, 2000, 300), (20, 32000, 500)]:
    per, mc, need, cards = plan(qps, p, o)
    print(f"QPS {qps:3d}，提示词 {p:5d}，输出 {o:3d}：每请求 KV {per:5.2f} GiB，"
          f"单卡并发上限 {mc:3d}，需要并发 {need:6.1f}，按 60% 水位 → {cards} 卡")
```

```output
QPS   2，提示词  2000，输出 300：每请求 KV  0.28 GiB，单卡并发上限 182，需要并发    4.3，按 60% 水位 → 1 卡
QPS  20，提示词  2000，输出 300：每请求 KV  0.28 GiB，单卡并发上限 182，需要并发   43.3，按 60% 水位 → 1 卡
QPS  20，提示词 32000，输出 500：每请求 KV  3.97 GiB，单卡并发上限  12，需要并发  263.3，按 60% 水位 → 37 卡
```

三行里最值得注意的是最后一行：QPS 与前一行相同，只是提示词从 2000 变成 32000，卡数就从个位数跳到三十多张。**长上下文是成本的主要放大器**，它同时推高 KV 占用与每个请求占用 GPU 的时间。

## 第五步：用一段可复算的模拟核对目标

上一个算例只回答「装不装得下」。要回答的是「这个配置下 TTFT P95 会不会破 800 ms、TPOT P95 会不会破 50 ms」——花钱压测之前，先让一个最小模型把队排一遍：

- 一次迭代的总预算 = `max_num_batched_tokens`；活跃序列各占 1 个 token 解码，剩下的按 FIFO 给排队请求做预填充；
- 迭代耗时 = max(解码耗时, 预填充 token ÷ prefill 吞吐)，预填充完成的请求在本轮末尾出第一个 token；
- 到达是泊松过程，长度在均值 ±50% 内均匀浮动，固定种子可复现。

```python
import random


def simulate(qps, n_req, prompt_mean, out_mean, seed=0, max_num_seqs=64, token_budget=8192,
             prefill_rate=20000.0, decode_base_ms=12.0, decode_ms_per_seq=0.25):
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
        for req in queue:                            # FIFO：剩下的预算给预填充
            take = min(req["left"], max(budget, 0))
            req["left"] -= take
            budget -= take
            prefilled += take
        dec_ms = decode_base_ms + decode_ms_per_seq * len(active) if active else 0.0
        step_ms = max(dec_ms, prefilled / prefill_rate * 1000)
        if step_ms <= 0:                             # 空闲：跳到下一次到达
            now = arrivals[min(i_arr, n_req - 1)][0]
            continue
        now += step_ms / 1000
        for req in active:                           # 解码：各出 1 个 token
            req["first"] = req["first"] or now
            req["last"] = now
            req["out_left"] -= 1
        fresh = [r for r in queue if r["left"] == 0][: max_num_seqs - len(active)]
        for req in fresh:                            # 预填充完的在本轮末尾出第一个 token
            queue.remove(req)
            req["first"] = req["last"] = now
            req["out_left"] -= 1
        done += [r for r in active + fresh if r["out_left"] <= 0]
        active = [r for r in active + fresh if r["out_left"] > 0]
    ttft = sorted((r["first"] - r["arrive"]) * 1000 for r in done)
    tpot = sorted((r["last"] - r["first"]) / (r["out"] - 1) * 1000 for r in done)
    span = max(r["last"] for r in done)
    ok = lambda r: ((r["first"] - r["arrive"]) * 1000 <= 800
                    and (r["last"] - r["first"]) / (r["out"] - 1) * 1000 <= 50)
    pct = lambda xs, q: xs[min(len(xs) - 1, int(q * len(xs)))]
    total, good = sum(r["out"] for r in done), sum(r["out"] for r in done if ok(r))
    return pct(ttft, 0.95), pct(tpot, 0.95), total / span, good / span, good / total


for qps, p, o in [(2, 2000, 300), (4, 2000, 300), (6, 2000, 300), (2, 8000, 300), (4, 8000, 300)]:
    t95, tp95, thr, good, ratio = simulate(qps, 60, p, o)
    print(f"QPS {qps}、提示词 ~{p}、输出 ~{o}：TTFT P95 {t95:4.0f} ms，TPOT P95 {tp95:4.1f} ms，"
          f"吞吐 {thr:4.0f} tok/s，达标 goodput {good:4.0f} tok/s（{ratio:3.0%}）")
```

```output
QPS 2、提示词 ~2000、输出 ~300：TTFT P95  215 ms，TPOT P95 20.0 ms，吞吐  479 tok/s，达标 goodput  479 tok/s（100%）
QPS 4、提示词 ~2000、输出 ~300：TTFT P95  269 ms，TPOT P95 26.8 ms，吞吐  794 tok/s，达标 goodput  794 tok/s（100%）
QPS 6、提示词 ~2000、输出 ~300：TTFT P95  405 ms，TPOT P95 36.1 ms，吞吐  962 tok/s，达标 goodput  962 tok/s（100%）
QPS 2、提示词 ~8000、输出 ~300：TTFT P95 2462 ms，TPOT P95 59.4 ms，吞吐  441 tok/s，达标 goodput  107 tok/s（24%）
QPS 4、提示词 ~8000、输出 ~300：TTFT P95 8922 ms，TPOT P95 107.9 ms，吞吐  524 tok/s，达标 goodput    0 tok/s（ 0%）
```

读这五行（数字是**示例量级**，就是这段代码跑出来的）：

1. **2000 token 提示词，2→6 QPS 全部达标**：TTFT P95 从 215 ms 涨到 405 ms，TPOT P95 从 20.0 ms 涨到 36.1 ms，还有余量。
2. **提示词换成 8000 token，2 QPS 就破 SLO**：TTFT P95 2462 ms、TPOT P95 59.4 ms 两个都超，吞吐还有 441 tok/s 而达标 goodput 只有 107 tok/s；4 QPS 时 goodput 直接归零——这就是验收要压 SLO 的原因。

{{fig:deploy-planning-goodput|同一份模拟的五个场景：前一根是输出吞吐，后一根是达标 goodput。长提示词把两者拉开，最右一组直接归零。}}

<details class="deep" markdown="1">
<summary>这段模拟哪里不像真实引擎？（用之前先知道边界）</summary>

- **没有 attention 随长度变慢**：解码步耗时用 `decode_base_ms + 0.25 × 序列数` 粗估，真实长上下文的 TPOT 只会更差。
- **没有前缀缓存、抢占、投机解码**：这些大多让真实结果更好，但真实流量的尖峰与超长尾又会把 P95 拉难看。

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
