---
title: 指标与 SLA：TTFT、TPOT、ITL、吞吐与成本
summary: 同样的八个并行槽，闭环既可能测不到等待，也可能测出长队。用两段实验分清到达率、在途量和延迟，再按合格请求与合格输出各算一次成本。
points:
  - 首字延迟、每 token 延迟、token 间间隔分别量的是什么
  - 吞吐、并发与成本：为什么不能只看每秒 token 数
  - P50/P95/P99：尾延迟从哪里来
  - 用一张图把四个指标放在同一条时间线上
src: "[vLLM 基准指标实现](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/lib/utils.py) · [vLLM bench serve](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) · [vLLM 官方文档](https://docs.vllm.ai/) · [bench serve 的目标与速率参数](https://docs.vllm.ai/en/latest/cli/bench/serve/)"
verified: 2026-12-23
updated: 2026-12-27
math: true
ran: Python 3.12
see_also: [llm-inference/benchmarking, llm-inference/lifecycle, llm-inference/roofline, llm-inference/vllm-perf, llm-inference/scheduler, inference-deployment/deploy-planning, inference-deployment/acceptance, inference-deployment/nvidia-tuning]
tags: [TTFT, TPOT, ITL, 吞吐, SLA, goodput]
---

## 四个指标，一条时间线

{{fig:metrics-timeline|TTFT、ITL、TPOT 与端到端延迟在同一条时间线上：TTFT 覆盖排队与预填充，ITL 是相邻 token 的间隔，TPOT 是首个 token 之后的平均值。}}

以 vLLM 2026-12 的基准实现为准，四个延迟指标的定义是：

| 指标 | 量的是什么 | 决定它的阶段 |
| --- | --- | --- |
| TTFT | 客户端发出请求到收到第一个 token | 排队 + 预填充 + 网络 |
| ITL | 相邻两个 token 到达的间隔 | 解码每一步（保留抖动） |
| TPOT | 首个 token 之后的平均每 token 时间 | 解码每一步（抹平抖动） |
| E2EL | 客户端总延迟 | 全部 |

[基准实现](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/lib/utils.py)用 `(latency - ttft) / (output_len - 1)` 计算 TPOT，输出不足两个 token 时返回 `None`。在 [serve.py](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) 的 goodput 判定里，这类成功请求按 TPOT 为 0 处理。它们可以计入达标请求，不能当作测得了零延迟解码。

### 一个请求里的三种间隔

假设四个 token 分别在发起后 100、110、120、200 ms 到达。逐 token 可见时，三个间隔是 10、10、80 ms。首个到末个的平均间隔是 33.3 ms。若网关把前两个 token 合并发送，又把后两个合并发送，客户端只看见两次事件，相隔 90 ms。丢掉分块内部的时间戳后，无法从这个值反推哪一步慢了。

若最后一个 token 在 200 ms 到达，结束事件在 230 ms 到达，取后者作 `latency`，上式会给出 43.3 ms。排查前先写清楚最后一次计时止于内容、结束事件还是连接关闭。工具记录的流式事件间隔与引擎 token 间隔只有在一对一发送时才能直接比较。

## 吞吐：为什么不能只看每秒 token 数

`vllm/benchmarks/serve.py`给出三个吞吐：

- `output_throughput` = 输出 token 数 ÷ 时长；
- `total_token_throughput` =（输入 + 输出）token 数 ÷ 时长；
- `request_throughput` = 完成的请求数 ÷ 时长。

三个数字可以走出完全不同的曲线：短提示词长输出的负载，`output_throughput` 好看；长提示词短输出的负载，`total_token_throughput` 好看但输出吞吐很低。报数时必须说清是哪一个。

{{fig:metrics-throughput-latency|并发加大的两条曲线：吞吐先涨后平，TPOT 先平后陡；越过 SLO 的部分不计入 goodput。}}

这张图说明一个核心取舍：并发较低时，增加批量可能改善资源利用。超过饱和点，吞吐可能不再增长，甚至因抢占而回落。分界线要在给定的长度分布下实测。

## 尾延迟从哪里来

{{fig:metrics-percentiles|P50 与 P99 请求的时间构成：P99 多出来的时间主要来自排队、被长提示词阻塞的预填充，以及抢占。}}

把一次慢请求拆开看，多出来的时间几乎总是这五类：

1. **排队**：突发流量、批太大、准入没做。
2. **预填充被长提示词阻塞**：一个 32K 的提示词进来，整批解码都被它卡住（分块预填充就是为了缓解这个）。
3. **抢占**：显存不够时把请求挤出去重算或换出，解码被打断。
4. **KV 传输**：PD 分离部署时，跨节点搬 KV 的时间。
5. **抖动**：CPU 侧序列化、GC、调度器本身的固定开销。

定位顺序就是这张表从上到下：先看排队（改并发与准入），再看预填充（改分块与路由），再看抢占（改显存预算），最后才怀疑抖动。

## goodput：把 SLO 变成可优化的量

vLLM 的 `--goodput ttft:200 tpot:50 e2el:2000` 要求一次请求同时满足多个目标，参数单位为毫秒。`request_goodput` 的分子是达标的成功请求数，单位是**请求/秒**。核算每百万合格输出 token 的成本，还要把这些请求各自贡献的输出长度相加。设观测窗口为 $T$ 秒，达标集合为 $G$，窗口内持续使用相同的卡：

$$
R_{\rm req}=\frac{|G|}{T},\qquad
R_{\rm tok}=\frac{\sum_{i\in G} n_i}{T},\qquad
C_{\rm M}=\frac{\text{每小时总卡费}\times 10^6}{3600R_{\rm tok}}.
$$

如果没有合格输出，就报告合格数为零，单位成本无法给出有限值。若副本数随时间变化，分子改成窗口内各副本的实际卡费总和，再直接除以窗口内合格输出总数。下例只计卡费，不含网络、存储或闲置预留。


```python
# 合成结束记录：成功、首包 ms、总时长 ms、输出 token 数
rows = [(True, 100, 100, 1), (True, 150, 450, 11),
        (True, 230, 730, 101), (True, 150, 750, 11),
        (False, 0, 2000, 0)]

def passes(row):
    ok, first, end, n = row
    if not ok:
        return False
    tpot = (end - first) / (n - 1) if n > 1 else 0
    return first <= 200 and tpot <= 50 and end <= 2000

good = [r for r in rows if passes(r)]
tokens = sum(r[-1] for r in good)
seconds, hourly = 2, 3.6
print("达标请求", len(good), "/", len(rows))
print("每秒", len(good) / seconds, "请求", tokens / seconds, "合格 token")
print("全部输出", sum(r[-1] for r in rows if r[0]))
print(f"每百万合格输出 {hourly * seconds / 3600 * 1e6 / tokens:.2f} 元")
assert tokens == 12
```

```output
达标请求 2 / 5
每秒 1.0 请求 6.0 合格 token
全部输出 124
每百万合格输出 166.67 元
```

第三条长回答贡献了 101 个 token，但首包超时；第四条首包合格，平均间隔却达 60 ms。若拿总输出乘请求达标率，得到 49.6 个合格 token，远高于逐条筛出的 12 个。只有请求长度与达标事件独立时，前一种算法才有机会接近。

## 开环与闭环：压测方式决定结论

同一个引擎、同一组参数，换一种发压方式，结论可以完全相反。

- **闭环**固定在途数，收到结果后才补下一条。服务变慢时发出速率会随之下降。在途上限若大于服务能力，服务端仍然会排队。
- **开环**按时间表安排到达，服务变慢时不主动减速。`--request-rate` 指定到达率，`inf` 表示不人为等待。再配 `--max-concurrency` 则会限制实际在途数。若压测端先积压，应同时报告计划到达、真实发送和响应完成的时间。

到达过程还能调形状：`--burstiness` 默认 1.0，对应泊松过程；小于 1 更突发，大于 1 更均匀（实现上用伽马分布生成间隔）。另有线性或指数的爬坡模式（`ramp_up_strategy`），用来找「吞吐不再涨、延迟开始陡增」的那个拐点。

还有一个很实用的开关：`--probe-request-rate`。它会在主负载之外按给定速率插入**单 token 的探测请求**，这些探测请求绕过 `--max-concurrency`，延迟单独统计。用途写在源码注释里：测量主负载把无关请求拖慢了多少，也就是「邻居噪声」。多租户共享集群里这是必须看的指标。

`--num-warmups` 优先给预热请求加唯一的 `cache_salt`。服务端拒绝时工具可能改为无盐重试，实际是否命中仍要检查。具体条件见[基准测试]({{base}}/project/llm-inference/benchmarking/)。

## SLO 该怎么定

交互场景通常要同时约束首包、生成节奏与整条回答的完成率。若投诉集中在生成中途，可额外统计每条回答最长的可见停顿，再看多少条回答发生过长停顿。把所有 ITL 混在一起求分位数会让长回答贡献更多样本。

按场景给几个常见的起点（量级参考，不是标准）：

| 场景 | TTFT 目标 | TPOT 目标 | 说明 |
| --- | --- | --- | --- |
| 交互式对话 | 300–800 ms | 30–60 ms | 人对「开始说话」的耐心大约一秒 |
| 代码补全 | 100–300 ms | 20–40 ms | 补全发生在键入过程中，超过 300 ms 基本失去意义 |
| 智能体循环 | 500 ms–2 s | 50–100 ms | 单步慢一点可接受，但步数多，总时长敏感 |
| 离线批处理 | 不约束 | 不约束 | 只看吞吐与成本 |

定了之后，用 `--goodput ttft:... tpot:... e2el:...` 把 SLO 交给压测工具，让它直接告诉你「达标的那部分吞吐」是多少。

## 从指标到调参

把症状映射到第一手怀疑对象：

| 症状 | 先看什么 | 常见手段 |
| --- | --- | --- |
| TTFT 高，TPOT 正常 | 排队与预填充 | 降并发、分块预填充、前缀缓存、PD 分离 |
| TPOT 高，TTFT 正常 | 解码每步时间 | 先扫批量与上下文长度，再比较权重或 KV 量化 |
| ITL 有尖峰，TPOT 正常 | 抢占与调度抖动 | 放宽显存预算、KV 量化、降低并发上限 |
| 吞吐上不去，延迟都正常 | 批大小或内核 | 检查注意力后端、张量并行度、是否被 CPU 侧卡住 |
| P99 远高于 P50 | 长度分布与抢占 | 用真实长度分布重测，检查抢占计数 |

每一条的细节在后面各自的页面里展开；这里要记住的是**顺序**：先确认是哪个指标坏，再去找那个指标背后的阶段，不要一上来就调参数。

## 同样八个槽位，为什么两种压测看见的队列不同

把引擎简化成八个相互独立的槽位，每条请求固定服务 200 ms。上限是每秒 40 条。开环按每秒 34 条生成泊松到达，负载率 85%。闭环分别模拟八个和十六个客户端，每个客户端收到回复就立即发下一条。两个模式共用同一个先进先出服务模型，**都实际计算等待时间**。

```python
from heapq import heappop, heappush
from random import Random
from statistics import mean, quantiles

def replay(clients, count=400, rate=34, capacity=8, service_s=.2):
    rng = Random(7)
    slots = [0.] * capacity
    ready = [0.] * clients
    waits, arrival = [], 0.
    for _ in range(count):
        # 所有时间用秒，最后展示时统一转为毫秒
        arrival = (heappop(ready) if clients
                   else arrival + rng.expovariate(rate))
        start = max(arrival, heappop(slots))
        finish = start + service_s
        waits.append((start - arrival) * 1000)
        heappush(slots, finish)
        if clients:
            heappush(ready, finish)
    return waits, arrival, max(slots)

for k in (8, 16, 0):
    waits, sent, done = replay(k)
    p99 = quantiles(waits, n=100, method="inclusive")[98]
    print(k or "开环", f"均值 {mean(waits):.1f} ms，P99 {p99:.1f} ms，"
          f"末次到达 {sent:.2f} s，排空 {done:.2f} s")

assert max(replay(8)[0]) == 0
assert abs(mean(replay(16)[0]) - 196) < 1e-6
```

```output
8 均值 0.0 ms，P99 0.0 ms，末次到达 9.80 s，排空 10.00 s
16 均值 196.0 ms，P99 200.0 ms，末次到达 9.60 s，排空 10.00 s
开环 均值 57.9 ms，P99 238.7 ms，末次到达 11.26 s，排空 11.61 s
```

闭环八客户端刚好填满八个槽。十六客户端在开始时多送了八条，除了首批八条，后面 392 条都等了 200 ms，平均恰是 196 ms。吞吐几乎相同，体验却不同。开环平均到达率低于容量，局部突发仍能形成短队。最后一条到达后还要继续计时，直到所有在途请求排空。

**复核单位**。将 `expovariate(34)` 的秒数直接和数字 200 比较，相当于把单次服务时间设成 200 秒。上限从每秒 40 条降到每秒 0.04 条。遇到输入负载不高、队列却从头涨到尾的结果，先独立算一遍 `capacity / service_s`。这段模拟没有连续批处理、长度差异或抢占，无法据此预测某台 GPU 的 P99。

## 常见误区

1. **只报平均值。** 平均 TTFT 200 ms 的系统，P99 可能是 2 s。
2. **把 TPOT 当成 ITL 的分位数。** 它是均值，测不出抖动。
3. **用固定的输入输出长度压测。** 真实负载的长度分布决定结论；固定长度会把排队和预填充的冲突抹掉。
4. **不区分 output_throughput 和 total_token_throughput。** 两者在长提示词场景下差好几倍。
5. **吞吐涨了就说「更快了」。** 先看 TPOT 和 P99 有没有同步恶化。

下一步：[显存账本]({{base}}/project/llm-inference/memory-ledger/) 把「能开多少并发」算清楚，再看 [Roofline]({{base}}/project/llm-inference/roofline/) 解释为什么解码阶段是带宽说了算。
