---
title: 指标与 SLA：TTFT、TPOT、ITL、吞吐与成本
summary: 四个延迟指标量的是四个不同的阶段；吞吐可以靠加并发拉高，代价是尾延迟，所以成本要按 goodput 算。
points:
  - 首字延迟、每 token 延迟、token 间间隔分别量的是什么
  - 吞吐、并发与成本：为什么不能只看每秒 token 数
  - P50/P95/P99：尾延迟从哪里来
  - 用一张图把四个指标放在同一条时间线上
src: "[vLLM 基准指标实现](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/lib/utils.py) · [vLLM bench serve](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) · [vLLM 官方文档](https://docs.vllm.ai/)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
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

TPOT 的实现就一行：`compute_tpot(latency, ttft, output_len) = (latency - ttft) / (output_len - 1)`（`vllm/benchmarks/lib/utils.py` 第 161 行），输出不足两个 token 时返回 `None`。统计用 `summarize_latencies_ms()`：numpy 算均值、标准差、中位数和指定百分位（`np.percentile`）。

!!! hint "TPOT 是均值，ITL 才是分布"
    TPOT 把一个请求内部的所有间隔平均掉。抢占、调度抖动造成的尖峰，在 ITL 的 P99 里看得见，在 TPOT 里被抹平。只报 TPOT 的系统，尾延迟一定是「测出来还好，用户说卡」。

## 吞吐：为什么不能只看每秒 token 数

`vllm/benchmarks/serve.py`（第 859–862 行）给出三个吞吐：

- `output_throughput` = 输出 token 数 ÷ 时长；
- `total_token_throughput` =（输入 + 输出）token 数 ÷ 时长；
- `request_throughput` = 完成的请求数 ÷ 时长。

三个数字可以走出完全不同的曲线：短提示词长输出的负载，`output_throughput` 好看；长提示词短输出的负载，`total_token_throughput` 好看但输出吞吐很低。报数时必须说清是哪一个。

{{fig:metrics-throughput-latency|并发加大的两条曲线：吞吐先涨后平，TPOT 先平后陡；越过 SLO 的部分不计入 goodput。}}

这张图说明一个核心取舍：**吞吐可以靠加并发一直买到，代价是延迟**。越过 SLO 之后多出来的吞吐，对用户来说不是收益。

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

吞吐最大化不等于收益最大化。vLLM 的基准工具直接支持这个口径：`--goodput ttft:200 tpot:50 e2el:2000`（`vllm/benchmarks/serve.py` 第 738 行起），只有三个 SLO **全部**满足的请求才计入 `request_goodput = good_completed / dur_s`。

于是成本可以这样算：

$$\text{每百万 token 成本} = \frac{\text{卡数} \times \text{单卡每小时价格}}{\text{goodput（token/s）} \times 3600} \times 10^6$$

注意分子里是 goodput 而不是峰值吞吐——这也是为什么「把并发调到 128 让吞吐翻倍」往往并不省钱。

## 开环与闭环：压测方式决定结论

同一个引擎、同一组参数，换一种发压方式，结论可以完全相反。

- **闭环**（固定并发）：客户端始终只保持 N 个在途请求，前一个完成才发下一个。排队被客户端自己吸收了，服务端永远看不到积压，所以 TTFT 显得很漂亮。vLLM 的 `--max-concurrency` 就是这个口径。
- **开环**（固定速率）：请求按给定速率到达，不管服务端忙不忙。真实流量就是这样，排队会真实地出现在 TTFT 里。vLLM 的 `--request-rate` 属于这一类，默认值是 `inf`，也就是「所有请求在 0 时刻一起发出」——源码注释写得很直白：`If this is inf, then all the requests are sent at time 0`。

到达过程还能调形状：`--burstiness` 默认 1.0，对应泊松过程；小于 1 更突发，大于 1 更均匀（实现上用伽马分布生成间隔）。另有线性或指数的爬坡模式（`ramp_up_strategy`），用来找「吞吐不再涨、延迟开始陡增」的那个拐点。

还有一个很实用的开关：`--probe-request-rate`。它会在主负载之外按给定速率插入**单 token 的探测请求**，这些探测请求绕过 `--max-concurrency`，延迟单独统计。用途写在源码注释里：测量主负载把无关请求拖慢了多少，也就是「邻居噪声」。多租户共享集群里这是必须看的指标。

预热也有讲究：`--num-warmups` 发出的预热请求会带一个唯一的 `cache_salt`，目的是**不要把前缀缓存预热给正式压测**，否则测出来的 TTFT 偏乐观。

## SLO 该怎么定

SLO 必须同时约束 TTFT 和 TPOT，只写一个会被优化带偏：只压 TTFT 会让调度器把批缩到最小，TPOT 立刻变差；只压 TPOT 会让调度器攒大批，TTFT 立刻变差。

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
| TPOT 高，TTFT 正常 | 解码每步时间 | 加大批大小、权重量化、投机解码、KV 量化 |
| ITL 有尖峰，TPOT 正常 | 抢占与调度抖动 | 放宽显存预算、KV 量化、降低并发上限 |
| 吞吐上不去，延迟都正常 | 批大小或内核 | 检查注意力后端、张量并行度、是否被 CPU 侧卡住 |
| P99 远高于 P50 | 长度分布与抢占 | 用真实长度分布重测，检查抢占计数 |

每一条的细节在后面各自的页面里展开；这里要记住的是**顺序**：先确认是哪个指标坏，再去找那个指标背后的阶段，不要一上来就调参数。

## 自己算一遍

```python
import statistics

ttfts = [210, 180, 240, 320, 190, 410, 205, 230]          # 毫秒
itls = [12, 11, 13, 12, 45, 12, 11, 13, 12, 10]           # 含一次抢占造成的尖峰
out_lens = [128, 96, 150, 64, 200, 80, 110, 140]


def pct(xs, p):
    """线性插值百分位，和 numpy.percentile 的默认口径一致。"""
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def tpot_ms(e2e_ms, ttft_ms, out_len):
    """vLLM 的口径：(总延迟 - 首字延迟) / (输出 token 数 - 1)。"""
    return None if out_len <= 1 else (e2e_ms - ttft_ms) / (out_len - 1)


print(f"TTFT  P50 {pct(ttfts, 50):.0f} ms，P95 {pct(ttfts, 95):.0f} ms")
print(f"ITL   均值 {statistics.mean(itls):.1f} ms，P99 {pct(itls, 99):.1f} ms，最大 {max(itls)} ms")
print(f"ITL   均值把 {max(itls)} ms 的尖峰摊成了 {statistics.mean(itls):.1f} ms —— 这就是只看均值的问题")

tpots = [tpot_ms(210 + 12 * (n - 1), 210, n) for n in out_lens]
print(f"TPOT  均值 {statistics.mean(tpots):.1f} ms（每个请求内部先平均，再跨请求平均）")

slo_ttft, slo_itl = 250, 15
ok = [t for t in ttfts if t <= slo_ttft]
print(f"goodput 占比：{len(ok)}/{len(ttfts)} = {len(ok) / len(ttfts):.0%}")

cards, price_per_card_hour, goodput = 8, 32, 2400        # 示例单价与有效吞吐
cost = cards * price_per_card_hour / (goodput * 3600) * 1e6
print(f"每百万 token 成本：{cost:.2f} 元（8 卡 × 32 元/卡时 ÷ 2400 token/s）")
```

```output
TTFT  P50 220 ms，P95 378 ms
ITL   均值 15.1 ms，P99 42.1 ms，最大 45 ms
ITL   均值把 45 ms 的尖峰摊成了 15.1 ms —— 这就是只看均值的问题
TPOT  均值 12.0 ms（每个请求内部先平均，再跨请求平均）
goodput 占比：6/8 = 75%
每百万 token 成本：29.63 元（8 卡 × 32 元/卡时 ÷ 2400 token/s）
```

```python
import random


def open_loop(arrivals, service_ms, slots):
    """开环：请求按到达时间进来，slots 个槽位；返回每个请求的排队时间。"""
    free = [0.0] * slots
    waits = []
    for t in arrivals:
        k = min(range(slots), key=lambda i: free[i])
        start = max(t, free[k])
        waits.append(start - t)
        free[k] = start + service_ms
    return waits


def closed_loop(n, service_ms, slots):
    """闭环：客户端始终只保持 slots 个在途请求，槽位空出来才发下一个。"""
    free = [0.0] * slots
    waits = []
    for _ in range(n):
        k = min(range(slots), key=lambda i: free[i])
        waits.append(0.0)              # 排队被客户端吸收，服务端测不到
        free[k] += service_ms
    return waits


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


random.seed(7)
n, service, slots = 400, 200.0, 8
closed = closed_loop(n, service, slots)
print(f"闭环：平均排队 {sum(closed) / len(closed):.0f} ms，P99 {pct(closed, 99):.0f} ms，"
      f"总时长 {n * service / slots / 1000:.1f} s")

rate = 0.85 * slots / (service / 1000)          # 85% 负载下的到达率（req/s）
arrivals, t = [], 0.0
for _ in range(n):
    t += random.expovariate(rate)
    arrivals.append(t)
waits = open_loop(arrivals, service, slots)
print(f"开环（85% 负载，{rate:.0f} req/s）：平均排队 {sum(waits) / len(waits):.0f} ms，"
      f"P99 {pct(waits, 99):.0f} ms，总时长 {arrivals[-1]:.1f} s")
print("同一套服务能力：闭环看不到排队，开环把排队算进了 TTFT。")
```

```output
闭环：平均排队 0 ms，P99 0 ms，总时长 10.0 s
开环（85% 负载，34 req/s）：平均排队 4895 ms，P99 9789 ms，总时长 11.3 s
同一套服务能力：闭环看不到排队，开环把排队算进了 TTFT。
```

## 常见误区

1. **只报平均值。** 平均 TTFT 200 ms 的系统，P99 可能是 2 s。
2. **把 TPOT 当成 ITL 的分位数。** 它是均值，测不出抖动。
3. **用固定的输入输出长度压测。** 真实负载的长度分布决定结论；固定长度会把排队和预填充的冲突抹掉。
4. **不区分 output_throughput 和 total_token_throughput。** 两者在长提示词场景下差好几倍。
5. **吞吐涨了就说「更快了」。** 先看 TPOT 和 P99 有没有同步恶化。

下一步：[显存账本]({{base}}/project/llm-inference/memory-ledger/) 把「能开多少并发」算清楚，再看 [Roofline]({{base}}/project/llm-inference/roofline/) 解释为什么解码阶段是带宽说了算。
