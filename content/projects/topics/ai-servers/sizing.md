---
title: 容量规划：多少卡能扛多少并发
summary: 100 QPS 平时能跑，120 QPS 峰值时少一台机器还能否达标？用同一套字节账核对批量上限、预填充与解码卡时，区分正常容量、故障接管和需要压测确认的尾延迟。
points:
  - 从目标 QPS 反推资源
  - 留多少余量
  - 一个完整的算例
src: "[vLLM 指标源码](https://github.com/vllm-project/vllm/blob/main/vllm/v1/metrics/loggers.py) · [vLLM 缓存配置源码](https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py) · [NVIDIA H100 产品页](https://www.nvidia.com/en-us/data-center/h100/) · [NVIDIA H200 产品页](https://www.nvidia.com/en-us/data-center/h200/) · [H100 SXM 规格表](https://www.nvidia.com/en-eu/data-center/h100/) · [vLLM 分块预填充](https://docs.vllm.ai/en/latest/configuration/optimization/)"
verified: 2026-12-23
updated: 2026-12-27
math: true
ran: Python 3.12
see_also: [ai-servers/hw-to-inference, ai-servers/procurement, llm-inference/memory-ledger, llm-inference/roofline, inference-deployment/deploy-planning, inference-deployment/cloud-cost, inference-deployment/cloud-managed, ai-servers/hw-roadmap]
tags: [容量规划, QPS, 并发, 余量, 算例]
---

## 维护窗口里，少一台能不能接住峰值

设一项服务平时每秒 100 条请求，峰值 120 条，每条输入 2048 token，输出 256 token。目标是首个 token 的 P99 不超过 1.5 秒、每请求平均生成间隔的 P99 不超过 40 毫秒。机房按八卡节点扩容。运维希望峰值期间也能停一台维护，服务还剩多少容量？

{{fig:sizing-flow|先根据请求形状估算单卡能承担的工作量，再从整组容量中扣掉要停的节点。最后一步仍需重放真实流量。}}

本页给出**压测前的教学估算**。模型为 80 亿参数的稠密解码器，32 层、8 个 KV 头、头维 128，权重和 KV 各两字节，每卡一个完整副本。所有副本均匀分流，不跨卡切分。以下吞吐和利用率都由假设推算，没有在 H100 上做服务压测。

## 第一步：把延迟目标拆成预算

普通自回归的首次采样在预填充结束时完成。从收到首个 token 到第 256 个，后面还有 255 个间隔。若某次请求首个 token 用 1.5 秒，平均间隔 40 ms，它的末个 token 将在 $1.5 + 255\times0.04 = 11.7$ 秒到达。首包里还可以进一步分配排队、入口和模型计算时间。

{{fig:sizing-latency-budget|同一条 256 token 回答的预算示例。首包 1.5 秒中给入口与排队 0.3 秒，给预填充 1.2 秒，随后 255 个间隔共 10.2 秒。}}

**不能把两个 P99 相加当作端到端 P99**。一百条请求中，如果一条仅首包超标，另一条仅平均间隔超标，各指标均有 99 条达标，联合达标的却只有 98 条。平均间隔达标也可能掩盖局部长停顿。真正验收时应按请求 ID 联合统计，逐个间隔的分布另列，见[指标与 SLA]({{base}}/project/llm-inference/metrics/)。

## 第二步：算每个请求会占多少显存

每 token 的 KV 为 $2\times32\times8\times128\times2=131072$ 字节，即 128 KiB。按输入和最大输出总长预留 2304 个位置，即 288 MiB。最后一次采样未必还要写回 KV，这里多留一个位置。实际引擎按块分配，部分请求提前结束，共享前缀也会减少物理块占用。

参考 [H100 SXM 规格](https://www.nvidia.com/en-eu/data-center/h100/) 的 80 GB 和 3.35 TB/s。本例显式以 $80\times10^9$ 字节作容量输入，不将厂商标称值当成驱动可分配字节数。计划使用其中 90%，减去权重 16 GB、激活和工作区 3 GiB，剩余约 49.15 GiB，最多预留 174 份完整上下文。90% 和 3 GiB 是算例参数，替换为实测时应优先采用引擎初始化后报告的 KV 块数。

## 第三步：找出刚好越界的那一个请求

假设解码只受传输限制，实际可用带宽取标称的 50%，即 1.675 TB/s。让整个批读一次权重，每个请求按最长上下文读一次 KV。若解码步长预算为 40 ms，最多搬运 67 GB。扣去权重后，批量 $B$ 必须满足：

$$
B \leq \frac{67\times10^9-16\times10^9}{288\times2^{20}}\approx168.88.
$$

并发槽位只能向下取整。168 条的搬运时间约 39.84 ms，169 条已经到 40.02 ms。两个数只差 0.18 ms，实际执行很容易被别的开销淹没。因此应在 168 以下也布置测试点，不能把算出来的边界直接写成生产并发上限。

{{fig:sizing-two-caps|每批按满上下文读取 KV。横坐标 168 到 169 之间触及时间预算，174 是按显存计算的上限。两条线右侧为忽略限制后的理论曲线。}}

## 第四步：把预填充和解码换成相同单位

以稠密矩阵乘为主的预填充，取约 989 TFLOP/s 的 FP16 稠密算力基准，假设达到其中 40%。这里不用产品表中带稀疏加速的数值。每个请求的预填充卡时近似为：

$$
g_{\rm pre}=\frac{2\times2048\times8\times10^9}{989\times10^{12}\times0.4}=0.08283\;\text{GPU·s}.
$$

解码采用 168 条一批的结果，吞吐约 $168/0.03984=4217$ token/s。连续批处理能一直补足这个批量时，每个请求分摊 $255/4217=0.06047$ GPU·s。若将批量放宽成连续变量，40 ms 处会得到约 4222 token/s，这个近似只适合粗算。

预填充和解码相加得到 0.1433 GPU·s。**一个请求在墙钟上经历约十秒的生成，分摊到它的卡时却可能只有零点几秒**，因为解码步骤由整批共同占用。这个近似忽略了预填充与解码混跑造成的相互遮蔽、排队、调度和批尾利用率下降。上下文再增长，注意力的二次项也可能让预填充估算偏低。

## 第五步：乘以到达率，检查单独算解码会漏掉什么

每秒 100 条请求需要约 14.33 个连续工作的单卡副本等效容量。其中预填充占 8.28，解码占 6.05。只看生成吞吐容易误判一台八卡机足够。按上面的假设，光预填充就超出它的能力。

峰值每秒 120 条则需要约 17.20 张卡的等效容量。正常运转按八卡取整，至少要三台。这里尚未计入整机维护。

{{fig:sizing-worked|从平均负载到峰值，再按整机向上取整。三台能提供 24 个单卡副本，停一台只剩 16 个。}}

## 第六步：按故障单位预留容量

若停一整台后仍要覆盖峰值，要求是 $(M-1)\times8\geq17.20$，其中 $M$ 为节点总数。乘一个小百分比无法保证这个条件。正常需要三台，额外预留一台，共四台、32 张卡。如果只要求在平时每秒 100 条时维护，停一台后剩 16 张就已超过 14.33 张的算术需求。两个采购数对应不同的服务承诺。

{{fig:sizing-headroom|四台容量拆解。基线约 14.3 张，峰值增量 2.9 张，整机取整增加约 6.8 张，最后为故障接管额外留出八张。}}

```python
from math import ceil, floor

def estimate(qps, prompt=2048, output=256, step_ms=40, bw_fraction=.50,
             gpu_bytes=80_000_000_000, node=8, offline=1):
    if not (qps > 0 and prompt > 0 and output >= 1 and step_ms > 0
            and 0 < bw_fraction <= 1 and node >= 1 and offline >= 0):
        raise ValueError("请检查长度、速率和容量")
    weights = 16_000_000_000
    kv = (prompt + output) * 128 * 1024
    pool = gpu_bytes * .90 - weights - 3 * 2**30
    bandwidth = 3.35e12 * bw_fraction
    memory_cap = floor(pool / kv)
    time_cap = floor((step_ms / 1000 * bandwidth - weights) / kv)
    if memory_cap < 1 or (output > 1 and time_cap < 1):
        raise ValueError("单请求也超预算，增加副本不能解决")
    batch = min(memory_cap, time_cap) if output > 1 else 0
    step = (weights + batch * kv) / bandwidth
    pre = 2 * prompt * 8e9 / (989e12 * .40)
    dec = (output - 1) * step / batch if batch else 0
    demand = (pre + dec) * qps
    normal = ceil(demand / node)
    return batch, round(demand, 2), normal, normal + offline

for name, kwargs in [
    ("平时", dict(qps=100)), ("峰值", dict(qps=120)),
    ("带宽四成", dict(qps=120, bw_fraction=.40)),
    ("输入翻倍", dict(qps=120, prompt=4096)),
    ("仅首个", dict(qps=120, output=1)),
]:
    print(name, *estimate(**kwargs))

assert estimate(120)[0] == 168
assert estimate(120)[-1] == 4
try:
    estimate(120, step_ms=8)
except ValueError as e:
    print(e)
```

```output
平时 168 14.33 2 3
峰值 168 17.2 3 4
带宽四成 124 19.78 3 4
输入翻倍 89 33.58 5 6
仅首个 0 9.94 2 3
单请求也超预算，增加副本不能解决
```

输出依次为假设批量、等效卡数、正常节点数和允许一台离线时所需的总节点数。带宽降至四成，批量会收缩，即便节点数没跨过下一档，也已损失余量。只输出一个 token 时不需要额外解码，第一列用零标出不适用。解码预算若改成 8 ms，仅搬运权重就需要约 9.55 ms；继续复制同样的副本只提高总体服务率，无法缩短这一步。

## 怎样把估算变成可验收的方案

1. 固定模型、并行度、精度和权重版本。先分别量预填充吞吐、不同长度与批量下的解码步长，替换算例的两项效率。保留每次启动报告的 KV 总量和异常退出。
2. 按时间顺序重放线上脱敏后的长度与到达间隔，保留输入长度和输出长度的配对。对比冷缓存和稳定命中两组。核对计划到达、实际发送、完成、拒绝和超时数，避免压测端先限流。
3. 先以完整节点数测峰值，再在隔离环境排空一台，维持同样的到达率。记录各副本排队斜率、抢占、联合达标率和最慢一组用户的延迟。流量若偏向少数热前缀副本，均匀分流假设就不成立。
4. 若需要维持四台才够日常峰值，就不能再将其中一台记作故障备用。把压测得到的可持续到达率换回公式，再用[整机故障域]({{base}}/project/ai-servers/failure-domain/)检查是否存在多个节点一起离线的风险。

## 接下一页

容量算完、采购定完，还剩一个问题：你买的这代卡能撑多久。下一页：[2026 年的硬件格局与路线图]({{base}}/project/ai-servers/hw-roadmap/)，把已发布与还在路线图上的东西分开。
