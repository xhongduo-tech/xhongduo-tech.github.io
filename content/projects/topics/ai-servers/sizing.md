---
title: 容量规划：多少卡能扛多少并发
summary: 从目标 QPS 与延迟反推卡数只有六步：目标 → 单请求账 → 单卡上限 → 单卡吞吐 → 卡数 → 余量取整。下面用一个可复算的算例走完：100 QPS、8B 模型、H100，最后得到 24 卡。
points:
  - 从目标 QPS 反推资源
  - 留多少余量
  - 一个完整的算例
src: "[vLLM 指标源码](https://github.com/vllm-project/vllm/blob/main/vllm/v1/metrics/loggers.py) · [vLLM 缓存配置源码](https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py) · [NVIDIA H100 产品页](https://www.nvidia.com/en-us/data-center/h100/) · [NVIDIA H200 产品页](https://www.nvidia.com/en-us/data-center/h200/)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [ai-servers/hw-to-inference, ai-servers/procurement, llm-inference/memory-ledger, llm-inference/roofline, inference-deployment/deploy-planning, inference-deployment/cloud-cost, inference-deployment/cloud-managed, ai-servers/hw-roadmap]
tags: [容量规划, QPS, 并发, 余量, 算例]
---

## 一个必须回答的问题

业务方问：我们上线一个新模型，要求峰值 100 QPS，输入 2048 token、输出 256 token，首字 P99 不超过 1.5 秒，每个字间隔 P99 不超过 40 毫秒。要买多少卡？

拍脑袋说「十张八张」和拍脑袋说「先买三台」一样不负责。这个问题有确定的算法，六步就够：

{{fig:sizing-flow|从目标 QPS 与延迟反推卡数的六个步骤。顺序很重要：先算单请求的账，再算单卡的账，最后才是总卡数。}}

下面拿一组具体参数把六步填满。**模型用 8B（GQA：32 层、8 个 KV 头、头维 128），权重 fp16；卡用 H100 SXM 80 GB；精度与并列策略先用单卡不切分，占位。**

## 第一步：把延迟目标拆成预算

两个延迟指标分开看：

- **TTFT P99 ≤ 1.5 s** = 排队 + 预填充。给定余量，预填充可以占 1.2 s。
- **TPOT P99 ≤ 40 ms** 是解码阶段每一步的时间预算，直接决定单卡能同时跑多少请求。

端到端时间 = TTFT + 输出 token 数 × TPOT ≈ 1.5 + 256 × 0.04 ≈ 11.7 秒（若输出 400 token 则是 17.5 秒）。

{{fig:sizing-latency-budget|一个 400 token 输出的请求预算分配：解码占了 80%，余量留 11%。把预算画成条，能一眼看出应该先优化哪一段。}}

拆分的关键是：**TTFT 卡算力（预填充），TPOT 卡带宽（解码），两段用不同的约束，要分开算。**

## 第二步：算单请求的两笔账

**显存账（KV）**。KV 每 token = $2 \times L \times H_{kv} \times d \times b = 2 \times 32 \times 8 \times 128 \times 2 = 131072$ 字节 = 128 KiB。

一次请求共处理 $2048 + 256 = 2304$ 个 token，所以：

$$\text{KV}_{\text{请求}} = 2304 \times 128\ \text{KiB} = 288\ \text{MiB} = 0.28125\ \text{GiB}$$

**算力账（预填充与解码）**。

- 预填充：$2 N P = 2 \times 2048 \times 8 \times 10^9 = 3.277 \times 10^{13}$ FLOPs。
- 解码每步：权重 16 GB（$8 \times 10^9 \times 2$ 字节）加该批 KV；批为 $B$ 时，每步读 $16\ \text{GB} + B \times 2304 \times 128\ \text{KiB}$ 字节。

## 第三步：单卡并发上限，取两个天花板的小值

先看显存：80 GiB 按 0.9 利用率算可用 72 GiB，减权重 14.9 GiB、减激活与预留 3 GiB（量级估计，MoE 与长上下文要实测），KV 池约 54.1 GiB：

$$\text{并发}_{\text{显存}} = \left\lfloor \frac{54.1\ \text{GiB}}{0.28125\ \text{GiB}} \right\rfloor = 192$$

再看 TPOT：每步时间预算 40 ms，带宽 3.35 TB/s、MBU 取 0.5，有效带宽 1.675 TB/s = 每步最多读 67 GB：

$$40\ \text{ms} \times 1.675\ \text{TB/s} = 67\ \text{GB} \ge 16\ \text{GB} + B \times 0.302\ \text{GB} \Rightarrow B \le \frac{67 - 16}{0.302} = 168.9$$

两个天花板取小：显存说最多 192 个并发，TPOT 说最多 168.9 个。**实际可用并发 = 168.9，被延迟卡住，显存还有余。**

{{fig:sizing-two-caps|单卡解码吞吐随并发上升而趋平；两条竖线是两个天花板（TPOT 40 ms 与显存）。实际可用的并发必须同时满足两个约束，所以取小的那个。}}

## 第四步：单卡吞吐与单请求占用的 GPU·秒

这一步最有用的一招是换算成「一个请求要占用多少 GPU·秒」——卡数就能直接相乘得到：

$$g_{\text{decode}} = \frac{256}{168.9 / 0.04} = \frac{256}{4222} = 0.0606\ \text{GPU·s}$$

$$g_{\text{prefill}} = \frac{3.277 \times 10^{13}}{989 \times 10^{12} \times 0.4} = 0.0828\ \text{GPU·s}$$

$$g_{\text{请求}} = g_{\text{decode}} + g_{\text{prefill}} = 0.1435\ \text{GPU·s}$$

这里有个值得盯的发现：**预填充比解码更吃卡（占 58%）。** 输入 2048 token 的 QPS 100，光预填充就要 8.3 张卡，解码只要 6.1 张卡。很多人只算 decode 的 t/s，会严重低估卡数。

## 第五步：乘出卡数

$$N_{\text{基线}} = \text{QPS} \times g_{\text{请求}} = 100 \times 0.1435 = 14.3\ \text{张}$$

实际部署不能上 14.3 张卡，这就进入第六步。

## 第六步：余量与取整

余量要写成「买到了什么」：

- **峰值系数 ×1.2**：100 QPS 是均值，晚高峰与批量任务会到 120 → 14.3 × 1.2 = 17.2 卡。
- **维护与 N+1 ×1.08**：满负载时还要能做滚动升级、备一台主机 → 17.2 × 1.08 = 18.7 卡。
- **取整到节点**：8 卡节点向上取整 → 24 卡 = 3 台。

{{fig:sizing-worked|把 14.3 张卡的基线一路加到 24 卡：×1.3 余量 → 18.7 → 取整到 8 卡节点 → 24 卡。最后实际水位只有 60%，余量是真的。}}

{{fig:sizing-headroom|四段余量：业务基线 14.4 卡，峰值与突发 +2.9，维护与 N+1 +1.4，节点取整 +5.3，合计 24 卡。}}

把六步写成代码，改参数就能重算：

```python
import math

L, H_KV, D, B_BYTES = 32, 8, 128, 2
kv_tok = 2 * L * H_KV * D * B_BYTES            # 131072 字节

def calc(qps=100, n_in=2048, n_out=256, tpot=0.040, node=8, headroom=1.3):
    P = 8e9
    w = P * 2                                  # fp16 权重字节
    kv_pool = 80 * 1024**3 * 0.9 - w - 3 * 1024**3
    kv_req = kv_tok * (n_in + n_out)
    bw_eff = 3.35e12 * 0.5
    b_mem = int(kv_pool // kv_req)
    b_lat = (tpot * bw_eff - w) / kv_req
    b_max = min(b_mem, b_lat)
    dec_tps = b_max / tpot
    g_dec = n_out / dec_tps
    g_pre = 2 * n_in * P / (989e12 * 0.4)
    g_req = g_dec + g_pre
    base = qps * g_req
    total_cards = math.ceil(base * headroom / node) * node
    return dict(kv_req_mib=kv_req / 1024**2, b_mem=b_mem, b_lat=b_lat, dec_tps=dec_tps,
                g_pre=g_pre, g_dec=g_dec, base=base, cards=total_cards,
                util=base / total_cards)

r = calc()
print(f"每请求 KV {r['kv_req_mib']:.0f} MiB；上限 显存 {r['b_mem']} / TPOT {r['b_lat']:.1f} → 并发 {r['b_lat']:.1f}")
print(f"单卡解码 {r['dec_tps']:.0f} t/s；g_prefill={r['g_pre']:.4f}，g_decode={r['g_dec']:.4f}，合计 {r['g_pre'] + r['g_dec']:.4f} GPU·s")
print(f"基线 {r['base']:.1f} 卡 → 余量×1.3 → 取整到 8 卡 → {r['cards']} 卡，水位 {r['util']:.0%}")
print("敏感性：")
for lab, kw in (("输入 4096", dict(n_in=4096)), ("输出 1024", dict(n_out=1024)), ("QPS 200", dict(qps=200))):
    rr = calc(**kw)
    print(f"  {lab}: 基线 {rr['base']:.1f} → {rr['cards']} 卡，水位 {rr['util']:.0%}")
```

```output
每请求 KV 288 MiB；上限 显存 192 / TPOT 168.9 → 并发 168.9
单卡解码 4222 t/s；g_prefill=0.0828，g_decode=0.0606，合计 0.1435 GPU·s
基线 14.3 卡 → 余量×1.3 → 取整到 8 卡 → 24 卡，水位 60%
敏感性：
  输入 4096: 基线 28.0 → 40 卡，水位 70%
  输出 1024: 基线 40.6 → 56 卡，水位 73%
  QPS 200: 基线 28.7 → 40 卡，水位 72%
```

## 怎么读这份输出

- **第一行是准入判断。** 并发被 TPOT（168.9）而不是显存（192）卡住：如果业务把 TPOT 宽限到 60 ms，单卡并发可以到显存上限 192，卡数会降。
- **第二行是结构判断。** 预填充比解码吃卡（0.083 vs 0.061），这是输入长度与 QPS 决定的；想少买卡，先压输入长度、做前缀缓存，而不是先压模型。
- **第三行是预算判断。** 基线 14.3 卡、最终 24 卡，水位 60%：多买的 10 张买的是峰值、N+1 和整机边界。不想买这么多，可以把余量降成 1.15 并接受故障时降级。
- **敏感性三行告诉你哪个参数最敏感。** 输入长度翻倍直接把卡数推到 40 张：每请求 KV 翻倍、单卡并发降到 84，预填充也翻倍，两段同时收紧；输出变长 4 倍时，解码那 42% 涨成主体，卡数到 56 张；QPS 翻倍是纯线性，28.7 → 40 张（受取整影响）。

## 一个反例：只算解码会少买多少卡

很多容量估算是在 decode 的 t/s 上做的：单卡 4222 tok/s，业务需要 100 × 256 = 25600 tok/s，于是算 25600 ÷ 4222 = 6.1 张卡，乘 1.3 余量、取整到 8 卡节点，得到「1 台就够了」。

问题在于，这 6.1 张卡只覆盖了解码那一段。同一时间，100 QPS 的预填充要消耗 8.3 GPU·秒每秒；如果只上 1 台 8 卡机，光预填充就已经超载，预填充排队会让 TTFT 直接越过 1.5 秒的目标——用户不会再等，网关会先开始超时。

两个数字摆在一起看得很清楚：**只按解码算会得到 8 卡，按两段合算是 24 卡，差了三倍。** 差距主要来自三处：预填充占 58% 的卡时；余量里的峰值与 N+1；以及 8 卡节点向上取整。这三处都不是「保守」，而是让公式成立的必须项。

反过来说，如果你的业务提示词特别短（比如 256 token）、输出特别长（比如 2048 token），把上例重算一遍，解码会重新变成主体，预填充从 58% 降到约 4%，只按解码算与合算的差距就小很多。**先看你的输入输出比例，再决定用哪一段做估算的起点。**

## 留多少余量：一个有依据的口径

余量不是一个拍出来的百分比，它可以拆成四项：

| 项 | 典型值 | 依据 |
| --- | --- | --- |
| 峰值/均值 | 1.1–1.5 | 业务流量曲线（看过去 30 天的 P95/P50） |
| 维护与 N+1 | 1.05–1.15 | 滚动升级要腾出一台；单故障要有备机 |
| 效率损耗 | 1.0–1.2 | MFU/MBU 取估值时留出的误差（实测后回落） |
| 取整到节点 | 1.0–1.8 | 8 卡节点向上取整，小集群上这一项最大 |

注意最后一项：卡数少的时候，「取整到 8」比所有余量加起来都大。这就是为什么算完卡数之后要反过来看一次水位：如果算出 17 张写成 24 张、水位只有 40%，要么把业务目标提到能填满，要么接受这是为了 N+1 买的。

## 常见错误

1. **把平均输入长度当 P99 长度。** KV 按最长序列预留，按 P50 算会高估并发、低估卡数。
2. **只算 decode 不算 prefill。** 上例里 prefill 占 58% 卡时，只算 decode 会少买一半卡。
3. **拿「tokens/s」直接除 QPS。** 模型是多对多的：QPS 要乘「每请求 GPU·秒」，不是除吞吐。
4. **用平均值当延迟 SLO。** 容量应该按 P99 反推，均值达标但 P99 超了，用户只会记得那一次超时。
5. **忘记批处理效率是「上限」不是「日均」。** 估算里的单卡吞吐是理想块大小下的上界；上线后要看 `vllm:num_requests_waiting` 与 `kv_cache_usage_perc`，如果排队长时间不为零而 KV 没满，就是预填充/调度瓶颈，不是显存瓶颈。
6. **把余量当缺省值。** 余量写进文档同时写清「如果不给，就说明业务要接受降级到什么程度」。

## 接下一页

容量算完、采购定完，还剩一个问题：你买的这代卡能撑多久。下一页：[2026 年的硬件格局与路线图]({{base}}/project/ai-servers/hw-roadmap/)，把已发布与还在路线图上的东西分开。
