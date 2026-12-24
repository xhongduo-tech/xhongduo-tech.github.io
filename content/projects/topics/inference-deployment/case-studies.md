---
title: 案例：几个典型场景的完整部署
summary: 四个场景——低延迟对话、高吞吐批处理、长上下文文档问答、端侧助手——各自的需求、选型、启动参数、验收口径与容量算例。每个算例都给出复算代码，性能与成本数字都是示例量级，不是承诺值；把常量换成你在启动日志里量到的值，就能算自己的账。
points:
  - 低延迟对话服务
  - 高吞吐批处理
  - 长上下文文档问答
  - 端侧助手
src: "[vLLM bench serve 源码](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) · [基准指标实现](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/lib/utils.py) · [vLLM 优化文档](https://github.com/vllm-project/vllm/blob/main/docs/configuration/optimization.md) · [llama.cpp server](https://github.com/ggml-org/llama.cpp/tree/master/tools/server) · [llama.cpp 参数定义](https://github.com/ggml-org/llama.cpp/blob/master/common/arg.cpp) · [DistServe 论文](https://arxiv.org/pdf/2401.09670)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [inference-deployment/acceptance, inference-deployment/rollout, inference-deployment/nvidia-tuning, inference-deployment/nvidia-single, inference-deployment/deploy-planning, llm-inference/metrics, llm-inference/benchmarking, llm-inference/decision-tree, llm-inference/memory-ledger, llm-inference/prefix-caching, llm-inference/llama-server]
tags: [案例, 算例, 部署参数, 低延迟, 批处理, 长上下文, 端侧]
---

## 四个场景，四组约束

把前几页的流程套到具体业务上，先要看清**哪个指标被卡住**。低延迟对话卡在 TPOT 与 ITL；批处理卡在单位成本；长上下文卡在 KV 与预填充算力；端侧卡在内存与带宽。选型与参数都是这四个约束的函数。

{{fig:case-studies-matrix|四个场景的需求特征、关键选型与验收口径对照。看这张图时先看「需求特征」那一列：它决定了后面两列，也决定了哪个旋钮最先要动。}}

四个算例共用一组常量（都是示例量级，必须换成你自己的）：

| 常量 | 取值 | 来源 |
| --- | --- | --- |
| 8B bf16 权重 | 15 GiB | 参数量 × 2 字节，加少量元数据 |
| 每 token KV | 128 KiB | 2 × 32 层 × 8 个 KV 头 × 128 维 × 2 字节 |
| KV 池 | 40 GiB | **启动日志** `GPU KV cache size` 那一行换算 |
| 显存带宽 | 3.35 TB/s | H100 SXM 规格量级 |
| 每步固定开销 | 8 ms | 算子启动、调度、图重放的量级估计 |
| 8B 预填充算力 | 990 TFLOP/s × MFU | H100 SXM 的 bf16 稠密规格量级；MFU 取 0.3（示例） |

每 token 的 KV 字节由模型结构决定：$2 \times L \times H_{kv} \times d \times b$，其中 $L$ 是层数、$H_{kv}$ 是 KV 头数（GQA/MQA 时小于注意力头数）、$d$ 是头维度、$b$ 是每元素字节数。这个式子的机制在 [显存账本]({{base}}/project/llm-inference/memory-ledger/)；这里只用它算数。

## 场景一：低延迟对话服务

### 需求

在线对话助手：中位输入 1024 token（系统提示 + 多轮历史），中位输出 128 token，峰值 20 QPS。SLO 写法示例：**P99 TTFT ≤ 500 ms，P99 TPOT ≤ 30 ms**（这两个数从产品侧来，参照区间见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)）。

### 选型

8B 级模型、bf16、**单张 H100 一个副本**，前面放两个副本做冗余（N+1）。为什么不上 TP=4：单个副本已经装得下（权重 15 GiB + KV 池），而 TP 会增加每层的集合通信，在 TPOT 已经达标时只是多花钱。两个副本还能做滚动升级——这正是 [上线与回滚]({{base}}/project/inference-deployment/rollout/) 需要的最小冗余。

### 参数

```bash
vllm serve /models/chat-8b \
  --served-model-name chat --port 8000 \
  --max-model-len 16384 \
  --max-num-seqs 512 \
  --max-num-batched-tokens 8192 \
  --performance-mode interactivity \
  --enable-prefix-caching
```

每一项为什么是这个值：

- **`--max-model-len 16384`**：按「业务最长多轮上下文 + 余量」设，不照抄模型上限。它决定「一条最长请求要预留多少 KV」，是最有效的第一个旋钮。
- **`--max-num-seqs 512`**：H100 在线的默认档是 1024（`vllm/engine/arg_utils.py` 的分档）；但 KV 只够 284 条（见下面的算例），设 512 已不卡 KV，又避免按 1024 预分配 runner 缓冲。
- **`--max-num-batched-tokens 8192`**：H100 在线默认值。更大的预算让预填充一次吃更多 token（TTFT 好），但同一步里挤进更多预填充会让别的请求 ITL 变差；对话场景先保持默认。
- **`--performance-mode interactivity`**：在延迟导向与吞吐导向之间选前者（`balanced` 是默认，`throughput` 会把批参数翻倍）。对话场景的尾延迟比峰值吞吐重要。
- **`--enable-prefix-caching`**：默认就是 True，这里显式写出来。多轮对话与固定系统提示共享前缀，命中时直接省掉那部分预填充；观测口径是 `vllm:prefix_cache_queries` 与 `vllm:prefix_cache_hits`。
- **不设 `--gpu-memory-utilization`**：扩展 KV 开启时它的默认行为是尽量用满（详见 [调参实战]({{base}}/project/inference-deployment/nvidia-tuning/)）；只有同卡还有别的进程时才需要显式设低。

### 验收口径

```bash
vllm bench serve --model chat --host 127.0.0.1 --port 8000 \
  --dataset-name random --random-input-len 1024 --random-output-len 128 --seed 7 \
  --num-prompts 1000 --request-rate 20 --max-concurrency 256 \
  --ignore-eos --num-warmups 8 \
  --goodput ttft:500 tpot:30 \
  --percentile-metrics ttft,tpot,itl --metric-percentiles 99 \
  --save-result --save-detailed --result-dir ./accept/dialog
```

判据按 [验收测试]({{base}}/project/inference-deployment/acceptance/) 的三道门槛：goodput 过绝对（SLO）与相对（不劣于基线）门槛、P99 进 SLO、抢占计数为 0。长度分布这里用 `random` 定长只是**回归比对**的口径；上线前还要再跑一次 `sharegpt` 或线上的真实长度分布，因为定长会把「长请求挤占短请求」的效果抹掉。

### 容量算例

{{fig:case-studies-dialog|低延迟对话的容量算例：KV 池 40 GiB 时，1152 token 的请求只能同时装 284 条；而 TPOT 目标 30 ms 下单步批量上限是 381 条，所以先卡住的是 KV。TPOT 收紧到 20 ms 时反过来，TPOT 先卡住。}}

```python
def kv_bytes_per_token(layers, kv_heads, head_dim, elem_bytes=2):
    return 2 * layers * kv_heads * head_dim * elem_bytes


KV = kv_bytes_per_token(32, 8, 128)          # 8B 级：32 层、8 个 KV 头、head_dim 128、bf16
POOL = 40 * 1024**3                           # 示例：启动日志里的 KV 池，按你的实际值替换
print(f"每 token KV = {KV} B = {KV / 1024:.0f} KiB")
for in_len, out_len in [(1024, 128), (4096, 128)]:
    per_req = (in_len + out_len) * KV
    print(f"请求 {in_len}+{out_len} token → {per_req / 2**20:.0f} MiB → KV 维度并发上限 {POOL // per_req}")

# TPOT 目标下的单步解码批量上限：t_step(b) ≈ (W + b·K)/BW + c
FIXED, BW, W = 0.008, 3.35e12, 15 * 1024**3
for target in (20.0, 30.0, 50.0):
    b = ((target / 1000 - FIXED) * BW - W) / ((1024 + 128) * KV)
    print(f"TPOT 目标 {target:.0f} ms → 单步解码批量上限约 {max(int(b), 0)} 条")
```

```output
每 token KV = 131072 B = 128 KiB
请求 1024+128 token → 144 MiB → KV 维度并发上限 284
请求 4096+128 token → 528 MiB → KV 维度并发上限 77
TPOT 目标 20 ms → 单步解码批量上限约 159 条
TPOT 目标 30 ms → 单步解码批量上限约 381 条
TPOT 目标 50 ms → 单步解码批量上限约 825 条
```

读法：20 QPS × 单请求约 4 s（TTFT + 128 × TPOT）≈ 80 条并发，离 KV 上限 284 条还有余量，所以一个副本够用；第二个副本是为了冗余与滚动升级，不是为了吞吐。

### 什么时候这套不成立

- 输入涨到 4K：KV 并发上限从 284 掉到 77（上面第二行），20 QPS 下已经贴边——这时要降并发承诺、加 `--kv-cache-dtype fp8`（每 token KV 减半），或者加副本。
- 并发承诺提到 40 QPS：TPOT 的批量上限 381 条还够，但 KV 先满，会出现抢占（`vllm:num_preemptions` 涨）。

## 场景二：高吞吐批处理

### 需求

离线任务：把 50 万条文档批量摘要，任务跑在夜间。**不看延迟，只看「每百万 token 多少钱」与「多久跑完」**。输入 4096、输出 512。

### 选型

8B 级、bf16、**单机 8 张 H100、TP=8、单个副本**。离线场景不需要多副本做冗余：任务失败就从断点重跑，而 TP=8 让权重摊到每卡 1/8，KV 池与批量都最大化。可选的下一步是权重 INT8/FP8 量化——离线对精度敏感度通常低于在线（但**要先跑精度回归**，见 [验收测试]({{base}}/project/inference-deployment/acceptance/) 路径二）。

### 参数

```bash
vllm serve /models/chat-8b \
  --served-model-name chat --port 8000 \
  --tensor-parallel-size 8 \
  --max-model-len 8192 \
  --max-num-seqs 1024 \
  --max-num-batched-tokens 16384 \
  --performance-mode throughput
```

- **`--performance-mode throughput`**：在线 `balanced` 之下，批量吞吐优先；没有显式给批参数时，它会把 `max_num_batched_tokens` 与 `max_num_seqs` 各翻倍（`vllm/engine/arg_utils.py`）。这里已经显式给了值，所以翻倍不生效——显式值优先，这一点要看清楚再设。
- **`--max-num-batched-tokens 16384`**：H100 的**离线**档默认值（在线是 8192）。离线不需要保护 ITL，预算越大越好。
- **`--max-num-seqs 1024`**：H100 默认档。KV 池在 TP=8 下能装约 995 条（见算例），1024 与 KV 上限基本贴合。
- **不设 `--max-num-active-seqs`**：它只压解码批、不动 runner 容量，是延迟场景的工具；离线场景不需要。
- **不设 `--enable-chunked-prefill`**（默认真）：它让预填充与解码混批、提高利用率，离线同样受益。

### 验收口径

```bash
vllm bench serve --model chat --host 127.0.0.1 --port 8000 \
  --dataset-name random --random-input-len 4096 --random-output-len 512 --seed 7 \
  --num-prompts 2000 --request-rate inf --max-concurrency 1024 \
  --ignore-eos --goodput e2el:120000 \
  --percentile-metrics ttft,tpot --metric-percentiles 99 \
  --save-result --save-detailed --result-dir ./accept/batch
```

离线场景有两处与在线不同，别照搬：

1. **`--request-rate inf` 在这里是对的**。在线它是陷阱（所有请求 0 时刻发出，测的是突发），但离线任务本来就一次性全提交；此时真正的闸门是 `--max-concurrency`。
2. **goodput 用 `e2el` 就够了**。离线用「单个请求总时长上限」当 SLO（示例 120 s），比 TTFT/TPOT 更贴合业务的真实约束。

### 容量算例

{{fig:case-studies-batch|读量模型下的吞吐曲线：批量越大吞吐越高，但很快撞上带宽渐近线（TP=8 下约 44k token/s 的读量模型上界）。这张图只用来说明形状与比较配置；真实吞吐更低，必须实测。}}

```python
KV, W, BW, FIXED, TP = 128 * 1024, 15 * 1024**3, 3.35e12, 0.008, 8
per_req = (4096 + 512) * KV                   # 每条请求 4608 token 的 KV

# 读量模型：每步读一遍权重 + 这一批的 KV；只算显存读取，忽略注意力算力与通信
for b in (64, 256, 512, 1024):
    t = (W + b * per_req) / (TP * BW) + FIXED
    print(f"批量 {b:4d}：单步 {t * 1000:5.1f} ms，读量模型吞吐上界 {b / t:6.0f} token/s")

# KV 池能同时装多少条（TP=8 下每卡 KV 池按 70 GiB 估，示例）
pool = 8 * 70 * 1024**3
print(f"KV 池 560 GiB → 并发上限 {pool // per_req} 条")

# 成本：分子是卡数 × 单卡时价，分母是实测 goodput
cards, yuan_per_card_hour = 8, 32             # 示例单价，按你的采购价替换
for measured in (10_000, 20_000):             # 换成你 --goodput 里那一行
    cost = cards * yuan_per_card_hour / (measured * 3600) * 1e6
    print(f"实测 {measured} token/s → 每百万 token {cost:.2f} 元")
```

```output
批量   64：单步  10.0 ms，读量模型吞吐上界   6372 token/s
批量  256：单步  14.4 ms，读量模型吞吐上界  17814 token/s
批量  512：单步  20.1 ms，读量模型吞吐上界  25422 token/s
批量 1024：单步  31.7 ms，读量模型吞吐上界  32325 token/s
KV 池 560 GiB → 并发上限 995 条
实测 10000 token/s → 每百万 token 7.11 元
实测 20000 token/s → 每百万 token 3.56 元
```

三行结论：

1. **批量到 1024 还在涨，但边际收益已经很小**：读量模型里 512 → 1024 只多 27%，而单步时间从 20 ms 涨到 32 ms。真正卡住的是 KV 池的 995 条。
2. **这个模型是上界，不是预测**。注意力算力、TP 的集合通信、调度与图重放都不在里面。拿它比较「TP=4 还是 TP=8」，不要拿它报数。
3. **成本必须用实测 goodput 算**：分子是卡数 × 单卡时价，分母是 `--goodput` 给出的有效吞吐。10k 与 20k 之间差一倍——所以压测里那行数字决定成本结论，不是采购单价。

## 场景三：长上下文文档问答

### 需求

RAG 文档问答：把一本手册（约 30K token）与用户问题一起送给模型，输出 256 token。峰值 1 QPS。SLO 写法示例：**P99 TTFT ≤ 5 s，P99 TPOT ≤ 50 ms**（长 prompt 的预填充天然慢，TTFT 目标要放宽）。

### 选型

8B 级、bf16、**单卡一个副本**，**打开前缀缓存**，KV 视并发决定是否量化到 fp8。这里最有效的旋钮不是批参数，而是「共享前缀」：同一本手册被反复提问，前缀缓存的 KV 块是**共享**的（块级哈希命中 + 写时复制），N 条请求只存一份前缀 KV。机制见 [前缀缓存]({{base}}/project/llm-inference/prefix-caching/)。

### 参数

```bash
vllm serve /models/chat-8b \
  --served-model-name chat --port 8000 \
  --max-model-len 40960 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --long-prefill-token-threshold 8192 \
  --enable-prefix-caching
```

- **`--max-model-len 40960`**：留出 32K 前缀 + 后缀 + 输出的余量。注意这个值直接决定「一条最长请求要多少 KV」，设大了并发就没了。
- **`--max-num-seqs 64`**：长上下文下并发本来就低，64 足够；它同时决定 runner 的预分配，别按 1024 设。
- **`--long-prefill-token-threshold 8192`**：长预填充封顶。32K 的提示词会被切成多块进入同一步，避免它一口吃掉整步预算把同批解码拖慢；代价是这条请求自己的 TTFT 变长。当批里只有它一个请求时封顶不生效（`vllm/config/scheduler.py` 的注释）。
- **`--max-num-batched-tokens 8192`**：保持在线默认。想再快可以抬到 16384，换更大的单步预填充。
- 并发不够时加 **`--kv-cache-dtype fp8`**：每 token KV 减半、并发翻倍，代价是精度——先跑精度回归。

### 验收口径

```bash
vllm bench serve --model chat --host 127.0.0.1 --port 8000 \
  --dataset-name prefix_repetition \
  --prefix-repetition-prefix-len 30000 --prefix-repetition-suffix-len 2768 \
  --prefix-repetition-num-prefixes 1 --prefix-repetition-output-len 256 \
  --num-prompts 200 --request-rate 1 --max-concurrency 32 \
  --ignore-eos --num-warmups 4 \
  --goodput ttft:5000 tpot:50 \
  --percentile-metrics ttft,tpot --metric-percentiles 99 \
  --save-result --save-detailed --result-dir ./accept/longctx
```

用 `prefix_repetition` 而不是 `random`，因为要测的正是「共享前缀」这条路径。想量前缀缓存的收益，就同一命令跑两遍：一遍开缓存、一遍 `--no-enable-prefix-caching`，比 TTFT 与 `vllm:prefix_cache_hits`。注意 `--num-warmups` 发的预热请求带唯一 `cache_salt`，**不会**替正式压测预热前缀缓存；这不影响「同一前缀被正式请求复用」，但意味着第一次命中仍要等一条请求把前缀算完。

### 容量算例

{{fig:case-studies-longctx|长上下文下每请求 KV 随长度线性增长：同一块 40 GiB 的 KV 池，4K 能并发 80 条，128K 只剩 2 条。上下文翻倍，并发就减半。}}

```python
KV, POOL = 128 * 1024, 40 * 1024**3

for ctx in (4_096, 16_384, 32_768, 65_536):
    per_req = ctx * KV
    print(f"{ctx // 1024:3d}K 上下文 → 每请求 {per_req / 2**30:.1f} GiB → 40 GiB 池上限 {POOL // per_req} 条")

# 共享前缀：同一本 30K 的手册，只存一份前缀 KV
prefix, suffix, n = 30_000 * KV, 2_768 * KV, 20
shared = prefix + n * suffix
print(f"共享 30K 前缀 + 20 条请求 → {shared / 2**30:.1f} GiB（不共享要 {n * (prefix + suffix) / 2**30:.1f} GiB）")


def prefill_s(tokens, params=8e9, tflops=990, mfu=0.30):
    """预填充算力：约 2 × 参数量 × token 数 FLOPs。"""
    return 2 * params * tokens / (tflops * 1e12 * mfu)


print(f"32K 预填充（无命中）≈ {prefill_s(32_768):.1f} s；命中 30K 前缀后只算 2.7K ≈ {prefill_s(2768):.2f} s")
```

```output
  4K 上下文 → 每请求 0.5 GiB → 40 GiB 池上限 80 条
 16K 上下文 → 每请求 2.0 GiB → 40 GiB 池上限 20 条
 32K 上下文 → 每请求 4.0 GiB → 40 GiB 池上限 10 条
 64K 上下文 → 每请求 8.0 GiB → 40 GiB 池上限 5 条
共享 30K 前缀 + 20 条请求 → 10.4 GiB（不共享要 80.0 GiB）
32K 预填充（无命中）≈ 1.8 s；命中 30K 前缀后只算 2.7K ≈ 0.15 s
```

两个结论都落在同一处——**先算清楚 KV 的账，再决定加卡还是改策略**：

1. 32K 上下文时 KV 只够 10 条并发；而 1 QPS × 单请求约 18 s（TTFT + 256 × 50 ms）需要约 18 条并发。**差了一倍**，所以要么 KV fp8（并发到 20 条），要么靠前缀共享。
2. 前缀共享把 20 条请求的 KV 从几十 GiB 压到十几 GiB，同时把预填充从 1.8 s 降到 0.15 s 量级——**这是长上下文场景里性价比最高的一步**，比换卡便宜得多。

不用前缀缓存却硬扛并发，会出现抢占：`vllm:num_preemptions` 涨、TTFT 的 P99 炸。这是重算模式（V1 默认 `RECOMPUTE`）在长上下文下的典型失败模式。

## 场景四：端侧助手

### 需求

单用户、离线、隐私敏感；设备是一台 6 GiB 可用内存的笔记本或迷你主机（无独显或只有入门独显）；上下文 4K；目标 **≥ 15 token/s**（阅读速度）与首 token < 1 s。

### 选型

llama.cpp + **Q4_K_M 的 GGUF 权重** + 3B 或 7B 模型。为什么不用 vLLM：单用户、无批、模型要能装进 6 GiB，llama.cpp 的块量化与 CPU/GPU 混合卸载是唯一务实的选择（引擎对比见 [选型决策树]({{base}}/project/llm-inference/decision-tree/)，量化族见 [量化家族]({{base}}/project/llm-inference/quantization-families/)）。

### 参数

```bash
llama-server -m models/assistant-3b-q4_k_m.gguf \
  --host 127.0.0.1 --port 8080 \
  -c 4096 -np 1 -t 6 -fa on \
  -ctk q8_0 -ngl 99
```

- **`-c 4096`**：上下文长度（`--ctx-size`）。它同时决定 KV 的大小；端侧不要按「越大越好」设。
- **`-np 1`**：只开一个 slot（`--parallel`）。单用户场景多开 slot 只会按倍数放大 KV 与内存。
- **`-t 6`**：CPU 线程数（`--threads`）。按物理核数设，别超过物理核——超线程在同一次矩阵乘里帮不上忙。
- **`-fa on`**：开 Flash Attention（`--flash-attn` 接受 `on|off|auto`），减少注意力实现的显存占用，长上下文时更明显。
- **`-ctk q8_0`**：KV 的 K 缓存量化到 q8（`--cache-type-k`），把 KV 折半。V 侧有 `-ctv`，是否一起量化要看你的实测质量。
- **`-ngl 99`**：把能卸载的层全放到 GPU（`--gpu-layers`）。**别以为「去掉它就是纯 CPU」**：`-ngl` 的默认值是 auto（`common/common.h:511` 的 `n_gpu_layers = -1`），不写它照样会自动卸载；纯 CPU 要显式写 `-ngl 0`，想彻底不用 GPU 用 `--device none`（`docs/build.md:911-913`，与 [llama.cpp 端侧部署]({{base}}/project/inference-deployment/edge-llamacpp/) 的口径一致）。

### 验收口径

端侧不走 `vllm bench serve`（后端不同）。用两个工具：

```bash
# 1) 吞吐：llama-bench 直接量 pp（预填充）与 tg（解码）速度
llama-bench -m models/assistant-3b-q4_k_m.gguf -t 6 -ngl 99 -p 512 -n 128

# 2) 首 token 与交互体验：起 server 后用 OpenAI 兼容客户端打一次并计时
llama-server -m models/assistant-3b-q4_k_m.gguf -c 4096 -np 1 -t 6 -fa on -ngl 99 --port 8080 &
curl -s -w 'total=%{time_total}s\n' http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"assistant","messages":[{"role":"user","content":"用三句话解释什么是 KV 缓存"}],"max_tokens":128}'
```

判据：`tg` 速度 ≥ 15 token/s、首 token < 1 s、常驻内存不超过设备上限的 80%（留余量给系统）。指标口径与在线场景一致（见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)），只是量级差两个数量级。

### 容量与速度算例

{{fig:case-studies-edge|6 GiB 可用内存下两个量化档位的账本：3B 档留 3 GiB 余量，7B 档只剩 0.4 GiB。解码速度上界由「读一遍权重与 KV」决定，端侧真正卡的是带宽，不是算力。}}

```python
def kv_per_token(layers, kv_heads, head_dim, elem_bytes=2):
    return 2 * layers * kv_heads * head_dim * elem_bytes


BUDGET_GIB, BW = 6.0, 100e9        # 6 GiB 可用内存；统一内存带宽量级 100 GB/s
RUNTIME = {"3B": 0.8, "7B": 0.9}   # 运行时与临时开销，量级估计
cases = [
    ("3B", 26, 4, 128, 2.0),       # 名称、层数、KV 头、head_dim、Q4_K_M 权重 GiB
    ("7B", 32, 4, 128, 4.4),
]
for name, layers, kv_heads, head_dim, w_gib in cases:
    per_tok = kv_per_token(layers, kv_heads, head_dim)
    for ctx in (4096, 8192):
        kv_gib = per_tok * ctx / 2**30
        used = w_gib + kv_gib + RUNTIME[name]
        # 解码每 token 要读一遍权重 + 当前 KV（量级模型）
        t_s = (w_gib + kv_gib) * 2**30 / BW
        print(f"{name} {ctx:4d}：权重 {w_gib:.1f} + KV {kv_gib:.2f} + 运行时 {RUNTIME[name]:.1f}"
              f" = {used:.2f} GiB（余 {BUDGET_GIB - used:.1f}），解码上界约 {1 / t_s:.0f} token/s")
```

```output
3B 4096：权重 2.0 + KV 0.20 + 运行时 0.8 = 3.00 GiB（余 3.0），解码上界约 42 token/s
3B 8192：权重 2.0 + KV 0.41 + 运行时 0.8 = 3.21 GiB（余 2.8），解码上界约 39 token/s
7B 4096：权重 4.4 + KV 0.25 + 运行时 0.9 = 5.55 GiB（余 0.4），解码上界约 20 token/s
7B 8192：权重 4.4 + KV 0.50 + 运行时 0.9 = 5.80 GiB（余 0.2），解码上界约 19 token/s
```

读法：

1. **3B 档**在 4K 与 8K 下都有 3 GiB 级余量，解码上界 40 token/s 量级，超过阅读速度的 15 token/s。这是「能稳」的档位。
2. **7B 档**把上下文从 4K 提到 8K，余量从 0.4 GiB 掉到 0.2 GiB：一换页，首 token 就抖。这不是模型不行，是内存账本算完了。
3. **速度上界受带宽限制**：带宽减半，速度减半。所以端侧优化的顺序是「先量化权重（读得更少）→ 再看 KV 量化 → 最后才看线程数」。

### 什么时候不该在端侧做

- 需要 32K 以上上下文、或多用户并发：内存账本直接算不过来，走 [端云协同]({{base}}/project/inference-deployment/edge-hybrid/) 的云端路径。
- 需要严格的输出一致性（比如受监管的业务）：端侧量化档位多、设备杂，一致性验证成本比省下的钱高。
- 模型更新频繁：多个设备的权重分发与校验成本高（[模型准备]({{base}}/project/inference-deployment/model-prep/) 讲过权重校验）。

## 四个场景放在一起看

| 场景 | 谁先卡住 | 第一顺位的旋钮 | 验收里最该看的一行 |
| --- | --- | --- | --- |
| 低延迟对话 | TPOT（紧目标）/ KV（松目标） | `max_num_seqs` + `max_model_len` | `P99 ITL` 与 goodput |
| 高吞吐批处理 | KV 池与带宽上界 | `max_num_batched_tokens` + TP | 实测 goodput → 每百万 token 成本 |
| 长上下文问答 | KV（每请求线性涨）+ 预填充算力 | 前缀缓存，其次 KV fp8 | `vllm:prefix_cache_hits` 与抢占计数 |
| 端侧助手 | 内存与带宽 | 权重量化档位（Q4） | 常驻内存与 `tg` 速度 |

四条通用规则：

1. **先算 KV 的账**，再决定加卡还是改策略。所有场景里 KV 都是最容易算、也最容易算错的一项。
2. **先关掉「靠感觉」的旋钮**。`gpu_memory_utilization` 默认别设、`--enable-chunked-prefill` 默认别关、`--performance-mode` 先按场景选一个——这三项定完，剩下的才轮得到批参数。
3. **压测的命令与参数要能重放**。换个人、换一周，跑出一样的数字，才叫证据。
4. **所有数字都带口径**：示例量级、复算公式、从哪个日志里量的。

## 常见误区

1. **照抄参数表**。上表的每个值都是「某个卡型 + 某个负载 + 某个 SLO」的解，换一个条件就不是解。
2. **用 40 GiB 当 KV 池的默认值**。它是示例；你的值是启动日志里 `GPU KV cache size` 那一行换算出来的。
3. **在线场景用 `--request-rate inf`**，或者**离线场景坚持用有限到达率**。前者测的是突发，后者会把离线任务拖成几十分钟。
4. **长上下文只加 `max_model_len`，不开前缀缓存**。KV 立刻不够，抢占把 P99 炸掉。
5. **端侧按「上下文越大越好」设 `-c`**。KV 随上下文线性涨，内存账本一算就知道到顶了。
6. **把读量模型当成预测值**。它只算显存读取，忽略注意力算力、通信与调度，是上界。
7. **换量化档不跑精度回归**。离线场景也有质量底线，只是容忍度不同。
8. **成本表只算卡时**。运维、冗余、闲置都要算；单价高不一定贵，闲置率高才是真的贵。

## 下一步

四个场景的参数与算例可以拿去直接用，但上线前仍要回到三条主线：按 [验收测试]({{base}}/project/inference-deployment/acceptance/) 三关验收、按 [上线与回滚]({{base}}/project/inference-deployment/rollout/) 灰度与回滚、按 [调参实战]({{base}}/project/inference-deployment/nvidia-tuning/) 的闭环继续优化。理论侧：[指标与 SLA]({{base}}/project/llm-inference/metrics/) 的口径、[压测与可复现方案]({{base}}/project/llm-inference/benchmarking/) 的陷阱、[显存账本]({{base}}/project/llm-inference/memory-ledger/) 的推导、[选型决策树]({{base}}/project/llm-inference/decision-tree/) 的引擎对比。
