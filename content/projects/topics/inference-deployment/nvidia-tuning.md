---
title: 调参实战：显存、批大小与延迟目标
summary: 调参的顺序是显存 → 批参数 → 延迟目标 → 验证，一次只动一类参数；判定用同一口径下的 goodput 与 P99，而不是单次吞吐。这一页给出每个旋钮的源码默认值、什么时候动它、怎么算它值多少，以及调参前后的对比方法；数字均为示例量级。
points:
  - 显存利用率怎么设
  - 批大小与延迟的平衡
  - 分块预填充与抢占开关
  - 调参前后的对比方法
src: "[优化与调参](https://github.com/vllm-project/vllm/blob/main/docs/configuration/optimization.md) · [引擎参数源码](https://github.com/vllm-project/vllm/blob/main/vllm/engine/arg_utils.py) · [调度器配置源码](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py) · [缓存配置源码](https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py) · [serve 基准源码](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [inference-deployment/nvidia-single, inference-deployment/nvidia-production, inference-deployment/deploy-planning, inference-deployment/acceptance, llm-inference/vllm-perf, llm-inference/metrics, llm-inference/memory-ledger, llm-inference/scheduler, llm-inference/prefix-caching]
tags: [调参, gpu_memory_utilization, max_num_seqs, max_num_batched_tokens, 分块预填充, 抢占, goodput]
---

## 调参是三件事，不是“多试几个值”

把参数改来改去，最后又改回去——这是调参最常见的结局，原因通常不是参数不懂，而是**没有可比性**：上一轮改了并发，这一轮改了数据集，两个数字根本不在同一个口径下。

可复现的调参只有三件事：

1. **口径固定**：数据集、长度分布、到达率、客户端并发、goodput 的 SLO，整轮实验里一动不动。
2. **一次一变量**：一轮只改一类参数（显存 / 批 / 调度开关），改完重跑，和上一轮比。
3. **用 goodput 判定**：同时满足 TTFT 与 TPOT 的请求才算有效产出；吞吐涨了但 P99 破了 SLO，是变差不是变好。

{{fig:nvidia-tuning-loop|调参闭环：固定口径 → 跑基线 → 单变量 → 同口径复测 → 判定收档。接受后重写基线，进入下一轮。}}

这一页按“先口径、再逐个旋钮、最后顺序与对比表”来组织。所有默认值以 2026-12 的 vLLM main（提交 2bf3418）为准；所有性能与容量数字都是**示例量级**，不是承诺值，也不是实测值。

## 先把口径钉死：vllm bench serve 的六个固定项

对比的前提是两次测量之间只有参数变了。`vllm bench serve` 里这六项每一项都能毁掉可比性：

```bash
vllm bench serve \
  --model chat --host 127.0.0.1 --port 8000 \
  --dataset-name random --random-input-len 1024 --random-output-len 128 \
  --num-prompts 1000 --request-rate 20 --max-concurrency 128 --ignore-eos \
  --percentile-metrics ttft,tpot,itl --metric-percentiles 99,95 \
  --goodput ttft:2000 tpot:30 \
  --save-result --save-detailed
```

- **数据集与长度分布**：`--dataset-name` 默认 `random`，`--num-prompts` 默认 1000，`--request-rate` 默认 `inf`（所有请求在 0 时刻一起发，测的是突发不是稳态，见 `vllm/benchmarks/serve.py` 的用法说明第 14–18 行）。要稳态就用有限到达率，或用 `--ramp-up-strategy linear` 从低到高压。
- **客户端并发**（`--max-concurrency`）：这是客户端的闸门，不是服务端的 `max_num_seqs`。客户端压得低，服务端的排队被背压遮住；客户端不设，观测到的队列长度才是真实的。
- **`--ignore-eos`**：不加它，模型提前停，输出变短，吞吐“变高”。这是压测里最常见的失真。
- **百分位**：`--metric-percentiles` 写 `99,95` 才出 P99 与 P95；只按默认看 P99 就够，但要一致。
- **`--goodput ttft:2000 tpot:30`**（毫秒）：把 SLO 交给工具算 goodput——满足这两个条件的请求数与速率（概念来自 DistServe，讨论见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)）。
- **`--save-detailed`**：逐请求的 ttft/itl/tpot 都存下来，否则尾部分析做不了。

再加一条纪律：**基线跑两次**。两次的差异大于你要优化的幅度，说明噪声太大，先加 `--num-prompts`，别急着改参数。完整参数语义见 [性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/)。

## 旋钮一：gpu_memory_utilization——新版默认是“别设”

{{fig:nvidia-tuning-gpu-mem|gpu_memory_utilization 的决策树：扩展 KV 开着时默认 1.0、不要随手设低；估算定容时默认 0.92。两种情况下的检查点不同。}}

这是 2026 年的 vLLM 里最容易踩的旧经验。默认值是 `None`（`vllm/config/cache.py:238`），解析规则在 `resolved_gpu_memory_utilization`（`cache.py:555`）：

- 开着扩展 KV cache（`enable_extensible_kv_cache`，CUDA/ROCm 默认开）→ **1.0**；
- 关闭扩展 KV（显式 `--no-enable-extensible-kv-cache`、设了 `--kv-cache-memory-bytes`、或某些不支持的 KV connector 让它退回估算）→ **0.92**（`cache.py:202` 的 `DEFAULT_GPU_MEMORY_UTILIZATION`）。

**只有四种情况才需要显式设低**，判定标准是“vLLM 量不到、但确实要占显存的东西”（`cache.py` 的字段注释与 `docs/configuration/optimization.md` 都列了）：同卡还有别的进程（另一个 vLLM 实例、训练、编码器），且它可能在 vLLM 启动后才分配显存；统一内存设备（DGX Spark 这类 CPU 与 GPU 共享内存的）；权重更新（RL 场景）或 KV connector 自己分配设备缓冲；以及你要给系统留安全余量。

设低的代价是可量化的：文档说得很直接，任何低于 1.0 的值都是从 KV 池里拿走内存；启动时如果给了一个高于 0.7 却“把空闲显存挡在 KV 外面”的值，vLLM 还会在日志里警告（`docs/configuration/optimization.md` 的 “GPU Memory Utilization” 一节）。所以在扩展 KV 模式下，`--gpu-memory-utilization 0.9` 不是保险，是**主动把 10% 的显存从 KV 池里砍掉**。

**什么情况下要调高**：估算定容模式（默认 0.92）下，KV 池小导致并发上不去、抢占频繁，就往 0.95 方向调，但每次只动 0.02 量级（示例步长），并盯着启动日志的 `GPU KV cache size` 与持续负载下的 `vllm:num_preemptions`。调的过程就是“启动一次、看日志算容量、跑一轮压测看抢占”。

顺带说清另外两个显存旋钮的分工：

- `--max-model-len` 决定“一条请求最长能要多长的 KV”，**不直接增加 KV 总量**；在 [单机部署]({{base}}/project/inference-deployment/nvidia-single/) 里算过：128K → 16K 能让并发上限从 3 跳到 29（示例算例）。它是显存调参的第一顺位。
- `--kv-cache-dtype fp8` 让每 token KV 字节减半（换容量），代价是精度与可能的量化开销——先跑 fp16/bf16 基线，再单项回归。

## 旋钮二：批参数——两个名字，两种作用

`max_num_seqs` 是“一步最多处理多少条序列”，`max_num_batched_tokens` 是“一步的 token 预算”。两者的默认值都不是常数，而是 `EngineArgs.get_batch_defaults()`（`vllm/engine/arg_utils.py:3133`）按设备显存与卡名、再按使用场景（离线 `LLM` 还是在线 API server）算出来的。复现一遍：

```python
def batch_defaults(device_gib, device_name, usage, performance_mode="balanced"):
    """复现 vLLM 的批参数分档（vllm/engine/arg_utils.py:3133 get_batch_defaults 与 :3377 的 throughput 翻倍）。"""
    name = device_name.lower()
    if device_gib >= 160:                       # B200 / B300 类
        tokens, seqs = 16384, 1024
    elif device_gib >= 70 and "a100" not in name:   # H100 / H200 类
        tokens, seqs = (16384 if usage == "offline" else 8192), 1024
    else:                                       # 其余（含 A100、24G 卡）
        tokens, seqs = (8192 if usage == "offline" else 2048), 256
    if performance_mode == "throughput":        # 没显式给值时各翻倍
        tokens, seqs = tokens * 2, seqs * 2
    return tokens, seqs


for gib, name in [(180, "B200"), (80, "H100"), (80, "A100"), (24, "RTX 4090")]:
    for usage in ("offline", "online"):
        t, s = batch_defaults(gib, name, usage)
        print(f"{name:9s} {gib:3d} GiB {usage:7s}：max_num_batched_tokens={t:5d}，max_num_seqs={s}")
```

```output
B200      180 GiB offline：max_num_batched_tokens=16384，max_num_seqs=1024
B200      180 GiB online ：max_num_batched_tokens=16384，max_num_seqs=1024
H100       80 GiB offline：max_num_batched_tokens=16384，max_num_seqs=1024
H100       80 GiB online ：max_num_batched_tokens= 8192，max_num_seqs=1024
A100       80 GiB offline：max_num_batched_tokens= 8192，max_num_seqs=256
A100       80 GiB online ：max_num_batched_tokens= 2048，max_num_seqs=256
RTX 4090   24 GiB offline：max_num_batched_tokens= 8192，max_num_seqs=256
RTX 4090   24 GiB online ：max_num_batched_tokens= 2048，max_num_seqs=256
```

三行结论：

1. **默认值是分档的起点，不是为你的负载调好的**。H100 在线是 8192/1024，A100 在线故意降到 2048/256。源码注释的解释是：给 A100 设很大的 `max_num_batched_tokens` 反而降低吞吐（PR #17885），所以分档里加了一次设备名检查。
2. **`--performance-mode`** 是成对的开关：`balanced`（默认）、`interactivity`（小批量下优先单请求延迟，细粒度 CUDA graph、延迟导向内核）、`throughput`（高并发下优先总吞吐，更大的图、更激进的批）。`throughput` 下若你没显式给值，`max_num_batched_tokens` 与 `max_num_seqs` 各翻倍（`arg_utils.py:3377`）。
3. 校验规则要记住两条（`vllm/config/scheduler.py` 的 `verify_max_model_len`）：`max_num_batched_tokens` 不能小于 `max_num_seqs`，否则直接报错；`max_num_batched_tokens` 超过 `max_num_seqs * max_model_len` 会警告“行为可能不符合预期”。

### 这两者各自影响什么

```text
每步 token 预算 = Σ（在跑的 decode 请求，每条 1 token）+ 本步的 prefill 分块
```

{{fig:nvidia-tuning-budget|三个例子看预算怎么分：H100 在线默认 8192 预算里 decode 占 12.5%；A100 在线 2048 预算比例相同但总量只有 1/4；并发只有 48 条时预算根本花不完。}}

所以：

- `max_num_batched_tokens` 主要影响 **TTFT**（预填充能一次吃多少 token）与 **ITL**（同一步里被预填充占掉多少时间）。文档给的经验：更小（如 2048）ITL 更好，因为挤进同一步的预填充更少；更大则 TTFT 更好。要冲吞吐，小模型配大卡时建议 > 8192。
- `max_num_seqs` 主要影响**并发上限**与**每步解码批量**。它同时决定模型 runner 的缓冲区与 CUDA graph 的尺寸（`vllm/config/scheduler.py:62` 一带有说明），所以不是“随便设大”——它按上限预分配显存。
- 想要“只压小解码批、不动 runner 容量”，有 **`--max-num-active-seqs`**（`scheduler.py:69`）：它只限制同时进入 RUNNING 的请求数，必须 ≤ `max_num_seqs`。这是调 TPOT 与吞吐平衡时比直接砍 `max_num_seqs` 更干净的工具。
- 想要“队列别无限长”，用 **`--max-num-queued-reqs`**（`scheduler.py` 的字段，默认 `None`）：达到上限新请求直接返回 HTTP 503，把背压交还给客户端重试。字段注释说得很清楚：它是对 vLLM 原本无界的请求队列做粗粒度容量阀门；同组还有 `--max-num-queued-tokens`，是 TTFT 的 QoS 闸门（按“目标 TTFT × 预填充吞吐”定预填充积压）。

### 解码批量的理论上限：一个算例

在给定 TPOT 目标下，一批最多能放多少条？解码受显存带宽限制，每步时间近似为：

$$t_{\text{step}}(b) \approx \frac{W + b \cdot K}{BW} + c$$

其中 $W$ 是权重字节，$b$ 是本步解码条数，$K$ 是每请求的平均 KV 字节，$BW$ 是显存带宽，$c$ 是每步固定开销（算子启动、调度、kernel 发射）。代入一个 8B、bf16 的模型（权重 15 GiB、每请求 1152 token 的 KV、H100 SXM 的带宽量级 3.35 TB/s、固定开销 8 ms 的示例值）：

```python
# 量级估算：在 TPOT 目标下，一批能放多少条解码请求（解码受带宽限制）
W = 15 * 1024**3                         # 权重 15 GiB
kv_per_seq = (1024 + 128) * 131072       # 每请求 1152 token，KV 每 token 128 KiB（上一页算过）
BW = 3.35e12                             # 显存带宽量级，H100 SXM
fixed = 0.008                            # 每步固定开销，示例 8 ms
for tpot_slo in (0.020, 0.030, 0.050):
    budget = tpot_slo - fixed
    b = (budget * BW - W) / kv_per_seq
    print(f"TPOT 目标 {tpot_slo * 1000:4.0f} ms → 单步解码上限约 {max(int(b), 0)} 条")
```

```output
TPOT 目标   20 ms → 单步解码上限约 159 条
TPOT 目标   30 ms → 单步解码上限约 381 条
TPOT 目标   50 ms → 单步解码上限约 825 条
```

读法：

- TPOT 目标 20 ms 时，单步最多约 159 条；30 ms 时约 381 条；50 ms 时约 824 条。**默认的 `max_num_seqs=1024`（H100 在线）在 30 ms 的 TPOT 目标下是装不满的**——它会先撞上 TPOT 而不是先撞上 `max_num_seqs`。
- 反过来说：如果你的 TPOT 目标很松（50 ms+），`max_num_seqs` 才是约束，可以调大；目标紧（20 ms 级），把 `max_num_seqs` 调大只会让每步更慢，对该目标下的 goodput 没帮助。
- 这是“只算读取”的理论下限模型，不含注意力算力、通信、调度抖动；它的用途是告诉你**调 `max_num_seqs` 之前先算一下目标批量的量级**，而不是拿它当预测值。

## 旋钮三：分块预填充与抢占开关

### 分块预填充（`--enable-chunked-prefill`）

默认 `True`（`vllm/config/scheduler.py:172`）。V1 的调度策略在文档里写得很清楚（`docs/configuration/optimization.md`）：**先批所有待解码的请求，再用预算剩下的 token 调度预填充；待预填充如果塞不进 `max_num_batched_tokens`，就自动切块**。两个收益：优先解码改善 ITL；同一批里同时有算力受限（预填充）与带宽受限（解码）的请求，GPU 利用率更好。

关掉它的规则写在源码里（`scheduler.py` 的 `verify_max_model_len`）：关掉分块预填充时，`max_num_batched_tokens < max_model_len` 会直接报错，文案是 “This effectively limits the maximum sequence length to max_num_batched_tokens and makes vLLM reject longer sequences”。文档的 warning 也一样：关掉它就得把 `max_num_batched_tokens` 至少设到 `max_model_len`。另外，如果引擎在启动时发现模型没有 KV cache，会**自动关掉分块预填充与前缀缓存**，并在需要时压低有效上下文长度（文档同节）——这类“悄悄改了行为”的情况要看启动日志。

**什么时候真的考虑关掉**：基本只有一种——你要复现 V0 时代“整块预填充”的行为做对照实验，或者底层算子不支持分块预填充（此时看日志）。默认开着就是正确选择。

### 长预填充封顶（-`--long-prefill-token-threshold`）

默认 0（关闭，`scheduler.py:105`）。开了之后，prompt 长度超过阈值的请求会被单独切成更小的块，避免它一口吃掉整步预算把同批解码拖慢；注释还补了一条：**当批里只有它一个请求时，这个封顶不生效**（反正没有别人会被它饿着）。配套的 `--long-prefill-token-threshold-adaptive`（默认 False）会把阈值下限取成“`max_num_batched_tokens` ÷ 排队与在跑请求数”，即按公平份额托底（`scheduler.py:118`）。校验：阈值不能大于 `max_model_len`。

使用场景：负载里混着超长 prompt 和普通请求，且你在意 ITL 的 P99。代价是那条超长请求自己的延迟会更长（分更多步）。

### 前缀缓存（-`--enable-prefix-caching`）

默认 `True`（`cache.py:291`），块大小 `DEFAULT_BLOCK_SIZE = 64`（`cache.py:201`）。多轮对话、共享系统提示、RAG 里重复的上下文，命中前缀缓存能直接省掉那部分预填充的算力——观测口径是 `vllm:prefix_cache_queries` 与 `vllm:prefix_cache_hits`。**什么时候关**：请求之间没有共享前缀时，它只有哈希与块表的开销、没有收益；但收益也近乎零、代价也小，所以默认不用动它。真正要注意的是**会被忽略**的情况：引擎没有 KV cache 时它会被自动关掉（同上）。

### 抢占（Preemption）

KV 空间不够时，vLLM 会抢占请求——V1 里默认是 `RECOMPUTE`（重新计算）而不是 `SWAP`（换出），文档给的原因是 V1 架构下重算开销更低（`docs/configuration/optimization.md`）。日志里的样子是：

```text
WARNING ... Sequence group 0 is preempted by PreemptionMode.RECOMPUTE mode because there is not enough KV cache space. This can affect the end-to-end performance. Increase gpu_memory_utilization or tensor_parallel_size to provide more KV cache memory. total_cumulative_preemption_cnt=1
```

处置顺序照文档（也与所有约束对得上）：

1. `gpu_memory_utilization`：扩展 KV 下保持**未设**（默认 1.0）；估算模式下往 1.0 方向调；
2. 降低 `max_num_seqs` 或 `max_num_batched_tokens`（并发少了，KV 需求就少）；
3. 增加 `tensor_parallel_size`（权重摊薄，每卡 KV 更多，但有通信代价）；
4. 增加 `pipeline_parallel_size`（按层分卡，间接留出 KV，但有延迟代价）。

监控口径：`vllm:num_preemptions`（累计）与 `vllm:request_num_preemptions`（单请求分布）。**抢占次数大于 0 就要能解释**；它是 ITL 尾部尖峰最常见的原因。

### 一张开关对照表

| 开关 | 默认 | 主要影响 | 什么时候动 |
| --- | --- | --- | --- |
| `--enable-chunked-prefill` | True | ITL 与 GPU 利用率 | 保持默认；关掉必须同时抬高 token 预算 |
| `--enable-prefix-caching` | True | 共享前缀的 TTFT | 保持默认；没有共享前缀时收益接近零 |
| `--long-prefill-token-threshold` | 0（关） | ITL 尾部 | 超长 prompt 与普通请求混跑时设 |
| `--max-num-active-seqs` | None | 解码批量（不动 runner 容量） | 想压 TPOT 又不想砍 `max_num_seqs` 时 |
| `--max-num-queued-reqs` | None | 排队上限（超过返回 503） | 队列失控、TTFT 被拖垮时 |
| `--long-prefill-token-threshold-adaptive` | False | 阈值的公平下限 | 开了阈值且并发较高时 |

## 调参顺序：四步，每步一个检查点

{{fig:nvidia-tuning-order|四步顺序与每步的检查点。顺序反了会得到“指标都好看、吞吐很低”的配置。}}

**第 1 步：显存。** 改 `gpu_memory_utilization`（默认别设）、`--max-model-len`（按业务最长上下文）、必要时 `--kv-cache-dtype`。检查点：启动日志里 `GPU KV cache size: ... tokens, Maximum concurrency for ... tokens per request: ...x` 那一行符合你的预期（`docs/serving/parallelism_scaling.md` 用的就是这个例子）。

**第 2 步：批。** 改 `--max-num-seqs`、`--max-num-batched-tokens`。检查点：吞吐上来了，而 TPOT 没有明显恶化；上面那个算例告诉你目标 TPOT 下合理的批量量级。

**第 3 步：延迟目标。** 用 `--long-prefill-token-threshold`、`--max-num-active-seqs`、`--max-num-queued-reqs` 这三类“形状”旋钮压尾部。检查点：P99 TTFT 与 P99 ITL 进 SLO，抢占次数接近 0。

**第 4 步：验证。** 同一口径重跑 `vllm bench serve`，看 goodput。检查点：goodput 比基线高，且 P99 没破。

## 一个完整的对照实验（示例量级）

设定（全是示例）：8B、bf16、单张 H100 SXM，负载 1024 输入 / 128 输出、到达率 20 QPS、客户端并发 128、goodput SLO 为 `ttft:2000 tpot:30`、1000 条请求。基线用默认参数（在线分档 8192 / 1024）。假设这一轮只改一个旋钮，得到：

{{fig:nvidia-tuning-compare|调参前后对比要记录的四个字段：goodput、P99 TTFT、P99 ITL、抢占次数。数字是示例量级（示意），不是实测也不是承诺值。}}

怎么读这张表：

1. **goodput 是判定**：18 → 24 req/s 才算改对了；如果吞吐涨了但 goodput 没涨，说明新增加的吞吐都是“不达标的吞吐”。
2. **两个 P99 必须一起看**：TTFT 从 1200 降到 900 是变好，但 ITL 从 28 升到 45 是变差——能否接受取决于你的 SLO 里 TPOT 给的是 30 还是 50。如果 SLO 是 30，这组数字里 ITL 的 P99 已经破了，goodput 里的“达标”会把它扣掉（这也是为什么要看 goodput 而不能只看吞吐）。
3. **抢占归零**说明 KV 余量够了：往往是 `--max-model-len` 或并发上限改对了，而不是某个“性能开关”。
4. **没有一次改两个参数**：上面每一行都对应一次单独的实验；表里把四次实验的结果并排放在一起，只是为了展示“每行要看什么”。

一个实践中的写法：每次实验把命令、参数、四个数写进变更记录。命令要能复制粘贴重现，参数要写前后值，数字要带口径（数据集、长度、到达率、并发、SLO）。评审时只要看这张表，就知道该不该接受。

## 常见误区

1. **一次改三个参数。** 好了不知道是谁的功劳，坏了不知道是谁的问题。
2. **不设 goodput，只看吞吐。** 超过 SLO 的吞吐不算有效产出；产能涨了但用户更慢了，是变差。
3. **把 `--gpu-memory-utilization 0.9` 当口诀。** 新版扩展 KV 下默认 1.0，设低是把 KV 池变小。
4. **把 `--max-num-seqs` 调大当成“加吞吐”。** 它按上限预分配 runner 与图容量；超过目标 TPOT 的批量只会让每步更慢。
5. **关掉分块预填充却不抬 token 预算**：`max_num_batched_tokens < max_model_len` 直接报错（`scheduler.py` 的校验）。
6. **拿 A100 的默认当 H100 的默认**：A100 在线是 2048/256，H100 在线是 8192/1024，差 2–4 倍。
7. **只看均值不看 P99/ITL**：抢占的尖峰只在尾部，均值看不见。
8. **压测时客户端并发太低**：`--max-concurrency` 变成瓶颈，服务端的 `max_num_seqs` 根本没被摸到。
9. **反复在 0.01 的 `gpu_memory_utilization` 上打磨**：先看是不是 `max_model_len` 或并发上限的问题，显存比例的边际收益往往很小。

## 下一步

调参的最后一环是验收：用什么口径证明“改对了”、以及变更怎么上线与回滚。见 [验收测试]({{base}}/project/inference-deployment/acceptance/) 与 [上线与回滚]({{base}}/project/inference-deployment/rollout/)；生产侧的探针、指标与升级流程见 [生产化]({{base}}/project/inference-deployment/nvidia-production/)。理论侧：调度与抢占的机制在 [调度器]({{base}}/project/llm-inference/scheduler/)，前缀缓存在 [前缀缓存]({{base}}/project/llm-inference/prefix-caching/)，显存账本在 [显存账本]({{base}}/project/llm-inference/memory-ledger/)，指标口径在 [性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/)。
