---
title: 性能调优与基准测试
summary: 调参之前先能复现。vllm bench serve 的每个默认值都决定了你看到的数字；默认参数又是按卡型分档的（H100 的 API server 默认 8192 token / 1024 序列，A100 故意降到 2048）。定位顺序是：复现负载 → 看 TTFT 还是 TPOT 先超 SLO → 对照各自的检查清单 → 一次只改一个参数。
points:
  - 关键启动参数速查与含义
  - benchmark 工具怎么用，指标怎么读
  - 常见瓶颈的定位顺序
  - 调参前后对比的一个完整例子
src: "[serve 基准源码](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) · [benchmark 库](https://github.com/vllm-project/vllm/tree/main/vllm/benchmarks) · [ scheduler 配置](https://github.com/vllm-project/vllm/blob/main/vllm/config/scheduler.py) · [cache 配置](https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py) · [DistServe 论文（goodput）](https://arxiv.org/abs/2401.09670)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/benchmarking, llm-inference/metrics, llm-inference/quantization, llm-inference/roofline, llm-inference/scheduler, inference-deployment/acceptance, inference-deployment/nvidia-tuning, inference-deployment/nvidia-single]
tags: [基准测试, vllm bench serve, TTFT, TPOT, 调优, goodput]
---

## 先别改参数：你还没复现问题

「线上变慢了」里通常混着三件事：负载变了（输入变长、输出变长、QPS 涨了）、资源变了（别的东西占了显存、卡数缩了）、代码/配置变了（升级、换了镜像、改了量化）。在能重复出同一个现象之前改参数，得到的只会是一串无法归因的对比。

这一页给一条可操作的链：先把负载变成可重复的（benchmark 工具）、把参数的含义与默认值弄清楚（源码）、按顺序定位（决策流程），最后跑一个完整的对照。所有数字都可以自己复算；示例里的具体数值统一标为量级估计，真实结果必须自己测。

## benchmark：每个数字是怎么造出来的

`vllm bench` 有一组子命令：`serve`（在线服务，最常用）、`latency`（单批延迟）、`throughput`（离线吞吐）、`forward`、`startup`、`sweep`、`mm_processor`（`vllm/entrypoints/cli/benchmark/`）。读结果之前先知道每个参数在发生什么。

{{fig:vllm-perf-bench-flow|vllm bench serve 的一轮流程。默认的 random 数据集是 1024 输入 / 128 输出，默认请求速率是 inf（全部在 t=0 发出），所以不加参数直接跑出来的结果既不是真实流量也不是稳定的。}}

```bash
# 一个能复现“真实一点”的负载的最小命令
vllm bench serve \\
  --model meta-llama/Llama-3.1-8B-Instruct \\
  --dataset-name random --random-input-len 1024 --random-output-len 128 \\
  --num-prompts 1000 --request-rate 20 --max-concurrency 128 \\
  --percentile-metrics ttft,tpot,itl --metric-percentiles 99,95 \\
  --goodput ttft:2000 tpot:30 \\
  --ignore-eos --save-result --save-detailed
```

这条命令里每个参数都对应源码里的一个默认值或一个决策：

- `--dataset-name` 默认 `random`，`RandomDataset.DEFAULT_INPUT_LEN = 1024`、`DEFAULT_OUTPUT_LEN = 128`（`vllm/benchmarks/datasets/datasets.py:653`）；`--num-prompts` 默认 1000。
- `--request-rate` 默认 `inf`：**所有请求在 0 时刻发出**，这测的是「一次突发」而不是稳态吞吐。有限值走 Poisson 过程，并用 `--burstiness`（默认 1.0）控制突发度（小于 1 更突发、大于 1 更均匀）。要稳态就用「有限的 request-rate + 合理的 num-prompts」，或者用 `--ramp-up-strategy linear --ramp-up-start-rps ... --ramp-up-end-rps ...` 从低到高压。
- `--max-concurrency` 是**客户端**的并发上限。它和服务端的 `max_num_seqs` 是两个东西：客户端限了，服务端的排队就被背压遮住；客户端不限，服务端队列长度才是你要观测的对象。
- `--percentile-metrics` 默认 `ttft,tpot,itl`（生成式模型）；`--metric-percentiles` 默认 `99`。想看 P95 就写 `99,95`。
- `--goodput ttft:2000 tpot:30` 单位是毫秒，算出「同时满足这两个 SLO 的请求占比」以及每秒合格请求数（`request_goodput`）。这个概念来自 DistServe——**吞吐再高，超过 SLO 的部分不算有效产出**。
- `--ignore-eos` 让请求必然跑满 `--output-len`。不跳它的话，模型提前复 EOS，输出变短，吞吐就“变高”了，这是 benchmark 里最常见的失真。
- `--num-warmups` 默认 0。预热请求会带一个独特的 `cache_salt`，**故意不让它污染本轮的 prefix cache**——这点很重要，否则开了前缀缓存的对照实验会被预热吃掉优势。
- `--save-result --save-detailed` 才把逐请求的 ttft/itl/tpot 存下去；只存汇总没法做尾部分析。

### 四个指标的定义

{{fig:vllm-perf-metrics-formula|四个指标在同一条时间线上。TTFT 到首 token 为止，ITL 是相邻 token 的间隔，TPOT 是首 token 之后的平均值，E2EL 包住全部。}}

源码里 `compute_tpot`（`vllm/benchmarks/lib/utils.py:161`）只有一行：

$$\text{TPOT} = \frac{\text{E2EL} - \text{TTFT}}{\text{输出 token 数} - 1}, \qquad \text{输出 token 数} \le 1 \text{ 时无定义}$$

注意 `output_len <= 1` 时 TPOT 返回 `None`，goodput 里这种请求按 0 计。看尾延迟要看 **ITL 的 P99**：TPOT 是均值，一个被抢占的尖峰很容易被抹平。

### 样本量：1000 条刚好卡在边上

```python
import math

for p in (0.5, 0.9, 0.99, 0.999):
    n = math.ceil(10 / (1 - p) - 1e-9)   # 尾部期望有 10 个样本时的最小样本量
    print(f"P{p * 100:g}：至少需要约 {n} 个样本（尾部 10 个点）")
print("\nserve.py 的 --num-prompts 默认值：1000 → 对 P99 就是最小可用量；要 P99.9 就要跑到 10000 条")
```

```output
P50：至少需要约 20 个样本（尾部 10 个点）
P90：至少需要约 100 个样本（尾部 10 个点）
P99：至少需要约 1000 个样本（尾部 10 个点）
P99.9：至少需要约 10000 个样本（尾部 10 个点）

serve.py 的 --num-prompts 默认值：1000 → 对 P99 就是最小可用量；要 P99.9 就要跑到 10000 条
```

这条推导很朴素（尾部样本太少，P99 就不是一个稳定的统计量），但它解释了为什么「只跑 100 条看 P99」的结果不能拿去上线：那可能是 1 个请求的耗时。

### 另外两个工具

- `vllm bench latency`：单批的端到端延迟，默认 `--input-len 32 --output-len 128 --batch-size 8`——适合测「一步有多快」，不适合测服务。它直接起本地 `LLM` 类，不经过 HTTP，排除了网络与序列化。
- `vllm bench throughput`：离线吞吐，默认是一个用 `LLM.generate` 的循环。适合「二十分钟内查清一张卡能跑多少」，不适合评估 SLO。

## 启动参数速查（以源码默认值为准）

{{fig:vllm-perf-param-map|每个参数只改时间式子里的一项；先想清楚你要动的是哪一项，再选参数。}}

| 参数 | 源码里的默认 | 改什么 | 什么时候动它 |
| --- | --- | --- | --- |
| `--max-num-batched-tokens` | 按卡分档（H100 API server 8192） | 每步 token 预算（prefill 分块粒度） | 短请求多、要低 TTFT 时别压太小；长 prompt 阻塞时看它 |
| `--max-num-seqs` | 按卡分档（H100 1024，A100 256） | 每步最多序列数（并发上限） | 显存够就让它大；要稳 TPOT 可降 |
| `--gpu-memory-utilization` | 未设：extensible KV cache 时为 1.0，否则 0.92 | KV 池占比 | 同卡有其它进程、或 KV connector 自己开设备缓冲时才显式调低 |
| `--max-model-len` | 取模型配置上限 | 单请求的 KV 上限 | 按业务最大上下文设，能省下大量 KV |
| `--enable-prefix-caching` | 模型支持则默认开 | 共享前缀的 KV 复用 | 多轮对话、共享系统提示时保持开 |
| `--enable-chunked-prefill` | 模型支持则默认开 | 长 prefill 切片混进解码批 | 长 prompt + 短请求混合时是默认正确选择 |
| `--kv-cache-dtype` | `auto`（模型 dtype） | KV 每 token 字节 | 长上下文、显存紧时评估 `fp8` |
| `--enforce-eager` | `False`（用 CUDA graph） | 关掉图捕获 | 只在排查与调试时开，别当加速手段 |
| `--tensor-parallel-size` | 1 | 矩阵切分 + 每层通信 | 单卡放不下才加；别按「加卡一定更快」假设 |

两个容易被忽略、但确实写在源码里的细节：

1. **批预算的默认值不是常数，而是按卡分档**。`EngineArgs.get_batch_defaults()`（`vllm/engine/arg_utils.py:3137`）按显存与卡名分三档；注释里直接写明「A100 上调大 `max_num_batched_tokens` 反而降低吞吐，见 PR #17885」，所以 A100 落到最低档 2048/256。

{{fig:vllm-perf-batch-defaults|同一个参数在不同卡上的默认值：≥160 GiB 的 B200/B300 用 16384/1024，≥70 GiB 的 H100/H200 用 8192/1024，A100 和其它卡用 2048/256（以上为 API server 口径）。}}

2. **`--gpu-memory-utilization` 的默认已经变了**。`CacheConfig.resolved_gpu_memory_utilization`（`vllm/config/cache.py:555`）在开启 extensible KV cache（CUDA/ROCm 默认开）时返回 1.0，因为 KV 大小不再靠启动时的估算，而是先把地址范围预留、等 CUDA graph 捕获完再按实测空闲内存提交物理页（字段注释写得很细，`cache.py:420`）。旧版惯用的 0.92 只在关闭 extensible KV cache 时才作为 `DEFAULT_GPU_MEMORY_UTILIZATION` 生效。也正因为如此，文档建议：**开启 extensible KV cache 时不要随手设它**——只有别的进程要分显存、或 KV connector 自己分配设备缓冲时才需要。

另外几个参数值得知道存在：

- `--scheduling-policy`：`fcfs`（默认）或 `priority`（按请求的 `priority` 值，越小越先）。
- `--long-prefill-token-threshold`（默认 0 关闭）：分块预填充时把「长预填充」一刀切小，防止它饿死其他请求；配 `--long-prefill-token-threshold-adaptive` 时阈值下限取「每请求均分预算」。
- `--max-num-active-seqs`：只改「同时进 RUNNING 的请求数」，不动 `max_num_seqs` 对 runner/CUDA graph 的尺寸——想压低单批大小又不想牺牲图容量时用。
- `--max-num-queued-reqs` / `--max-num-queued-tokens`：在 API 进程做粗粒度准入，超限直接 503；后者是 TTFT 的 QoS 闸门（按「目标 TTFT × 预填充吞吐」定目标预填充积压）。
- `--enable-logging-iteration-details`（默认关）、`--profiler-config`：要定位到每步就要开这两个。

## 瓶颈定位的顺序

{{fig:vllm-perf-bottleneck-order|定位顺序：先用真实负载复现，再判断是 TTFT 还是 TPOT/ITL 超 SLO，然后才进对应的清单——两次判断之前不要动参数。}}

每一层的具体做法：

**第 0 步：把负载固定下来。** 记录输入长度分布、输出长度分布、到达率、并发上限。用 `random` 数据集时至少对齐中位数与 P90，用 `sharegpt` / `hf` 时对齐真实分布。然后先跑一遍基线，**以及一遍重复基线**——两次之间差异大于你要优化的幅度，就说明噪声太大，先加样本量或重复次数。

**第 1 步：看谁先超 SLO。** TTFT 高（首字慢）和 TPOT/ITL 高（后面慢）是两种病，资源也不同：前者是排队 + 预填充（计算 + 显存分配），后者是每步的解码时间（权重 + KV 读取）。

**第 2 步（TTFT 高）：查排队与预填充。**

- 看 `running` / `waiting` 数量：等待队列在涨说明并发上限或 KV 容量不够（要么 `max_num_seqs` 小，要么 KV 池小导致准入不进去）。
- 看前缀缓存：`cached tokens / prompt tokens` 高不高？多轮/共享系统提示时，`--enable-prefix-caching` 开没开、block 粒度（默认 64 token）合不合适。
- 看预填充是否被拖长：`--long-prefill-token-threshold` 没设时，一条 32K 的预填充可能占满整个 token 预算，把同批的解码都拖慢。
- 多模态：encoder 缓存命中率与每步 encoder 预算（见 [LoRA、多模态与结构化输出]({{base}}/project/llm-inference/lora-multimodal/)）。
- 量一下单条长 prompt 的预填充时间，和 `roofline` 算出的理论值对比：差很多就去看内核和并行。

**第 3 步（TPOT/ITL 高）：查解码每步。**

- 实际批量有没有吃满？把 `max_num_seqs` 调大后 TPOT 涨了多少，就是「加批还能不能换吞吐」的边际。
- 上下文长度与 KV 读取：平均上下文多长？要不要 KV 量化？
- 抢占：日志里出现抢占（重新排队/换出）时，TPOT 与 ITL 会出现尖峰。**先查显存**（`--max-model-len`、`--kv-cache-dtype`、并发），而不是先查内核。
- CUDA graph 是否真的在跑：`--enforce-eager` 开着就肯定不在；看 `cudagraph_stats`（`ModelRunnerOutput` 里每步都带）能知道本步是图还是 eager。
- TP 通信：同一批下 TP=1 和 TP=2 的每步时间差，能直接看出通信占比。

**第 4 步：用 profiler 定到算子。**

```bash
vllm serve <model> \\
  --profiler-config '{"profiler": "torch", "torch_profiler_dir": "/tmp/vllm-prof", "max_iterations": 10, "delay_iterations": 5}'
```

然后跑 `vllm bench serve --profile`（要求服务端开了 profiler）。看 trace 时把 GPU 时间和 CPU 时间分开：**CPU 时间里的空档（如调度、元数据准备、位掩码）如果落在 GPU 计算的间隙里，就是隐藏的序列化点**。

## 一个完整的对照例子（量级估计）

假设：8B 模型、fp16、单张 H100 SXM（3.35 TB/s、989 TFLOPS bf16）、1024 输入 / 128 输出、到达率 20 QPS、目标 TTFT ≤ 1 s、TPOT ≤ 20 ms。以下数字都是**量级估计**，用来说明「先算后测」的顺序，不是实测。

先用 Little 定律估在途并发和每步的理论下限：

```python
QPS, TTFT, TPOT, OUT = 20, 1.0, 0.02, 128
latency = TTFT + (OUT - 1) * TPOT                  # 平均端到端延迟（秒）
concurrency = QPS * latency                        # Little 定律：在途请求 ≈ 到达率 × 平均耗时
P, BW, FLOPS = 8e9, 3.35e12, 989e12                # H100 SXM
KV_TOKEN = 2 * 32 * 8 * 128 * 2                    # 32 层、8 个 KV 头、头维 128、fp16
kv = concurrency * (1024 + OUT) * KV_TOKEN
step_lb = (P * 2 + kv) / BW
print(f"平均延迟 {latency:.2f} s → 在途并发 ≈ {concurrency:.0f} 条")
print(f"这时的 KV 约 {kv / 1024**3:.1f} GiB，权重 {P * 2 / 1024**3:.1f} GiB")
print(f"每步理论下限（只算读）：{step_lb * 1000:.1f} ms；SLO 允许 {TPOT * 1000:.0f} ms")
print(f"若把并发翻倍到 {concurrency * 2:.0f}：每步下限 {(P * 2 + kv * 2) / BW * 1000:.1f} ms")
```

```output
平均延迟 3.54 s → 在途并发 ≈ 71 条
这时的 KV 约 10.0 GiB，权重 14.9 GiB
每步理论下限（只算读）：8.0 ms；SLO 允许 20 ms
若把并发翻倍到 142：每步下限 11.2 ms
```

这段计算给出的三个判断：

1. **权重约 15 GiB、KV 约 10 GiB，80GB 卡很宽松**，所以基线里显存不是第一嫌疑人；如果实测的 KV 占用远超这个数，说明 `--max-model-len` 没按业务设，或者发生了抢占。
2. **每步理论下限只有 SLO 的四成**：剩下六成花在非读取上（算子效率、调度、同步），或实际批量比这个估算大。这告诉你优化的方向是「每步常量开销」而不是「加批」。
3. **并发翻倍后每步下限只涨了几毫秒**：解码仍然带宽受限，加并发是划算的——但前提是 KV 池装得下，而且 `max_num_seqs` 没把它提前卡住。

一个常见的调参前后对比（**示意**）：

| 动作 | 预期方向 | 要观察什么 | 风险 |
| --- | --- | --- | --- |
| 开 `--enable-prefix-caching` | 共享前缀的 TTFT 下降 | prefix cache 命中率 | 请求间前缀不同则无收益甚至多占显存 |
| `--max-model-len` 从 128K 降到 16K | 并发上升、抢占减少 | waiting 队列、抢占次数 | 超过业务上限的请求被拒 |
| `--kv-cache-dtype fp8` | KV 池容量约翻倍 | TPOT 是否反而涨（量化开销） | 精度下降、需校准 scale |
| `--max-num-batched-tokens` 2048 → 8192 | 预填充吞吐上升、TTFT 下降 | TPOT 是否被长 prefill 拖高 | 解码延迟变差；A100 上反而变慢 |
| `--enforce-eager` 关掉 | 每步固定开销下降 | `cudagraph_stats` | 图捕获吃显存、首次请求慢 |

每一行都要单独一次实验，并且重测时固定负载与客户端并发；一次改两个参数的对比不成立。

## 常见陷阱

- **客户端先撞上限**：`--max-concurrency` 太小、`--request-rate` 太低（或 `inf` 一次性发完），测的是客户端不是服务端。
- **`--ignore-eos` 忘了加**：输出长度不可控，吞吐和 TPOT 都不可比。
- **只测一次、只看均值**：均值会把尖峰抹平；两次重复就能暴露噪声。
- **把 `--enforce-eager` 当成「关掉图更快」**：CUDA graph 的收益在于消除每步的算子启动开销，关掉它只会让每步更慢；它只适合调试。
- **拿 `--gpu-memory-utilization 0.9` 当固定口诀**：新版默认已经是「按实测空闲内存」定 KV（1.0），降它只是把 KV 池变小。
- **用吞吐当唯一指标**：没设 goodput 时，超过 SLO 的那部分吞吐不算数。

## 下一步

这些参数在每步里具体对应哪段代码，见 [源码走读：一次 generate 的调用链]({{base}}/project/llm-inference/vllm-codewalk/)；roofline 与数字的估算方法见 [Roofline]({{base}}/project/llm-inference/roofline/)；指标的完整定义与 SLA 设计见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)。基准测试的方法论与更多基准工具，在这一组之外的 [怎么测才可信]({{base}}/project/llm-inference/benchmarking/) 展开。
