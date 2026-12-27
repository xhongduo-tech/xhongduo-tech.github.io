---
title: 性能调优与基准测试
summary: 用同一批请求区分客户端排队、服务端等待与流式停顿。对照 vLLM v0.35.0 的计时和准入代码，从一条能复跑的命令走到单卡负载预算。
points:
  - 关键启动参数速查与含义
  - benchmark 工具怎么用，指标怎么读
  - 常见瓶颈的定位顺序
  - 调参前后对比的一个完整例子
src: "[serve 基准源码](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/serve.py) · [benchmark 库](https://github.com/vllm-project/vllm/tree/v0.35.0/vllm/benchmarks) · [调度器配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/scheduler.py) · [cache 配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/cache.py) · [DistServe 论文（goodput）](https://arxiv.org/abs/2401.09670) · [流式计时实现](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/lib/endpoint_request_func.py) · [引擎参数](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/engine/arg_utils.py)"
verified: 2026-12-27
updated: 2026-12-27
math: true
ran: Python 3.12.16
see_also: [llm-inference/benchmarking, llm-inference/metrics, llm-inference/quantization, llm-inference/roofline, llm-inference/scheduler, inference-deployment/acceptance, inference-deployment/nvidia-tuning, inference-deployment/nvidia-single]
tags: [基准测试, vllm bench serve, TTFT, TPOT, 调优, goodput]
---

## 先别改参数：你还没复现问题

「线上变慢了」里通常混着三件事：负载变了（输入变长、输出变长、QPS 涨了）、资源变了（别的东西占了显存、卡数缩了）、代码/配置变了（升级、换了镜像、改了量化）。在能重复出同一个现象之前改参数，得到的只会是一串无法归因的对比。

先用相同的输入重放问题，确定用户在等待哪一段，再决定改动。这里把客户端和服务端锁在 vLLM v0.35.0。带宽和延迟数字来自教学假设，命令按该版本参数核对，未在目标加速卡上压测。末尾的容量估算与上面的启动命令使用不同的模型形状。

## benchmark：每个数字是怎么造出来的

沿用[单卡部署]({{base}}/project/inference-deployment/nvidia-single/)的本地服务，地址是 `127.0.0.1:8000`，服务名为 `chat`。在另一终端运行同版本客户端。客户端需要能访问和服务端一致的分词器，下面假设完整快照也在本机。把服务别名误当作本地分词器路径，可能在发出第一条请求之前就失败。

{{fig:vllm-perf-bench-flow|发出请求前先看客户端的到达计划和并发上限。服务实际收到多少条，要再用发出时刻和服务端日志检验。}}

```bash
vllm --version
vllm bench serve --model chat --tokenizer /models/qwen3-8b \
  --host 127.0.0.1 --port 8000 \
  --dataset-name random --random-input-len 1024 --random-output-len 128 \
  --seed 7 --temperature 0 --num-prompts 1000 --num-warmups 8 \
  --request-rate 20 --max-concurrency 128 \
  --percentile-metrics ttft,tpot,itl,e2el,client_queue_time \
  --metric-percentiles 50,95,99 \
  --goodput ttft:2000 tpot:30 \
  --ignore-eos --save-result --save-detailed
```

**负载。** [RandomDataset](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/datasets/datasets.py) 默认目标是输入 1024、输出 128 个词元。`--ignore-eos` 要求后端忽略结束词元，便于对齐输出工作量。它无法消除服务拒绝、其他停止条件和传输失败。核对成功条数与实际长度分布。另跑一轮自然结束的业务请求，检查结论会不会翻转。

**到达过程。** 默认 `--request-rate inf` 不主动在请求之间等待，不能保证所有 HTTP 请求同时上网。给定有限速率且不爬坡时，工具按 Gamma 分布抽间隔，`--burstiness 1` 对应指数间隔，再按整轮目标时间统一缩放。上例计划在约 50 秒内提交一千份工作。客户端并发上限为 128，已满时请求还得等空位。发送计划、真正发送与最后一条完成，是三条不同的时间线。

**预热。** `--num-warmups` 默认 0，设置后会重复首条请求。该版本先给每次预热不同的 `cache_salt`，减少前缀互相命中的影响。若预热均未成功且遇到不接受该字段的响应，工具会尝试去掉盐重发。查警告和前缀命中量，同一服务上重复使用同一随机种子也可能复用上一轮的缓存。

**保存。** 默认生成任务选 TTFT、TPOT、ITL，分位数默认 P99。`--save-detailed` 配合 `--save-result` 保留 `ttfts`、`latencies`、`itls`、`output_lens`、`queue_times`、`errors` 等列表。时间明细以秒计，汇总中带 `_ms` 的字段以毫秒计。这个版本没有逐条 `tpots` 列，需要用下面的公式还原。明细还可能包含生成文本。拿真实样本复测时先约定哪些记录可以保留。

**门槛。** 上例要求成功、首词元不晚于 2000 毫秒且后续平均间隔不超过 30 毫秒。`request_goodput` 是合格数除以整轮秒数。若有 950 条合格且全程花 55 秒，就是 17.27 条/秒，合格比例则是 95%。工具接受的门槛键只有 `ttft`、`tpot`、`e2el`。要限制任意一次长停顿，需从明细另算。

### 四个指标的定义

{{fig:vllm-perf-metrics-formula|以默认 completions 流式请求为例。首段到达、末段到达和每段之间的停顿都在客户端记录。发送前的等待单列。}}

看[流式请求函数](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/lib/endpoint_request_func.py)。`async_request_openai_completions` 从请求函数开始计时。第一个含非空 `choices` 列表的事件给出 TTFT，即使这一段文字为空。后续同类事件的间隔记入 ITL，最后一个同类事件决定这条请求的 latency。若网关把多个词元合并发送，ITL 条数就不等于输出词元数减一。若关心用户看到第一行，还要单独记首次有可见正文的时刻。

[calculate_metrics](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/serve.py) 对输出多于一个词元的成功请求计算

$$\text{TPOT}=\frac{\text{latency}-\text{TTFT}}{\text{输出词元数}-1}$$

少于两个词元时，没有可估计的后续间隔。这些成功请求不参加普通 TPOT 分布，但在检查 goodput 时把该项按零处理。工具还会优先用后端给出的输出计数，缺少时可能重新分词。失败请求不能按零延迟混入分位数。

试一条合成记录。客户端原本打算在第 0 毫秒发出，等到第 300 毫秒才拿到并发名额。第 420、440、540 毫秒分别收到三段，总共六个词元。工具侧 TTFT 为 120 毫秒，TPOT 为 120÷5=24 毫秒，ITL 为 20 和 100 毫秒。按上面的两道门槛可以通过。若要求用户从原计划时刻算起 400 毫秒内看到首段，或任意两段之间不超过 80 毫秒，这条就失败了。

### 样本量：1000 条刚好卡在边上

如果真正落到某个固定阈值外的概率是 1%，独立抽一千条，超阈值的期望数是十。它不保证每轮都能观察到十次。下面算少于十次的概率，并问另一个问题，真实超时概率是千分之一，连发一千条恰好一次也没看到，有多常见？

```python
from math import comb

def below_ten(n, p):
    return sum(comb(n,k)*p**k*(1-p)**(n-k) for k in range(10))

for n, p in [(100, .01), (1000, .01), (1000, .001), (10000, .001)]:
    print(n, p, "期望", n*p, "不到十次", f"{below_ten(n,p):.6%}",
          "一次也没有", f"{(1-p)**n:.6%}")
```
```output
100 0.01 期望 1.0 不到十次 99.999992% 一次也没有 36.603234%
1000 0.01 期望 10.0 不到十次 45.730059% 一次也没有 0.004317%
1000 0.001 期望 1.0 不到十次 99.999989% 一次也没有 36.769542%
10000 0.001 期望 10.0 不到十次 45.786712% 一次也没有 0.004517%
```

千分之一的故障在一千条里完全没出现，概率仍约 37%。上面假定阈值事先给定、请求相互独立。若从同一份样本先求 P99 再数顶端的点，不能套这张表。线上常有一组请求同时卡在同一个实例，复测时应换时段、换随机种子并保留实例分组。

### 另外两个工具

- `vllm bench latency` 默认每批 8 条、输入 32、目标输出 128。它直接跑本地引擎，一次批延迟包含预填充和生成，不能当成单个解码步骤的耗时。
- `vllm bench throughput` 适合比较离线处理同一份任务的速率，不经过相同的 HTTP 排队过程。不要和在线达标吞吐混算。

## 启动参数速查（以源码默认值为准）

{{fig:vllm-perf-param-map|先选一个可验证的假设。一个开关可能同时改变单步工作量、内存峰值和队列长度。}}

| 参数 | 源码里的默认 | 改什么 | 什么时候动它 |
| --- | --- | --- | --- |
| `--max-num-batched-tokens` | 按卡分档（H100 API server 8192） | 每步 token 预算（prefill 分块粒度） | 短请求多、要低 TTFT 时别压太小；长 prompt 阻塞时看它 |
| `--max-num-seqs` | 按卡分档，普通在线 H100 初值 1024 | 每步最多调度的序列数 | 先看每步实际调度量，区别于客户端并发和在途总数 |
| `--gpu-memory-utilization` | 未设时扩展 KV 路径 1.0，其他路径 0.92 | 执行器设备内存预算，含权重与运行时 | 同卡另有进程或额外设备缓冲时复核余量 |
| `--max-model-len` | 由模型配置等推导 | 单条请求输入和输出合计上限 | 明确允许的最长请求，结合实际块数看短请求容量 |
| `--enable-prefix-caching` | 模型支持则默认开 | 共享前缀的 KV 复用 | 多轮对话、共享系统提示时保持开 |
| `--enable-chunked-prefill` | 模型支持则默认开 | 长 prefill 切片混进解码批 | 长 prompt + 短请求混合时是默认正确选择 |
| `--kv-cache-dtype` | `auto`（模型 dtype） | KV 每 token 字节 | 长上下文、显存紧时评估 `fp8` |
| `--enforce-eager` | False | 强制 eager 执行 | 排查捕获和编译路径，比较启动与稳态两项 |
| `--tensor-parallel-size` | 1 | 矩阵切分 + 每层通信 | 单卡放不下才加；别按「加卡一定更快」假设 |

[EngineArgs.get_batch_defaults](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/engine/arg_utils.py) 按检测到的设备内存和设备类型给初值。吞吐模式、显式选项、模型长度以及分块预填充是否启用，都可能改变最终数值。核对服务的有效配置。

{{fig:vllm-perf-batch-defaults|普通在线路径的初值。第二档排除 A100 与计算能力为 12.1 的 GB10 分支。不是所有大显存设备都属于同一档。}}

[CacheConfig](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/cache.py) 的可扩展 KV 路径会先预留地址空间，再按测得的内存情况决定实际提交。即使预算取 1.0，也要扣除权重和运行时占用。若显式指定 `--kv-cache-memory-bytes`，KV 定容改用字节预算。两种控制方式不要重复折算。

[SchedulerConfig](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/scheduler.py) 另有三类容易混淆的限制。

- `--long-prefill-token-threshold` 为 0 时不限制长预填充。按开启分块的普通情形，只有一个请求时没有竞争者。若选择自适应阈值，还会考虑当前预算的公平份额。
- `--max-num-active-seqs` 可以收紧允许进入运行态的请求数，不能大于 `max_num_seqs`。这与客户端允许多少个 HTTP 请求同时发送不同。
- `--max-num-queued-reqs` 在 API 进程统计它路由的在途量，包含等待和运行。`--max-num-queued-tokens` 保守统计还在预填充的请求的完整提示长度，不能按已经计算的进度逐步扣除。达到门槛后可能直接返回 503。

## 瓶颈定位的顺序

{{fig:vllm-perf-bottleneck-order|定位顺序：先用真实负载复现，再判断是 TTFT 还是 TPOT/ITL 超 SLO，然后才进对应的清单——两次判断之前不要动参数。}}

每一层的具体做法：

**第 0 步：把负载固定下来。** 记录输入长度分布、输出长度分布、到达率、并发上限。用 `random` 数据集时至少对齐中位数与 P90，用 `sharegpt` / `hf` 时对齐真实分布。然后先跑一遍基线，**以及一遍重复基线**——两次之间差异大于你要优化的幅度，就说明噪声太大，先加样本量或重复次数。

**第 1 步：看谁先超 SLO。** TTFT 高（首字慢）和 TPOT/ITL 高（后面慢）是两种病，资源也不同：前者是排队 + 预填充（计算 + 显存分配），后者是每步的解码时间（权重 + KV 读取）。

**第 2 步（TTFT 高）：查排队与预填充。**

- 看 `running` 与 `waiting`。队列上涨先核对进入、完成、取消与拒绝速率，再检查序列上限、可用 KV 块和每步计算预算。若只有客户端在排队，服务端看板可能仍很平静。
- 看前缀缓存：`cached tokens / prompt tokens` 高不高？多轮/共享系统提示时，`--enable-prefix-caching` 开没开、block 粒度（默认 64 token）合不合适。
- 看预填充是否被拖长：`--long-prefill-token-threshold` 没设时，一条 32K 的预填充可能占满整个 token 预算，把同批的解码都拖慢。
- 多模态：encoder 缓存命中率与每步 encoder 预算（见 [LoRA、多模态与结构化输出]({{base}}/project/llm-inference/lora-multimodal/)）。
- 量一下单条长 prompt 的预填充时间，和 `roofline` 算出的理论值对比：差很多就去看内核和并行。

**第 3 步（TPOT/ITL 高）：查解码每步。**

- 实际批量有没有吃满？把 `max_num_seqs` 调大后 TPOT 涨了多少，就是「加批还能不能换吞吐」的边际。
- 上下文长度与 KV 读取：平均上下文多长？要不要 KV 量化？
- 抢占：日志里出现抢占（重新排队/换出）时，TPOT 与 ITL 会出现尖峰。**先查显存**（`--max-model-len`、`--kv-cache-dtype`、并发），而不是先查内核。
- 若使用 `--enforce-eager`，先与默认路径做单变量对照。未开启强制 eager 也不保证每种形状都命中图捕获，结合实际执行跟踪确认。
- 改张量并行度会同时改变每卡权重读取、矩阵形状和通信，不能把两次单步耗时的差直接当通信占比。对齐集合通信区间与计算区间，再检查没有被遮住的部分。

**第 4 步：用 profiler 定到算子。**

在隔离的测试进程里启用分析器，先结束原来占用同一张卡的测试作业，确认路径可写。这里选择另一个本机端口。

```bash
vllm serve /models/qwen3-8b --served-model-name chat \
  --host 127.0.0.1 --port 8100 \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"/tmp/vllm-prof","max_iterations":10,"delay_iterations":5}'
```

待服务就绪，把上面的压测命令改为 `--port 8100`，并在同一条命令追加 `--profile`。依照[分析器配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/profiler.py)检查记录窗口。按请求时间找关键的一步，先查设备空档，再看依赖的 CPU 调度、拷贝或集合调用。分析器自身也有开销，最终验收应关闭后重测。

## 一个完整的对照例子（量级估计）

另取一份 32 层、8 个键值头、头宽 128 的稠密模型，共 80 亿参数，权重和 KV 用两字节。单卡读带宽上界取 3.35 TB/s。负载为每秒完成 20 条，每条 1024 个输入词元，恰好生成 128 个词元。假定稳定期的**平均值**是 TTFT 1 秒、每条后续平均间隔 20 毫秒。它们是教学输入，不能拿服务承诺的上限或 P99 替换。

```python
rate, ttft, gap, out = 20, 1.0, .020, 128
tail = (out-1)*gap
print("平均在途", round(rate*(ttft+tail), 1),
      "首词元前", rate*ttft, "首词元后", round(rate*tail, 1))

unit = 2*32*8*128*2
weights, peak = 8_000_000_000*2, 3.35e12
for batch in (32, 64, 128):
    # 另取一个解码步骤的快照，每条都读取 1100 个历史位置
    kv = batch*1100*unit
    ms = 1000*(weights+kv)/peak
    print(batch, "KV GiB", round(kv/2**30, 3),
          "按峰值 ms", round(ms, 2), "按五成 ms", round(ms/.5, 2))
```
```output
平均在途 70.8 首词元前 20.0 首词元后 50.8
32 KV GiB 4.297 按峰值 ms 6.15 按五成 ms 12.31
64 KV GiB 8.594 按峰值 ms 7.53 按五成 ms 15.06
128 KV GiB 17.188 按峰值 ms 10.29 按五成 ms 20.57
```

第一行用 Little 定律。平均在途 70.8 条，其中约 20 条尚未见首词元。即使能准确量出这个平均数，也不能断定某一步有 71 条在解码。首词元前可能还没分配 KV，也可能已经完成了一部分预填充。平均在途量无法给出瞬时内存峰值。

后三行独立假设每步都读一次完整权重和一次给定长度的 KV。128 条时仅把有效带宽改成峰值的一半，单步估算达到 20.57 毫秒，已经越过 20 毫秒。若实测单步为 20 毫秒、峰值估算为 8 毫秒，差的 12 毫秒可能来自同一条内存路径没有跑满，不能直接判给调度。结合实际调度记录、内存流量和算子时间，才能决定下一步测什么。

一个常见的调参前后对比（**示意**）：

| 动作 | 预期方向 | 要观察什么 | 风险 |
| --- | --- | --- | --- |
| 开 `--enable-prefix-caching` | 共享前缀的 TTFT 下降 | prefix cache 命中率 | 请求间前缀不同则无收益甚至多占显存 |
| `--max-model-len` 从 128K 降到 16K | 超长请求不再进入系统 | 固定短请求长度与可用块数，比较实际占用 | 可能只是拒绝更多，短请求吞吐未变 |
| `--kv-cache-dtype fp8` | 原来两字节的 KV 主体变为一字节 | 复核实际块数、TPOT 和精度 | 元数据和其他瓶颈可能抵消收益 |
| `--max-num-batched-tokens` 2048 → 8192 | 预填充吞吐上升、TTFT 下降 | TPOT 是否被长 prefill 拖高 | 解码延迟变差；A100 上反而变慢 |
| `--enforce-eager` 关掉 | 允许使用支持的编译和图捕获路径 | 记录实际命中形状与单步耗时 | 额外显存和预热代价 |

每一行都要单独一次实验，并且重测时固定负载与客户端并发；一次改两个参数的对比不成立。

## 常见陷阱

- **只记录给定到达率。** 从开始时刻和客户端等待重建实际发出的请求，再与服务端接收记录核对。
- **每轮输出量不同。** 报实际完成与生成长度分布。固定长度和自然停止的试验分别解释。
- **热身改变了前缀。** 清点预热的输入、服务是否重启、是否复用了上一轮缓存。保留冷、热两种结果。
- **只看一次 P99。** 多次独立复跑，记录每轮失败和分位数，保留回滚基线。若组间差小于重复噪声，先不作选择。
- **只看成功样本。** 工具的 TPOT 约束无法保证每段都流畅。按原始请求数另报端到端合格比例和未收到正文的数量。

## 下一步

这些参数在每步里具体对应哪段代码，见 [源码走读：一次 generate 的调用链]({{base}}/project/llm-inference/vllm-codewalk/)；roofline 与数字的估算方法见 [Roofline]({{base}}/project/llm-inference/roofline/)；指标的完整定义与 SLA 设计见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)。基准测试的方法论与更多基准工具，在这一组之外的 [怎么测才可信]({{base}}/project/llm-inference/benchmarking/) 展开。
