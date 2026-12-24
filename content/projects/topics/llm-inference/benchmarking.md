---
title: 怎么测才可信：基准工具与常见陷阱
summary: 同一模型同一张卡，两个人报出的吞吐能差两倍，多数时候不是谁测错了，而是口径不同：工具默认怎么发压、输入输出长度怎么分布、并发卡在客户端还是服务端、预热到哪一层、SLO 怎么算。这一页把 vllm bench 的默认值对着源码逐条核过，再给出一份别人照着敲就能复现的方案。
points:
  - 常见基准工具各自测什么
  - 输入输出长度分布如何决定结果
  - 预热、并发、批大小的陷阱
  - 可复现的测试方案
src: "[vLLM 基准文档](https://github.com/vllm-project/vllm/blob/main/docs/benchmarking/cli.md) · [serve 基准源码](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) · [数据集默认值](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/datasets/datasets.py) · [LLMPerf](https://github.com/ray-project/llmperf) · [GuideLLM](https://github.com/vllm-project/guidellm) · [DistServe（goodput）](https://arxiv.org/abs/2401.09670)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [llm-inference/metrics, llm-inference/roofline, llm-inference/serving, llm-inference/vllm-perf, inference-deployment/acceptance, inference-deployment/rollout, llm-inference/kv-advanced, inference-deployment/case-studies]
tags: [基准测试, vllm bench, 可复现, goodput, 长度分布, 预热]
---

## 先立规矩：什么算一份可信的基准

TTFT、TPOT、ITL、E2EL、吞吐与 goodput 的定义在 [指标与度量]({{base}}/project/llm-inference/metrics/) 里讲过，`vllm bench` 的日常用法在 [性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/) 里给过。这一页只回答一个问题：**怎么测，数字才经得起别人复算**。

同一张 H100、同一个 FP8 模型，两份报告给出 800 tok/s 和 2400 tok/s 都可能是真的：一份用 `--request-rate inf` 把 1000 条请求在 0 时刻全部发出，测的是峰值吞吐；另一份用固定并发模拟网关限流，测的是稳态；一份输入固定 1024、输出固定 128，另一份跑 ShareGPT 的长尾；一份在刚启动的 server 上跑第一轮（要付编译与图捕获），另一份预热过。**口径不同，数字就没有可比性**——这不叫谁测错了，而叫基准报告没把口径写全。

一份最低限度的可复现报告要写清七项：vLLM 版本与服务端启动参数（`max_num_seqs`、`max_num_batched_tokens`、`gpu_memory_utilization`、KV 池大小）、模型与量化、并行配置（TP/DP/EP，见 [分布式并行]({{base}}/project/llm-inference/parallelism/)）、数据集与长度分布、发压方式（到达率、并发上限、是否爬坡）、预热与缓存状态（`--seed`、是否重启、是否开 `--num-warmups`）、SLO 与失败计数。少任何一项，别人复算时只能猜。

{{fig:benchmarking-tools|六类工具与它们各自回答的问题。左边是命令，中间是发压口径，右边是能回答什么问题、要注意什么。}}

## 工具地图：先问「要回答什么问题」

| 工具 | 测什么 | 关键默认值 / 发压口径 | 注意点 |
| --- | --- | --- | --- |
| `vllm bench serve` | 在线：TTFT、TPOT、ITL、E2EL、吞吐、goodput | `--request-rate inf`、`--burstiness 1.0`、`--max-concurrency` 无上限、`--num-warmups 0`、`--seed 0`、`--dataset-name random`、`--num-prompts 1000`、`--metric-percentiles 99` | `inf` 是突发不是稳态；重复跑会命中上一轮的前缀缓存 |
| `vllm bench latency` | 单批端到端延迟，不起 server | `--batch-size 8`（`vllm/benchmarks/latency.py:37`） | 不含排队、网络与连续批处理 |
| `vllm bench throughput` | 离线吞吐（LLM 生成循环） | `--num-prompts 1000`（`vllm/benchmarks/throughput.py:852`） | 请求一次给完，没有到达过程，也没 SLO |
| `vllm bench startup` | 引擎构造；加 `--serve-cmd` 后量新 server 到首个 token | 默认只量 engine construction；`--serve-cmd` 见 `vllm/benchmarks/startup.py:457` | 冷启动用空缓存；`--server-ready-timeout` 默认 1800 秒 |
| `vllm bench sweep serve` | 多配置扫描 | 每个配置重启 server，顺带清缓存 | 适合做参数对比，不适合模拟长稳 |
| `LLMPerf` | 跨供应商 API 的 ITL 与生成吞吐 | `--num-concurrent-requests` 固定并发，长度用均值 / 标准差 | 统一用 LlamaTokenizer 计 token，便于横评 |
| `genai-perf` | TTFT、time to second token、ITL、吞吐 | `--concurrency` 或 `--request-rate`、`--measurement-interval`、`--warmup-request-count 0` | 官方文档已标注正被 AIPerf 取代 |
| `GuideLLM` | 生产 server 的压测与报告 | 文档推荐入口（`docs/benchmarking/cli.md:10`） | 数据集加载、请求格式与负载模式更灵活 |

`vllm bench serve` 是主力在线压测，它的行为几乎全由默认值决定（都出自 `vllm/benchmarks/serve.py`）：`--endpoint` 默认 `/v1/completions`（:1800-1803），`--request-rate` 默认 `inf`（:1882-1886，inf 表示 0 时刻全部发出），`--burstiness` 默认 1.0（:1891-1897），`--max-concurrency` 默认 None（:1815-1826），`--num-warmups` 默认 0（:1917-1923），`--ignore-eos` 默认关（:1971-1975），`--percentile-metrics` 未指定时对生成模型报 `ttft,tpot,itl`（:1987-1993），`--metric-percentiles` 默认 `99`（:1998-2003），`--temperature` 默认 None（:2046-2049，交给服务端默认采样）。指标怎么算也有源码可查：`vllm/benchmarks/lib/utils.py:146-161` 的 `summarize_latencies_ms` 用 `np.mean`、`np.median` 与 `np.percentile`，`compute_tpot` 是 `(latency - ttft) / (output_len - 1)`，`output_len <= 1` 时返回 `None`。也就是说，仓库默认只给「平均值 + P99」——平均值会藏住长尾，单一 P99 又看不出分布形状。

顶层 `benchmarks/benchmark_serving.py` **已经废弃**：它现在只打印 `DEPRECATED: This script has been moved to the vLLM CLI` 然后 `exit(1)`（`benchmarks/benchmark_serving.py:6-17`），同一功能改走 `vllm bench serve`（`vllm/benchmarks/serve.py`）。如果一份报告里还写着 `python benchmarks/benchmark_serving.py`，先问清它跑的是哪个版本。

`LLMPerf`（ray-project）是横评外部 API 的老工具：`--mean-input-tokens/--stddev-input-tokens/--mean-output-tokens/--stddev-output-tokens` 控制长度分布，`--num-concurrent-requests` 固定并发，`--max-num-completed-requests` 收尾；它统一用 LlamaTokenizer 计数，所以跨供应商的 token 吞吐能放在一起比。`genai-perf` 报 TTFT、time to second token、ITL 与吞吐，`--concurrency` 或 `--request-rate` 发压、`--warmup-request-count` 默认 0、`--synthetic-input-tokens-mean/stddev` 与 `--output-tokens-mean/stddev` 给合成长度，官方文档已标注它正被 AIPerf 取代。至于 `vllm bench sweep serve` 和 `GuideLLM`，文档给的分工是：前者做多配置扫描（每个配置重启 server，自然清掉缓存），后者做生产 server 的压测与自动报告（`docs/benchmarking/cli.md:10`、`:196-202`）。

## 长度分布：最容易被省略的一格

{{fig:benchmarking-length-dist|固定长度与对数正态（均值 128、CV 0.8）的输出长度 CDF：同均值下 P99 从 128 变成约 513。右侧列了 KV 占用放大与几个非默认参数。}}

`random` 数据集的默认值在 `vllm/benchmarks/datasets/datasets.py`：`DEFAULT_NUM_PROMPTS = 1000`（:70），`RandomDataset.DEFAULT_INPUT_LEN = 1024`、`DEFAULT_OUTPUT_LEN = 128`、`DEFAULT_RANGE_RATIO = 0.0`（:654-656）；命令行这一侧，`--dataset-name` 默认 `random`（:1651-1653）、`--seed` 默认 0（:1639-1642）、`--num-prompts` 默认 1000（:1645-1647）、`--random-range-ratio` 默认 `0.0`（:1959-1963）、`--random-prefix-len` 默认 0（:1968-1978）。

于是不改参数时，每一条请求长度完全一样。`--random-range-ratio` 是个范围比：单个浮点数同时作用于输入与输出，也可以写成 JSON 字典分别设输入、输出（:1959-1963）；`--random-prefix-len` 给每条请求加一段相同前缀——这正好是前缀缓存实验的入口（机制见 [前缀缓存]({{base}}/project/llm-inference/prefix-caching/)）。

固定长度为什么危险：解码的每一步由批里最长的请求决定，长尾请求把批的存活时间拉长，后续请求的 TPOT 跟着变差；KV 占用按 L·(L+1)/2 随单条长度累积，同均值、CV 0.8 的对数正态会把这一项放大约 1+CV² = 1.64 倍（文末代码块复算）。固定长度只适合做上限测试与回归对比，不适合冒充在线负载。

`ShareGPT` 是最好的替代需要时的默认选择：它先过滤掉不足两轮的对话（`datasets.py:1397-1401`），再取每条对话的前两轮当 prompt / completion（`datasets.py:1424-1427`），并用 `--sharegpt-output-len` 允许覆盖输出长度（`datasets.py:1741-1745`）。代价是它带真实长尾的同时也带真实噪声——同一数据集的不同子集、不同 tokenizer 版本都会让长度漂移，所以报告里要固定 `--seed` 与数据集路径。还有 `hf` 与 `random-mm` 等其它选项（:1651-1660），以及用真实 trace 重放的能力（`--dataset-name timed_trace` 默认启用 self-timed，见 `serve.py:1978-1986`）。

最后一个常被忽略的开关：`--ignore-eos` 默认**关**（`serve.py:1971-1975`）。这意味着输出长度由模型何时吐出 EOS 决定，`--output-len` 只是上限；要严格固定生成长度（比如测 TPOT 的平台期）才打开它，代价是与真实流式场景脱节。

## 开环、闭环与三个必须对得上的数

{{fig:benchmarking-triangle|客户端并发、到达率与服务端容量三者的关系：N = λ×L 是硬约束，客户端并发上限会替服务端藏住排队。}}

两种发压方式要先分清。**开环**：给有限的 `--request-rate`，配合 `--burstiness` 决定到达间隔分布——文档给的公式是 Gamma 到达、形状参数为 `burstiness`、变异系数 CV = 1/√b（`docs/benchmarking/cli.md:858-865`：0.1 很突发、1.0 是泊松、5.0 近似等间隔）。**闭环**：用 `--max-concurrency` 限并发。默认 `--request-rate inf`，此时 `--burstiness` 不生效（`cli.md:889`）——这就是开头 2400 tok/s 的来源：它测的是突发上限，不是稳态吞吐。

Little 定律把三个数锁在一起：在途请求数 N = λ·L。例：目标 20 req/s、平均端到端 2 秒，需要 40 个在途请求；如果客户端只放 16 个并发，实际速率最多 8 req/s，只有目标的 40%。`serve.py:1815-1826` 的帮助原文写得很直白：两者同时用时，实际请求速率可能低于 `--request-rate`。

服务端也有两个上限。`max_num_seqs` 是每个 DP rank 的调度上限（细节见 [调度器]({{base}}/project/llm-inference/scheduler/)）；KV 池给出的上限是 `kv_cache_size ÷ max_model_len`，`cli.md:896-904` 的启动日志示例是 15,728,640 token，按 8192 的 `max_model_len` 算出 1920 个满长请求，同一段还建议容量规划时把 `--max-concurrency` 设到该上限的 80%–90%。

要找饱和点就用爬坡：`--ramp-up-strategy` 支持 `linear` 与 `exponential`（`serve.py:2104-2112`），配 `--ramp-up-start-rps` / `--ramp-up-end-rps`，对应文档的「Maximum Throughput」用法（`cli.md:800-815`）：在延迟预算下找能扛住的最大速率。

把 SLO 写进命令里的是 `--goodput`（`serve.py:2007-2019`）：接受 `ttft`、`tpot`、`e2el` 三个键，单位毫秒（`serve.py:742-755` 按毫秒转秒比较），`output_len <= 1` 时 TPOT 按 0 处理（:728）。goodput 的定义出自 DistServe（[arXiv 2401.09670](https://arxiv.org/abs/2401.09670)），也是 `serve.py:2013-2017` 帮助里点名的那篇。SLO 怎么定、准入怎么配合，见 [服务化：路由、负载均衡、SLO 与弹性伸缩]({{base}}/project/llm-inference/serving/)。

## 预热、缓存与干扰：四层「热」

{{fig:benchmarking-warmup|同一组参数，四次运行可以给出四个吞吐：冷进程、引擎就绪、复用前缀缓存、干净基线。}}

- **冷进程**：首次请求要付 `torch.compile`、JIT、FlashInfer autotuning 与 CUDA graph 捕获。这些阶段在 `vllm bench startup` 的分阶段拆解里逐项可见（`cli.md:1722-1735`：device init、weight loading、torch.compile、JIT warmup、FlashInfer autotuning、CUDA graph capture）。
- **缓存复用**：官方明确警告（`docs/benchmarking/cli.md:196-202`），对同一个 server 重复跑 `vllm bench serve` 会命中上一轮留下来的前缀缓存、把吞吐抬高，而 `--seed` 默认就是 0，挡不住；缓存命中也可以来自本轮内部的公共前缀。要干净基线就换 `--seed`、重启 server，或者用 `vllm bench sweep serve`（`cli.md:202`：它在两次运行之间重置服务端缓存）。
- **预热请求**：`--num-warmups` 默认 0（`serve.py:1917-1923`）。打开后每个预热请求都带唯一的 `cache_salt`（`serve.py:116-126` 复制请求并换成新 salt，让它既打不中前缀缓存、也不会把缓存热起来），预热与探针都不计入统计（`cli.md:209-211`）。
- **启动计时**：`vllm bench startup` 用两只钟——一只停在首次 `/health` 成功，一只停在首个流式完成的第一个非空 token；冷启动使用空的 `VLLM_CACHE_ROOT`、TorchInductor 与 Triton 缓存，warmup 与 warm 复用调用者的缓存（`cli.md:1691-1718`），`--server-ready-timeout` 默认 1800 秒。冷启动本身对部署的影响见 [服务化：路由、负载均衡、SLO 与弹性伸缩]({{base}}/project/llm-inference/serving/)。
- **干扰探针**：`--probe-request-rate` 默认 0.0，设正数后会以该速率发单 token 的小探针，**绕过 `--max-concurrency`**，单独报告它们的延迟（`serve.py:1903-1910`）——这是测「主负载把无关请求卡了多久」的正确工具，比只报平均 TPOT 有信息量得多。
- **批大小陷阱**：`vllm bench latency` 的 `--batch-size` 默认 8（`vllm/benchmarks/latency.py:37`），它测的静态单批与在线连续批不是一回事；离线 `vllm bench throughput` 的批是满的，也没有到达过程。

## 一份可以照抄的测试方案

| 报告字段 | 填什么 | 为什么必须写 |
| --- | --- | --- |
| 环境 | vLLM 版本、模型与量化、TP/DP/EP、KV 池大小 | 同一命令换配置就不成立 |
| 负载 | 数据集与路径、长度分布（P50 与 P99）、到达率或并发、爬坡策略 | 决定尾延迟与 KV 压力 |
| 预热 | 冷 / 热、`--num-warmups`、`--seed`、是否重启 | 缓存与编译会抬高吞吐 |
| 结果 | TTFT / TPOT / ITL / E2EL 的 P50 与 P99、吞吐、goodput、失败计数 | 平均值会藏住长尾 |
| 复算 | 完整命令与 `--save-result` 的 JSON（需要逐请求时加 `--save-detailed`） | 别人照着敲能得到同一量级 |

```bash
# 1) 冷启动与分阶段：冷缓存下起一个新 server，量到首个 token
vllm bench startup --serve-cmd 'vllm serve <model> --port 8100' \
  --num-iters-cold 1 --num-iters-warmup 1 --num-iters-warm 3 \
  --output-json startup.json

# 2) 稳态在线：开环、真实长尾、固定 seed、带 SLO 的 goodput
vllm bench serve --model <model> --dataset-name sharegpt \
  --num-prompts 1000 --seed 0 \
  --request-rate 20 --burstiness 1.0 \
  --goodput ttft:500 tpot:30 e2el:3000 \
  --metric-percentiles 50,90,99 \
  --save-result --save-detailed --label s

# 3) 换网关口径：客观并发上限 + 干扰探针 + 预热请求
vllm bench serve --model <model> --dataset-name random \
  --input-len 1024 --output-len 128 --random-range-ratio 0.5 \
  --max-concurrency 16 --probe-request-rate 1.0 \
  --num-warmups 8 --save-result --label gw
```

三段命令各回答一个问题：第一段是冷启动与各阶段耗时；第二段是开环下的稳态吞吐与达标率；第三段是「网关只放 16 个并发时」的客户端视角，并用探针看主负载对无关请求的干扰。跑完要连着启动参数一起存：vLLM 的启动日志会打印 KV 池 token 数与「Maximum concurrency for ... tokens per request」，两个数正好用来对账第三段的并发是否落在服务端容量之内。

## 复算：长度分布与并发

下面这段代码只用标准库，手算两件事：同均值、CV 0.8 的对数正态在样本上把 P99 和 KV 占用放大成什么样；以及 Little 定律给出的客户端并发缺口。图上标的数字就是这组参数（均值 128、CV 0.8、seed 0）。

```python
import math
import random
import statistics

CV, MEAN, N, SEED = 0.8, 128.0, 20000, 0
rng = random.Random(SEED)
s2 = math.log(1 + CV * CV)
mu, sd = math.log(MEAN) - s2 / 2, math.sqrt(s2)
lens = sorted(max(1, round(rng.lognormvariate(mu, sd))) for _ in range(N))
p50 = lens[N // 2]
p99 = lens[int(0.99 * N) - 1]
amp = statistics.fmean(L * (L + 1) / 2 for L in lens) / (MEAN * (MEAN + 1) / 2)
print(f'样本均值 {statistics.fmean(lens):.1f}，中位数 {p50}，P99 {p99}')
print(f'解析 P99 = exp(mu + 2.326*sd) = {math.exp(mu + 2.326 * sd):.0f}')
print(f'KV 占用放大（样本 / 固定 128）= {amp:.2f}倍；解析 1+CV^2 = {1 + CV * CV:.2f}倍')

lam, lat, cap = 20.0, 2.0, 16
need = lam * lat
print(f'目标 {lam:g} req/s、平均端到端 {lat:g} s 时，在途请求数 N = {need:g}')
print(f'客户端并发上限 {cap} 时，实际速率最多 {cap / lat:g} req/s，只有目标的 {cap / lat / lam:.0%}')

kv, maxlen = 15_728_640, 8192
print(f'KV 池 {kv:,} token 除以 max_model_len {maxlen:,} = {kv // maxlen} 个满长请求')
```
```output
样本均值 128.2，中位数 100，P99 510
解析 P99 = exp(mu + 2.326*sd) = 513
KV 占用放大（样本 / 固定 128）= 1.63倍；解析 1+CV^2 = 1.64倍
目标 20 req/s、平均端到端 2 s 时，在途请求数 N = 40
客户端并发上限 16 时，实际速率最多 8 req/s，只有目标的 40%
KV 池 15,728,640 token 除以 max_model_len 8,192 = 1920 个满长请求
```

输出里样本的 P99 落在 510 附近、解析值是 513，KV 放大在样本上是 1.63 倍、解析值是 1.64 倍——样本与解析对得上，说明图上那两个数是可复算的，不是估出来的。第三组数字（15,728,640 与 8192 得出 1920）直接取自 `docs/benchmarking/cli.md:896-904` 的启动日志示例。

## 小结

- **先写口径，再报数字**：到达率、并发、长度分布、预热、SLO 五样缺一不可；能照抄的命令比一句「吞吐 2400 tok/s」有用得多。
- **默认值最容易骗人**：`--request-rate inf` 是突发、`--random-range-ratio 0.0` 是等长、`--seed 0` 加同一 server 会复用前缀缓存、`--num-warmups 0` 不预热、`--ignore-eos` 关着长度由模型决定。
- **数字要能复算**：图上每个数都给出参数与解析式，文末代码块能重跑；指标定义回 [指标与度量]({{base}}/project/llm-inference/metrics/)，参数与定位顺序回 [性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/)，SLO、准入与弹性伸缩回 [服务化]({{base}}/project/llm-inference/serving/)，KV 池与算力上限回 [Roofline 与性能模型]({{base}}/project/llm-inference/roofline/)。
