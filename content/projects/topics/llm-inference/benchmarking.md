---
title: 怎么测才可信：基准工具与常见陷阱
summary: 同样的平均输出长度，为何生成时的累计 KV 负担会不同？用长度分布和客户端积压两个反例，核对压测的输入、实际发送速率、缓存状态与有效吞吐。
points:
  - 常见基准工具各自测什么
  - 输入输出长度分布如何决定结果
  - 预热、并发、批大小的陷阱
  - 可复现的测试方案
src: "[vLLM 基准文档](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/benchmarking/cli.md) · [serve 基准源码](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/serve.py) · [数据集默认值](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/datasets/datasets.py) · [LLMPerf](https://github.com/ray-project/llmperf) · [GuideLLM](https://github.com/vllm-project/guidellm) · [DistServe（goodput）](https://arxiv.org/abs/2401.09670) · [vLLM bench serve 参数与回退条件](https://docs.vllm.ai/en/v0.35.0/cli/bench/serve/) · [启动验证流程](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/startup.py)"
verified: 2026-12-27
updated: 2026-12-27
math: true
ran: Python 3.12.16
see_also: [llm-inference/metrics, llm-inference/roofline, llm-inference/serving, llm-inference/vllm-perf, inference-deployment/acceptance, inference-deployment/rollout, llm-inference/kv-advanced, inference-deployment/case-studies]
tags: [基准测试, vllm bench, 可复现, goodput, 长度分布, 预热]
---

## 先立规矩：什么算一份可信的基准

TTFT、TPOT、ITL、E2EL、吞吐与 goodput 的定义在 [指标与度量]({{base}}/project/llm-inference/metrics/) 里讲过，`vllm bench` 的日常用法在 [性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/) 里给过。这一页只回答一个问题：**怎么测，数字才经得起别人复算**。

同一个模型，一份报告用 `--request-rate inf` 让客户端尽快发完 1000 条请求，另一份模拟网关只放行 16 个并发。即使它们的 token/s 相同，排队位置和用户看到的等待时间也可能完全不同。以下按 vLLM v0.35.0 核对参数与实现。文中样例只在本机复算过长度分布和排队模型，未实测 GPU 吞吐。

一份最低限度的可复现报告要写清七项：vLLM 版本与服务端启动参数（`max_num_seqs`、`max_num_batched_tokens`、`gpu_memory_utilization`、KV 池大小）、模型与量化、并行配置（TP/DP/EP，见 [分布式并行]({{base}}/project/llm-inference/parallelism/)）、数据集与长度分布、发压方式（到达率、并发上限、是否爬坡）、预热与缓存状态（`--seed`、是否重启、是否开 `--num-warmups`）、SLO 与失败计数。少任何一项，别人复算时只能猜。

{{fig:benchmarking-tools|六种测试入口与它们各自回答的问题。左边是命令，中间是发压口径，右边是能回答什么问题、要注意什么。}}

## 工具地图：先问「要回答什么问题」

| 工具 | 测什么 | 关键默认值 / 发压口径 | 注意点 |
| --- | --- | --- | --- |
| `vllm bench serve` | 在线服务 | 默认 `--request-rate inf`、无并发上限、随机数据 1000 条、`--seed 0` | 无额外间隔的突发，未必进入稳态 |
| `vllm bench latency` | 静态单批延迟 | 默认 `--batch-size 8` | 不含线上排队与网络 |
| `vllm bench throughput` | 离线吞吐 | 默认 `--num-prompts 1000` | 一次提交，无在线到达过程 |
| `vllm bench startup` | 引擎构造或完整服务启动 | 传 `--serve-cmd` 时另起服务，默认允许 1800 秒就绪 | 记录首次就绪与首次非空流式文本，不能等同于热服务的 TTFT |
| `vllm bench sweep serve` | 多组配置对比 | 运行间重置服务端缓存 | 保留每组配置和重置记录 |
| `GuideLLM` | 生产服务负载与报告 | 可配数据集、请求格式与负载模式 | 横向比较时统一分词器、计时边界与失败分母 |

生成测试默认走 `/v1/completions`，分位指标是 `ttft,tpot,itl`，默认请求的分位点只有 99，另有均值和中位数。要查慢请求具体慢在哪里，同时打开 `e2el` 和逐请求明细。ITL 按流事件间隔汇总，长回答通常贡献更多样本。切到聊天接口后还要对齐模板、首事件的含义与实际输入长度，不能只换 URL。

有并发上限时可报 `client_queue_time`，再加有限的 `--request-rate` 才有 `e2el_including_client_queue` 分位结果。这里加回的是基准器记录的到达至发出间隔。发压机自身跟不上预定计划造成的更早延误，仍要另存计划时刻才能定位。

## 长度分布：最容易被省略的一格

{{fig:benchmarking-length-dist|固定长度与对数正态（均值 128、CV 0.8）的输出长度 CDF：同均值下 P99 从 128 变成约 513。右侧列出累计生成位置的变化和几种长度分布的配置。}}

默认 `random` 数据集的目标输入长 1024、目标输出长 128、`--random-range-ratio 0.0`、`--random-prefix-len 0`。固定的是采样目标。重分词、特殊 token、提前停止都可能让服务实际处理的长度偏离目标。

`--random-range-ratio` 可传单个浮点数，也能用 JSON 字典分别设输入与输出范围。`--random-prefix-len` 用于构造共享开头，便于做[前缀缓存]({{base}}/project/llm-inference/prefix-caching/)对照。测完要核对服务端记录的实际匹配块数。

对**静态批次**，要等最长的回答完成才能结束整批。连续批处理中，短回答可以先释放槽位，新请求也可以加入，整批不再有固定的终止时刻。长回答仍会更久地持有 KV。这里有两个容易混淆的量：

- **瞬时占用**看同一时刻还保留多少位置。单请求保留全部历史，输入长 $P$、输出到第 $j$ 个位置，按每次生成后预留当前位置的简化模型，共计 $P+j$ 个位置。
- **累计占用**是在每一步把这些位置数加起来。输出长 $L$ 时总计 $PL+L(L+1)/2$，单位是位置乘步。若每步时长不同，估算位置乘秒还要逐步乘以实际驻留时间。

先忽略提示词，设 $L$ 的均值为 $m$、变异系数为 $c$。由 $E[L^2]=m^2(1+c^2)$ 得到，相对固定长度 $m$，累计项的倍率是 $1+c^2m/(m+1)$。取 $m=128,c=0.8$，得到约 1.635。若再把固定的 2048 token 提示词计入，倍率降到约 1.019。**两者均不能直接解释为峰值显存倍率**。若长输入往往也对应长输出，需从配对记录计算 $E[PL]$，只保留两列平均值会丢掉相关性。

`ShareGPT` 采样器取本地 JSON 数组中每个条目 `conversations` 的前两条消息，读取各自的 `value`，按长度规则筛选。默认用第二条消息的分词长度确定生成预算，可用 `--sharegpt-output-len` 覆盖。这并未重放整段多轮对话。报告中保存输入文件的版本、分词器快照、种子、过滤后条数与重复样本数。

`--ignore-eos` 默认关闭。模型可以提前结束，因此不要拿目标输出长代替服务实际生成量。打开后可减少 EOS 对等长测试的影响，代价是偏离真实停止行为。

## 开环、闭环与三个必须对得上的数

{{fig:benchmarking-triangle|对齐统计窗口后，用实际吞吐和平均响应时间反推平均在途量。客户端上限与服务端调度上限约束不同的边界。}}

开环按计划时刻安排请求，闭环在上一个完成后才补位。有限固定速率模式先用 Gamma 分布采样间隔，再按目标总时长归一化。形状参数 `--burstiness` 为 1 时原始间隔服从指数分布，小于 1 更突发，大于 1 更均匀。并发封顶时，实际发出过程还会被截流。

Little 定律适用于同一边界下的稳态均值。要实际完成 20 req/s，若从发出到完成平均 2 秒，平均在途量为 40。客户端上限为 16 且发送后耗时仍为 2 秒时，最多约 8 req/s。若限流后排队减少，响应变快，这个上界也要重算。

`max_num_seqs` 约束每个 DP rank 单步可调度的序列数，见[调度器]({{base}}/project/llm-inference/scheduler/)。在普通全注意力、无共享、整块对齐的例子中，KV 池有 15,728,640 个位置，每条占满 8192 个位置时可容纳 1920 条。短请求可能占用更少，混合注意力模型的各层缓存约束也不同。这个容量不能直接拿来设客户端并发，更不能当作持续达标的并发。

找饱和点可配 `--ramp-up-strategy linear`、`--ramp-up-start-rps` 和 `--ramp-up-end-rps`。爬坡时去掉有限的 `--request-rate`，否则该版本会拒绝运行。找到疑似拐点，再单独复跑几个恒定速率，检查每个窗口的完成量、积压与超时。

`--goodput` 只接受 `ttft`、`tpot`、`e2el` 三种毫秒门槛。每个请求需成功且满足全部门槛，输出不超过一个 token 时 TPOT 在这里按 0 处理。工具报的是达标请求数除以测量秒数。若按 [DistServe](https://arxiv.org/abs/2401.09670) 的思路寻找满足指定达标比例的最大服务速率，还要逐档核对达标比例和稳定性，单次运行的 `request_goodput` 给不出这个最大值。

### 四条时间戳就能发现的假稳态

假设每 50 ms 计划发一条，客户端只允许两条在途，服务端收到请求后固定 200 ms 返回。下方按毫秒重放八条请求，服务端没有额外排队。分别从计划时刻和实际发出时刻开始计时。

```python
from heapq import heappop, heappush

free = [0, 0]
for planned in range(0, 400, 50):
    sent = max(planned, heappop(free))
    done = sent + 200
    heappush(free, done)
    print(planned, sent, done - sent, done - planned)
```

```output
0 0 200 200
50 50 200 200
100 200 200 300
150 250 200 300
200 400 200 400
250 450 200 400
300 600 200 500
350 650 200 500
```

四列依次是计划时刻、实际发送、发送后等待和计划后总等待。最后一条从计划到真正发送积压了 300 ms。只看第三列，所有请求的延迟都是 200 ms；按第四列，最后一条已经等了 500 ms。若并发限制属于真实网关，这段等待应算入用户体验。若限制来自压测机，则先扩大发压能力，否则还没有测到目标负载。

复查原始记录时，用同一个单调时钟采集这三个事件。分窗口核对计划到达数、已发送数、收到终态数，保留未发出与未完成的原因。压测结束时别把仍在客户端排队的请求从分母里删掉。

## 预热、缓存与干扰：四层「热」

{{fig:benchmarking-warmup|同一组参数，四次运行可以给出四个吞吐：冷进程、引擎就绪、复用前缀缓存、干净基线。}}

- **冷进程**。加载、编译、JIT 和图捕获可能在服务就绪前完成，也可能在某些输入形状第一次出现时触发。分开记录进程启动、就绪与首个业务请求。
- **缓存复用**。相同 seed 在同一服务上跑两遍，第二轮可能命中上一轮的 KV。更换 seed 仍可能有公共前缀，比较配置时保持数据相同并明确重置服务或缓存。
- **预热请求**。`--num-warmups` 默认 0。指定后优先使用唯一的 `cache_salt`。若没有一次成功且服务端返回 400 或 422 拒绝，可回退到不带 salt 的请求。核对回退日志与缓存命中率。
- **启动计时**。`bench startup --serve-cmd` 会启动新进程，记录就绪和首段非空文本，并检查多轮输出一致性。冷轮隔离相关编译缓存，不能保证清掉操作系统文件页缓存。部署影响见[服务化]({{base}}/project/llm-inference/serving/)。
- **干扰探针**。`--probe-request-rate 1` 通过独立连接发短请求，绕过主负载并发上限。源码先等待返回，再休眠 1 秒。若每次耗时 250 ms，持续速率约为 0.8 次/秒。拥塞时探针会主动降频，不能据此声称每秒都有一个观测点。

## 一份可以照抄的测试方案

| 报告字段 | 填什么 | 为什么必须写 |
| --- | --- | --- |
| 环境 | vLLM 版本、模型与量化、TP/DP/EP、KV 池大小 | 同一命令换配置就不成立 |
| 负载 | 数据集与路径、长度分布（P50 与 P99）、到达率或并发、爬坡策略 | 决定尾延迟与 KV 压力 |
| 预热 | 冷 / 热、`--num-warmups`、`--seed`、是否重启 | 缓存与编译会抬高吞吐 |
| 结果 | TTFT / TPOT / ITL / E2EL 的 P50 与 P99、吞吐、goodput、失败计数 | 平均值会藏住长尾 |
| 复算 | 完整命令与 `--save-result` 的 JSON（需要逐请求时加 `--save-detailed`） | 别人照着敲能得到同一量级 |

先准备完整模型快照 `/models/qwen3-8b`、有使用权限的本地样本 `/data/sharegpt.json` 和资源充足的独占测试机。需要时替换路径与上下文长度。先查版本，确认 8100、8000 两个端口均空闲。第一段结束后，8100 的临时进程也随之退出。

```bash
vllm --version
vllm bench startup \
  --serve-cmd 'vllm serve /models/qwen3-8b --host 127.0.0.1 --port 8100 --max-model-len 16384' \
  --num-iters-cold 1 --num-iters-warmup 1 --num-iters-warm 3 \
  --output-json startup.json
```

在终端 A 单独启动常驻服务，记录启动参数及 KV 池容量。等它就绪后在终端 B 发压。服务别名是 `chat`，客户端须另指明本地分词器。

```bash
vllm serve /models/qwen3-8b --served-model-name chat \
  --host 127.0.0.1 --port 8000 --max-model-len 16384
```

```bash
# B：有到达计划的在线负载，达标吞吐以请求/秒报告
vllm bench serve --model chat --tokenizer /models/qwen3-8b \
  --host 127.0.0.1 --port 8000 \
  --dataset-name sharegpt --dataset-path /data/sharegpt.json \
  --num-prompts 1000 --seed 0 --temperature 0 \
  --request-rate 20 --burstiness 1.0 \
  --goodput ttft:500 tpot:30 e2el:3000 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 \
  --save-result --save-detailed --label open
```

另起一轮，先在终端 A 停掉自己的测试进程并用原命令重启，保持其他流量隔离。终端 B 这次测的是限并发下的干扰。两个方案同时改变了数据与发压过程，无法直接归因。若要测探针本身的开销，只删掉下面的 `--probe-request-rate 1` 再跑一遍。

```bash
vllm bench serve --model chat --tokenizer /models/qwen3-8b \
  --host 127.0.0.1 --port 8000 \
  --dataset-name random --random-input-len 1024 --random-output-len 128 \
  --random-range-ratio 0.5 --num-prompts 1000 --seed 0 --temperature 0 \
  --request-rate 20 --max-concurrency 16 --probe-request-rate 1 \
  --num-warmups 8 --save-result --save-detailed --label gw \
  --percentile-metrics ttft,tpot,itl,e2el,client_queue_time,e2el_including_client_queue \
  --metric-percentiles 50,90,99
```

将两轮的计划量、发送量、完成量、失败量按时段对齐，分别保存结果和服务日志。若客户端队列持续增长，发送后的 TTFT 再短也无法证明能承接全部计划流量。

## 复算：长度分布与并发

下面这段代码只用标准库，手算两件事：同均值、CV 0.8 的对数正态在样本上把 P99 和 累计生成位置放大成什么样；以及 Little 定律给出的客户端并发缺口。图上标的数字就是这组参数（均值 128、CV 0.8、seed 0）。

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
print(f'累计生成位置倍率（样本 / 固定 128）= {amp:.2f}倍；理论 {1 + CV**2 * MEAN/(MEAN+1):.3f}倍')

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
累计生成位置倍率（样本 / 固定 128）= 1.63倍；理论 1.635倍
目标 20 req/s、平均端到端 2 s 时，在途请求数 N = 40
客户端并发上限 16 时，实际速率最多 8 req/s，只有目标的 40%
KV 池 15,728,640 token 除以 max_model_len 8,192 = 1920 个满长请求
```

输出里样本的 P99 落在 510 附近、解析值是 513，累计生成位置在样本上是 1.63 倍、解析值约 1.635 倍——样本与解析对得上，说明图上那两个数是可复算的，不是估出来的。第三组数字（15,728,640 与 8192 得出 1920）直接取自 `docs/benchmarking/cli.md` 的启动日志示例。

## 小结

- **先写口径，再报数字**：到达率、并发、长度分布、预热、SLO 五样缺一不可；能照抄的命令比一句「吞吐 2400 tok/s」有用得多。
- **核对默认值**。`--request-rate inf` 不额外插入发送间隔。随机目标等长不保证输出等长，复用服务时也要留意上一轮的前缀。
- **数字要能复算**：图上每个数都给出参数与解析式，文末代码块能重跑；指标定义回 [指标与度量]({{base}}/project/llm-inference/metrics/)，参数与定位顺序回 [性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/)，SLO、准入与弹性伸缩回 [服务化]({{base}}/project/llm-inference/serving/)，KV 池与算力上限回 [Roofline 与性能模型]({{base}}/project/llm-inference/roofline/)。
