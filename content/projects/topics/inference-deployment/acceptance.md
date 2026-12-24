---
title: 验收测试：正确性、性能与压测
summary: 验收按「算得对不对 → 快不快且稳不稳 → 真实流量下成不成立」三关走：正确性用输出对齐、精度回归与确定性三条路径，性能用固定口径的 goodput 与带样本量的分位数，压测用开环到达、真实长度分布、预热与探测。这一页给命令、判据写法与可执行的验收清单；阈值一律由 SLO 推出，数字均为示例量级。
points:
  - 正确性怎么验
  - 性能验收的指标与口径
  - 压测模型与工具
src: "[vLLM bench serve 源码](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) · [基准指标实现](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/lib/utils.py) · [批不变推理文档](https://github.com/vllm-project/vllm/blob/main/docs/features/batch_invariance.md) · [批不变基准脚本](https://github.com/vllm-project/vllm/blob/main/benchmarks/benchmark_batch_invariance.py) · [DistServe 论文](https://arxiv.org/pdf/2401.09670) · [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [inference-deployment/case-studies, inference-deployment/nvidia-tuning, inference-deployment/rollout, llm-inference/benchmarking, llm-inference/deploy-checklist, llm-inference/metrics, llm-inference/vllm-perf, inference-deployment/deploy-planning]
tags: [验收, 正确性, 确定性, goodput, 压测, P99]
---

## 服务能起来、压测也好看，为什么还不能上线

一个常见的翻车：服务起来了，启动日志干净，压测吞吐也不差；上线第二天，用户反馈「同样的问题，回答变短、答非所问」。回滚后查两天才发现，那次改动动了两样东西——KV 缓存精度换成 fp8，attention 后端也换了。压测时只盯了吞吐，没有人对比过输出。

启动日志不会报错，因为系统**确实**在正常工作，只是算得不一样了。能拦住这类问题的只有一类关卡：**把验收拆成三件事，按顺序做完**。

1. **算得对不对**（正确性）：输出对齐、精度回归、确定性。
2. **快不快且稳不稳**（性能）：固定口径的 goodput 与带样本量的分位数。
3. **真实流量下还成不成立**（压测）：开环到达、真实长度分布、预热与探测。

顺序不能换：第三关的数字只有在第二关口径正确时才有意义，第二关的数字只有在第一关够好的时候才有意义。

{{fig:acceptance-layers|验收三关与每关要验的东西：正确性问「算得对不对」，性能问「快不快、稳不稳」，压测问「真实流量下还成不成立」。三关都过才进灰度。}}

指标的定义（TTFT、ITL、TPOT、E2EL、吞吐、goodput）在 [指标与 SLA]({{base}}/project/llm-inference/metrics/) 已经给过；压测里容易出错的细节（开环与闭环的差别、预热为什么带 salt、`--ignore-eos` 的陷阱）在 [压测与可复现方案]({{base}}/project/llm-inference/benchmarking/) 讲过。这里不复述，只讲一件事：**把这些串成一条能下结论的验收流程**。

所有默认值与行为以 2026-12 的 vLLM main（提交 2bf3418）为准；所有性能数字是示例量级，不是实测值也不是承诺值。

## 第一关：正确性验收

### 三条路径，对三类改动

| 你改了什么 | 先跑哪条路径 | 判据长什么样 |
| --- | --- | --- |
| 换后端 / 换参数 / 升引擎版本 | 输出对齐 | 同输入同 seed，逐 token 的前缀一致率 |
| 换权重 / 量化 / 精度档 | 精度回归 | 固定评测集的分数差，对比同配置重跑的噪声带 |
| 需要回放、审计、RL rollout | 确定性 | batch=1 与 batch=N 逐 token 相同 |

{{fig:acceptance-correctness|正确性验收的三条路径：每条都有「比什么」和「怎么判」；判据必须写成可复算的差，而不是「看起来一样」。}}

### 路径一：输出对齐——同一份权重，换执行路径

输出对齐回答的是「同一份权重换一条执行路径会不会变」。换 attention 后端、开关 CUDA graph、升级引擎、改 KV 精度都会改变浮点累加顺序，进而改变少数 token 的 logits。绝大多数差异落在第 k 个 token 之后、不改变语义；偶尔才会有一个真分歧。

所以判据不能写「输出必须一模一样」（浮点世界永远过不了），也不能写「看着差不多」（等于没验）。可复算的写法是三条一起：

1. **采样钉死**：`temperature=0` 贪心解码，需要更稳时同时给 `seed`；
2. **样本来自线上**：从日志抽 N 条真实 prompt（去敏），基线跑一次、候选跑一次，`max_tokens` 给到能覆盖实际回答长度；
3. **记两个数**：完全相同率，以及首个分歧位置的分位数。

```bash
# 基线与候选各起一个实例（8000 / 8001），对同一批 prompt 跑贪心解码
for port in 8000 8001; do
  curl -s "http://127.0.0.1:$port/v1/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"chat","prompt":"<一条真实 prompt>","max_tokens":256,"temperature":0,"seed":42}' \
    > "accept/base-vs-cand-$port.json"
done
```

统计端只需要两个字段：是否完全一致、首个分歧位置（按 token 计）。用一段合成样本把读法走一遍：

```python
import random

random.seed(42)
# 合成 200 条样本：完全一致 / 晚分歧（浮点噪声区）/ 早分歧（要查）
kinds = []
for _ in range(200):
    r = random.random()
    if r < 0.825:
        kinds.append(("same", None))
    elif r < 0.975:
        kinds.append(("late", random.randint(90, 200)))
    else:
        kinds.append(("early", random.randint(1, 8)))


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


same = sum(1 for k, _ in kinds if k == "same")
firsts = sorted(v for k, v in kinds if v is not None)
early = [v for k, v in kinds if k == "early"]
print(f"完全相同率：{same}/200 = {same / 200:.1%}（门槛示例 95%）")
print(f"首分歧位置：P50 = {pct(firsts, 50):.0f} token，最早 = {firsts[0]} token")
print(f"早分歧样本 {len(early)} 条 —— 先查 chat template 与 tokenizer")
```

```output
完全相同率：167/200 = 83.5%（门槛示例 95%）
首分歧位置：P50 = 162 token，最早 = 2 token
早分歧样本 4 条 —— 先查 chat template 与 tokenizer
```

怎么读：完全相同率没过门槛，说明有真差异；但首分歧位置的 P50 落在合理区，问题**集中**在少数早分歧样本上。查的顺序是 chat template → tokenizer 版本 → 量化档位，而不是把整批输出全看一遍。反过来说，如果完全相同率很高但首分歧位置 P50 只有 3–5 个 token，那更可能是某个前处理（模板、BOS token、截断）不一致——这类问题往往不报错，只在质量上体现。

### 路径二：精度回归——换了权重，只能比分数

输出对齐比的是同一份权重在不同执行路径下的一致性；精度回归比的是**权重变了**之后质量掉了多少：量化、剪枝、蒸馏、微调合并都属此类。权重一变，逐 token 对比毫无意义，只能比任务分数。

做法是三条纪律：

- **固定评测集**：自建的 300–1000 条业务题最好（覆盖你的真实分布），公开集（GSM8K、MMLU 之类）做兜底。用 [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) 或自己的评测脚本都行，关键是**同一套题、同一条判定规则**。
- **同一张卡、同一后端**：把评测与推理环境解耦，否则你量的是环境差不是权重差。
- **先量噪声带**：同一配置重跑两次，分数差的绝对值就是噪声带。候选的下降必须落在带内。

判据写法（量级示例，不是推荐值）：`Δ分数 ≥ −1.0 且 Δ分数 ≥ −2 × 重跑噪声`。比如两次重跑的差是 0.4 分，那么「下降 1.0 分」已经接近 2 倍噪声，该当回归处理。

什么时候不该做精度回归：只换了 attention 后端、没动权重。那时候输出对齐就够了，跑评测集只是浪费时间，而且会把噪声当成信号。

### 路径三：确定性——批不变模式与它的代价

确定性回答的是「同一条请求，今天跑和下周跑，结果是否逐 token 相同」。三种场合是硬需求：RL 的 rollout 要可复现、审计场景要能回放、A/B 对比要排除随机性。

vLLM 提供批不变模式：环境变量 `VLLM_BATCH_INVARIANT`，默认 `False`（`vllm/envs.py:101`）。设成 1 之后，worker 启动时会调 `init_batch_invariance()`（`vllm/v1/worker/gpu_worker.py:2141`，实现见 `vllm/model_executor/determinism/batch_invariant.py`）。

!!! warning "源码注释与文档在硬件门槛上不一致"
    `vllm/envs.py:667` 的注释写的是「Requires NVIDIA GPU with compute capability >= 9.0」，而 `docs/features/batch_invariance.md` 第 22 行把硬件要求写成「compute capability 8.0 or higher」，文档开头还标注 batch invariance 仍是 beta。两处矛盾，以你的环境实测为准，别只信其中一处。

开启它要付代价，代价由你量：仓库自带的 `benchmarks/benchmark_batch_invariance.py` 就是干这个的——同一负载跑 `VLLM_BATCH_INVARIANT=0` 与 `=1` 两遍再对比，默认模型 `Qwen/Qwen3-1.7B`、5 次 trial，模型、TP、批量都可用 `VLLM_BENCH_*` 环境变量换。

```bash
# 量批不变模式的吞吐代价（换成你的模型与 TP）
VLLM_BENCH_MODEL="<你的模型>" VLLM_BENCH_TP_SIZE=1 VLLM_BENCH_NUM_TRIALS=3 \
  python benchmarks/benchmark_batch_invariance.py
```

什么时候**不值得**开：普通聊天服务。确定性的收益用户看不见，代价却由吞吐付。只有回放、审计、RL 这类「结果必须能复现」的场景才付这笔钱。

!!! hint "确定性 ≠ 采样固定"
    `seed` 固定的是采样随机流，不保证 batch 内的浮点结果相同。没有 `VLLM_BATCH_INVARIANT=1`，同一 seed、同一 prompt 在 batch=1 与 batch=32 下仍可能不同——因为矩阵乘的规约顺序随批量变。要可复现，两件事都得做。

单个请求的线上验证也别漏掉 `/health_generate`：它与 `/health` 分工不同，前者还会让每个 engine rank 真的跑一次模型，返回 503 时说明这条副本现在不能接生成请求（`docs/serving/online_serving/README.md:100-117`）。

### 正确性验收最常漏的四项

1. **只验了「能返回 200」**。探活只说明进程活着，不说明算得对。
2. **chat template 或 tokenizer 不一致**。不报错，只掉质量。用 `/tokenize` 与 `/tokenizer_info` 对比两个版本对同一条消息的渲染结果，是最便宜的检查（`docs/serving/online_serving/README.md:192-194`）；其中 `/tokenizer_info` 默认不注册，启动时要加 `--enable-tokenizer-info-endpoint`，否则 curl 直接 404。
3. **只测短 prompt、只测一种语言**。长度与语言的边界才是分歧的高发区。
4. **换了量化档却没跑精度回归**。这条最贵：性能好了 10%，质量掉了 3 分，用户立刻能感觉到。

## 第二关：性能验收的指标与口径

指标定义在 [指标与 SLA]({{base}}/project/llm-inference/metrics/) 已给，这里只讲验收时的**口径**——同一个引擎换一种发压方式，结论可以完全反过来。

### 口径一：用 goodput 判定，不用峰值吞吐

`vllm bench serve` 支持把 SLO 直接交给工具：`--goodput ttft:... tpot:... e2el:...`（`vllm/benchmarks/serve.py:738-760`；键只能是 `ttft`、`tpot`、`e2el`，单位毫秒，帮助文本注明概念来自 DistServe）。工具逐请求判断，只有给出的条件**全部**满足才计入 `good_completed`，最后输出 `request_goodput = good_completed / dur_s`（`serve.py:860`）。

一个容易忽略的实现细节：输出长度 ≤ 1 的请求，TPOT 被当作 0 参与 goodput 判定（`serve.py:727` 的注释）。所以别拿超短输出做验收样本——否则单 token 请求会白送进「达标」。

### 口径二：开环、有限到达率、固定长度分布

`--request-rate` 默认是 `inf`（`serve.py:17` 的用法说明与参数定义），意思是**所有请求在 0 时刻一起发出**。它测的是突发，不是稳态。验收至少跑两个点：低负载（看延迟本身有没有恶化）与目标负载（看排队、goodput）。

长度分布同理。`--dataset-name` 支持 `random`、`sharegpt`、`custom`、`prefix_repetition` 等（`vllm/benchmarks/datasets/datasets.py:1652`）。共享长前缀（系统提示、RAG 上下文）的场景，用 `prefix_repetition` 才测得出前缀缓存的真实收益；用 `random` 会低估。

### 口径三：分位数要配样本量

要报 P99，需要多少条请求？一个可复算的下界：想以 95% 把握至少打到一个落在 P99 分位以上的样本，需要

$$ n \ge \frac{\ln(1-C)}{\ln q} = \frac{\ln 0.05}{\ln 0.99} \approx 299 $$

四档分位的数字直接算出来：

```python
import math

for q, name in [(0.90, "P90"), (0.99, "P99"), (0.995, "P99.5"), (0.999, "P99.9")]:
    n = math.ceil(math.log(0.05) / math.log(q))
    print(f"{name:6s} n >= {n}")
```

```output
P90    n >= 29
P99    n >= 299
P99.5  n >= 598
P99.9  n >= 2995
```

{{fig:acceptance-samplesize|四档分位需要的请求数：P99 要 299 条，P99.9 要 2995 条。重尾的延迟分布里，分位数越靠后越由极少数请求决定，样本不够就是在拿一两条请求编故事。}}

`--num-prompts` 的默认值是 1000（`serve.py:18` 的用法说明），恰好够报 P99 与 P99.5 的交界，报 P99.9 不够。要报 P99.9 就把请求数提到 3000 以上，或者干脆只报 P99 并在记录里写清口径。

### 口径四：预热与探测

`--num-warmups` 默认 0；它发出的预热请求会带一个唯一的 `cache_salt`，目的就是**不把前缀缓存预热给正式压测**（`serve.py:1917` 的帮助文本；实现见 `_with_unique_cache_salt`）。不预热，第一次请求要付 CUDA graph 捕获与权重首次访问的成本；带了 salt，测出来才是「没有缓存命中」时的真实 TTFT。

`--probe-request-rate` 默认 0；它会在主负载之外按给定速率发**单 token 的探测请求**，绕过 `--max-concurrency`，延迟单独统计（`serve.py:1903` 的帮助文本与 `:1141-1157` 的实现）。用途是把主负载对无关请求的拖慢量出来：多租户共卡、混部、有旁路任务时，这个数字比主负载自己的 P99 更能说明用户体验。

## 第三关：压测模型与验收命令

工具只有一个：`vllm bench serve`。顶层的 `benchmarks/benchmark_serving.py` 已经废弃——它现在只打印一段「请改用 vllm bench serve」的指引然后 `sys.exit(1)`，别再用它。

{{fig:acceptance-pipeline|验收流水线：定口径 → 预热 → 主负载 → 探测 → 判定与归档。每一步都有检查点，任何一步缺数据，结论都不可复算。}}

### 一条能当证据的命令

```bash
vllm bench serve \
  --model chat --host 127.0.0.1 --port 8000 \
  --dataset-name random --random-input-len 1024 --random-output-len 128 --seed 7 \
  --num-prompts 1000 --request-rate 20 --burstiness 1.0 --max-concurrency 128 \
  --ignore-eos --num-warmups 8 \
  --percentile-metrics ttft,tpot,itl --metric-percentiles 99,95 \
  --goodput ttft:800 tpot:30 \
  --probe-request-rate 0.2 \
  --save-result --save-detailed --result-dir ./accept/2026-12-24
```

逐项说清哪一项决定结论：

- **`--request-rate 20`**：有限到达率，开环。想找「吞吐不再涨、延迟开始陡增」的拐点，加 `--ramp-up-strategy linear --ramp-up-start-rps 2 --ramp-up-end-rps 30`；线性与指数两种爬坡在 `serve.py:478-500`。
- **`--burstiness 1.0`**：泊松到达。小于 1 更突发，大于 1 更均匀（帮助文本在 `serve.py:520-540`；实现用伽马分布采样，`:576-580`）。
- **`--max-concurrency 128`**：客户端闸门，默认 `None`。设了它，超过闸门的请求会在客户端排队，服务端看到的队列就不是真实的——所以验收里要么不设，要么设得足够高并说明。
- **`--num-prompts 1000`**：够报 P99（需 299 条以上）。
- **`--ignore-eos`**：不让模型提前停，否则输出变短、吞吐「变高」。代价是输出长度被钉死在 128，与真实分布不同——真实长度用 `--dataset-name sharegpt --sharegpt-output-len ...` 或 `custom`。
- **`--goodput`**：把 SLO 交给工具判定，输出 `Request goodput (req/s)`。
- **`--save-result --save-detailed`**：逐请求结果存档。没有它，后面复算与画尾部分布都做不了。

### 把判定阈值写成一份配置

阈值不写死在命令里，也不写死在页面里——它来自 SLO。把 SLO 与判定规则一起写成一份配置，评审时只看它：

```yaml
# accept/slo-chat.yaml（示例写法；数值按你的 SLO 填，不是推荐值）
service: chat
slo:
  ttft_ms: 800          # 来自产品目标：交互式对话能等多久
  tpot_ms: 30
  e2el_ms: 20000        # 可选：超长输出给一个总时长上限
gate:
  absolute:  goodput >= 基线 goodput * 0.98     # 不劣于基线 2%
  tail:      p99_ttft <= slo.ttft_ms and p99_itl <= slo.tpot_ms
  stability: |run1 - run2| <= noise_band        # 同配置重跑两次的差
  health:    preemptions == 0 and http_5xx == 0
```

绝对门槛回答「能不能上」，相对门槛回答「这次改动有没有变差」。两者必须一起看，否则会出现「基线本来就很差、改动后也达标」的放行。

## 从逐请求结果复算判定

`--save-detailed` 存的逐请求结果（ttft、tpot、itl、e2el）是验收判定的原始依据。下面用一段合成数据把三件事走完：算 goodput、算 P99、用 bootstrap 看 P99 自己抖多大。最后一条最容易被忽略：**如果 P99 的置信区间上界跨过 SLO 线，说明样本量还不够下结论，该加请求而不是加结论**。

```python
import random

random.seed(7)
SLO_TTFT, SLO_TPOT = 800.0, 30.0
rows = [(random.lognormvariate(5.85, 0.35), random.lognormvariate(3.2, 0.20))
        for _ in range(1000)]


def pct(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


ttfts = [t for t, _ in rows]
ok = sum(1 for t, p in rows if t <= SLO_TTFT and p <= SLO_TPOT)
print(f"goodput 占比 {ok}/{len(rows)} = {ok / len(rows):.1%}"
      f"（SLO ttft<={SLO_TTFT:.0f} ms、tpot<={SLO_TPOT:.0f} ms）")
print(f"P50 TTFT {pct(ttfts, 50):.0f} ms，P99 TTFT {pct(ttfts, 99):.0f} ms")

# bootstrap：把样本重抽 2000 次，看 P99 自己抖多大
random.seed(11)
p99s = []
for _ in range(2000):
    sample = [ttfts[random.randrange(len(ttfts))] for _ in range(len(ttfts))]
    p99s.append(pct(sample, 99))
p99s.sort()
lo, hi = pct(p99s, 2.5), pct(p99s, 97.5)
print(f"P99 的 95% 置信区间：{lo:.0f} – {hi:.0f} ms（宽度 {hi - lo:.0f} ms）")
print(f"区间上界 {hi:.0f} ms " + ("> SLO，样本量还不配下结论" if hi > SLO_TTFT else "<= SLO，可以下结论"))
```

```output
goodput 占比 856/1000 = 85.6%（SLO ttft<=800 ms、tpot<=30 ms）
P50 TTFT 344 ms，P99 TTFT 799 ms
P99 的 95% 置信区间：713 – 843 ms（宽度 130 ms）
区间上界 843 ms > SLO，样本量还不配下结论
```

三种门槛写成函数，评审时直接读它的输出：

```python
def gate(candidate, baseline, noise_band, slo):
    """三道门槛：绝对（进 SLO）、相对（不劣于基线）、稳定性（重跑差在带内）。"""
    checks = {
        "绝对：P99 进 SLO": candidate["p99_ttft"] <= slo["ttft"] and candidate["p99_itl"] <= slo["tpot"],
        "相对：不劣于基线 2%": candidate["goodput"] >= baseline["goodput"] * 0.98,
        "稳定：重跑差在噪声带内": abs(candidate["goodput"] - candidate["rerun_goodput"]) <= noise_band,
    }
    return all(checks.values()), checks


slo = {"ttft": 800, "tpot": 30}
baseline = {"goodput": 18.2, "p99_ttft": 1200, "p99_itl": 28}
candidate = {"goodput": 21.0, "p99_ttft": 760, "p99_itl": 27, "rerun_goodput": 20.4}

passed, checks = gate(candidate, baseline, noise_band=1.5, slo=slo)
for k, v in checks.items():
    print(f"{'通过' if v else '不通过'}  {k}")
print("总体判定：", "接受" if passed else "拒绝并回退")
```

```output
通过  绝对：P99 进 SLO
通过  相对：不劣于基线 2%
通过  稳定：重跑差在噪声带内
总体判定： 接受
```

注意基线那条：它的 P99 TTFT 是 1200 ms，本来就破 SLO。绝对门槛只对候选生效，基线只用来做相对比较——把基线也拿去撞绝对门槛，会让你误以为「没有能上线的配置」。

## 可执行的验收清单

| 步骤 | 做什么 | 命令或检查点 | 判定 |
| --- | --- | --- | --- |
| 1 | 探活与就绪 | `curl /health`、`curl /health_generate` | 都是 200 |
| 2 | 输出对齐 | 双端口跑同一批 prompt，比较脚本 | 相同率 ≥ 阈值；记录首分歧 P50 |
| 3 | 精度回归 | 评测集跑基线与候选 | Δ 在重跑噪声带内 |
| 4 | 确定性（按需） | `VLLM_BATCH_INVARIANT=1` 跑两遍 | 逐 token 相同；记录吞吐代价 |
| 5 | 低负载基线 | `--request-rate` 取目标值的 1/4 | 延迟没有异常抬升 |
| 6 | 目标负载 | 开环、目标 QPS、真实长度分布 | goodput 过绝对与相对门槛 |
| 7 | 尾部分布 | 读 P99 TTFT / P99 ITL、抢占计数 | 进 SLO；`vllm:num_preemptions` 为 0 |
| 8 | 邻居噪声（多租户） | `--probe-request-rate` | 探测延迟在可接受范围 |
| 9 | 归档 | `--save-result --save-detailed` | 命令、参数、数据、SLO 齐全 |

这张清单的用法是逐行签字，不是逐行打勾：第 2、3 行的判定要写出数字，第 6、7 行要写出与上一版基线的差。验收记录的数据结构在 [上线与回滚]({{base}}/project/inference-deployment/rollout/) 里接着用。

## 常见误区

1. **只跑一条短 prompt 对齐就宣布「输出一致」**。样本量和采样设置都不够。
2. **拿贪心解码在 batch=1 下比，却对比 batch=32 的生产流量**。没开批不变时，这个对比本身不成立。
3. **把 `--request-rate` 默认值当成稳态**。默认 `inf` 是所有请求同一时刻发出。
4. **用 100 条请求报 P99**。报的其实是「第 2 大的那条」。
5. **忘了 `--num-warmups`**。第一次请求的 CUDA graph 捕获与权重首访被算进了延迟。
6. **用 `--ignore-eos` 又不说明输出长度**。输出短了，吞吐好看，但与真实流量不是一回事。
7. **换了量化只跑性能**。三条正确性路径里最贵的那条被跳过了。
8. **验收环境与生产环境不一致**。卡型、驱动、后端、张量并行度任一不同，数字就不可搬。
9. **阈值写死成数字**。没有 SLO 来源的阈值，换业务就失效；评审也无法判断它是不是拍脑袋。

## 下一步

验收通过之后是三件事：把变更固化成可回滚的版本、按比例放量并盯线上差分、出事按条件回滚——见 [上线与回滚]({{base}}/project/inference-deployment/rollout/)；把上面的口径套到四个具体场景里，见 [案例：几个典型场景的完整部署]({{base}}/project/inference-deployment/case-studies/)。理论侧：[指标与 SLA]({{base}}/project/llm-inference/metrics/) 的定义、[压测与可复现方案]({{base}}/project/llm-inference/benchmarking/) 的陷阱、[调参实战]({{base}}/project/inference-deployment/nvidia-tuning/) 的旋钮、[部署清单]({{base}}/project/llm-inference/deploy-checklist/) 的四层检查。
