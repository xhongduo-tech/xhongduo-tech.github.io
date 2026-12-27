---
title: 调参实战：显存、批大小与延迟目标
summary: 同一千条请求，达标速率从 18 升到 19.2 条每秒，用户看到的停顿却变长了。复算设备预算、批量、排队和逐词元门槛，判断这次变更能否通过。
points:
  - 显存利用率怎么设
  - 批大小与延迟的平衡
  - 分块预填充与抢占开关
  - 调参前后的对比方法
src: "[优化与调参](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/configuration/optimization.md) · [引擎参数源码](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/engine/arg_utils.py) · [调度器配置源码](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/scheduler.py) · [缓存配置源码](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/cache.py) · [serve 基准源码](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/serve.py) · [v0.35.0 压测参数](https://docs.vllm.ai/en/v0.35.0/cli/bench/serve/)"
verified: 2026-12-27
updated: 2026-12-27
math: true
ran: Python 3.12.16
see_also: [inference-deployment/nvidia-single, inference-deployment/nvidia-production, inference-deployment/deploy-planning, inference-deployment/acceptance, llm-inference/vllm-perf, llm-inference/metrics, llm-inference/memory-ledger, llm-inference/scheduler, llm-inference/prefix-caching]
tags: [调参, gpu_memory_utilization, max_num_seqs, max_num_batched_tokens, 分块预填充, 抢占, goodput]
---

## 把“更快”拆成两个验收条件

团队只改一次调度预算。压测显示每秒多完成了一些达标请求，首词元也更早出现，读者却说回复中间常常停一下。模型团队拿出了平均每个后续词元的时间，确实没有超过约定。客户端团队逐个记录到达间隔，发现最慢的一批已经超标。两份结果可以同时成立。

{{fig:nvidia-tuning-loop|保留同一批请求、同一组门槛与重复基线。每轮只改一项，既看达标速率，也看等待和失败。}}

本页参数按 vLLM v0.35.0 核对。容量、用时和请求记录均为教学假设。Python 算例可在本机复算，没有使用 GPU 或真实服务跑出这些性能数字。

## 先确定每一轮究竟发了什么

沿用[单卡服务]({{base}}/project/inference-deployment/nvidia-single/)的模型目录与 `chat` 别名。若在另一台机器压测，需要让客户端读到同一份分词器，并通过实际授权的服务入口发送请求。示例用本机回环地址，先保留可比的一轮。

```bash
vllm bench serve \
  --model /models/qwen3-8b --served-model-name chat \
  --host 127.0.0.1 --port 8000 --seed 17 \
  --dataset-name random --random-input-len 1024 --random-output-len 128 \
  --num-prompts 1000 --request-rate 20 --max-concurrency 128 --ignore-eos \
  --percentile-metrics ttft,tpot,itl --metric-percentiles 99,95 \
  --goodput ttft:2000 tpot:30 \
  --save-result --save-detailed
```

- **固定分词器和消息。** `--model` 给出本地路径，`--served-model-name` 指定发给服务的名称。只填 `--model chat` 可能让客户端尝试从名为 chat 的位置加载分词器。固定随机种子后仍应保存请求清单，并核对模板后的实际长度。
- **固定负载过程。** 20 是目标到达率，128 是客户端在途上限。后者若先被占满，计划发送时间与真实发出时间会分离。对比两次实际抵达服务的速率，记录客户端等待，不能把排在客户端的时间抹掉。随机到达也不保证一千条恰好用五十秒。
- **固定停止条件。** 这里忽略模型自然结束标记，便于比较相同解码长度。之后再开一次自然停止，复测真实输出长度、截断和业务正确性。
- **固定门槛。** 首词元延迟 TTFT 与平均后续词元时间 TPOT 均以毫秒给定。`--percentile-metrics` 另报逐次到达间隔 ITL 的分位数。要求展示 ITL 不会自动把它变成每条请求的达标条件。
- **保留失败与原始记录。** 对照详细结果中的响应状态、实际输出长度、逐请求时延和错误，避免从只包含成功样本的统计量反推成功率。需要判断网络分片时，再用客户端记录每次事件到达时间。

先重复基线。若两次差异已经大过期望收益，检查预热、缓存命中、设备功率和其他工作负载。条件稳定后再交替测试新旧配置，避免只让后测的版本享受已经编译和预热的环境。

## 显存比例和 KV 容量不是同一个比例

{{fig:nvidia-tuning-gpu-mem|先核对生效的容量规划路径，再比较可用块数和负载下的余量。图像编码器与其他进程可能在服务启动后才开始用显存。}}

[缓存配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/cache.py)里，`gpu_memory_utilization` 不填时先保持未指定状态，再按路径解析。启用扩展 KV 时取 1.0，其余路径取 0.92。手工指定 `--kv-cache-memory-bytes` 属于直接设置缓存预算的路径，不能再根据这两个比例推算实际缓存量。

假定一张卡有 80 GiB，权重、临时工作区、图捕获等一共固定占去 21 GiB。简化为按整卡比例分配，预算由 1.0 改到 0.9，相当于总预算从 80 降到 72 GiB，剩余 KV 从 59 降到 51 GiB。少掉的是整卡的 10%，却是原 KV 预算的约 13.6%。如果原先就有其他进程占用，或容量受其他上限约束，这个差值还会改变。

外部编码器稍后才申请显存、运行中热更新权重、连接器自行分配工作区，都可能需要额外余量。先在最长请求和最繁忙混合负载下核对峰值，再决定是否收紧预算。要调高时则先查抢占是否确实由 KV 容量引起，记录每次启动后的可用块数，再用原流量验证。

`--max-model-len` 控制单条长度上限。若每条都写满，长度从 32768 降到 16384，可以让[前一页的算例]({{base}}/project/inference-deployment/nvidia-single/)从容纳 13 份完整历史变为 26 份。两次都只用到 4096 个位置，理想容量仍是 104 份。换用 FP8 缓存还要另测精度、比例尺开销及后端支持情况。

## 为什么还有七千多个词元的预算，却放不进一个新请求

`max_num_seqs` 限制调度处理的序列数，`max_num_batched_tokens` 限制一步处理的词元数。先看[初值分档](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/engine/arg_utils.py)中常见的 CUDA 分支。以下假定在线 API 服务、默认性能模式、没有显式覆盖，且没有触发多模态等后续调整。

| 设备条件 | 词元预算 | 序列数上限 |
| --- | --- | --- |
| 显存至少 160 GiB | 16384 | 1024 |
| 其余至少 70 GiB，排除 A100 与 GB10 | 8192 | 1024 |
| 其余普通 CUDA 分支 | 2048 | 256 |

不要把 H100 的初值直接当作 A100 的配置。模型限制、`--performance-mode` 和手工配置都会影响最后生效的值。`balanced` 是默认模式，`interactivity` 倾向小批交互延迟，`throughput` 倾向总吞吐。比较时先抄下生效的调度参数与运行环境，再解释性能。

{{fig:nvidia-tuning-budget|假定没有投机解码，每条运行中的解码序列用一个位置。先数还能接纳几条新序列，再看有多少词元预算可用。}}

下面只有正在解码的序列和一份等待中的新提示。没有继续预填充的旧请求，不考虑缓存、抢占和多模态限制，长提示允许切块。三个场景都取 8192 个词元和 1024 个序列名额。返回值为实际用于新提示的数量和本步尚未使用的预算。

```python
def admit(active, waiting, limit=1024, budget=8192):
    if not 0 <= active <= limit <= budget or waiting < 0:
        raise ValueError("预算冲突")
    free = budget - active
    prefill = min(free, waiting) if active < limit else 0
    return prefill, free - prefill

for dec, prompt in [(1024, 9000), (1023, 9000), (48, 1024)]:
    print(dec, prompt, admit(dec, prompt))
assert admit(1024, 9000)[0] == 0
assert admit(1023, 9000)[0] == 7169
```
```output
1024 9000 (0, 7168)
1023 9000 (7169, 0)
48 1024 (1024, 7120)
```

第一行剩 7168 个位置，但序列名额已经用完。第二行只释放一个名额，同一份长提示就能处理 7169 个位置。第三行只有一份短提示，1024 个位置足够，余下 7120 个位置无需硬塞满。由此可见，剩余预算、能否接纳和有没有待处理工作，是三处不同的限制。

[调度配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/scheduler.py)还有几个容易混淆的约束。

| 参数 | 实际约束 | 应核对的边界 |
| --- | --- | --- |
| `--max-num-active-seqs` | 进入运行态的请求数 | 不超过序列数上限。可先限制活跃规模，不直接缩小执行器容量 |
| `--max-num-queued-reqs` | 同一 API 进程管理的等待与运行请求合计 | 名称有 queued，却包含正在执行的请求。达到限制时新请求可被拒绝 |
| `--max-num-queued-tokens` | 同一 API 进程在预填充阶段承担的提示词元 | 用预计可留给预填充的时间乘实测预填充速率作起点，另留排队和网络时间 |
| `--long-prefill-token-threshold` | 分块时限制长提示单次处理量 | 默认 0 关闭。仅此一条请求时不应用该上限 |

例如 API 进程接到 96 条在途请求，80 条运行、16 条等待。若请求数上限设成 96，新请求已经可能收到 503。以为还能再排 80 条，会把拒绝率误诊为模型故障。若有多个 API 进程，应逐进程看限制与分流情况。

## 解码批量还要同时通过两笔预算

沿用 Qwen3-8B，每个位置按 144 KiB 计。假设一条请求已缓存 1152 个位置，当前每步读一次完整历史，一批共同读取一次 15 GiB 权重。把可用 KV 容量设成 59 GiB，假定读取带宽 3.35 TB/s、固定开销 8 毫秒。固定开销与读取串行，忽略计算、额外元数据和跨卡通信，用它们分别给出带宽预算与容量预算允许的批量。

```python
weights = 15 * 1024**3
per_seq = 1152 * 144 * 1024
resident = 59 * 1024**3 // per_seq
for target_ms in (20, 30, 50):
    remaining = (target_ms - 8) / 1000 * 3.35e12 - weights
    bandwidth = max(0, int(remaining / per_seq))
    print(target_ms, bandwidth, resident, min(bandwidth, resident, 1024))
```
```output
20 141 372 141
30 339 372 339
50 733 372 372
```

每行是目标毫秒数、按读取时间可容纳的序列数、按 KV 容量可驻留的序列数，以及再叠加 1024 名额后的最小值。放宽到 50 毫秒后，先碰到的是缓存容量。此时把序列上限从 1024 改到 2048，算例里的有效上限完全不变。

这里 1152 恰好是 64 的整数倍。如果每条都再需要一个新块，按 1216 个位置重新算驻留量。历史还会继续增长，真实系统还可能复用共享前缀。把每一步的在用块数、计算时间和抢占事件对齐，才知道先碰到的是哪条边界。

## 分块、前缀与抢占怎么分开看

按[该版调优说明](https://docs.vllm.ai/en/v0.35.0/configuration/optimization/)，V1 的分块预填充会优先安排解码，再利用剩余预算处理提示。若为了对照关闭分块，词元预算必须覆盖模型最大长度。减小预算可能缓解同批解码等待，也可能延长长请求自己的首词元时间。测试时应把长短请求分组。

前缀命中省去已计算过的部分。先让相同系统提示连续进入，再换成长度相同但开头不同的一组输入。只看平均首词元延迟，会把缓存受益错算成调度优化。对比命中情况时同时记录缓存查询总量，并核对指标单位是词元还是请求。

若 KV 紧张导致抢占，V1 默认通过重新计算恢复。检查真实使用量、活跃上限和长请求到达时刻。一次试验只收紧活跃序列数，其余配置不动。若抢占减少，仍要看等待和拒绝有没有转移到客户端。零抢占也可能是工作量没送进来。

{{fig:nvidia-tuning-order|先查显存与容量，再检查调度预算、延迟和达标速率。每个条件都要用同一批请求复测。}}

## 达标速率提高，为什么还要暂缓发布

用一份完全合成的对照。每个方案总观察时间恰好五十秒，开始时无在途任务，结束时全部结清。各发一千条，未完成生成的请求记失败。成功请求恰有 128 个输出词元，每个词元单独送达，首个之后有 127 个间隔。单条要求 TTFT 不超过 2000 毫秒、TPOT 不超过 30 毫秒。产品还单独要求成功样本汇总的 ITL 第九十九百分位不超过 40 毫秒。

```python
from math import ceil
from statistics import mean

def audit(success, first, gaps):
    assert len(gaps) == 127
    tpot = mean(gaps)
    eligible = success if first <= 2000 and tpot <= 30 else 0
    ordered = sorted(gaps * success)
    p99 = ordered[ceil(.99 * len(ordered)) - 1]
    print("失败", 1000 - success, "达标/秒", eligible / 50,
          "TPOT", round(tpot, 2), "P99 ITL", p99, "尾部合格", p99 <= 40)

audit(900, 1200, [28] * 127)
audit(960, 900, [20] * 125 + [45] * 2)
```
```output
失败 100 达标/秒 18.0 TPOT 28 P99 ITL 28 尾部合格 True
失败 40 达标/秒 19.2 TPOT 20.39 P99 ITL 45 尾部合格 False
```

{{fig:nvidia-tuning-compare|合成账表的前三行由上面的输入决定，抢占次数另设。两列对应同一对配置，四行从不同角度检查这次改动。}}

达标速率从每秒 18 条增至 19.2 条。改后每条成功请求只有两次较长的等待，平均间隔约为 20.39 毫秒。它们都满足 TPOT 门槛，但两次停顿占所有间隔的 2/127，超过百分之一，所以按向上取整的次序统计量，P99 ITL 为 45 毫秒，单独的尾部门槛未通过。

这段程序给每个方案的所有成功请求安排了相同轨迹。真实数据要逐请求判定 TTFT 与 TPOT，再把符合条件的请求数除以完整测量时长。多个词元合并到一个流式事件时，还要区分事件间隔与词元间隔。若还有错误率门槛，本例的 100 次和 40 次失败都要单独核对。记录请求数、实际到达时间、失败原因、输出长度和裁决规则，才能在下一版重现同一个发布判断。

## 下一步

调参的最后一环是验收：用什么口径证明“改对了”、以及变更怎么上线与回滚。见 [验收测试]({{base}}/project/inference-deployment/acceptance/) 与 [上线与回滚]({{base}}/project/inference-deployment/rollout/)；生产侧的探针、指标与升级流程见 [生产化]({{base}}/project/inference-deployment/nvidia-production/)。理论侧：调度与抢占的机制在 [调度器]({{base}}/project/llm-inference/scheduler/)，前缀缓存在 [前缀缓存]({{base}}/project/llm-inference/prefix-caching/)，显存账本在 [显存账本]({{base}}/project/llm-inference/memory-ledger/)，指标口径在 [性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/)。
