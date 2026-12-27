---
title: 部署清单与调参速查
summary: 先核对模型、环境、参数和回滚条件，再把同一百条请求交给两套配置。候选多通过八条，为什么单位时间内的达标请求反而减少？
points:
  - 上线前的检查项
  - 每个参数的含义与推荐起点
  - 变更后的回归验证
src: "[vLLM 配置源码](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/) · [引擎参数解析](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/engine/arg_utils.py) · [vLLM 部署文档](https://docs.vllm.ai/) · [v0.35.0 请求级门槛与汇总](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/serve.py)"
verified: 2026-12-27
updated: 2026-12-27
math: false
ran: Python 3.12.16
see_also: [inference-deployment/nvidia-tuning, llm-inference/memory-ledger, llm-inference/metrics, llm-inference/vllm-perf, inference-deployment/acceptance, inference-deployment/nvidia-production, inference-deployment/nvidia-single, llm-inference/troubleshooting]
tags: [部署, 调参, 清单, 显存, 批大小]
---

## 上线前的四层检查

{{fig:deploy-checklist-layers|上线前的四层检查：模型、环境、参数、观测与回滚；每层都有可执行的检查项。}}

**模型层**

- 权重来源与哈希（优先 safetensors，避免 pickle 带来的执行风险）。
- 保存分词器、特殊词元和对话模板版本。用同一段多轮输入比对词元编号和停止位置。模板不匹配可能显式报错，也可能静默改变输出。
- 先定一个可复现的精度基线，再谈量化。

**环境层**

- 驱动、运行时与框架的版本对应关系（版本矩阵）。
- 镜像装了什么、体积多大、能不能分层缓存。
- 压测环境与生产环境一致。

**参数层**

- 记录实际可用 KV 块数、批参数和分块预填充设置。给最慢请求留一份调度与抢占记录。

**观测与回滚层**

- 指标与告警：TTFT、TPOT、排队长度、抢占计数、显存水位。
- 压测口径与基线：用 `--goodput` 把 SLO 交给工具。
- 回滚脚本与变更记录。

## 参数速查

以下以 [vLLM v0.35.0](https://github.com/vllm-project/vllm/tree/v0.35.0/vllm/config) 的普通 CUDA 文本生成路径为例。表中是分档与解析的初值，启动后还要核对实际生效配置。

| 参数 | 默认值 | 作用 | 调它解决什么 |
| --- | --- | --- | --- |
| `gpu_memory_utilization` | `None` → 可扩展 KV 时 1.0，否则 0.92 | 显存预算 | 启动 OOM；想给 KV 多留一些 |
| `max_model_len` | 由模型配置推导 | 单请求输入与输出总长度上限 | 能否接下最长请求，按最长请求估算要占多少块 |
| `block_size` | 64（后端可按内核要求调整） | KV 块粒度 | 内部碎片；内核兼容性 |
| `max_num_seqs` | 按档：1024 或 256 | 单步最大序列数 | 吞吐与尾延迟的平衡 |
| `max_num_batched_tokens` | 按档：16384 / 8192 / 2048 | 单步 token 预算 | 预填充与解码谁优先 |
| `max_num_active_seqs` | `None` | RUNNING 准入上限（必须 ≤ `max_num_seqs`） | 只想压小解码批、不动 runner 容量 |
| `max_num_queued_reqs` | `None` | 在途请求上限，超限返回 503 | 排队失控、延迟被拖垮 |
| `enable_prefix_caching` | 视模型支持情况 | 前缀复用 | 共享提示能否减少预填充 |
| `cache_dtype`（KV） | `auto`（可设 fp8） | KV 精度 | 提并发、降 KV 字节 |
| `long_prefill_token_threshold` | 0（关闭） | 长预填充封顶 | 尾延迟尖峰 |
| `enable_chunked_prefill` | 视模型支持情况 | 分块预填充 | 长输入与解码批之间的竞争 |
| `pp_microbatch_min_tokens` | 4096 | 流水线并行预填充分块策略的下限参数 | 平衡各阶段工作，不能让不存在的输入凑满一块 |

!!! hint "批参数的默认值不是写死的"
    [vllm/config/scheduler.py](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/scheduler.py) 中的兜底值 128 条序列、2048 个词元不代表在线服务一定用这一组。引擎会先结合设备和使用场景查表，再考虑分块、模型长度与性能模式。

## 按卡分档的推荐起点

「默认值」是上游按显存与使用场景给的起点，「推荐值」是你在起点上按 SLO 再调的一步。先把起点记牢（源码位置：`vllm/engine/arg_utils.py` 的 `EngineArgs.get_batch_defaults()`）：

| 卡与显存档 | 在线 batched_tokens | 在线 seqs | 离线 batched_tokens | 离线 seqs |
| --- | --- | --- | --- | --- |
| ≥ 160 GiB（B200 / B300） | 16384 | 1024 | 16384 | 1024 |
| 70 至不足 160 GiB，排除 A100、计算能力 12.1 | 8192 | 1024 | 16384 | 1024 |
| 其余（含 A100 80 GB 和 GB10 的 12.1 分支） | 2048 | 256 | 8192 | 256 |

{{fig:deploy-checklist-tiers|分档默认值：三档卡各自的在线 / 离线 token 预算与序列数；A100 被单独排在最小一档，源码注释写明给它设大 token 预算反而掉吞吐。}}

用 API 启动服务时查在线列，用 `LLM` 类直接生成时查离线列。第一档线上线下相同，不应再统一乘二。表中的 GiB 按设备实际可见字节换算，不能把型号里的十进制 GB 数字原样填入。

- **在线低延迟对话。** 使用原始参数作为基线，降低一档单步词元预算，观察长输入遇到解码请求时的最坏停顿。代价可能是长输入要多等几轮。
- **在线高吞吐。** 分别记录每轮调度的序列数和词元数。若前者没有碰到上限，扩大序列槽位未必有用。
- **离线批处理。** 固定任务清单、输出要求和设备时长，比较完成份数、有效词元与失败数。不能把离线生成速度当作线上达标容量。
- **长上下文。** 启动日志按最大长度折算的并发数，回答的是每条都用到上限时能放多少份。如果把 128K 改为 16K，数字可能提高八倍。只要可用块数和实际占用未变，同一批 4K 请求就不会凭空多出容量。[单卡案例]({{base}}/project/inference-deployment/nvidia-single/)给出逐块核算。

## 每个参数：改大了会怎样、改小了会怎样

调参最怕「知道它管什么，不知道它把哪个指标往反方向拽」。按参数给方向：

**批与调度参数**

| 参数 | 调大 | 调小 | 怎么定 |
| --- | --- | --- | --- |
| `max_num_batched_tokens` | 单步能容纳更多预填充，也可能拉长解码等待、抬高临时缓冲峰值 | 长提示分更多轮，可能降低其他请求的最长间隔 | 分开测两类长度分布及混合负载 |
| `max_num_seqs` | 允许更多序列同轮计算，部分缓冲也会增大 | 可能缩短单步时间，但增大排队 | 每轮调度上限，与 HTTP 在途总量不同 |
| `max_num_active_seqs` | 允许更多请求进入运行态 | 收紧准入而不缩小原本的执行槽位 | 不超过 max_num_seqs，未设时跟随后者 |
| `max_num_queued_reqs` | 在途队列堆得更长：TTFT 变差，但 503 少 | 超限直接返回 503：保护延迟但会丢流量 | 按可接受的排队时延定，看 503 计数 |
| `long_prefill_token_threshold` | 正阈值越大，允许一条长提示一次处理更多 | 正阈值越小，通常需要更多轮 | 0 表示禁用；还要检查分块开关、竞争请求和自适应阈值 |

**显存与 KV 参数**

| 参数 | 调大 | 调小 | 怎么定 |
| --- | --- | --- | --- |
| `gpu_memory_utilization` | 可能扩大设备预算，也可能挤占其他作业所需余量 | 限制执行器可用空间 | 显式指定 kv_cache_memory_bytes 时另按字节预算定容 |
| `max_model_len` | 单请求天花板高，但「按最长序列算的并发」下降 | 长请求被拒（超出上下文） | 按业务最长上下文设，别照抄模型配置上限 |
| `block_size` | 元数据少、块表短，内部碎片大 | 碎片小，块表长、块头开销大 | 默认 64；改之前看注意力后端对块大小的约束 |
| `kv_cache_dtype` | 从双字节改 FP8 可减半主体字节 | 选择模型原生精度作对照 | 同时查可用块数、缩放因子、实际精度和速度 |
| `enable_prefix_caching` | 开启后可复用匹配的前缀块 | 关闭后为每个请求重新计算 | 用同一组前缀和打乱的对照各测一次 |

!!! warning "别把它们当独立旋钮"
    `max_num_seqs`、`max_num_batched_tokens`、`gpu_memory_utilization` 是一起生效的：KV 块不够时，`max_num_seqs` 再大也会被抢占顶回来；token 预算太大时，单步时间会把 TPOT 抬上去。所以次序才是「先显存 → 再批 → 再延迟目标」。

## 调参顺序

{{fig:deploy-checklist-order|调参顺序：先显存、再批、再延迟目标、最后验证；每一步只动一类参数。}}

每一步的检查点：

1. **显存**：服务能起来，启动日志里的 KV cache 容量符合预期。
2. **批**：吞吐上去，TPOT 没有明显恶化。
3. **延迟目标**：P99 达标，抢占计数接近 0。
4. **验证**：同一口径下 goodput 上升，才算改对。

预先写下保留条件。若目标是把尾部停顿压到 30 毫秒，在相同资源与到达率下，即使每秒多交付一条，停顿越线也要回退。若目标是降低资源成本，还要固定有效产出与质量再比较成本。

## 变更后的回归验证

{{fig:deploy-checklist-regression|回归验证环：固定口径 → 跑压测 → 记四个数 → 与基线比 → 留下或回退；每一轮只动一类参数。}}

1. **固定口径**：同一数据集与长度分布、同一 `--max-concurrency` 或 `--request-rate`、同一 `--goodput` SLO。开环与闭环压测不要混着比（定义见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)）。
2. **预热**：每次压测前先跑暖机请求（`--num-warmups`），别把 CUDA graph 捕获、权重加载与分词器首次分配算进延迟。
3. **一次只动一类参数**：改 `max_num_batched_tokens` 就别同时改 `gpu_memory_utilization`。
4. **至少跑两个到达率**：低负载看延迟有没有恶化，目标负载看排队、抢占与 goodput。
5. **记四个数**：goodput、P99 TTFT、P99 ITL、显存水位；命令与输出一起存下来。
6. **判定**：goodput 升且 P99 ITL 不破 SLO 才留下；否则回退，并把拒绝理由写进变更记录。

[vLLM v0.35.0 的 goodput 汇总](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/serve.py)按成功请求逐项核对已指定的门槛。`--goodput ttft:300 tpot:20` 表示首个有效响应段不超过 300 毫秒，后续词元的平均耗时不超过 20 毫秒。它不检查最长停顿，也没有设置端到端限制。输出只有一个词元时，工具对此项按零计。若产品要求正文完整，需要另外检查停止原因和文本。

来做一次会改变选择的回放。以下一百条请求从第 0 毫秒开始，每隔 50 毫秒一条。都成功结束，假设每段对应一个词元。每项记录是首段等待和后续各段的间隔，单位为毫秒。第 100 条只有首段，基线等 550 毫秒，候选等 1550 毫秒。客户端没有并发限流，全程计时到最后一条完成。

```python
from math import ceil

normal = (250, [16]*5)
base = ([normal]*89 + [(350, [16]*5)]*4 + [(240, [24]*5)]*4
        + [(100, [])]*2 + [(550, [])])
candidate = ([normal]*88 + [(240, [8, 8, 8, 8, 64])]*9
             + [(100, [])]*2 + [(1550, [])])

def report(rows):
    assert len(rows) == 100
    good = 0
    end = 0
    intervals = []
    for i, (ttft, gaps) in enumerate(rows):
        tpot = sum(gaps)/len(gaps) if gaps else 0
        good += ttft <= 300 and tpot <= 20
        end = max(end, i*50 + ttft + sum(gaps))
        intervals.extend(gaps)
    p99 = sorted(intervals)[ceil(.99*len(intervals))-1]
    print(good, "合格", end/1000, "秒", round(good*1000/end, 2),
          "条/秒，P99 间隔", p99, "毫秒")
    return good, end, p99

old = report(base)
new = report(candidate)
assert old == (91, 5500, 24)
assert new == (99, 6500, 64)
```
```output
91 合格 5.5 秒 16.55 条/秒，P99 间隔 24 毫秒
99 合格 6.5 秒 15.23 条/秒，P99 间隔 64 毫秒
```

最后一条在 4.95 秒发出，两版都没过首段门槛，但整轮的结束时刻相差一秒。候选多通过八条，仍没能补偿这一秒的等待。第二个问题藏在那九条长停顿里。每条平均只用 19.2 毫秒，恰好能过 20 毫秒门槛，最后一次停顿却长达 64 毫秒。若事先要求 P99 间隔不超过 30 毫秒，候选还违反了第二项约束。

此处 P99 用向上取整的排序名次，工具用 NumPy 分位数；本例在相邻名次处取值一致。把最后一条的等待改回 550 毫秒重跑，达标速率将反超基线，长停顿问题仍在。做这个改动时要一起更新末行对结束时刻的断言。

## 复算：默认批参数怎么分档

用[引擎源码](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/engine/arg_utils.py)的前两道判断写成最小函数。这里直接给检测值，省略了其他平台、吞吐模式、并行策略、模型上限和显式覆盖。最后两行合成相同的 120 GiB 设备，只改变检测到的计算能力，检验为什么仅凭容量不够。

```python
def initial(gib, name, capability):
    if gib >= 160:
        return (16384, 1024), (16384, 1024)
    if gib >= 70 and "a100" not in name.lower() and capability != (12,1):
        return (8192, 1024), (16384, 1024)
    return (2048, 256), (8192, 256)

for args in [(160, "甲", (10,0)), (70, "乙", (9,0)),
             (80, "A100", (8,0)), (24, "丙", (8,9)),
             (120, "对照", (12,0)), (120, "对照", (12,1))]:
    online, offline = initial(*args)
    print(args, "在线", online, "离线", offline)
```
```output
(160, '甲', (10, 0)) 在线 (16384, 1024) 离线 (16384, 1024)
(70, '乙', (9, 0)) 在线 (8192, 1024) 离线 (16384, 1024)
(80, 'A100', (8, 0)) 在线 (2048, 256) 离线 (8192, 256)
(24, '丙', (8, 9)) 在线 (2048, 256) 离线 (8192, 256)
(120, '对照', (12, 0)) 在线 (8192, 1024) 离线 (16384, 1024)
(120, '对照', (12, 1)) 在线 (2048, 256) 离线 (8192, 256)
```

## 常见误区

1. **一上来就调批大小。** 显存没定好之前，批大小调出来的数字没有意义。
2. **同时改三个参数。** 出了问题不知道是哪一个造成的。
3. **只看吞吐不看 P99。** 吞吐涨了、尾延迟崩了，用户体验是变差的。
4. **用默认批参数跑生产。** 默认值是分档给的起点，不是为你的负载调好的。
5. **只看返回码。** 有 503 先查拒绝发生在哪一层，再比对 API 在途上限、预填充预算和实际排队时间。门槛过低与当前容量不足都可能造成拒绝。

下一步：[常见故障与排查]({{base}}/project/llm-inference/troubleshooting/) 把上面每一步的失败模式讲清楚。
