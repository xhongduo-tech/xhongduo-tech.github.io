---
title: 部署清单与调参速查
summary: 上线前把四层检查做完；调参按显存 → 批 → 延迟目标 → 验证的顺序走，一次只动一类参数，用同一压测口径比 goodput。
points:
  - 上线前的检查项
  - 每个参数的含义与推荐起点
  - 变更后的回归验证
src: "[vLLM 配置源码](https://github.com/vllm-project/vllm/blob/main/vllm/config/) · [引擎参数解析](https://github.com/vllm-project/vllm/blob/main/vllm/engine/arg_utils.py) · [vLLM 部署文档](https://docs.vllm.ai/)"
verified: 2026-12-23
updated: 2026-12-24
math: false
ran: Python 3.14
see_also: [inference-deployment/nvidia-tuning, llm-inference/memory-ledger, llm-inference/metrics, llm-inference/vllm-perf, inference-deployment/acceptance, inference-deployment/nvidia-production, inference-deployment/nvidia-single, llm-inference/troubleshooting]
tags: [部署, 调参, 清单, 显存, 批大小]
---

## 上线前的四层检查

{{fig:deploy-checklist-layers|上线前的四层检查：模型、环境、参数、观测与回滚；每层都有可执行的检查项。}}

**模型层**

- 权重来源与哈希（优先 safetensors，避免 pickle 带来的执行风险）。
- 分词器与 chat template 必须与训练一致。错了不会报错，只会静默掉质量。
- 先定一个可复现的精度基线，再谈量化。

**环境层**

- 驱动、运行时与框架的版本对应关系（版本矩阵）。
- 镜像装了什么、体积多大、能不能分层缓存。
- 压测环境与生产环境一致。

**参数层**

- 显存预算、批参数、分块预填充与抢占开关，见下表。

**观测与回滚层**

- 指标与告警：TTFT、TPOT、排队长度、抢占计数、显存水位。
- 压测口径与基线：用 `--goodput` 把 SLO 交给工具。
- 回滚脚本与变更记录。

## 参数速查

以 2026 年 12 月 main 分支的源码为准（`vllm/config/` 与 `vllm/engine/arg_utils.py`）：

| 参数 | 默认值 | 作用 | 调它解决什么 |
| --- | --- | --- | --- |
| `gpu_memory_utilization` | `None` → 可扩展 KV 时 1.0，否则 0.92 | 显存预算 | 启动 OOM；想给 KV 多留一些 |
| `max_model_len` | 由模型配置推导 | 单请求最长上下文 | KV 预留过大、并发上不去 |
| `block_size` | 64（后端可按内核要求调整） | KV 块粒度 | 内部碎片；内核兼容性 |
| `max_num_seqs` | 按档：1024 或 256 | 单步最大序列数 | 吞吐与尾延迟的平衡 |
| `max_num_batched_tokens` | 按档：16384 / 8192 / 2048 | 单步 token 预算 | 预填充与解码谁优先 |
| `max_num_active_seqs` | `None` | RUNNING 准入上限（必须 ≤ `max_num_seqs`） | 只想压小解码批、不动 runner 容量 |
| `max_num_queued_reqs` | `None` | 在途请求上限，超限返回 503 | 排队失控、延迟被拖垮 |
| `enable_prefix_caching` | `True` | 前缀复用 | 多轮对话省预填充 |
| `cache_dtype`（KV） | `auto`（可设 fp8） | KV 精度 | 提并发、降 KV 字节 |
| `long_prefill_token_threshold` | 0（关闭） | 长预填充封顶 | 尾延迟尖峰 |
| `enable_chunked_prefill` | `True` | 分块预填充 | TTFT 与 TPOT 的冲突 |
| `pp_microbatch_min_tokens` | 4096 | 流水线并行每步预填充下限 | 流水线气泡 |

!!! hint "批参数的默认值不是写死的"
    `vllm/config/scheduler.py` 里的 `DEFAULT_MAX_NUM_SEQS = 128`、`DEFAULT_MAX_NUM_BATCHED_TOKENS = 2048` 只是测试用的兜底值。真正生效的默认值由 `EngineArgs.get_batch_defaults()` 按显存与使用场景分档：显存 ≥160 GiB 的卡用 16384 / 1024；≥70 GiB 且不是 A100 的卡（如 H100、H200）离线 16384、在线 8192，序列数 1024；其余卡离线 8192、在线 2048，序列数 256。源码注释还专门提到：给 A100 设很大的 `max_num_batched_tokens` 反而会掉吞吐。

## 按卡分档的推荐起点

「默认值」是上游按显存与使用场景给的起点，「推荐值」是你在起点上按 SLO 再调的一步。先把起点记牢（源码位置：`vllm/engine/arg_utils.py` 的 `EngineArgs.get_batch_defaults()`）：

| 卡与显存档 | 在线 batched_tokens | 在线 seqs | 离线 batched_tokens | 离线 seqs |
| --- | --- | --- | --- | --- |
| ≥ 160 GiB（B200 / B300） | 16384 | 1024 | 16384 | 1024 |
| ≥ 70 GiB 且非 A100（H100 / H200） | 8192 | 1024 | 16384 | 1024 |
| 其余（A100 80G、24 GiB 卡） | 2048 | 256 | 8192 | 256 |

{{fig:deploy-checklist-tiers|分档默认值：三档卡各自的在线 / 离线 token 预算与序列数；A100 被单独排在最小一档，源码注释写明给它设大 token 预算反而掉吞吐。}}

在这条起点的上或下怎么挪，有一条经验性路线（**经验判断，不是源码默认**，用你的压测口径确认）：

- **在线低延迟对话**（TPOT 20–30 ms 量级）：`max_num_batched_tokens` 用默认档甚至再压一档（H100 在线 8192 → 4096），换 ITL 的尾部；`max_num_seqs` 按「不破 SLO 的并发」设，通常远小于默认的 1024。
- **在线高吞吐**（TTFT、ITL 都宽松）：`max_num_batched_tokens` 往 16384 走（A100 除外），`max_num_seqs` 留默认 1024，让 KV 块数成为真正的上限。
- **离线批处理**：用在线档的 2–4 倍——上游的离线档本身就是这么给的（A100 8192 vs 2048、H100 / H200 16384 vs 8192）；并发拉满，只看 goodput。
- **长上下文**（`max_model_len` ≥ 32K）：先看启动日志里 `Maximum concurrency for M tokens per request` 那行；它小于目标并发时，优先减 `max_model_len` 或开 KV 量化，而不是加 `max_num_seqs`。

## 每个参数：改大了会怎样、改小了会怎样

调参最怕「知道它管什么，不知道它把哪个指标往反方向拽」。按参数给方向：

**批与调度参数**

| 参数 | 调大 | 调小 | 怎么定 |
| --- | --- | --- | --- |
| `max_num_batched_tokens` | 单步 token 多：预填充吞吐涨、ITL 尖峰更大、启动更易 OOM（临时缓冲与 LoRA 等静态缓冲按它分配，`vllm/config/scheduler.py` 第 367–373 行有注释） | 步数多、权重读取的占比上升，吞吐降，但 ITL 更平稳 | 在线从默认档起；A100 别手动拉大（PR #17885） |
| `max_num_seqs` | runner 槽位多（per-request 缓冲与 CUDA graph 的 padded 缓冲按它分配），能接下更多解码请求，但要 KV 块装得下 | 解码批小、吞吐降、排队变长 | 它同时是 `max_num_active_reqs` 的默认值；不是并发上限 |
| `max_num_active_seqs` | 放到与 `max_num_seqs` 相等即失去意义 | 只压 RUNNING 准入、不动 runner 容量；并发被限、排队变长 | 想「少放解码、多留预填充」时用；必须 ≤ `max_num_seqs`（`scheduler.py` 第 492–496 行校验） |
| `max_num_queued_reqs` | 在途队列堆得更长：TTFT 变差，但 503 少 | 超限直接返回 503：保护延迟但会丢流量 | 按可接受的排队时延定，看 503 计数 |
| `long_prefill_token_threshold` | 长预填充不被封顶：TTFT 好、ITL 尖峰风险大 | 长请求被切得更碎：它自己的 TTFT 变长，别人的 ITL 更稳 | 默认 0（关）；只在有别的请求时生效（`scheduler.py` 的 `_effective_long_prefill_threshold`） |

**显存与 KV 参数**

| 参数 | 调大 | 调小 | 怎么定 |
| --- | --- | --- | --- |
| `gpu_memory_utilization` | 留给 KV 的多、并发高；风险是其它进程或 profiler 估算偏差导致运行期 OOM | 少给 KV，并发降 | 默认 `None`（可扩展 KV 时 1.0，否则 0.92）；启动日志会打印维持原 KV 容量的建议值 |
| `max_model_len` | 单请求天花板高，但「按最长序列算的并发」下降 | 长请求被拒（超出上下文） | 按业务最长上下文设，别照抄模型配置上限 |
| `block_size` | 元数据少、块表短，内部碎片大 | 碎片小，块表长、块头开销大 | 默认 64；改之前看注意力后端对块大小的约束 |
| `kv_cache_dtype`（`--kv-cache-dtype`，配置字段 `cache_dtype`） | fp8 时 KV 字节减半、并发上限约翻倍，代价是精度 | `auto` / bf16：精度好、显存紧 | 先跑精度基线再开，用同一回归口径验证 |
| `enable_prefix_caching` | 命中率高时省下整段预填充 | 关掉省哈希与共享块的开销，但每个请求都要重算 | 默认 `True`；多轮对话与共享系统提示词时别关 |

!!! warning "别把它们当独立旋钮"
    `max_num_seqs`、`max_num_batched_tokens`、`gpu_memory_utilization` 是一起生效的：KV 块不够时，`max_num_seqs` 再大也会被抢占顶回来；token 预算太大时，单步时间会把 TPOT 抬上去。所以次序才是「先显存 → 再批 → 再延迟目标」。

## 调参顺序

{{fig:deploy-checklist-order|调参顺序：先显存、再批、再延迟目标、最后验证；每一步只动一类参数。}}

每一步的检查点：

1. **显存**：服务能起来，启动日志里的 KV cache 容量符合预期。
2. **批**：吞吐上去，TPOT 没有明显恶化。
3. **延迟目标**：P99 达标，抢占计数接近 0。
4. **验证**：同一口径下 goodput 上升，才算改对。

反过来调（先压延迟再扩批）几乎总会得到一个「指标都好看但吞吐很低」的配置。

## 变更后的回归验证

{{fig:deploy-checklist-regression|回归验证环：固定口径 → 跑压测 → 记四个数 → 与基线比 → 留下或回退；每一轮只动一类参数。}}

1. **固定口径**：同一数据集与长度分布、同一 `--max-concurrency` 或 `--request-rate`、同一 `--goodput` SLO。开环与闭环压测不要混着比（定义见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)）。
2. **预热**：每次压测前先跑暖机请求（`--num-warmups`），别把 CUDA graph 捕获、权重加载与分词器首次分配算进延迟。
3. **一次只动一类参数**：改 `max_num_batched_tokens` 就别同时改 `gpu_memory_utilization`。
4. **至少跑两个到达率**：低负载看延迟有没有恶化，目标负载看排队、抢占与 goodput。
5. **记四个数**：goodput、P99 TTFT、P99 ITL、显存水位；命令与输出一起存下来。
6. **判定**：goodput 升且 P99 ITL 不破 SLO 才留下；否则回退，并把拒绝理由写进变更记录。

goodput 是唯一能把「吞吐」与「延迟」合成一个数的指标：请求完成且 TTFT、TPOT、E2EL 都不超 SLO 才算「好」。口径就在 `vllm/benchmarks/serve.py`：用 `--goodput ttft:300 tpot:20` 这样的键值对传阈值（第 2007–2015 行，帮助文本注明参考 DistServe 论文），工具逐请求判定后打印 `Request goodput (req/s)`。下面用一个合成分布（示例数字，量级估计）看一次对比：

```python
import random

random.seed(7)                        # 固定种子，任何人重跑都一样
TTFT_SLO, ITL_SLO = 300.0, 20.0       # ms
base = [(random.lognormvariate(5.2, 0.35), random.lognormvariate(2.3, 0.30)) for _ in range(1000)]
cand = [(t * 0.96, i * 1.04) for t, i in base]   # 候选：TTFT 好 4%，ITL 差 4%

def report(name, rows):
    ok = sum(1 for ttft, itl in rows if ttft <= TTFT_SLO and itl <= ITL_SLO)
    print(f"{name}：达标 {ok}/{len(rows)} = {ok / len(rows):.1%}（goodput 口径，阈值 ttft {TTFT_SLO:.0f} / itl {ITL_SLO:.0f} ms）")

report("基线", base)
report("候选", cand)
```

```output
基线：达标 907/1000 = 90.7%（goodput 口径，阈值 ttft 300 / itl 20 ms）
候选：达标 916/1000 = 91.6%（goodput 口径，阈值 ttft 300 / itl 20 ms）
```

两行数字看的是「哪个方向丢的请求更多」。示例里候选把 TTFT 拉好 4%、把 ITL 拉差 4%，goodput 略升所以按规则留下；但换成 ITL 更紧的 SLO，同样的改法就会降。这正是 goodput 比「吞吐」更适合做回归判据的原因：它不会让一个把尾延迟拖崩的「吞吐提升」蒙混过关。

## 复算：默认批参数怎么分档

```python
def batch_defaults(device_gib, device_name, usage):
    """复现 vLLM 的分档默认批参数（vllm/engine/arg_utils.py 的 get_batch_defaults）。"""
    name = device_name.lower()
    if device_gib >= 160:
        tokens = {"offline": 16384, "online": 16384}
        seqs = 1024
    elif device_gib >= 70 and "a100" not in name:
        tokens = {"offline": 16384, "online": 8192}
        seqs = 1024
    else:
        tokens = {"offline": 8192, "online": 2048}
        seqs = 256
    return tokens[usage], seqs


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

## 常见误区

1. **一上来就调批大小。** 显存没定好之前，批大小调出来的数字没有意义。
2. **同时改三个参数。** 出了问题不知道是哪一个造成的。
3. **只看吞吐不看 P99。** 吞吐涨了、尾延迟崩了，用户体验是变差的。
4. **用默认批参数跑生产。** 默认值是分档给的起点，不是为你的负载调好的。
5. **忘了 503 也是一个信号。** `max_num_queued_reqs` 触顶说明容量不够，而不是「参数太小」。

下一步：[常见故障与排查]({{base}}/project/llm-inference/troubleshooting/) 把上面每一步的失败模式讲清楚。
