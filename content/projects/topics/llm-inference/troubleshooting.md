---
title: 常见故障与排查
summary: 排查的第一原则是先定位阶段再动参数；显存、吞吐、尾延迟、精度四类问题各有一条最短路径。
points:
  - 显存不足、吞吐上不去、尾延迟高
  - 精度异常与输出漂移
  - 排查顺序与工具
src: "[vLLM 引擎与配置源码](https://github.com/vllm-project/vllm) · [vLLM 基准工具](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) · [批不变性基准](https://github.com/vllm-project/vllm/blob/main/benchmarks/benchmark_batch_invariance.py)"
verified: 2026-12-23
updated: 2026-12-24
math: false
ran: Python 3.14
see_also: [llm-inference/deploy-checklist, llm-inference/metrics, llm-inference/quantization, llm-inference/vllm-perf, inference-deployment/nvidia-single, llm-inference/ascend-tuning]
tags: [排障, OOM, 吞吐, 尾延迟, 精度]
---

## 一条总原则

先确认是哪个阶段出问题，再动参数。四个阶段（排队、预填充、解码、收尾）对应四类指标，指标一对上，怀疑对象就缩小了一大半。

{{fig:troubleshooting-symptom|症状 → 第一怀疑对象 → 排查动作：先定位阶段，再动参数；顺序错了会把两个问题搅在一起。}}

## 先看什么、再看什么：三步

进来先别动参数。按固定顺序看三处，多数问题在第二步就能定位：

{{fig:troubleshooting-first-look|排查顺序：先读启动日志的三行，再读 bench serve 的输出分段，最后看系统态；启动日志决定「能不能起来、能开多少并发」，bench 输出决定「慢在哪一段」，系统态决定「是不是卡在硬件外面」。}}

**第一步：启动日志的三行。** 引擎启动时会打印整份显存账本，先看这三行：

- `Available KV cache memory: X GiB`（`vllm/v1/worker/gpu_worker.py` 第 970 行）：减去权重与实测激活峰值后，真正划给 KV 的量。它比「显存 × `gpu_memory_utilization`」小，差额就是权重 + 峰值激活 + 保留。
- `GPU KV cache size: N tokens, Maximum concurrency for M tokens per request: Kx`（`vllm/v1/core/kv_cache_utils.py` 第 1201 行起）：N 是块池能装的 token 数，M 是 `max_model_len`，K 是「按最长请求算」的并发上限。K 远小于目标并发时，先减 `max_model_len` 或开 KV 量化，别去调 `max_num_seqs`。
- `Chunked prefill is enabled with max_num_batched_tokens=...`（`vllm/config/scheduler.py` 第 431 行）与 `Using X attention backend out of potential backends: [...]`（`vllm/platforms/cuda.py` 第 538 行）：确认分块预填充开着、注意力后端不是回退到的通用实现。

**第二步：bench serve 的输出分段。** 见下面「判读 vllm bench serve 的输出」一节。

**第三步：系统态。** 看三件事：显存是否贴着上限（贴顶意味着 KV 没余量，下一步就是抢占或 OOM）、SM 频率有没有掉（降频会让同样配置忽快忽慢）、有没有别的进程在抢卡。常用命令：

- NVIDIA：`nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,clocks.sm,clocks.mem --format=csv -l 1`，或 `nvidia-smi dmon -s um` 看时间序列。
- 昇腾：`npu-smi info` 看芯片利用率与显存；具体子命令随 CANN 版本变化，先 `npu-smi --help` 确认（**未核实**具体字段名）。

一条必须记住的判读：**解码阶段 GPU 利用率低是正常的**。解码每步只算一个 token，受显存带宽限制（见 [Roofline]({{base}}/project/llm-inference/roofline/)），利用率三四十个百分点也可能是满载。把 GPU util 当成「跑没跑满」的唯一判据，会把调参方向带偏；看步时间与带宽更可靠。

## 显存不足：启动期还是运行期

{{fig:troubleshooting-oom|启动期 OOM 与运行期 OOM 的两条排查路径：一条查固定开销，一条查随并发增长的部分。}}

**启动期 OOM** 是固定开销太大：权重 + 激活峰值 + 预留。对策按代价从低到高：降 `gpu_memory_utilization`、降 `max_model_len`、换更小的量化档位。

**运行期 OOM** 是随并发增长的那部分失控：KV 涨得比预期快。对策：降 `max_num_seqs`（或用 `max_num_active_seqs` 只压 RUNNING 准入）、开 KV 量化（`cache_dtype` 设 fp8）、换 MLA 结构的模型、检查是否有请求绕过准入塞进超长提示词。

判断方法很直接：看启动日志里的 KV cache 容量数字，再看运行时的显存曲线。前者决定「能不能起来」，后者决定「能撑多久」。

## 吞吐上不去的五个原因

按排查代价从低到高：

1. **批太小。** 看每一步的**实际**批大小，而不是配置值——`max_num_seqs` 是上限，不是实际值。
2. **注意力后端不是最优。** 启动日志会打印选中的后端；不兼容通常在启动期报错，但「能跑但不是最快」也会慢。
3. **并行方式不对。** 张量并行跨机器走 IB/RoCE，比机内 NVLink 慢一个量级；能放机内就不要跨机。
4. **CPU 侧卡住。** 分词、去分词、请求序列化都在 API 进程里，CPU 满了 GPU 会等。
5. **前缀缓存命中率低。** 命中率低意味着每个请求都在重算预填充，看指标里的缓存命中计数。

## 尾延迟尖峰

ITL 的尖峰几乎总是这四个来源之一：

- **排队**：到达比处理快，看排队长度。
- **长提示词**：一个长预填充把整批解码卡住，分块预填充与 `long_prefill_token_threshold` 就是为它准备的。
- **抢占**：显存不够时把请求挤出去重算或换出，看抢占计数。
- **KV 传输**：PD 分离部署时跨节点搬 KV 的抖动。

TPOT 是均值，会把尖峰抹平，所以排查尾延迟必须看 ITL 的分位数。

## 精度异常与输出漂移

按「先排除最容易错的」排序：

1. **chat template 与分词器**。最高频的坑，而且不报错。
2. **量化**。权重量化与 KV 量化都会掉精度；先关掉量化跑一遍基线，再逐项打开。
3. **采样参数**。温度、top-p、惩罚项、随机种子。
4. **批不变性**。同一个请求在不同批大小下数值结果可能不同——批内矩阵乘的分块方式不同造成的。vLLM 提供 `VLLM_BATCH_INVARIANT=1` 批不变模式（要求 NVIDIA GPU 计算能力 ≥ 9.0），让结果不随批的组成变化；仓库里 `benchmarks/benchmark_batch_invariance.py` 专门测它的性能开销。做严格回归或复现实验时，这是必须打开的开关。

## 工具箱

- `vllm bench serve`：TTFT、TPOT、ITL、吞吐、goodput 一次齐；支持开环 `--request-rate`、`--max-concurrency`、旁路探测 `--probe-request-rate`、带 `cache_salt` 的预热 `--num-warmups`。
- `--profile`：配合 profiler 看内核级时间分布。
- 启动日志：KV cache 容量、注意力后端、批参数分档结果。
- 运行指标：排队长度、抢占计数、前缀缓存命中、显存水位。
- 系统态：`nvidia-smi` / `nvidia-smi dmon`（NVIDIA）或 `npu-smi info`（昇腾），看显存水位、频率与利用率。

## 判读 vllm bench serve 的输出

`vllm bench serve` 按固定顺序打印三段（`vllm/benchmarks/serve.py` 第 1355–1399 行与第 1566–1569 行）：吞吐段、延迟段（TTFT / TPOT / ITL / E2EL）、逐请求明细。读法如下：

{{fig:troubleshooting-bench-readout|bench serve 三段输出怎么读：吞吐段先看每并发出流与 Peak concurrent，延迟段看 TTFT 与 ITL 的 P99/均值比，最后做自洽性检查。}}

用输出里的数字把几件事算出来（示例数字，量级估计）：

```python
# 一次压测的 bench serve 摘要（示例数字，量级估计）
out_tok_s, req_s, peak_conc = 1850.0, 3.4, 24        # 并发峰值冲到 24
ttft_mean, ttft_p99 = 210.0, 410.0                    # ms
tpot_mean, itl_mean, itl_p99 = 14.0, 14.5, 52.0       # ms
print(f"每并发输出吞吐：{out_tok_s / peak_conc:.1f} tok/s")
print(f"平均每个请求输出：{out_tok_s / req_s:.0f} token")
print(f"TTFT P99 / Mean = {ttft_p99 / ttft_mean:.2f}  → > 2 说明排队或长预填充占了大头")
print(f"ITL P99 / Mean = {itl_p99 / itl_mean:.2f}  → > 3 说明解码被抢占或长预填充打断")
print(f"TPOT {tpot_mean} ms vs ITL 均值 {itl_mean} ms：差得远说明有停顿被均值抹平")
```

```output
每并发输出吞吐：77.1 tok/s
平均每个请求输出：544 token
TTFT P99 / Mean = 1.95  → > 2 说明排队或长预填充占了大头
ITL P99 / Mean = 3.59  → > 3 说明解码被抢占或长预填充打断
TPOT 14.0 ms vs ITL 均值 14.5 ms：差得远说明有停顿被均值抹平
```

判读规则（阈值是量级判断，不是硬标准）：

- **Peak concurrent requests 远小于 `max_num_seqs`**：压测的到达率不够，瓶颈在客户端不在引擎——先加并发或提高 `--request-rate` 再看。
- **TTFT 的 P99 ÷ 均值 > 2**：排队（排队长度在涨）或长预填充（看分块预填充是否开着、`long_prefill_token_threshold` 是否压住了）。这两者要分开验证，规则见 [调度器]({{base}}/project/llm-inference/scheduler/)。
- **ITL 的 P99 ÷ 均值 > 3**：解码被抢占（看抢占计数）、长预填充切得不够碎，或 PD 分离时 KV 传输抖动。TPOT 是均值，会把这类尖峰抹平，所以尾延迟必须看 ITL 的分位数。
- **吞吐段还有两个提示**：`Request goodput (req/s)` 只有传了 `--goodput` 才打印；`Output token throughput` 与 `Peak output token throughput` 的差反映突发性，两者都不表示配置错误。

## 一个可运行的诊断脚本

```python
def diagnose(ttfts, itls, slo_ttft=300, slo_itl=20):
    """给定一次压测的样本，判断瓶颈落在哪一类。"""
    def pct(xs, p):
        xs = sorted(xs)
        k = (len(xs) - 1) * p / 100
        lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
        return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)

    mean_itl = sum(itls) / len(itls)
    p99_itl = pct(itls, 99)
    p95_ttft = pct(ttfts, 95)
    verdict = []
    if p95_ttft > slo_ttft:
        verdict.append("排队或预填充：看排队长度与长提示词")
    if p99_itl > 3 * mean_itl:
        verdict.append("解码被打断：看抢占计数与长预填充")
    if mean_itl > slo_itl:
        verdict.append("解码本身慢：看批大小、量化与注意力后端")
    return verdict or ["指标都在目标内"]


ttfts = [180, 210, 190, 240, 320, 205, 190, 410]
itls = [12, 11, 13, 12, 48, 12, 11, 13, 12, 10, 55, 12]
for line in diagnose(ttfts, itls):
    print("→", line)
```

```output
→ 排队或预填充：看排队长度与长提示词
```

## 多机与 PD 分离场景的额外故障

单机排查完，再往上加两层网络，故障面会明显变大：

- **集合通信初始化失败。** NCCL（NVIDIA）或 HCCL（昇腾）建链失败通常表现为启动卡住或直接退出。先看网卡与 rail 是否配对、IB/RoCE 链路是否 up、环境变量是否指向了正确的网卡。
- **KV 传输超时或重试。** PD 分离时预填充侧把 KV 推给解码侧，传输抖动会直接变成 ITL 尖峰。看传输队列长度与重试计数；必要时先退回混合部署，确认是传输问题还是调度问题。
- **两个池的比例失调。** 预填充池太小会让解码池空等（TTFT 变差），太大又会让解码侧显存吃紧。先用压测测出两阶段的单位成本，再按比例配。
- **故障域放大。** 一台机器掉线会连带它上面的 KV 与在跑的请求。看故障域划分与恢复策略，参考 [故障域与降级]({{base}}/project/ai-servers/failure-domain/)。

## 怎么写一份能复用的排查记录

排查最贵的成本不是找问题，而是下次遇到同类问题时重新找一遍。记录只要五栏：

| 栏位 | 内容 | 例子 |
| --- | --- | --- |
| 症状 | 哪个指标、什么形状 | ITL P99 是均值的 5 倍，集中在长提示词请求 |
| 假设 | 你认为的原因 | 长预填充阻塞了同批的解码 |
| 动作 | 只改一处 | 打开分块预填充并设 `long_prefill_token_threshold` |
| 结果 | 同一口径下的前后对比 | ITL P99 从 55 ms 降到 18 ms，goodput 下降 4% |
| 结论 | 留下还是回退 | 留下，并把阈值写进部署清单 |

五栏写下来，下一次同样的症状就能直接查表。

## 常见误区

1. **先调参数再看指标。** 参数改动会掩盖原始症状。
2. **用 TPOT 排查尾延迟。** 它是均值，尖峰被抹平了。
3. **把 OOM 一律当成「显存不够」。** 可能是预留、碎片，也可能是超长提示词绕过准入。
4. **精度问题先怀疑模型。** 多半是模板或量化。
5. **做严格回归却没开批不变性。** 同一个请求换个批大小结果就变，回归结论不成立。

下一步：[最小可运行实验]({{base}}/project/llm-inference/lab/) 用纯 NumPy 把分页 KV 与连续批处理跑一遍。
