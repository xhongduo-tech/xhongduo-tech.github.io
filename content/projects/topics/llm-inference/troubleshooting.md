---
title: 常见故障与排查
summary: 三条请求没有交叠，为什么压测工具显示峰值并发为三？从原始时间戳还原并发、停顿和失败，再用运行日志排查显存、吞吐和精度。
points:
  - 显存不足、吞吐上不去、尾延迟高
  - 精度异常与输出漂移
  - 排查顺序与工具
src: "[v0.35.0 在线基准的实际统计](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/serve.py) · [KV 容量](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/core/kv_cache_utils.py) · [运行指标](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/v1/metrics/loggers.py) · [批不变性](https://docs.vllm.ai/en/v0.35.0/features/batch_invariance/) · [NVIDIA SMI 指标定义](https://docs.nvidia.com/deploy/nvidia-smi/index.html)"
verified: 2026-12-27
updated: 2026-12-27
math: false
ran: Python 3.12.16
see_also: [llm-inference/deploy-checklist, llm-inference/metrics, llm-inference/quantization, llm-inference/vllm-perf, inference-deployment/nvidia-single, llm-inference/ascend-tuning]
tags: [排障, OOM, 吞吐, 尾延迟, 精度]
---

## 一条总原则

先确认是哪个阶段出问题，再动参数。四个阶段（排队、预填充、解码、收尾）对应四类指标，指标一对上，怀疑对象就缩小了一大半。

{{fig:troubleshooting-symptom|症状 → 第一怀疑对象 → 排查动作：先定位阶段，再动参数；顺序错了会把两个问题搅在一起。}}

## 先看什么、再看什么：三步

以下按 vLLM v0.35.0 的 CUDA 生成服务讨论，其他后端要核对实际日志。先留存故障窗口的请求标识、服务版本、启动参数与客户端记录。重启后再想找抢占变化或某批请求的时序，证据可能已经消失。

{{fig:troubleshooting-first-look|把引擎看到的容量、客户端经历的时间和系统负载联系到同一轮请求上。缺少某一项时，记录还不能排除哪些原因。}}

**第一步，读启动日志。**

- `Available KV cache memory` 在使用对应定容流程时显示可用于 KV 的预算。不同缓存路径的报告时机与字段可以不同。再核对最终块数和设备上真实可用空间。
- `GPU KV cache size` 和 `Maximum concurrency for M tokens per request` 描述缓存池与给定长度下的容量估计。若目标请求通常远短于 M，按实际长度和块粒度重新核算。若每一条都真的需要 M 个位置，把上限改小会拒掉它们。
- 查 `Chunked prefill is enabled` 与 `Using ... attention backend` 等提示，确认引擎用了哪条路径。日志能说明选中了什么，哪一种更快需要同一负载下的对照。

**第二步，核对请求。** 先看实际送出、成功、失败和超时数，再按请求标识对照客户端等名额、首段等待、每段间隔和结束状态。若网关主动断开，服务端成功与客户端成功可能不一致。

**第三步，分开看设备与引擎。** 一台测试机上可对照两条只读命令。第二条要求服务已经在本机开放指标端点；若有多个实例，保留标签逐个分析。

```bash
nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv
curl -fsS http://127.0.0.1:8000/metrics |
  grep -E '^vllm:(kv_cache_usage_perc|num_requests_waiting|num_requests_running|num_preemptions_total)([ {]|$)'
```

`nvidia-smi` 的 GPU 利用率是采样窗口内至少有一个内核执行的时间占比。90% 不能直接换算成九成算力或九成带宽。显存使用量还包括已分给引擎的空闲块。`vllm:kv_cache_usage_perc` 采用 0 到 1 的比例，0.8 表示约 80%。看抢占用计数器的时间增量，若进程已重启，先按进程生命周期分段。昇腾等其他平台需用本机工具做同类交叉检查，字段名和采样周期不能照搬。

## 显存不足：启动期还是运行期

{{fig:troubleshooting-oom|启动期 OOM 与运行期 OOM 的两条排查路径：一条查固定开销，一条查随并发增长的部分。}}

**启动期。** 先看失败发生在权重装入、激活剖析、KV 分配还是图捕获。若连权重本身都装不下，调小设备内存预算无法让权重变小。先确认卡与分片没有放错，再比较分片、量化或更小模型。若只在特定预填充形状或捕获阶段失败，保留原命令，只改单步词元预算或捕获路径中的一项，复核峰值。

**运行期。** 同时取设备显存、KV 占用、抢占增量和实际运行形状。若设备用量很高，KV 却有大量余块，先查非 KV 临时张量、图形状、适配器切换或外部进程。若可用块耗尽且抢占随长输入增加，限制同时在运行的请求，再回放同一批输入。抢占是引擎尝试释放块的动作，与一次设备分配失败有区别。

一个反例是设备显存始终保持 75 GiB 已用，但 KV 占用从 0.2 涨到 0.95。假设引擎已经预分配 40 GiB 池，池内使用量就从 8 GiB 涨到 38 GiB。这 30 GiB 差值不会再次出现在设备分配曲线上。

## 吞吐上不去的五个原因

按排查代价从低到高：

1. **批太小。** 看每一步的**实际**批大小，而不是配置值——`max_num_seqs` 是上限，不是实际值。
2. **注意力后端不是最优。** 启动日志会打印选中的后端；不兼容通常在启动期报错，但「能跑但不是最快」也会慢。
3. **通信占时。** 固定每次集合调用的消息大小与卡数，检查拓扑、单向发送量和实际调用时间，再看有多少与计算重叠。跨机并不自动给出某个固定的减速倍数。
4. **CPU 侧卡住。** 对齐分词、格式转换、调度、发送间隔和设备空档。用已经分词的相同输入作对照，注意同时核对输入编号。
5. **前缀复用不及预期。** 比较同一窗口查询词元和命中词元的增量，区分本来没有相同前缀、块无法命中和先前缓存已被逐出。

## 尾延迟尖峰

先分清停顿出现的位置。若慢在首个事件之前，查客户端等待、入口排队、预填充和第一段网络传输。若正文已经开始，才去看后续片段间隔。一个新请求加入等待队列，不能单独解释某条正在输出的请求停了三秒。

- **长提示词。** 将尖峰与该步实际预填充量对齐。固定到达次序，降低单步预填充量，看另一条正在解码的请求是否少等了。
- **抢占。** 看尖峰是否与抢占增量、缓存告急和随后重算同时出现。
- **跨机搬运。** 在预填充和解码分离的服务上查 KV 传输起止。首段若已由预填充侧发出，交接可能影响下一段；等交接完才发首段的实现会把等待放到 TTFT。
- **输出缓冲。** 在服务直连和网关转发两端分别记录相邻流式事件。若引擎持续生成而网关每隔一秒成批发送，改内核参数解决不了这段停顿。

整轮 ITL 分位数把长输出的更多间隔一起计入。若关心用户是否遇到过长停顿，还要先对每条请求取最大间隔，再统计超出业务门槛的请求比例。

## 精度异常与输出漂移

按「先排除最容易错的」排序：

1. **对话模板和分词器。** 先核对实际输入的词元编号、截断位置、特殊词元及停止原因。
2. **量化。** 分别改变权重精度和 KV 精度，记录同一组任务的能力差异与异常样本。
3. **采样参数**。温度、top-p、惩罚项、随机种子。
4. **批不变性。** 固定输入、解码策略和环境，只换同批请求。若输出不同，定位首次分叉并查看当步两个候选分数。在支持的环境中可再以 `VLLM_BATCH_INVARIANT=1` 做诊断对照。[v0.35.0 的平台表](https://docs.vllm.ai/en/v0.35.0/features/batch_invariance/)列出计算能力至少 8.0 的 NVIDIA GPU 等平台，仍需核对模型、内核与并行方式。生产未启用时保留原路径的回归，不能以另一种执行模式代替它。

## 工具箱

- `vllm bench serve` 支持目标发送速率、客户端并发上限和旁路探针，显式传入 `--goodput` 才会报告达标速率。
- `--profile`：配合 profiler 看内核级时间分布。
- 启动日志：KV cache 容量、注意力后端、批参数分档结果。
- 运行指标：排队长度、抢占计数、前缀缓存命中、显存水位。
- 系统态：`nvidia-smi` / `nvidia-smi dmon`（NVIDIA）或 `npu-smi info`（昇腾），看显存水位、频率与利用率。

## 判读 vllm bench serve 的输出

先看汇总，再读 `--save-result --save-detailed` 保存的逐请求记录。默认终端输出没有替你列出每条请求的明细。尤其要查 [v0.35.0 的 calculate_metrics](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/benchmarks/serve.py) 怎样计算 `max_concurrent_requests`。

{{fig:troubleshooting-bench-readout|三个请求先后完成，起止区间不重叠，但都碰到了同一个一秒桶。按秒触及的请求数与瞬时在途数含义不同。}}

该版本先取成功请求，以其中最早的开始时刻为起点分成一秒桶。每个请求从开始所属桶到结束所属桶都给计数加一，包括结束所在的桶。取最大的桶计数。下面让三条成功请求先后执行，每条用 150 毫秒。以毫秒为单位，区间左闭右开。瞬时并发用开始和结束事件扫描，恰好同刻时先结束再开始。

```python
from collections import Counter

def two_peaks(windows):
    if not windows:
        return None, None
    origin = min(a for a,b in windows)
    touched = Counter()
    events = []
    for a,b in windows:
        assert a < b
        touched.update(range((a-origin)//1000, (b-origin)//1000+1))
        events.extend([(a, 1), (b, -1)])
    active = peak = 0
    for t,delta in sorted(events):
        active += delta
        peak = max(peak, active)
    assert active == 0
    return max(touched.values()), peak

for times in [[(0,150), (200,350), (400,550)],
              [(0,150), (50,200), (100,250)],
              [(0,1000), (1000,1100)], []]:
    print(two_peaks(times))
```
```output
(3, 1)
(3, 3)
(2, 1)
(None, None)
```

前两行的工具峰值都是 3，实际瞬时峰值分别是 1 和 3。第三行还有一个落在秒边界的结束事件。照上述版本的实现，同一个桶算进了刚结束和刚开始的两条。空输入无法估出并发。我们用该发布包的统计函数和合成成功记录也复核了前三行的桶峰值，未启动推理服务。

这个差异会影响两个判断。第一，不能把每秒总输出直接除以桶峰值，称为每个用户的单流速率。第二，桶峰值不能和调度器的单步序列上限直接相减。客户端开始和结束之间还可能有等待，失败请求也被该汇总排除。若要问“服务端当时跑了几条”，需要引擎的运行态记录。

另一个反例不涉及抢占。请求甲有一次 10 毫秒的后续间隔，请求乙有九次 30 毫秒的间隔。每条都匀速且一段一个词元，逐请求 TPOT 的均值为 20 毫秒，所有 ITL 汇总的均值却是 28 毫秒。两数不同只因分母不同，不能据此断定有异常停顿。

## 一个可运行的诊断脚本

假设首段 P95 目标为 300 毫秒，后续间隔 P99 目标为 20 毫秒。先把观测和判断分开。程序只报告越线项，不依据 P99 与均值的比值猜出唯一故障。假定所有记录都有明确终态，失败请求单列，延迟输入单位是毫秒。分位数用相邻排序值线性插值，与 NumPy 默认算法一致。

```python
def percentile(xs, p):
    if not xs:
        return None
    xs = sorted(xs)
    k = (len(xs)-1)*p/100
    lo = int(k)
    hi = min(lo+1, len(xs)-1)
    return xs[lo] + (xs[hi]-xs[lo])*(k-lo)

def inspect(rows):
    passed = [(t,g) for ok,t,g in rows if ok]
    failed = len(rows)-len(passed)
    ttft = percentile([t for t,g in passed], 95)
    itl = percentile([v for t,g in passed for v in g], 99)
    print("失败", failed, "首段 P95", ttft, "间隔 P99", itl)
    for name, value, target in [("首段",ttft,300), ("间隔",itl,20)]:
        if value is None:
            print(name, "没有样本")
        elif value > target:
            print(name, "超过门槛")

inspect([(True, 200, [10]*9+[25])]*10)
inspect([(True, 180, []), (False, None, [])])
inspect([(False, None, [])])
```
```output
失败 0 首段 P95 200.0 间隔 P99 25.0
间隔 超过门槛
失败 1 首段 P95 180.0 间隔 P99 None
间隔 没有样本
失败 1 首段 P95 None 间隔 P99 None
首段 没有样本
间隔 没有样本
```

第一组的平均间隔只有 11.5 毫秒，P99 为 25 毫秒，未达到平均值的三倍也已经超标。第二组只有一条单段成功请求，没有后续间隔。第三组全部失败。把后两组空分布报成 0 毫秒，反而会给坏服务打高分。真实回放还要保留失败前已输出的文字和中断位置，并按请求核算验收比例。

## 多机与 PD 分离场景的额外故障

单机排查完，再往上加两层网络，故障面会明显变大：

- **集合通信初始化失败。** NCCL（NVIDIA）或 HCCL（昇腾）建链失败通常表现为启动卡住或直接退出。先看网卡与 rail 是否配对、IB/RoCE 链路是否 up、环境变量是否指向了正确的网卡。
- **KV 传输超时或重试。** 分开看源端准备、拷贝、目标端排队与首段发送时间，再对照同一输入在混合服务上的表现。
- **两个池的比例失调。** 预填充供给不足时解码池会等；预填充供给超过下游能力时，积压位置还取决于准入方式和在途缓存放在哪一侧。
- **故障域放大。** 一台机器掉线会连带它上面的 KV 与在跑的请求。看故障域划分与恢复策略，参考 [故障域与降级]({{base}}/project/ai-servers/failure-domain/)。

## 怎么写一份能复用的排查记录

排查最贵的成本不是找问题，而是下次遇到同类问题时重新找一遍。记录只要五栏：

| 栏位 | 内容 | 例子 |
| --- | --- | --- |
| 症状 | 哪个指标、什么形状 | ITL P99 是均值的 5 倍，集中在长提示词请求 |
| 假设 | 你认为的原因 | 长预填充阻塞了同批的解码 |
| 动作 | 只改一处 | 保持分块已开启，只降低 long_prefill_token_threshold |
| 结果 | 同一口径下的前后对比 | ITL P99 从 55 ms 降到 18 ms，goodput 下降 4% |
| 结论 | 是否满足预先写好的验收条件 | 若要求达标速率不降，则回退；若允许下降 5% 换取 P99 低于 20 毫秒，独立复跑再判断 |

五栏写下来，下一次同样的症状就能直接查表。

## 常见误区

1. **先调参数再看指标。** 参数改动会掩盖原始症状。
2. **用 TPOT 排查尾延迟。** 它是均值，尖峰被抹平了。
3. **把 OOM 一律当成「显存不够」。** 可能是预留、碎片，也可能是超长提示词绕过准入。
4. **只保留最终回答。** 缺少实际输入与停止原因，就很难区分模板变化和计算偏差。
5. **把诊断配置直接当生产验收。** 若为定位问题临时切换了内核或执行模式，还要回到目标配置复测。

下一步：[最小可运行实验]({{base}}/project/llm-inference/lab/) 用纯 NumPy 把分页 KV 与连续批处理跑一遍。
