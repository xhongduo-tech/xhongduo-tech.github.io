---
title: 监控与告警：利用率、显存、温度与链路
summary: GPU 利用率 95% 不代表算力用满，温度正常不代表没有降频。监控要分四层：硬件、运行时、引擎、业务，用关联键串成一条线，再把每条硬件告警接到用户可见的症状上。
points:
  - 必看的硬件指标
  - 怎样把硬件指标对上服务指标
  - 常见误报
src: "[DCGM 用户指南](https://docs.nvidia.com/datacenter/dcgm/latest/user-guide/feature-overview.html) · [dcgm-exporter](https://github.com/NVIDIA/dcgm-exporter) · [vLLM 健康检查源码](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/serve/instrumentator/health.py) · [vLLM 指标源码](https://github.com/vllm-project/vllm/blob/main/vllm/v1/metrics/loggers.py) · [vLLM-Ascend MS Service Metric](https://github.com/vllm-project/vllm-ascend/blob/main/docs/source/user_guide/ms_service_metric.md)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [ai-servers/cluster-scheduling, ai-servers/failure-domain, llm-inference/metrics, inference-deployment/nvidia-production, inference-deployment/rollout, inference-deployment/cloud-cost, inference-deployment/cloud-k8s]
tags: [监控, DCGM, Prometheus, 告警, vLLM]
---

## 一排绿灯，用户却在投诉

值班时最常见的场面：看板上 8 张卡的利用率都在 90% 以上，显存 60%，温度 70℃，链路图表没有红线，但推理接口的 P99 已经比上周慢了 40%。

这不一定是监控坏了，而是**看错了层**。硬件指标只能回答「机器在干什么」，回答不了「请求等了多久、为什么等」。要把这两件事接起来，需要四层指标加一个关联键。

{{fig:monitoring-layers|四层指标各管一段：业务层看结果，引擎层看排队与 KV，运行时层看错误，硬件层看利用率、显存、温度与链路。右侧是每层需要的关联键。}}

四层的用法相反：**排障时从业务往下钻**（哪个时间段慢 → 哪个副本 → 哪张卡的任务在跑 → 那段时间卡在干嘛）；**做容量规划时从硬件往上算**（这张卡的算力能换成多少 tokens/s → 换算成多少 QPS）。中间两层（引擎与运行时）就是两头的翻译器。

## 硬件必看指标：按问题分组

DCGM 的字段有几百个，[dcgm-exporter](https://github.com/NVIDIA/dcgm-exporter) 把它们转成 Prometheus 指标。实践中真正需要盯的只有六组：

{{fig:monitoring-dcgm-groups|六组 DCGM 指标各自回答一个问题，以及最容易误读的地方。字段全名带 DCGM_FI_DEV_ / DCGM_FI_PROF_ 前缀。}}

| 要回答的问题 | 字段（前缀 `DCGM_FI_DEV_`） | 怎么读 | 告警思路 |
| --- | --- | --- | --- |
| 卡忙不忙 | `GPU_UTIL`、`MEM_COPY_UTIL` | 时间占比，不是算力占比 | 仅看趋势，不建议单指标报警 |
| 显存够不够 | `FB_USED`、`FB_FREE` | 看 1 小时趋势与增长斜率 | 持续高位 + 引擎排队才报警 |
| 热不热 | `GPU_TEMP`、`MEMORY_TEMP` | 看是否逼近厂商阈值 | 接近阈值或开始降频才报警 |
| 有没有降频 | `SM_CLOCK`、`CLOCK_THROTTLE_REASONS` | 实际时钟 vs 标称 | 时钟掉 10% 以上持续 5 分钟 |
| 卡有没有坏 | `XID_ERRORS`、`UNCORRECTABLE_REMAPPED_ROWS`、`ROW_REMAP_FAILURE` | XID 非零即事件 | XID 79、remap 失败立即摘卡 |
| 链路通不通顺 | `NVLINK_BANDWIDTH_TOTAL`、`PCIE_REPLAY_COUNTER` | 对比同组其他节点 | 带宽同比下降 30% 以上 |

两个使用细节经常被忽略：

1. **dcgm-exporter 会给每条样本打上 GPU、UUID、Hostname 等标签。** 按 UUID 聚合还是按 Hostname 聚合，结果差很多：切了 MIG 之后一张物理卡会出多条，按 Hostname 求和会把两条切片加在一起，看起来「显存翻倍」。
2. **XID 是「事件」不是「度量」。** `DCGM_FI_DEV_XID_ERRORS` 报的是最近一次错误的编号，查告警要看 dmesg 或 DCGM 事件日志里的历史序列；只看当前值会漏掉已恢复的故障。

## 陷阱：GPU util 95% ≠ 算力用满

`GPU_UTIL` 的定义是「过去一段采样窗口里，至少有一个 kernel 在运行的时间占比」。它回答的是「卡有没有在干活」，不是「算力用得多满」。

{{fig:monitoring-util-trap|20 毫秒的时间轴上，只要每段都有 kernel 在跑，util 就是 95%；但矩阵单元真正在算的只占 35%。两行格子对比，就能看出 util 与有效算力的差距。}}

造成这种差别的原因在推理里很典型：

- **解码阶段每步只算一个 token**，kernel 启动与数据搬运占了大头，SM 大量时间在等内存。
- **小 kernel 串行**：RMSNorm、采样、KV 拷贝这些碎片 kernel 各自只占一小段时间，但每一小段都让 util 计为「忙」。
- **KV cache 的读写**计入 `MEM_COPY_UTIL`，并不进矩阵单元。

所以评估「这卡有没有被吃满」，要么看更细的管道指标（DCGM 的 `DCGM_FI_PROF_SM_ACTIVE` 等 profile 字段需要按采集配置显式开启），要么直接把服务指标算成 MFU/MBU：时间账本里那个「理论上限 vs 实测吞吐」的比值。

## 把硬件指标对上服务指标

引擎侧不需要另外造一套指标。vLLM 的 Prometheus 导出在 `vllm/v1/metrics/loggers.py`（2026-12-23 main），关键指标按「队列 → 阶段 → 结果」分成三组：

- **队列**：`vllm:num_requests_running`、`vllm:num_requests_waiting`（等待原因还有 `num_requests_waiting_by_reason`）、`vllm:kv_cache_usage_perc`、`vllm:num_preemptions`。
- **阶段耗时**：`vllm:request_queue_time_seconds`、`vllm:request_prefill_time_seconds`、`vllm:request_decode_time_seconds`。
- **用户看到的延迟**：`vllm:time_to_first_token_seconds`、`vllm:inter_token_latency_seconds`、`vllm:e2e_request_latency_seconds`、`vllm:request_time_per_output_token_seconds`。

把它们和 DCGM 并排看，就能区分几种长得很像的「变慢」：

| 症状 | 对应引擎信号 | 对应硬件信号 |
| --- | --- | --- |
| TTFT 变长、整体吞吐没跌 | `waiting` 上升、`queue_time` 上升 | 另一副本故障 / prefill 卡多 |
| TPOT 变长、等待数不变 | `inter_token_latency` 上升 | 时钟降频、链路降速 |
| 突刺式变慢 | `num_preemptions` 上升、KV 使用率触顶 | 显存压力（`FB_USED` 高位） |
| 请求直接失败 | 成功计数掉、引擎错误 | XID、remap 失败、health 503 |

健康检查也分两种，[`vllm/entrypoints/serve/instrumentator/health.py`](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/serve/instrumentator/health.py) 里写得很清楚：

- `/health` 调 `client.check_health()`，引擎死了就返回 503，并触发 `terminate_if_errored` 走终止流程；它适合做 **liveness**（进程还活着吗）。
- `/health_generate` 会检查每个引擎 rank 能否真的跑模型，失败时返回 503 带 `reason`，默认每个 rank 等 20 秒（`timeout_s` 可调）；它适合做 **readiness**（能不能接新流量），不适合每秒打。

昇腾侧对应的能力在 vLLM-Ascend 的 `docs/source/user_guide/ms_service_metric.md`：通过 `ms-service-metric` 采集运行时指标并以 Prometheus 格式导出，分 `basic` 与 `detail` 两档；`detail` 含每步耗时等高开销指标，默认不开。文档特别提醒：用 `/set_metrics_level` 在线切换只改内存不写回 `runtime_config.json`，两条通道不要混用，否则下一次配置热重载会把级别静默改回去。**监控采集本身有开销，默认只开便宜的，排查时再提级。**

## 告警要接到「用户会看到什么」

一个只有硬件视角的告警，值班收到后不知道该不该动业务。把每条硬件事件接到可观测信号、用户症状和处置动作，才是一个可执行的告警。

{{fig:monitoring-alert-chain|三条告警链：掉卡、链路降速、过热降频。每条都从硬件事件接到用户症状和值班动作，区分「节点不可用」与「副本不可用」。}}

搭这套链路时，有两个工程细节值得写进规范：

- **节点不可用 ≠ 副本不可用。** 前者触发摘除与调度；后者才是业务事件，决定是否扩容、是否降级。把两者分开，能消掉一大半夜晚误呼。
- **慢节点的定义是对比出来的。** 同一 TP 组的每步耗时取中位数，用 MAD（中位数绝对偏差）做稳健 z 分数，超过阈值就标记——这比绝对阈值更适合不同批次、不同型号混跑的集群。

把这段算成代码，就是一个能直接放进巡检脚本的片段：

```python
import random
import statistics

random.seed(7)
nodes = [f"node-{i}" for i in range(8)]
# 正常节点每步 10.0 ms；node-5 的卡降频，每步涨到 13.2 ms（+32%）
step_ms = {
    n: [round(random.gauss(10.0 if n != "node-5" else 13.2, 0.35), 2) for _ in range(50)]
    for n in nodes
}
meds = {n: statistics.median(v) for n, v in step_ms.items()}
base = statistics.median(meds.values())
mad = statistics.median(abs(m - base) for m in meds.values()) or 0.05
for n in nodes:
    z = (meds[n] - base) / (1.4826 * mad)
    print(f"{n}: 中位每步 {meds[n]:.2f} ms, 稳健 z = {z:+.1f}" + ("  <-- 慢节点" if z > 3 else ""))
```

```output
node-0: 中位每步 9.97 ms, 稳健 z = -1.6
node-1: 中位每步 10.11 ms, 稳健 z = +0.4
node-2: 中位每步 10.09 ms, 稳健 z = +0.1
node-3: 中位每步 10.02 ms, 稳健 z = -0.9
node-4: 中位每步 10.07 ms, 稳健 z = -0.1
node-5: 中位每步 13.18 ms, 稳健 z = +43.9  <-- 慢节点
node-6: 中位每步 10.11 ms, 稳健 z = +0.4
node-7: 中位每步 10.00 ms, 稳健 z = -1.1
```

阈值取 3 是个起点：它会在 8 个节点里稳定地把 32% 的偏移挑出来，同时不会把 ±2% 的噪声当故障。真实集群里应该按 TPOT P99 的目标反推「多慢算慢」：例如 TPOT 目标 40 ms、单步 10 ms，那么慢 30% 就已经吃掉了四分之三的余量。

## 常见误报

1. **显存一直占着 90% 报警**：推理引擎是按水位预留 KV 空间的，占用高是常态；要看的是「KV 使用率触顶 + 排队上升 + 抢占计数增加」这三件套。
2. **功耗或温度短时尖峰**：几秒钟的波动是负载抖动；要看持续 5 分钟均值，以及 `CLOCK_THROTTLE_REASONS` 有没有从 0 变成非零。
3. **一次性的 XID 报警**：某些 XID 是可恢复的上下文错误，单次出现不等于坏卡；要区分「次数在增长」与「点了一次」。
4. **MIG 切片下的 util 解读**：整卡 util 是两条切片之和，一条满载一条空闲看起来仍有 50%；要按切片维度看，不能拿整卡值归因到某个服务。
5. **链路带宽同比「下降」**：流量小的时候带宽自然低；要对比的是「同等负载下」的带宽，或看重传/修复计数是否增长。
6. **拿单卡指标解释 TP 组变慢**：TP 组里只要最慢的一张卡在拖，所有卡都会等；单卡 util 可能都正常，异常的是步耗时。

## 接下一页

监控会告警了，下一步是「报警之后怎么办」。下一班：[故障域与冗余]({{base}}/project/ai-servers/failure-domain/)，把掉卡、掉链路、掉节点三类事故的影响半径、降级路径和演练方法拆开。
