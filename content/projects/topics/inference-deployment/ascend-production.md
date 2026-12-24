---
title: 生产化与运维
summary: 昇腾上的监控与 GPU 同一套指标口径，差别在设备前缀、Ascend 自有指标要单独装 ms-service-metric、健康检查分三级；升级以版本带为单位，故障处理先留证再动手。
points:
  - 监控指标差异
  - 升级与回滚
  - 故障处理
src: "[vLLM-Ascend MS Service Metric](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/ms_service_metric.html) · [Runtime Guard](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/runtime_guard.html) · [vLLM-Ascend FAQ](https://docs.vllm.ai/projects/ascend/en/latest/faqs.html) · [vLLM 源码](https://github.com/vllm-project/vllm) · [vLLM-Ascend 源码](https://github.com/vllm-project/vllm-ascend)"
verified: 2026-12-24
updated: 2026-12-24
math: false
ran: Python 3.14
see_also: [ai-servers/ascend-servers, inference-deployment/acceptance, inference-deployment/ascend-serve, inference-deployment/ascend-setup, inference-deployment/rollout, llm-inference/ascend-tuning, llm-inference/metrics, inference-deployment/ascend-migration]
tags: [昇腾, 监控, 指标, 健康检查, 升级, 回滚, 故障处理]
---

## 场景：上线后响的不是「启动失败」

服务启动起来之后，值班要回答的问题换成了另外四个：**卡住了没有、慢在哪一段、该不该回滚、出了质量问题怎么留证**。昇腾上的答案与 GPU 大部分一致（引擎指标、请求日志、TTFT/ITL 的口径都是上游 vLLM 的），真正不同的只有三处：

1. 日志里的设备前缀变成 `NPU`；
2. 昇腾自有的细粒度指标（分阶段耗时、内存分项、抢占原因）要单独装 `ms_service_metric` 才看得到；
3. 故障分层多了 CANN plog 与主机锁页内存这两层，处理方式与 GPU 不一样。

本页的命令与字段以 vLLM main `2bf3418`、vllm-ascend `853b568`（2026-12-23）为准；阈值与告警线下面的数字都标注为示例量级，请按你的 SLO 与压测结果设定。

## 监控指标：哪些是同一套，哪些是昇腾特有

{{fig:ascend-production-metrics|四层可观测数据：vLLM 的 /metrics 指标、引擎日志里的容量与抢占、ms-service-metric 的昇腾分项指标、设备层 npu-smi 与 plog。}}

**第一层：vLLM 的 Prometheus 指标。** API server 通过 `vllm/entrypoints/serve/instrumentator/metrics.py` 把 Prometheus registry 挂到 `/metrics`，并把 `/metrics`、`/health`、`/health_generate` 等路径排除在 HTTP 指标之外。指标名在 `vllm/v1/metrics/loggers.py` 里定义，部署时最该死盯的一张表：

| 指标名 | 出处（loggers.py） | 看什么 |
| --- | --- | --- |
| `vllm:kv_cache_usage_perc` | 633 | KV 池占用比例；逼近 100% 时下一个症状就是抢占 |
| `vllm:num_requests_running` / `num_requests_waiting` | 541 / 551 | 排队积压还是模型慢，一眼分清 |
| `vllm:time_to_first_token_seconds` | 973 | TTFT 直方图（排队 + 预填充） |
| `vllm:inter_token_latency_seconds` | 983 | ITL / TPOT 直方图（解码速度） |
| `vllm:e2e_request_latency_seconds` | 1003 | 端到端时延 |
| `vllm:num_preemptions` | 752 | 抢占次数；与 KV 占用一起看 |
| `vllm:prefix_cache_queries` / `prefix_cache_hits` | 675 / 686 | 前缀缓存命中率 |
| `vllm:prompt_tokens` / `generation_tokens` | 761 / 812 | 吞吐与成本口径（goodput 用它折算） |
| `vllm:request_success` | 822 | 失败/中止分类计数 |
| `vllm:engine_sleep_state` | 607 | 服务是否处于 sleep（维护窗口） |

**与 GPU 的差异之一：指标名不带「GPU」，日志前缀换成 NPU。** 现在 v1 里 KV 占用指标叫 `vllm:kv_cache_usage_perc`（`loggers.py:633`），如果你的看板还按旧教程抓 `gpu_cache_usage_perc` 之类的名字，升级后先 `curl http://127.0.0.1:8000/metrics` 对一遍实际名字。日志里的设备前缀由 `loggers.py:118` 决定：`self.kv_cache_device = "GPU" if device_type == "cuda" else device_type.upper()`，而昇腾平台的 `device_type` 是 `"npu"`，所以日志写成 `NPU KV cache usage: 99.0%`。同理，启动日志里的容量行也是 NPU 前缀：

```text
NPU KV cache size: 66340 tokens
Maximum concurrency for 16,384 tokens per request: 4.05
```

（这两行是 FAQ 22 里的原文示例。）如果你的日志解析规则写死了 `GPU`，迁到昇腾后会全部匹配不到——这是迁移时最常见的一条监控断档。

**与 GPU 的差异之二：Ascend 自有指标要单独装。** `vllm_ascend/observability/ms_metrics/` 下的指标通过 `ms_service_metric` 的函数钩子采集，`docs/source/user_guide/ms_service_metric.md` 说明它需要单独安装，vllm-ascend 本身不依赖它运行。启用方式：

```bash
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics
mkdir -p "$PROMETHEUS_MULTIPROC_DIR"
ms-service-metric on
vllm serve <model-path>
# 发过请求后
curl http://127.0.0.1:8000/metrics
```

`PROMETHEUS_MULTIPROC_DIR` 每个服务实例要单独一个目录；重启做验证前，先确认没有运行中的服务在用该目录再清旧文件。指标定义在 `vllm_ascend/observability/ms_metrics/config/*.yaml`，`base_metrics.yaml` 里的名字很实用：`engine:memory:total_gb`、`utilization_ratio`、`reserved_gb`、`weights_gb`、`kvcache_gb`、`non_torch_gb`、`activation_gb`、`graph_gb`，以及 `executor:model_runner_execute_model:duration`、`executor:prepare_inputs:duration`。`scheduler_metrics.yaml` 还给了 `scheduler:ascend_preempt_outcome_total`，用 `reason` 标签区分 `recompute`、`aborted`、`lb_pause` 三种抢占后果。`--additional-config` 里的 `msmonitor_use_daemon` 控制是否用守护进程模式。

这些指标有采集开销，所以分了两级：`0` / `basic`（默认，低开销）与 `1` / `detail`（加上每步耗时等更贵指标）。级别写在 runtime_config.json 的 `metrics.level`，也可以在运行中改：

```bash
curl -X POST "http://127.0.0.1:8000/set_metrics_level?level=detail"
```

文档特别提醒**不要混用两条通道**：这个端点只改内存、不写回 `runtime_config.json`；若之后又编辑了 JSON（哪怕改的是别的键），热加载会把整个文件重新应用，`metrics.level` 会被悄悄重置回文件里的值。

**与 GPU 的差异之三：设备与系统层。** 卡侧用 `npu-smi info` 看 HBM 占用、进程、温度与 AICore 利用率；CANN 的日志是 plog。`unified_output_directory.md` 给了一份把各类日志/缓存收到同一个根目录（容器内常用 `/root/ascend/log`）的建议：服务日志走 `--additional-config` 的 `ascend_log_path`（`platform.py:616` 读取），CANN 用 `ASCEND_WORK_PATH` / `ASCEND_CACHE_PATH`，watchdog 的 `dump_dir` 与 Runtime Guard 的 `runtime_report_dir` 也都可以指到同一处，出事故时只打包一个目录。

## 健康检查：三级探针，别只用一个

{{fig:ascend-production-health|三种探针各回答一个问题：/health 证明引擎活着，/health_generate 证明每个 rank 能跑模型，/v1/models 只证明 API server 起了。}}

路由定义在 `vllm/entrypoints/serve/instrumentator/health.py`：

- `GET /health`（第 21 行起）：引擎健康返回 200；捕捉到 `EngineDeadError` 时返回 503，并在服务端触发 `terminate_if_errored`（第 33 行）。它是最便宜的存活探针，但它**不会**真的跑一次模型。
- `GET /health_generate`（路由在第 40 行，函数体从第 52 行起）：文档注释写着「Generation readiness check: 503 when an engine rank cannot run the model」。它逐个 engine rank 探测，`timeout_s` 查询参数默认 20 秒；失败返回 503 与 JSON，例如 `{"status": "not_ready", "reason": "engine_dead"}`，或 `reason` 加 `message`。这是最像「真的能用」的就绪探针。
- `GET /v1/models`：只说明 API server 在，引擎、设备、连接器都没验证；快速开始也提醒它只是第一步。

实际编排中常见的做法（**具体参数请在你的环境验证**，仓库并未规定探针参数）：存活探针用 `/health`（周期短、开销小），就绪探针用 `/health_generate`（带足够超时，失败即摘流），不要在就绪探针上打业务请求；多副本、DP、PD 布局要逐个副本/实例查，只看 API server 的 200 不够。

启动阶段的检查顺序也固定下来：等日志出现 `Application startup complete` → `curl /v1/models` → 一条极短请求确认 `choices[0].text` 非空 → 把 `NPU KV cache size` 与 `Maximum concurrency` 两行记进变更记录。关服务用 `kill -2`（优雅退出），文档还提醒机器上若同时跑了别的 `vllm serve`，先用 `pgrep` 确认 PID。

## 升级与回滚：以版本带为单位

{{fig:ascend-production-upgrade|升级四步与回滚要点：版本带整体换、整体退；灰度、验证、对齐做完再扩量。}}

**升级的对象是「版本带」，不是某一个包。** 兼容矩阵（`versioning_policy.md:24-26`）里一行包含 vLLM、CANN、PyTorch/torch_npu、Triton Ascend、Mooncake 等；只换 vllm-ascend 或只换 CANN 都属于跨行混搭。名字对齐的规则来自 `versioning_policy.md:1-19`：final 约每三个月一次、rc 按需发、post 只做修补；`v0.35.0rc1` 配 vLLM `v0.35.0`。

一次升级按四步走，每步都有可执行的检查点：

```bash
# ① 记录当前版本带（装之前先留档）
python3 collect_env.py > /var/log/ascend/upgrade-from.txt 2>&1

# ② 拉新版本带对应镜像（tag 的硬件后缀不要写错）
docker pull quay.io/ascend/vllm-ascend:<new-version>

# ③ 换镜像后先跑最小验证（容器内）
npu-smi info
python3 -c "import torch, vllm, vllm_ascend; assert torch.npu.is_available(); print('OK')"
curl --fail http://127.0.0.1:8000/v1/models

# ④ 灰度一个节点或一个副本，观察 /metrics 与日志后再扩量
curl -s http://127.0.0.1:8000/metrics | grep -E "kv_cache_usage|num_preemptions|request_success"
```

第三步之后还要补两件「升级特有」的核查：

- **配置迁移核查。** `additional_config.md:9-13` 写明旧环境变量「已从运行时移除，不再生效」，从旧版本带来的 `VLLM_ASCEND_*` 在升级后不会报错，只会静默失效——升级前把部署模板里的这类变量逐个改写成 `--additional-config` 键。
- **缓存行为变化。** `env_vars.md` 写明 `VLLM_USE_MEGA_AOT_ARTIFACT` 在昇腾上被禁用（包括设成 1），已有 Mega AOT 缓存条目会被绕过；所以升级后首次启动可能需要重新编译，冷启动时间要按这个预留。普通 AOT 缓存与 ACL Graph 模式不受影响。另外 dev/editable 构建若报的版本与源码基线不一致，用 `VLLM_VERSION=<基线>` 校正判定（FAQ 11），它不改安装版本。

第四步之后的精度与性能对齐方法在[验收测试]({{base}}/project/inference-deployment/acceptance/)；性能对比的六条同口径条件与 goodput 的读法在 [踩坑、迁移清单与性能对比]({{base}}/project/llm-inference/ascend-tuning/)，这里不重复。

**回滚。** 原则只有一句话：**镜像 tag 固定、旧镜像保留、回滚后重跑最小验证**。触发回滚的条件在[上线与回滚]({{base}}/project/inference-deployment/rollout/)里定义（错误率、TTFT/TPOT 回归、质量失败率），这里给回滚动作：

1. 把编排里的镜像切回上一个 tag（版本带一起退，别只降某组件）；
2. 清掉或忽略与新版本绑定的编译/图缓存，回滚后首次启动会重新编译与捕获（耗时属**量级估计**，随模型与图覆盖变化）；
3. 重跑最小验证与一条代表性请求，确认输出与回滚前基线一致；
4. 把升级时间、新旧版本带、回滚原因与验证结果写进变更记录。

## 故障处理：先留证，再分层

{{fig:ascend-production-incidents|故障处理矩阵：五类症状，每类只有一个「先看什么」；不能复现的先留证再重启。}}

**通用原则：读最早那条 ERROR。** `kv_cache_pool_troubleshooting.md:138` 的规则是：忽略最后一个 Python traceback（通常只是 `EngineCore failed to start`），把 `vllm serve`、MetaService / `mooncake_master`、MemFabric 或 Mooncake 的 TransferEngine、CANN plog 的日志按时间戳排序，读最早的 `ERROR`；并先区分「立即失败」（配置错、挂载缺、端口冲突、连接被拒）与「超时失败」。该文档还把系统分成六层：`L0` 路由与编排（负载均衡代理、MindIE Motor）、`L1` 推理引擎与连接器、`L2` KV 池存储与元数据、`L3` 传输与内存织物、`L4` CANN 运行时与通信（HIXL、HCCL、HCCP、ACL runtime）、`L5` 硬件/OS/驱动/网络。运维时先定位到层，再定位到项。

**按症状分五类：**

1. **设备与链路。** `npu-smi info` 看卡与健康；跨机问题回到 `hccn_tool` 的 `-link -g` / `-net_health -g`（A2/A3），950DT 用 UB 检查（`urma_admin show`、`urma_ping`）。判据都是 UP、Success、零丢包。
2. **主机锁页内存 `207001` / `EL0018`。** FAQ 26：驱动用 2 MB 复合页支撑锁页内存，碎片化后即使 `free -h` 还富裕也会失败，`dmesg` 与卡状态一切正常。处置顺序：用 `/proc/buddyinfo` 统计 Normal zone 空闲 2 MB 块数（脚本见[服务部署]({{base}}/project/inference-deployment/ascend-serve/)）→ `free -h` 看文件缓存 → `echo 3 > /proc/sys/vm/drop_caches` 回收 → `echo 1 > /proc/sys/vm/compact_memory` 合并，回到健康区间再启动；容器侧 `--shm-size` 与 memlock 只是减缓，不能替代宿主机侧处理。
3. **图捕获 `207008` / `EL0009`。** FAQ 17：先关图（`enforce_eager=True` 或 `cudagraph_mode="NONE"`）确认是捕获问题；补救顺序是升级匹配的 HDK/CANN、缩小 `cudagraph_capture_sizes` 或 `max_cudagraph_capture_size`、纯 decode 改用 `FULL` / `FULL_DECODE_ONLY`。内存不足（`TorchNPU OOM`）则按 FAQ 12 降 `--max-model-len`、调 `--gpu-memory-utilization`、设 `PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`。多实例共卡时，每个实例的利用率按总片上显存的分数算，别按「上一实例剩下的」算：

```python
def budget(card_gib, instances, util):
    """每个实例按总片上显存的分数设 gpu-memory-utilization（FAQ 12 口径）。"""
    each = card_gib * util
    outside = card_gib - instances * each
    return each, outside


for card, n, u in [(64, 1, 0.9), (64, 2, 0.4), (64, 4, 0.2)]:
    each, outside = budget(card, n, u)
    print(f"{card} GiB 卡 × {n} 实例 × {u:.1f}：每实例预算 {each:5.1f} GiB，预算外余量 {outside:5.1f} GiB")
```

```output
64 GiB 卡 × 1 实例 × 0.9：每实例预算  57.6 GiB，预算外余量   6.4 GiB
64 GiB 卡 × 2 实例 × 0.4：每实例预算  25.6 GiB，预算外余量  12.8 GiB
64 GiB 卡 × 4 实例 × 0.2：每实例预算  12.8 GiB，预算外余量  12.8 GiB
```

FAQ 12 的例子就是中间那一行：64 GiB 卡上两个实例各设 0.4，各预算 25.6 GiB，12.8 GiB 留在预算外给开销与其它进程。启动时逐实例起、每起一个用 `npu-smi info` 看剩余显存，比一次性全起更容易定位。

4. **KV 池 / PD 跨机。** 先按 `L0`–`L5` 定位层，再改配置；需要细节时把 `VLLM_LOGGING_LEVEL` 调到 `DEBUG`，KV 池审计日志可用 `--additional-config '{"kv_pool_range_debug": true}'`（`additional_config.md` 的 `kv_pool_range_debug`，平时保持关闭以免每层日志开销）。
5. **输出质量异常（重复、乱码、NaN/Inf）。** 用 Runtime Guard（`feature_guide/runtime_guard.md`）：它监视 decode 期信号（token 重复、乱码、非有限 logits、投机接受漂移），把结构化报告写到 `runtime/report/`，并可按需把某个请求的 KV 块 dump 到本机文件（`dump_kv`）。**默认所有 detector 关闭、热加载关闭**，开销可忽略，按需开启：

```bash
vllm serve Qwen/Qwen3-8B --additional-config '{
  "runtime_config_hot_reload": true,
  "runtime_config": {
    "detector": {
      "token_repeat": { "enabled": true },
      "logits_finite": { "enabled": true }
    }
  }
}'
```

两条踩坑点来自文档本身：其一，**启动时会用默认值 + `runtime_config` 覆盖并重写磁盘上的 `runtime_config.json`**，预先只放一个文件在盘上会被「清掉」，要热加载就等启动之后再改，要开机生效就写进 `runtime_config` 叠加层；其二，`dump.auto_max_times` 的配额按 DP 进程计，`report.save_sensitive_info` 打开后报告会包含 prompt 与生成的 token id，有隐私要求的环境要评估后再开。

**维护窗口的两个工具。** Sleep Mode（`feature_guide/sleep_mode.md`）把模型权重与 KV 从 NPU 释放：Level 1 把权重与运行时状态备份到 CPU、丢弃 KV 与 workspace，适合稍后复用同一模型；Level 2 丢弃参数类权重分配、备份其它状态，适合换模型或更新权重。在线用法是 `--enable-sleep-mode`，唤醒后 KV 内容未定义、需要重新计算；文档说明它使用 AscendCL 低层接口，需要按安装指南从源码构建。若部署在 RL 场景还要把 HCCL 与 ACL Graph 的 workspace 一起还给训练进程，可加 `--additional-config '{"rl_config": {"enabled": true, "sleep_mode_extra_cleanup": true}}'`，代价是唤醒变慢（需要重新捕获图）。普通在线服务做发布切换，更简单的是直接滚动重启副本，不必引入 sleep。

## 运维节奏：一张可执行的清单

| 时机 | 做什么 | 看 / 跑什么 | 判据（示例量级） |
| --- | --- | --- | --- |
| 启动后 | 记版本带与容量 | `collect_env.py`、两条 KV 容量日志 | 写进变更记录 |
| 每次发布 | 最小验证 + 灰度 | 导入检查、`/v1/models`、一条请求 | 三轮全过才扩量 |
| 持续 | 看指标与日志 | `/metrics` 的 KV 占用、抢占、TTFT/ITL、错误计数 | 阈值按 SLO 定 |
| 日常 | 看设备 | `npu-smi info` 的 HBM、温度、进程 | 与基线对比 |
| 告警时 | 先留证 | 最早 ERROR、plog、Runtime Guard 报告 | 再重启或调参 |
| 升级前 | 备份与基线 | 镜像 tag、collect_env、精度与性能基线 | 可回滚 |
| 空闲/维护 | 释放资源 | Sleep Mode 或滚动重启 | 唤醒后确认 KV 重建 |

## 常见误区

1. **升级只换 vllm-ascend。** 版本带里 vLLM、CANN、torch_npu 与它互相钉死；要么整行换，要么别换。
2. **以为回滚是「改个 tag」就结束。** 还要重跑最小验证与代表性请求；编译/图缓存与版本绑定，首次启动会重编译。
3. **用 `/v1/models` 当就绪探针。** 它不验证引擎与设备；就绪用 `/health_generate`，存活用 `/health`。
4. **看到 `NPU KV cache usage` 接近 100% 先调算子。** 那基本是容量问题（抢占重算），应按 FAQ 22 提高可用 KV 或降并发。
5. **把 207001 当成显存不足。** 它是宿主机锁页内存的 2 MB 复合页问题，查 `/proc/buddyinfo`，不是 `npu-smi`。
6. **在 Runtime Guard 启动前先手写 `runtime_config.json`。** 启动会用默认值 + 叠加层重写它，看起来像「文件被清掉」。

下一步：[从 GPU 迁移到昇腾]({{base}}/project/inference-deployment/ascend-migration/) 把检查清单、精度与性能对齐、以及不支持特性的替代方案收成一条可执行的迁移路径。
