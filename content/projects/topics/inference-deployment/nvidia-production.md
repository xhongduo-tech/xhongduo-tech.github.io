---
title: 生产化：镜像、编排、监控与滚动升级
summary: 生产化不是把单机命令包一层 YAML，而是四件事各有标准：镜像分层可解释（稳定层在下、权重不进镜像）、探针分工明确（/health 管活、/health_generate 管就绪）、先看队列与 KV 水位再看延迟、升级与回滚各有门。
points:
  - 镜像分层与体积
  - 编排与健康检查
  - 监控指标与告警
  - 滚动升级与回滚
src: "[vLLM 使用 Kubernetes](https://github.com/vllm-project/vllm/blob/main/docs/deployment/k8s.md) · [vLLM 使用 Docker](https://github.com/vllm-project/vllm/blob/main/docs/deployment/docker.md) · [在线服务接口与健康检查](https://github.com/vllm-project/vllm/blob/main/docs/serving/online_serving/README.md) · [生产指标](https://github.com/vllm-project/vllm/blob/main/docs/usage/metrics.md) · [Kubernetes GPU 调度](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/)"
verified: 2026-12-23
updated: 2026-12-23
math: false
ran: Python 3.14
see_also: [inference-deployment/nvidia-single, inference-deployment/nvidia-multi, inference-deployment/nvidia-tuning, inference-deployment/rollout, inference-deployment/acceptance, llm-inference/metrics, llm-inference/deploy-checklist, ai-servers/cluster-scheduling, ai-servers/monitoring]
tags: [生产化, 镜像, Kubernetes, 健康检查, Prometheus, 滚动升级, 回滚]
---

## 生产化多了哪四件事

单机部署的产出是“一个能接请求的进程”（见 [单机部署]({{base}}/project/inference-deployment/nvidia-single/)）。生产化要把它变成“能被别人运维的服务”，多出来的正好是四件事：

1. **镜像可解释**：知道里面有几层、每层多大、哪层会变；权重不在里面。
2. **编排能判活**：编排系统知道什么时候该把流量打进来、什么时候该摘掉、什么时候该重启。
3. **监控先看对指标**：指标有几十个，但只有几个是第一嫌疑人；告警挂在它们上面。
4. **升级与回滚有门**：每次变更都能回答“什么时候停、什么条件下退、退到哪一版”。

这一页按这个顺序给命令、配置与检查点。命令以 2026 年 12 月的镜像与源码为准，在你的环境里先验证；性能与容量数字都是示例量级。

## 镜像：分层与体积

{{fig:nvidia-production-layers|镜像分层：越靠下越稳定；把稳定层放前面、变化快的放最后。模型权重留在卷里，不进镜像。}}

官方镜像是分阶段构建的，`docker/Dockerfile` 开头的 STAGE MAP 写得很清楚：五个 phase，从构建环境的 `toolchain` / `base`（加 PyTorch），到构建产物的 `rust-build`、`csrc-build`、wheel，再到基于 `nvidia/cuda` 的运行时底座 `vllm-runtime-base`（Python、CUDA JIT 工具、PyTorch、FlashInfer、运行时依赖），最后到发布镜像 `vllm-base`（加 DeepEP 与 vLLM wheel）→ `vllm-openai-base`（可选 KV connector、EFA、标签）→ `vllm-openai`（`ENTRYPOINT ["vllm", "serve"]`，`:1310`）与它的非 root 版本 `vllm-openai-nonroot`（`USER vllm`，`:1326` 起）。

Dockerfile 自己写的排序规则值得抄下来：**同一阶段内，变化慢的步骤放前面**；因为一个步骤会因它自己的输入、或它上面任何一步重跑而重跑，所以“每次提交都变的东西”（wheel、`COPY .`、`.git`）必须放在最底下。这条规则同样适用于你派生出来的镜像。

**看体积的两个命令**（先在你的环境里跑）：

```bash
docker images vllm/vllm-openai --format '{{.Repository}}:{{.Tag}}  {{.Size}}'
docker history --no-trunc vllm/vllm-openai:v0.35.0 | head -20
```

第一行看总量，第二行看哪一层最大。体积主要在运行时底座（CUDA 运行时、PyTorch、FlashInfer 的内核产物）与 vLLM 的编译扩展上；**具体多少 GB 随 CUDA 版本、是否装 KV connector/EFA 而变，本页不给承诺值（未核实精确数字；量级是十几到几十 GB）**。真正该关注的是“这次升级要多拉多少字节”——把稳定层放在受控镜像里、别每次都重打整张镜像。

**派生镜像的写法**：能不加层就不加层，必须加的放最上面并钉版本：

```dockerfile
# 派生镜像：只把会变的东西放上面，下面全部复用官方镜像的层
FROM vllm/vllm-openai:v0.35.0

# 1) 额外依赖：钉死版本，能不加就不加（每加一个包，缓存与体积都变）
# RUN pip install --no-cache-dir <pkg>==<version>

# 2) 你的启动包装脚本（节点相关的配置不要写进镜像，放 ConfigMap/环境变量）
COPY deploy/entrypoint.sh /usr/local/bin/entrypoint.sh
ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
```

三条不要做的事：

- **不要把模型权重 COPY 进镜像**。权重的体积通常是镜像的数倍，拉取慢、缓存失效，许可证也会被带进镜像里（上一页的 [模型准备]({{base}}/project/inference-deployment/model-prep/) 说了许可证怎么管）。
- **不要把编译缓存当镜像的一部分**。`VLLM_CACHE_ROOT` 默认是 `~/.cache/vllm`，文档给的做法是挂一个命名卷 `-v vllm-cache:/root/.cache/vllm` 或把它预烘进镜像（`docs/deployment/docker.md` 的 “Persist the compile cache across containers”；`docs/configuration/optimization.md` 的 “Faster Startup”）。预烘的代价是缓存与“模型 + 配置 + 相关 VLLM_* 环境变量 + torch 构建 + GPU 型号”绑定，任意一项变了就失效（文档说得很细）。
- **不要用 `latest` 这种浮动 tag 上生产**。把 tag 与 digest 一起钉住（`image: vllm/vllm-openai:v0.35.0@sha256:...`），回滚时才有确定的“上一版”。

非 root 运行的支持姿势（`docs/deployment/docker.md`）：CUDA 版默认 root；用内置的 `vllm` 用户（UID 2000、GID 0）可以 `--user 2000:0`，或直接用 `vllm-openai-nonroot` 这个 target 构建。挂载的模型/缓存目录要改成 `/home/vllm/...` 并让 group 0 可写。

## 编排：资源申请与共享内存

Kubernetes 侧的 GPU 调度是标准设备插件模型（`kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/`）：节点上装厂商驱动与设备插件，集群就暴露 `nvidia.com/gpu` 这个可调度资源；申请规则有三条硬约束——GPU 只能写在 `limits` 里；`requests` 与 `limits` 都写时必须相等；不能只写 `requests` 不写 `limits`。多卡 TP=8 就是 `limits: {nvidia.com/gpu: 8}`。混部多种卡型时用节点标签 + `nodeSelector`。

vLLM 官方 K8s 示例（`docs/deployment/k8s.md`）里，除 GPU 外的几项都不是装饰：

- **`/dev/shm` 挂 emptyDir（medium: Memory）**：张量并行要用共享内存（示例里 `sizeLimit: "2Gi"`；多卡或大 batch 要按你的机器调大，Docker 文档给的 GPUDirect 例子里是 `--shm-size=16G` 加 `-v /dev/shm:/dev/shm`）。
- **CPU 与内存的 requests/limits**：示例是 requests `cpu: "2" memory: 6G`、limits `cpu: "10" memory: 20G`。加载权重阶段吃 CPU 内存，别按空闲机的数字给；宿主机内存不够会换页，启动会变得很慢（`docs/usage/troubleshooting.md` 提醒过）。
- **模型缓存放 PVC**：示例里 PVC 挂在 `/root/.cache/huggingface`，`HF_TOKEN` 走 Secret。若模型直接挂宿主目录，确认只读、且所有节点路径一致。

一个压缩版的 Deployment（结构对齐 `docs/deployment/k8s.md`，探针按下面一节的分工改过）：

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-chat
spec:
  replicas: 2
  strategy:
    rollingUpdate: {maxSurge: 1, maxUnavailable: 0}
  template:
    spec:
      volumes:
        - name: models
          persistentVolumeClaim: {claimName: models-pvc}
        - name: shm
          emptyDir: {medium: Memory, sizeLimit: 8Gi}
      containers:
        - name: vllm
          image: vllm/vllm-openai:v0.35.0
          args:
            - /models/qwen3-8b
            - --served-model-name
            - chat
            - --max-model-len
            - "16384"
          ports:
            - containerPort: 8000
          env:
            - name: HF_TOKEN
              valueFrom:
                secretKeyRef: {name: hf-token-secret, key: token}
          resources:
            limits: {nvidia.com/gpu: 1, cpu: "8", memory: 32Gi}
            requests: {nvidia.com/gpu: 1, cpu: "4", memory: 16Gi}
          volumeMounts:
            - {name: models, mountPath: /models, readOnly: true}
            - {name: shm, mountPath: /dev/shm}
```

多机（TP+PP 跨节点）时，Pod 之间还要能互通 `--master-addr`、`--master-port`（默认 29501）与 HTTP 端口；官方文档没有给“多机 Pod 怎么组网”的完整清单（**未核实**具体的 hostNetwork / headless Service 做法），这一部分按 [单机多卡与多机]({{base}}/project/inference-deployment/nvidia-multi/) 的端口要求与你的 CNI 能力来设计。K8s 上的扩缩容、多租户与冷启动另见 [K8s 上的推理服务与 GPU 调度]({{base}}/project/inference-deployment/cloud-k8s/)。

## 健康检查：两个接口分工

{{fig:nvidia-production-probes|一条时间线上的三段（startup / loading / serving）与三类探针：/health 管活着，/health_generate 管现在能生成，SIGTERM 管优雅停机。}}

vLLM 的在线服务文档把两个接口的分工写得很清楚（`docs/serving/online_serving/README.md`）：

- **`/health`**：检查 API server 与引擎进程**活着**。适合 liveness——进程死了才重启。
- **`/health_generate`**：还会检查**每一个 engine rank 现在能不能跑模型**。能就 200，不能就 503 并在响应体里给原因：

```json
{"status": "not_ready", "reason": "probe_timeout", "message": "...", "engine_ranks": [1], "timeout_s": 20.0}
```

原因有四种：`engine_dead`（引擎进程死了）、`sleeping`（引擎在休眠或暂停，例如权重同步期间）、`probe_timeout`（某个 rank 没在超时内应答——它的忙循环被卡住了，例如卡在集体通信里，或单步比超时长）、`probe_failed`（空闲 rank 的 GPU 探测报错）。两个行为细节很关键：

1. **繁忙的 rank 不需要额外 GPU 工作就被报告为就绪；空闲的 rank 会在每个 worker 上跑一次 dummy 前向**。所以别把 `/health_generate` 的探测周期设得很密，它本身会做一点计算。
2. **`timeout_s` 查询参数**（默认 20 秒）控制每个 rank 的等待时间，例如 `/health_generate?timeout_s=10`。此外 `/health_generate` 与 `/health` 一样**不受 `--api-key` 认证**，别把探针端点当成受保护接口。

按 [vLLM 的 Kubernetes 部署建议](https://docs.vllm.ai/en/latest/deployment/k8s/)，把能否处理生成请求和进程是否存活分开检查。下方是 Deployment 的 Pod 模板节选。排空宽限期放在 Pod 层，三个探针放在目标容器下。合并到自己的清单时保留镜像、参数、资源限制和卷配置。

```yaml
spec:
  template:
    spec:
      terminationGracePeriodSeconds: 60
      containers:
        - name: vllm
          startupProbe:
            httpGet: {path: /health, port: 8000}
            periodSeconds: 10
            failureThreshold: 60
          readinessProbe:
            httpGet: {path: "/health_generate?timeout_s=5", port: 8000}
            periodSeconds: 10
            timeoutSeconds: 8
            failureThreshold: 3
          livenessProbe:
            httpGet: {path: /health, port: 8000}
            periodSeconds: 20
            timeoutSeconds: 3
            failureThreshold: 3
```

两个与探针有关的真实故障，文档都点了名：

- **`failureThreshold` 太小**：K8s 会在加载还没完时杀掉容器，日志里出现 `KeyboardInterrupt: terminated`，`kubectl get events` 显示 `Container $NAME failed startup probe, will be restarted`。文档给的定阈值方法是：先把探针从 manifest 里去掉，量一次“从启动到就绪”要多久，再按这个时间反推（`docs/deployment/k8s.md` 的 Troubleshooting）。
- **把 `/health_generate` 当 liveness**：一个 rank 卡在慢的集体通信里，`probe_timeout` 会触发 503；如果是 liveness，容器会被重启——而重启并不能修通信。这就是文档强调“摘出轮换而不是重启”的原因。

## 监控：先看哪几个指标

{{fig:nvidia-production-metrics|指标的看顺序：先看队列与 KV 水位，再看尾延迟，最后看抢占与产出。每条带一句判读规则。}}

指标前缀是 `vllm:`，由 Prometheus 兼容的 `/metrics` 暴露（`vllm/v1/metrics/loggers.py` 定义；`docs/usage/metrics.md` 与 `docs/design/metrics.md` 说明）。按“先看什么”分三层：

**第一层：队列与容量**（出问题时最先动）

| 指标 | 看什么 | 判读 |
| --- | --- | --- |
| `vllm:num_requests_running` | 在跑多少条 | 是否贴近 `max_num_seqs` |
| `vllm:num_requests_waiting` | 排队多少条 | 持续上涨 = 并发超过服务能力，或 KV 池不够 |
| `vllm:num_requests_waiting_by_reason` | 排队原因 | 拆开看是容量还是 KV 不足（`loggers.py:561`） |
| `vllm:kv_cache_usage_perc` | KV 使用率 | 长期贴近 1：没有余量，下一次抢占就在路上 |
| `vllm:admission_rejections` | 准入拒绝 | 非零说明触到了 `--max-num-queued-reqs` 这类阀门，返回 503 |

**第二层：延迟与抢占**（用户感受到的）

- `vllm:time_to_first_token_seconds`（TTFT）、`vllm:inter_token_latency_seconds`（ITL）、`vllm:request_time_per_output_token_seconds`（TPOT）、`vllm:e2e_request_latency_seconds`；以及分段：`request_queue_time_seconds`、`request_prefill_time_seconds`、`request_decode_time_seconds`、`request_inference_time_seconds`（`docs/usage/metrics.md` 的分组表）。
- `vllm:num_preemptions`（计数器，累计抢占数）与 `vllm:request_num_preemptions`（直方图，单请求被抢占次数）。
- 看 **P99 而不是均值**：一个被抢占的尖峰会出现在 ITL 的尾部，却被均值抹平。
- 文档提示直方图默认桶最小边界是 0.3 s；要盯亚 300 ms 的 SLO 就用 `--custom-histogram-buckets` 覆盖 `request_latency` / `time_to_first_token` 等“桶家族”。代价是**桶基数**：每个边界都会给每条时间序列多一个桶，标签还带模型与 engine 编号、数据并行下还会相乘（`docs/usage/metrics.md` 的 warning）。只改你真在看的家族，列表要短。

**第三层：产出与利用率**（算账用的）

- `vllm:prompt_tokens`、`vllm:generation_tokens`（吞吐的分子）、`vllm:request_success`（按完成原因分标签；下跌说明引擎层失败）、`vllm:prefix_cache_queries` / `vllm:prefix_cache_hits`（前缀缓存命中率）。
- `vllm:cudagraph_step_tokens` 与 `vllm:cudagraph_padding_tokens`：想知道“为什么吞吐卡在一个平台”，先看这一步是不是退回了 eager（eager 步骤是 host-bound 的）。文档建议跑 `vllm bench serve` 前后对比这个计数（`docs/design/cuda_graphs.md`、`docs/contributing/agent-workflow.md`）。

几个直接能用的抓取与查询（PromQL 是示例写法，按你的抓取间隔与标签调整）：

```yaml
# prometheus.yml 片段
scrape_configs:
  - job_name: vllm
    metrics_path: /metrics
    static_configs:
      - targets: ["vllm-chat:8000"]
```

```promql
# P99 TTFT（5 分钟窗口）
histogram_quantile(0.99, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m])))
# KV 水位
vllm:kv_cache_usage_perc
# 每分钟新增抢占
rate(vllm:num_preemptions[5m]) * 60
# 排队长度
vllm:num_requests_waiting
```

告警阈值挂在第一层与第二层：KV 使用率长期 > 0.9、`waiting` 持续上涨、`num_preemptions` 有增量、P99 TTFT 破 SLO、`request_success` 下跌、`admission_rejections` 非零。**GPU 利用率不适合当主告警**：decode 为主的负载里 GPU 利用率看起来不高，但请求已经在排队了——用队列与 KV 水位代替它。机器侧的监控（显存、温度、功耗、ECC）见 [监控与可观测性]({{base}}/project/ai-servers/monitoring/)，指标定义与 SLA 的设计见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)。

别忘了统计日志：`--disable-log-stats` 默认 `False`（`vllm/engine/arg_utils.py:623`），间隔由 `VLLM_LOG_STATS_INTERVAL` 控制、默认 10 秒（`vllm/envs.py:54`）。日志里每行就有 running/waiting 与 KV 使用率，排障时它比翻面板快。

## 滚动升级与回滚

{{fig:nvidia-production-rollout|滚动升级的五个步骤与回滚门：起新副本 → 就绪门 → 灰度 → 全量 → 收旧副本；任一回滚条件触发就退回上一版。}}

**升级前**要准备好的三样：新镜像的 digest（不是 tag）、这次的参数 diff（vLLM 的参数也是配置，和镜像一起算一个版本）、以及上一版的镜像与配置（回滚目标）。

**升级策略**用 `maxSurge: 1, maxUnavailable: 0`：先多起一个新副本，就绪后再撤旧副本，容量不掉。这多出来的 1 个副本要能装下——按卡数算容量账（示例）：

```python
# 滚动升级的容量账（示例：4 副本、每副本可并发 128 条）
replicas, per_replica = 4, 128
print("策略                                   升级期间副本  可用并发   相对基线")
for name, surge, unavail in [
    ("maxSurge=1, maxUnavailable=0（推荐）", 1, 0),
    ("maxSurge=0, maxUnavailable=1", 0, 1),
    ("maxSurge=0, maxUnavailable=2", 0, 2),
]:
    live = replicas + surge - unavail
    conc = live * per_replica
    print(f"{name:38s} {live:>12d} {conc:>10d} {conc / (replicas * per_replica):>11.0%}")
```

```output
策略                                   升级期间副本  可用并发   相对基线
maxSurge=1, maxUnavailable=0（推荐）                  5        640        125%
maxSurge=0, maxUnavailable=1                      3        384         75%
maxSurge=0, maxUnavailable=2                      2        256         50%
```

算的是“升级期间最少同时有多少副本在服务”。`maxUnavailable=1` 的代价是容量掉 25%；`maxSurge=1` 的代价是要多一台空闲卡（或接受短暂超卖）。这一步没有免费选项，先算清楚再选。

**灰度**用流量比例而不是“把新副本平均混进去”：5% → 50% → 100%，每一档至少看：错误率（5xx 与 503）、P99 TTFT、P99 ITL、抢占计数、KV 水位，与基线压测（[调参实战]({{base}}/project/inference-deployment/nvidia-tuning/) 里那一次）对比。灰度与影子流量的完整做法在 [上线与回滚]({{base}}/project/inference-deployment/rollout/)，每个场景的验收清单在 [验收测试]({{base}}/project/inference-deployment/acceptance/)。

**回滚条件**要事前写成一句话，而不是出问题再讨论。四条常用的判据：

1. 5xx 比例或 503 准入拒绝超过基线；
2. P99 TTFT / P99 ITL 破 SLO，且持续一个观察窗口；
3. 出现抢占或 OOM，且下调并发后仍不消失；
4. 固定评测集上的输出质量回归（模板、分词器、量化、sampling 默认值都可能变——`generation_config` 的默认来源从 v0.8.0 起改成了模型提供的 `generation_config.json`，这类变化不报错，只改输出，`docs/usage/troubleshooting.md` 专门写过）。

**回滚动作**的顺序很重要：先把旧副本恢复接流量 → 等新副本的在途请求结束 → 再下线新副本。因为推理请求是流式长连接，直接杀进程会截断正在生成的响应；这也是 `terminationGracePeriodSeconds` 要够长的原因（示例 60 s，按你的最长生成时间定）。回滚后保留新副本的镜像 digest、参数与日志——下一次复盘要用。

**一次只改一个变量**：镜像 tag 与参数同时改，回滚时说不清是谁的问题。变更记录至少写四行：改了什么（tag/digest 或参数名与前后值）、为什么改、用哪条命令压的、四个数（goodput、P99 TTFT、P99 ITL、抢占次数）。

## 常见误区

1. **拿 `/health` 当就绪探针**。引擎卡住但进程活着时它照样 200，流量打进来就是超时。
2. **拿 `/health_generate` 当存活探针**。慢通信或暂停会被判成不健康并重启，而重启治不了通信。
3. **`startupProbe` 的 `failureThreshold` 照抄 10。** 大模型加载加编译几分钟，容器会被自己杀掉，日志里是 `KeyboardInterrupt: terminated`。
4. **把权重打进镜像**，或者把整个 HF 缓存做进镜像层。
5. **用 `latest` 或只用 tag 不钉 digest**：回滚时不知道回的是哪个字节。
6. **只盯 GPU 利用率**：decode 为主时它不高，但队列已经堆起来了。
7. **把直方图桶配得很细**：桶基数会把 Prometheus 的存储与查询成本拉上去。
8. **多机部署按单机 YAML 抄**：`master_port` 与 Pod 间网络没开，就绪探针永远 503。

## 下一步

镜像、探针、指标与回滚都就位之后，剩下最花时间的是 **把参数调到你的负载上**：显存怎么设、批参数怎么动、分块预填充与抢占开关怎么取舍，以及怎么把调参前后的对比做干净——见 [调参实战]({{base}}/project/inference-deployment/nvidia-tuning/)。把上线前的检查项合成一份可勾清单，见 [部署清单与调参速查]({{base}}/project/llm-inference/deploy-checklist/)。
