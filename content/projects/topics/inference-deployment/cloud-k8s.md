---
title: K8s 上的推理服务与 GPU 调度
summary: 从一份双副本 Deployment 查起。区分卡数和设备份额、调度失败和探针失败，再用两个总时长同为 384 秒的反例，确定启动、扩容与滚动更新各自需要的余量。
points:
  - 设备插件与资源申请
  - 扩缩容与冷启动
  - 多租户隔离
src: "[Kubernetes Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) · [Kubernetes Device Plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/) · [Kubernetes Topology-Aware Scheduling](https://kubernetes.io/docs/concepts/scheduling-eviction/topology-aware-scheduling/) · [NVIDIA GPU Operator GPU Sharing](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html) · [NVIDIA k8s-device-plugin v0.20.2](https://github.com/NVIDIA/k8s-device-plugin/releases/tag/v0.20.2) · [vLLM 使用 Kubernetes](https://github.com/vllm-project/vllm/blob/main/docs/deployment/k8s.md) · [Kubernetes v1.38.0](https://github.com/kubernetes/kubernetes/releases/tag/v1.38.0) · [vLLM v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) · [探针启动与失败语义](https://kubernetes.io/docs/concepts/workloads/pods/probes/) · [PDB 取整](https://kubernetes.io/docs/tasks/run-application/configure-pdb/) · [KEDA ScaledObject](https://keda.sh/docs/2.18/reference/scaledobject-spec/) · [设备插件共享模式](https://github.com/NVIDIA/k8s-device-plugin#shared-access-to-gpus)"
verified: 2026-12-24
updated: 2026-12-27
math: true
ran: Python 3.12
see_also: [inference-deployment/nvidia-production, inference-deployment/nvidia-single, inference-deployment/cloud-managed, inference-deployment/cloud-cost, inference-deployment/deploy-planning, ai-servers/cluster-scheduling, ai-servers/monitoring, llm-inference/serving, llm-inference/metrics]
tags: [Kubernetes, GPU, 设备插件, MIG, 时间片, 探针, 冷启动, 多租户]
---

## 先判断容器走到了哪一步

同样是扩容十分钟还没接到请求，三种现场需要三种处理。**Pending 且未绑定节点**，看调度事件和设备请求。**已经绑定但容器仍在 Waiting**，检查镜像拉取、卷挂载与设备分配。**启动过多次却从未就绪**，用上一轮终止原因和探针事件区分超时、进程退出与内存耗尽。只看最后一条退出日志，无法判断是哪个环节。

设备插件如何注册、`ListAndWatch` / `Allocate` 各做什么、DRA 怎么表达拓扑——这些机制在 [集群调度]({{base}}/project/ai-servers/cluster-scheduling/) 已经讲过，本页不重复，只接下去写“落到推理服务上，YAML、探针与隔离具体怎么写”。

版本口径以 2026 年 12 月为准：Kubernetes v1.38.0（2026-12-16）、NVIDIA k8s-device-plugin v0.20.2（2026-11-17）、vLLM v0.35.0（2026-12-08）。命令请在你的环境里先验证；性能与时间数字都是示例量级。

{{fig:cloud-k8s-yaml-annot|左边是一份 Pod 的资源与探针骨架，右边五条对应五个常见错误。先看这张图，再去抄下面完整的 YAML。}}

一份带探针、共享内存与权重卷的完整 Deployment（把模型目录、节点标签和镜像 digest 换成你的）：

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: vllm-chat
spec:
  replicas: 2
  strategy:
    rollingUpdate: {maxSurge: 1, maxUnavailable: 0}
  selector:
    matchLabels: {app: vllm-chat}
  template:
    metadata:
      labels: {app: vllm-chat}
    spec:
      nodeSelector:
        nvidia.com/gpu.product: NVIDIA-H100-80GB-HBM3  # 以 kubectl get nodes -L 的实际值为准
      terminationGracePeriodSeconds: 90
      volumes:
        - name: models
          persistentVolumeClaim: {claimName: vllm-models}
        - name: shm
          emptyDir: {medium: Memory, sizeLimit: 16Gi}
      containers:
        - name: vllm
          image: vllm/vllm-openai:v0.35.0   # 在生产里钉 digest
          # ENTRYPOINT 已是 ["vllm", "serve"]，args 里别再写 serve
          # 显存预算按实际模型、最大上下文及引擎版本核算
          args: ["/models/<模型目录>", "--served-model-name", "chat",
                 "--max-model-len", "16384"]
          ports: [{containerPort: 8000}]
          resources:
            requests: {cpu: "8", memory: 32Gi, nvidia.com/gpu: "1"}
            limits:   {cpu: "16", memory: 64Gi, nvidia.com/gpu: "1"}
          volumeMounts:
            - {name: models, mountPath: /models, readOnly: true}
            - {name: shm, mountPath: /dev/shm}
          startupProbe:
            httpGet: {path: /health, port: 8000}
            periodSeconds: 10
            failureThreshold: 30
          livenessProbe:
            httpGet: {path: /health, port: 8000}
            periodSeconds: 10
          readinessProbe:
            httpGet: {path: "/health_generate?timeout_s=20", port: 8000}
            periodSeconds: 10
            timeoutSeconds: 30
---
apiVersion: v1
kind: Service
metadata:
  name: vllm-chat
spec:
  selector: {app: vllm-chat}
  ports:
    - {name: http, port: 80, targetPort: 8000, protocol: TCP}
```

**部署与检查点**（每一步都先在你的集群验证）：

```bash
# 1) 看节点上到底上报了什么卡、什么型号、多少张
kubectl get nodes -L nvidia.com/gpu.product,nvidia.com/gpu.count,nvidia.com/mig.strategy
kubectl describe node "$GPU_NODE"  # 先将 GPU_NODE 设为目标节点名

# 2) 应用并观察状态（Running 不等于 Ready）
kubectl apply -f vllm-chat.yaml
kubectl get pods -l app=vllm-chat -o wide

# 3) 看事件与启动日志：启动探针失败、模型加载、KV 定容都在这里
kubectl get events --sort-by=.lastTimestamp | tail -20
kubectl logs -l app=vllm-chat --tail=100 | grep -E "KV cache size|Application startup complete|error"

# 4) 打通第一个请求
kubectl port-forward svc/vllm-chat 8000:80
# 看到 Forwarding 后，另开一个终端发请求
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"chat","prompt":"hello","max_tokens":4}'
```

若容器频繁重启，在替换 Pod 前保留 `kubectl describe pod "$POD"` 与 `kubectl logs "$POD" -c vllm --previous`。同一 Pod 名也要核对 UID 和重启次数。找出 `Unhealthy`、`Killing`、上次终止原因的时间顺序。没有上一轮实例时，`--previous` 没有可供读取的日志。

!!! warning "探针失败有三种处理结果"
    按 [Kubernetes 探针语义](https://kubernetes.io/docs/concepts/workloads/pods/probes/)，启动探针成功前不会运行存活和就绪探针。启动或存活探针连续失败达到阈值，容器会被终止，再按重启策略处理。就绪探针失败会使 Pod 退出正常服务端点，单独这一项不会触发重启。

## 资源申请：先问一个单位对应什么

Kubernetes 的 GPU 是扩展资源，规则与 CPU/内存不同，官方 [Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) 与 [Device Plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/) 文档写得明确：

| 写法 | 会怎样 |
| --- | --- |
| 只写 `limits: {nvidia.com/gpu: 1}` | 合法；`requests` 默认取 `limits` 的值 |
| `requests: 1` 且 `limits: 1` | 合法；两者必须相等 |
| `requests: 1` 但没写 `limits` | 拒绝；GPU 只能写在 `limits` 里 |
| `requests: 1, limits: 2` | 拒绝；两个值必须相等 |
| 写 `nvidia.com/gpu: 0.5` | 非法；扩展资源只能是整数，不能超卖 |
| 两个 Pod 各申请 1 张，节点只有 1 张 | 第二个 Pending；调度器不会把一张卡分给两个容器 |

最后一行假设没有其他候选节点，设备插件按整卡上报且未配置共享。一个扩展资源单位到底是整张卡、一个 MIG 实例还是时间片，仍要查节点实际配置。

CPU 与内存的坑在推理里也很常见：

- **memory limit 设太小**会在加载时 `OOMKilled`；官方 K8s 示例给的是 1 张 GPU 配 `cpu: 2/10`、`memory: 6G/20G`（requests/limits 分别为 2/6G 与 10/20G）。多副本或大上下文要留出宿主内存给分词、采样与运行时。
- **`/dev/shm`**：多进程张量并行可能依赖同一个 Pod 内可见的共享内存，官方示例用 `emptyDir` 挂 `/dev/shm`（示例给 2Gi；多卡并行通常要更大，量级需按你的模型与并行度验证）。容器默认的 `/dev/shm` 往往很小，先用 `df -h /dev/shm` 在你的运行环境核对；不挂载或太小，张量并行启动时会报通信/共享内存错误。
- **临时存储**：镜像层与模型缓存落在节点盘上；节点盘被打满会触发驱逐并让新 Pod 卡在拉镜像。权重放 PVC 或只读挂载，别让每个副本各下一份。

## 共享 GPU：独占、MIG、时间片与 MPS

{{fig:cloud-k8s-sharing|四种用法的隔离能力、资源名与适用场景。结论先行：有 SLO 的在线推理用独占；小模型多租户用 MIG；时间片只在“总比没有强”的场景用。}}

- **独占整卡**：按物理 GPU 分配，避免不同 Pod 争用同卡显存和计算单元。它们仍可能共享主机、PCIe 交换机或供电故障域。延迟敏感服务可以先用整卡建立基线，再比较切分后的尾延迟。
- **MIG 切片**：NVIDIA GPU Operator 文档说 MIG 把一张 GPU 切成若干预定义实例，每个实例像一个迷你 GPU，在硬件层提供显存与故障隔离。K8s 里切片作为独立资源名上报（形如 `nvidia.com/mig-1g.10gb`），**实际可用的 profile 与名称以你的卡型和插件配置为准**，先 `kubectl describe node` 看可分配资源再写 Pod。
- **时间片（time-slicing）**：给一张物理卡定义若干 `replicas`，每个副本独立分给一个 Pod，进程轮流使用 GPU。文档明确两条限制：**副本之间没有显存或故障隔离**；申请多个时间片副本并不保证得到成比例的算力（每个 Pod 可起任意多进程，GPU 在进程间等分时间）。配置通过 ConfigMap 给出，下面是一份示例骨架：

```yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: time-slicing-config
data:
  any: |-
    version: v1
    flags:
      migStrategy: none
    sharing:
      timeSlicing:
        resources:
          - name: nvidia.com/gpu
            replicas: 4
```

把这份配置交给设备插件的方式随安装方式而变（GPU Operator 是用 Helm 值指向这个 ConfigMap，具体键名请对照你的 Operator 版本）；启用后节点上会多出 `nvidia.com/gpu.replicas=4` 这类标签，型号标签会变成 `<型号>-SHARED`。这意味着**你的 `nodeSelector` 也要跟着改**，否则 Pod 找不到节点。另两条文档里的坑：DCGM-Exporter 在时间片下无法把指标关联到容器；Operator 不会监控 ConfigMap 变更，改完要触发插件重启或滚动更新。

- **MPS**：[NVIDIA 设备插件的 MPS 共享模式](https://github.com/NVIDIA/k8s-device-plugin#shared-access-to-gpus)借助控制守护进程限制客户端的显存用量和计算份额。它区别于普通时间片，也不能据此推断具备 MIG 的硬件故障隔离。核对部署版本、硬件支持与共享配置后再申请。

!!! warning "时间片不是“免费提利用率”"
    两个延迟敏感的在线服务共享一张卡时，P99 会互相拖；一旦变慢，监控上你甚至分不清是谁慢（DCGM 归因限制）。时间片适合突发批处理、验证环境与非关键任务；在线服务的基线容量用独占或 MIG。

## 拓扑与多卡：调度器只数数量

传统设备插件路径下，调度器主要按整数个 `nvidia.com/gpu` 选节点，不感知 NVLink 域、NUMA 与跨机拓扑；DRA 与拓扑属性选择见 [集群调度]({{base}}/project/ai-servers/cluster-scheduling/)。在实际推理集群里，下面几件事是每天会碰到的：

- **节点标签要逐字匹配**：GPU 型号标签来自驱动字符串，带接口与显存（示例：`NVIDIA-H100-80GB-HBM3`），不是你想写什么就有什么。先 `kubectl get nodes --show-labels | grep nvidia.com/gpu` 抄准确值；时间片开着时型号带 `-SHARED`，`migStrategy` 也会影响标签。
- **单个 Pod 不能把两台节点的余卡拼起来**。单容器申请八张整卡，某节点就要能提供全部八张。两台各剩四张，全集群有八张，仍会 Pending。把同一个应用拆成两组四卡进程是架构调整，还需考虑组间通信、会合和失败回收。
- **多机启动有两道约束**。一是最少几个成员同时获准运行，二是这些成员能放在哪些拓扑域。前者用整组准入策略，后者看集群、设备驱动和调度器支持。不要把「已满足拓扑条件」等同于「所有进程已通过健康检查」。

## 扩缩容与冷启动：模型加载是预算的一部分

{{fig:cloud-k8s-coldstart|扩容从请求新副本开始计时。启动探针从目标容器启动后计时。示例中的前 225 秒属于节点和镜像准备。}}

### 用两个起点观察同一次扩容

假设节点供给、拉镜像、读权重和编译依次进行。伸缩器关心从申请副本到它能分流的时间，kubelet 则从**目标容器启动后**检查应用。若权重由 init 容器预取，下载也应记在主容器启动之前。若应用进程启动后才下载，下载就占用了该容器的探针预算。

下面是两条合成时间线。假设 `/health` 在初始化完成后立即可用，探针在启动后第 0、10、20 秒依次发出，成功或失败立刻返回。实际首次探测偏移、超时与重启退避均未建模。第二条把镜像准备省下的时间转移到权重下载，总工作时间保持不变。

```python
from math import ceil

def simulate(node, image, load, compile_s, period=10, threshold=30):
    before = node + image
    startup = load + compile_s
    # 严格小于 startup 的探测都失败，恰好到达时成功。
    failures = ceil(startup / period)
    if failures >= threshold:
        event = f"触发终止 {before + (threshold - 1) * period}s"
    else:
        event = f"启动探测通过 {before + failures * period}s"
    return before, startup, before + startup, failures, event

for args in [(75, 150, 64, 95), (75, 0, 214, 95)]:
    print(*simulate(*args))
assert simulate(0, 0, 290, 0)[3] == 29
assert simulate(0, 0, 291, 0)[3] == 30
```

```output
225 159 384 16 启动探测通过 385s
75 309 384 31 触发终止 365s
```

五列依次是容器启动前耗时、容器内耗时、无重启时可响应的绝对时刻、假设一直探测到成功需要经历的失败数，以及实际遇到的事件。第二行不会真的失败 31 次，第 30 次就触发终止。第一行在第 385 秒通过启动探针，**还要等 readiness 及流量路由生效**。后文成本算例用 384 秒近似冷启动，省略了这段尾部时间。

文档里的 `periodSeconds × failureThreshold` 是估算窗口。首探时刻取零时，第 30 次失败发生在第 290 秒，不能把 300 秒当精确期限。实测时按镜像缓存状态、权重来源与节点类型分组，分别记录以下时间点。

| 观测区间 | 数据来源 | 变慢时查什么 |
| --- | --- | --- |
| 申请副本到主容器启动 | 伸缩记录、Pod UID、`state.running.startedAt` | 调度、节点、卷与镜像事件 |
| 容器启动到首次成功响应启动探针 | 应用启动日志、探针访问日志和重启次数 | 权重读取、编译、初始化失败 |
| 启动通过到第一条真实请求成功 | Ready 条件变化、网关与应用同一请求 ID | 就绪探测、端点传播、路由 |

只统计启动成功的容器会漏掉最慢的一批。把超限重启单列，保留每次尝试已经等过的时间。可在隔离的预发布环境拉长窗口寻找启动长尾，再验证卡死时多久能被发现；改变阈值无法缩短拉取镜像的时间。扩容策略的压力测试见[扩容滞后]({{base}}/project/inference-deployment/autoscaling-lag/)。

**缩容与就绪的细节**：

- **探针分工**：`/health` 只查服务进程是否活着，做 liveness 与 startup；`/health_generate` 会真正检查引擎能否生成，做 readiness。vLLM 文档提醒两点：`/health_generate?timeout_s=20` 的探针 `timeoutSeconds` 要大于 `timeout_s`（默认 1 s 会短于空闲 GPU 的一次探针）；不要把 `/health_generate` 用作 liveness，因为引擎 sleep 时它返回 503，会把正常休眠的容器杀掉。
- **扩缩信号**：用排队请求数、排队 token、P99 TTFT 这类领先指标，而不是 GPU 利用率；路由、准入与 SLO 闸门的完整设计在 [服务化]({{base}}/project/llm-inference/serving/)，这里只给 K8s 侧的骨架（示意，指标名按你的 exporter 适配）：

```yaml
apiVersion: keda.sh/v1alpha1
kind: ScaledObject
metadata:
  name: vllm-chat
spec:
  scaleTargetRef: {name: vllm-chat}
  minReplicaCount: 1       # 交互服务不缩到 0：冷启动 384s 会直接超时
  maxReplicaCount: 6
  advanced:
    horizontalPodAutoscalerConfig:
      behavior:
        scaleDown:
          stabilizationWindowSeconds: 600
  triggers:
    - type: prometheus
      metadata:
        serverAddress: http://prometheus.monitoring:9090
        query: 'sum(vllm:num_requests_waiting{job="vllm-chat"})'
        threshold: "8"
---

apiVersion: policy/v1
kind: PodDisruptionBudget
metadata:
  name: vllm-chat
spec:
  minAvailable: 80%
  selector:
    matchLabels: {app: vllm-chat}
```

- **缩到 0 的条件**：只适合非交互、可排队、能接受完整冷启动等待的场景，或配合引擎的休眠/唤醒（vLLM 的 sleep 模式与代价见 [服务化]({{base}}/project/llm-inference/serving/)）；交互服务保留 `minReplicaCount ≥ 1`。
- **缩容稳定窗口**。这里最少保留一个副本。[KEDA 的 `cooldownPeriod`](https://keda.sh/docs/2.18/reference/scaledobject-spec/)针对缩到零，一到多个副本之间由 HPA 管理。样例把 600 秒写入 HPA 的缩容稳定窗口，避免短暂低谷立刻减少副本。Prometheus 查询的标签要先在实际监控里验证，确保只统计这一组服务。

### 为什么两张卡跑两个副本，更新却卡住

上面的 Deployment 要保持两份可用，`maxSurge: 1` 允许先创建一份新的，`maxUnavailable: 0` 要求可用数不下降。若池中恰好两张卡都在占用，新副本就会等第三张。调大启动窗口对尚未分配设备的 Pod 无效。先确认能否临时补卡，或者在压测证明单副本仍可承载流量后，调整更新策略并安排[排空]({{base}}/project/inference-deployment/graceful-drain/)。

再看维护驱逐。按 [PDB 的百分比取整](https://kubernetes.io/docs/tasks/run-application/configure-pdb/)，两份副本的 `minAvailable: 80%` 向上取整为 2，健康副本恰好只有两份时，不允许通过正常驱逐接口移走一份。PDB 针对受约束的自愿中断，Deployment 自身的滚动更新仍要看上面的更新策略。

## 多租户隔离：六层边界

{{fig:cloud-k8s-tenant|六层隔离各拦一类冲突：命名空间管配额、节点管争抢、网络管越权、存储管串读、调度管抢占、审计管追责。}}

- **命名空间与配额**：ResourceQuota 限制每租户能申请的 GPU 与 CPU/内存，LimitRange 给没写 requests 的 Pod 设默认值。示例（字段名以你的 K8s 版本验证）：

```yaml
apiVersion: v1
kind: ResourceQuota
metadata: {name: team-a-quota, namespace: team-a}
spec:
  hard:
    requests.nvidia.com/gpu: "8"
    requests.cpu: "64"
    requests.memory: 256Gi
    pods: "20"
```

- **节点隔离**：推理节点池打污点（`workload=inference:NoSchedule`），只有带容忍的 Pod 能进；批处理池用另一组节点。容忍只允许进入，配合节点亲和性约束去向，并通过准入策略限制谁能添加这些配置。
- **调度与抢占**：PriorityClass 让在线服务在高优先级，批任务可被抢占；PodDisruptionBudget 限制驱逐时同时下线的副本数（注意：节点 drain 走驱逐会尊重 PDB，硬回收不会）。
- **网络**：在支持策略执行的网络插件上显式建立[默认拒绝规则](https://kubernetes.io/docs/concepts/services-networking/network-policies/)，再放通网关入口、DNS 与必要的出口；跨租户服务不要靠“记得别调”来隔离。
- **存储**：每租户独立 PVC 与缓存目录；不要用共享的 `hostPath`（既会把缓存串读，也把节点文件系统暴露出去）；权重卷只读挂载。
- **安全与审计**：非 root 运行（官方有 `vllm-openai-nonroot` 镜像，见 [生产化]({{base}}/project/inference-deployment/nvidia-production/)）、最小权限 RBAC、开启审计日志并定期检查；密钥用 Secret 或外部密钥管理注入，不进镜像。
- **监控归因**：按命名空间看指标；若用了时间片，记住 DCGM 无法把指标归到容器，隔离失效时会失去定位能力；在线池建议独占或 MIG 并在告警里带租户维度。

!!! hint "混部的边界"
    Kubernetes 的 PriorityClass 抢占的是整个 Pod，不会去限制同一个 GPU 上另一个进程的算力与显存带宽。如果在线 decode 与大批量 prefill 共享一张物理卡，即使 Pod 优先级不同，P99 ITL 也可能被批任务拖高——要么分开节点池，要么用 MIG 分区，不要只靠优先级。

## 常见误区

1. **写 `0.5` 张 GPU 或指望两个 Pod 共享一张卡且互不影响**：扩展资源只能是整数；共享要换 MIG 或时间片，并接受隔离代价。
2. **startupProbe 照抄 10×3=30 s**：模型加载与编译远超它，容器会被自己杀掉（日志 `KeyboardInterrupt: terminated`）。
3. **readiness 用 `/health`**：引擎卡死但进程活着时它照样 200，流量打进来就是超时；liveness 用 `/health_generate` 又会误杀休眠中的容器。
4. **探针 `timeoutSeconds` 保持默认 1 s**：`/health_generate?timeout_s=20` 可能在服务完成检查之前就被 kubelet 视为超时。
5. **只按容器启动时间估冷启动**：节点供给、镜像拉取、权重读取、初始化编译四段都要算进预算。
6. **忘记挂载 `/dev/shm` 或给太小**：张量并行启动时通信失败；挂载后先用 `df -h /dev/shm` 核对大小。
7. **用时间片跑在线 SLO 服务**：延迟互相拖且监控归因缺失；时间片只用于批处理与验证环境。
8. **升级用浮动 tag**：镜像 `latest` 让回滚失去确定目标，生产钉 tag + digest（见 [生产化]({{base}}/project/inference-deployment/nvidia-production/)）。

## 下一步

K8s 把副本、探针与隔离写对之后，账单上的三个乘数（单价、开机小时、浪费）就成了下一场战斗：竞价实例怎么用、弹性边界在哪、混部与错峰怎么算——见 [成本优化：竞价实例、弹性与混部]({{base}}/project/inference-deployment/cloud-cost/)。选型层面如果还在纠结托管与自建，回看 [托管推理服务与自建对比]({{base}}/project/inference-deployment/cloud-managed/)；指标定义与 SLA 口径见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)。
