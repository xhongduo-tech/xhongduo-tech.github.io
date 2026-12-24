---
title: K8s 上的推理服务与 GPU 调度
summary: 在 Kubernetes 上跑推理，失败大多不在引擎，而在三处 YAML：GPU 只写 limits 且必须是整数（与 limits 相等），共享只能靠 MIG 或时间片并付出隔离代价；模型加载必须算进 startupProbe 窗口（示例：拉镜像 150s + 读权重 64s + 初始化 95s + 节点 75s = 384s，窗口 300s 会被杀）；多租户隔离要六层一起上，缺一层就在故障时暴露。
points:
  - 设备插件与资源申请
  - 扩缩容与冷启动
  - 多租户隔离
src: "[Kubernetes Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) · [Kubernetes Device Plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/) · [Kubernetes Topology-Aware Scheduling](https://kubernetes.io/docs/concepts/scheduling-eviction/topology-aware-scheduling/) · [NVIDIA GPU Operator GPU Sharing](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/latest/gpu-sharing.html) · [NVIDIA k8s-device-plugin v0.20.2](https://github.com/NVIDIA/k8s-device-plugin/releases/tag/v0.20.2) · [vLLM 使用 Kubernetes](https://github.com/vllm-project/vllm/blob/main/docs/deployment/k8s.md) · [Kubernetes v1.38.0](https://github.com/kubernetes/kubernetes/releases/tag/v1.38.0) · [vLLM v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [inference-deployment/nvidia-production, inference-deployment/nvidia-single, inference-deployment/cloud-managed, inference-deployment/cloud-cost, inference-deployment/deploy-planning, ai-servers/cluster-scheduling, ai-servers/monitoring, llm-inference/serving, llm-inference/metrics]
tags: [Kubernetes, GPU, 设备插件, MIG, 时间片, 探针, 冷启动, 多租户]
---

## 一个能跑起来的 Pod：先把它写对

第一次在 K8s 上起推理服务，常见两种失败：Pod 一直 Pending；或者反复重启，日志最后一行是 `KeyboardInterrupt: terminated`。前者多半是资源申请写错（GPU 不是按你写的方式分配），后者多半是启动探针窗口短于模型加载时间。它们都不是引擎的问题，而是 YAML 的问题。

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
          # 独占整卡不设 --gpu-memory-utilization（扩展 KV 下默认 1.0）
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
            failureThreshold: 60
          livenessProbe:
            httpGet: {path: /health, port: 8000}
            periodSeconds: 10
          readinessProbe:
            httpGet: {path: /health_generate?timeout_s=20, port: 8000}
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
kubectl describe node <gpu-node> | grep -A8 Allocatable

# 2) 应用并观察状态（Running 不等于 Ready）
kubectl apply -f vllm-chat.yaml
kubectl get pods -l app=vllm-chat -w

# 3) 看事件与启动日志：启动探针失败、模型加载、KV 定容都在这里
kubectl get events --sort-by=.lastTimestamp | tail -20
kubectl logs -l app=vllm-chat --tail=100 | grep -E "KV cache size|Application startup complete|error"

# 4) 打通第一个请求
kubectl port-forward svc/vllm-chat 8000:80 &
curl -s http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
  -d '{"model":"chat","prompt":"hello","max_tokens":4}'
```

每个检查点看什么：第 1 步若没有 `nvidia.com/gpu` 可分配，先查设备插件与驱动（节点标签由 GPU Feature Discovery 一类组件写入，值直接来自驱动字符串）；第 2 步一直 Running 但 0/1 Ready，是模型还在加载或就绪探针未过；第 3 步出现 `failed startup probe, will be restarted` 就按下一节算启动窗口；第 4 步返回模型名与 token，才说明服务真的可用。

!!! warning "启动探针失败长这样"
    vLLM 的 K8s 文档专门列了这个故障：容器日志出现 `KeyboardInterrupt: terminated`，`kubectl get events` 里出现 `Container $NAME failed startup probe, will be restarted`——原因是 startup/readiness 探针的 `failureThreshold` 小于启动所需时间。文档建议的做法是先去掉探针测出真实就绪时间，再定 `failureThreshold`。

## 资源申请：requests/limits 的五条硬规则

Kubernetes 的 GPU 是扩展资源，规则与 CPU/内存不同，官方 [Schedule GPUs](https://kubernetes.io/docs/tasks/manage-gpus/scheduling-gpus/) 与 [Device Plugins](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/) 文档写得明确：

| 写法 | 会怎样 |
| --- | --- |
| 只写 `limits: {nvidia.com/gpu: 1}` | 合法；`requests` 默认取 `limits` 的值 |
| `requests: 1` 且 `limits: 1` | 合法；两者必须相等 |
| `requests: 1` 但没写 `limits` | 拒绝；GPU 只能写在 `limits` 里 |
| `requests: 1, limits: 2` | 拒绝；两个值必须相等 |
| 写 `nvidia.com/gpu: 0.5` | 非法；扩展资源只能是整数，不能超卖 |
| 两个 Pod 各申请 1 张，节点只有 1 张 | 第二个 Pending；调度器不会把一张卡分给两个容器 |

最后一行是“独占”的含义：设备插件模型下 `nvidia.com/gpu: 1` 是一张整卡，**容器之间不共享设备**。想共享必须换机制（下一节），并且资源名或节点标签会随之变化。

CPU 与内存的坑在推理里也很常见：

- **memory limit 设太小**会在加载时 `OOMKilled`；官方 K8s 示例给的是 1 张 GPU 配 `cpu: 2/10`、`memory: 6G/20G`（requests/limits 分别为 2/6G 与 10/20G）。多副本或大上下文要留出宿主内存给分词、采样与运行时。
- **`/dev/shm`**：vLLM K8s 文档写明张量并行需要访问宿主的共享内存，官方示例用 `emptyDir` 挂 `/dev/shm`（示例给 2Gi；多卡并行通常要更大，量级需按你的模型与并行度验证）。容器默认的 `/dev/shm` 往往很小，先用 `df -h /dev/shm` 在你的运行环境核对；不挂载或太小，张量并行启动时会报通信/共享内存错误。
- **临时存储**：镜像层与模型缓存落在节点盘上；节点盘被打满会触发驱逐并让新 Pod 卡在拉镜像。权重放 PVC 或只读挂载，别让每个副本各下一份。

## 共享 GPU：独占、MIG、时间片与 MPS

{{fig:cloud-k8s-sharing|四种用法的隔离能力、资源名与适用场景。结论先行：有 SLO 的在线推理用独占；小模型多租户用 MIG；时间片只在“总比没有强”的场景用。}}

- **独占整卡**：默认方式，设备插件把整卡分给容器，显存、算力与故障都隔离。**有延迟 SLO 的推理服务用它**，也是多卡张量并行（一个 Pod 申请 `nvidia.com/gpu: N`）的前提。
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

- **MPS**：CUDA 层面的多进程共享，显存不隔离，在 K8s 多租户里不如前两者常用；同样需要额外配置与客户端配合（属于常见做法，具体支持以你的设备插件版本为准）。

!!! warning "时间片不是“免费提利用率”"
    两个延迟敏感的在线服务共享一张卡时，P99 会互相拖；一旦变慢，监控上你甚至分不清是谁慢（DCGM 归因限制）。时间片适合突发批处理、验证环境与非关键任务；在线服务的基线容量用独占或 MIG。

## 拓扑与多卡：调度器只数数量

调度器只认“整数个 `nvidia.com/gpu`”，不感知 NVLink 域、NUMA 与跨机拓扑；DRA 与拓扑属性选择见 [集群调度]({{base}}/project/ai-servers/cluster-scheduling/)。在实际推理集群里，下面几件事是每天会碰到的：

- **节点标签要逐字匹配**：GPU 型号标签来自驱动字符串，带接口与显存（示例：`NVIDIA-H100-80GB-HBM3`），不是你想写什么就有什么。先 `kubectl get nodes --show-labels | grep nvidia.com/gpu` 抄准确值；时间片开着时型号带 `-SHARED`，`migStrategy` 也会影响标签。
- **拓扑敏感时把“一台机器”作为分配单位**：TP=8 的副本申请 `nvidia.com/gpu: 8`，调度器会尽量放进同一节点（因为一个节点只有 8 张才满足）；但 TP=4 的两个副本可能各自被塞到不同节点、跨 PCIe 域。常见做法是给拓扑敏感节点打污点、Pod 加容忍并独占整机，或用选择器与反亲和限制每节点只放一组副本。
- **多机并行不是调度器负责灌**：跨节点 TP/PP 需要两个 Pod 同时到位，K8s 默认逐个 Pod 调度；生产中常见做法是用 Kueue、Volcano、LWS 这类队列/作业层做整组提交。Kubernetes 自身的 Topology-Aware Scheduling 在 2026-12 的文档里仍标为 Beta since v1.38、默认关闭，它解决的是 PodGroup 在同一拓扑域内的选址，而不是替你建 gang 语义。

## 扩缩容与冷启动：模型加载是预算的一部分

{{fig:cloud-k8s-coldstart|一次扩容的完整时间线：节点供给、拉镜像、读权重、初始化编译、探针就绪，合计 384s（示例）。启动窗口 300s 会提前杀掉容器，改成 600s 才够。}}

扩容是两段式：副本伸缩器（HPA、KEDA 一类）改 `replicas`，节点供给器（Karpenter、Cluster Autoscaler 一类）加节点；具体组件以你的集群实际安装为准。把端到端就绪时间写成预算：

$$T_{\text{ready}} \approx T_{\text{node}} + \frac{S_{\text{img}}}{B_{\text{img}}} + \frac{S_{\text{w}}}{B_{\text{w}}} + T_{\text{init}} + T_{\text{probe}}$$

其中 $T_{\text{node}}$ 是节点供给到 kubelet Ready，$S/B$ 分别是镜像与权重的大小除以有效带宽，$T_{\text{init}}$ 含引擎启动、编译/图捕获与 KV 定容，$T_{\text{probe}}$ 是探针把 Pod 标成 Ready 的延迟。代入一组示例值算一遍：

```python
# 冷启动预算与 startupProbe 窗口（示例量级）
node_provision_s = 75            # 节点供给到 kubelet Ready
image_gb, image_bw = 18, 0.12    # 镜像 18 GB，拉取 0.12 GB/s
weights_gb, weight_bw = 16, 0.25 # 权重 16 GB，节点本地盘 0.25 GB/s
init_compile_s = 95              # 引擎初始化、编译/图捕获、KV 定容
margin_s = 20                    # 调度与探针抖动余量
t_image = image_gb / image_bw
t_weights = weights_gb / weight_bw
ready_s = node_provision_s + t_image + t_weights + init_compile_s
print(f"镜像拉取 {t_image:.0f}s，权重读取 {t_weights:.0f}s")
print(f"端到端就绪 ≈ {ready_s:.0f}s")
for period, thr in [(10, 30), (10, 60), (5, 120)]:
    window = period * thr
    ok = "够" if window >= ready_s + margin_s else "不够"
    print(f"periodSeconds={period:2d} × failureThreshold={thr:3d} = {window:4d}s -> {ok}")
need = -(-(ready_s + margin_s) // 10)  # 向上取整
print(f"periodSeconds=10 时至少需要 failureThreshold = {int(need)}")
burst_min = 30
print(f"若每次突发持续 {burst_min} 分钟，冷启动 {ready_s:.0f}s 占突发时长的 {ready_s/(burst_min*60):.0%}")
```

```output
镜像拉取 150s，权重读取 64s
端到端就绪 ≈ 384s
periodSeconds=10 × failureThreshold= 30 =  300s -> 不够
periodSeconds=10 × failureThreshold= 60 =  600s -> 够
periodSeconds= 5 × failureThreshold=120 =  600s -> 够
periodSeconds=10 时至少需要 failureThreshold = 41
若每次突发持续 30 分钟，冷启动 384s 占突发时长的 21%
```

读法：示例里镜像拉取 150 s、权重 64 s、节点 75 s、初始化 95 s，合计 384 s；启动窗口 `10×30=300s` 不够，容器会被杀；`10×60=600s` 够用，`periodSeconds=10` 时 `failureThreshold` 至少要 41（我们的 YAML 写 60 留余量）。官方 gRPC 示例更保守，给的是 `periodSeconds: 10, failureThreshold: 120`（1200 s）来容纳模型加载。如果每次突发只持续 30 分钟，冷启动就占掉 21% 的时长——这正是弹性有边界的原因（下一页用账本展开）。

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
  cooldownPeriod: 600      # 缩容冷却，避免抖动
  triggers:
    - type: prometheus
      metadata:
        serverAddress: http://prometheus.monitoring:9090
        query: sum(vllm:num_requests_waiting)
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
- **检查点**：用 `kubectl get events` 量 Pod 创建到 Ready 的真实秒数（别用容器启动时间代替）；把 `T_ready` 写进容量文档，扩容策略与告警阈值都按它估。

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

- **节点隔离**：推理节点池打污点（`workload=inference:NoSchedule`），只有带容忍的 Pod 能进；批处理池用另一组节点。配额只在命名空间内生效，**节点池与污点才防止跨租户争抢同一张卡**。
- **调度与抢占**：PriorityClass 让在线服务在高优先级，批任务可被抢占；PodDisruptionBudget 限制驱逐时同时下线的副本数（注意：节点 drain 走驱逐会尊重 PDB，硬回收不会）。
- **网络**：NetworkPolicy 默认拒绝，只放网关到推理服务的入口与必要的出口；跨租户服务不要靠“记得别调”来隔离。
- **存储**：每租户独立 PVC 与缓存目录；不要用共享的 `hostPath`（既会把缓存串读，也把节点文件系统暴露出去）；权重卷只读挂载。
- **安全与审计**：非 root 运行（官方有 `vllm-openai-nonroot` 镜像，见 [生产化]({{base}}/project/inference-deployment/nvidia-production/)）、最小权限 RBAC、开启审计日志并定期检查；密钥用 Secret 或外部密钥管理注入，不进镜像。
- **监控归因**：按命名空间看指标；若用了时间片，记住 DCGM 无法把指标归到容器，隔离失效时会失去定位能力；在线池建议独占或 MIG 并在告警里带租户维度。

!!! hint "混部的边界"
    Kubernetes 的 PriorityClass 抢占的是整个 Pod，不会去限制同一个 GPU 上另一个进程的算力与显存带宽。如果在线 decode 与大批量 prefill 共享一张物理卡，即使 Pod 优先级不同，P99 ITL 也可能被批任务拖高——要么分开节点池，要么用 MIG 分区，不要只靠优先级。

## 常见误区

1. **写 `0.5` 张 GPU 或指望两个 Pod 共享一张卡且互不影响**：扩展资源只能是整数；共享要换 MIG 或时间片，并接受隔离代价。
2. **startupProbe 照抄 10×3=30 s**：模型加载与编译远超它，容器会被自己杀掉（日志 `KeyboardInterrupt: terminated`）。
3. **readiness 用 `/health`**：引擎卡死但进程活着时它照样 200，流量打进来就是超时；liveness 用 `/health_generate` 又会误杀休眠中的容器。
4. **探针 `timeoutSeconds` 保持默认 1 s**：`/health_generate?timeout_s=20` 永远超时，Pod 永远不 Ready。
5. **只按容器启动时间估冷启动**：节点供给、镜像拉取、权重读取、初始化编译四段都要算进预算。
6. **忘记挂载 `/dev/shm` 或给太小**：张量并行启动时通信失败；挂载后先用 `df -h /dev/shm` 核对大小。
7. **用时间片跑在线 SLO 服务**：延迟互相拖且监控归因缺失；时间片只用于批处理与验证环境。
8. **升级用浮动 tag**：镜像 `latest` 让回滚失去确定目标，生产钉 tag + digest（见 [生产化]({{base}}/project/inference-deployment/nvidia-production/)）。

## 下一步

K8s 把副本、探针与隔离写对之后，账单上的三个乘数（单价、开机小时、浪费）就成了下一场战斗：竞价实例怎么用、弹性边界在哪、混部与错峰怎么算——见 [成本优化：竞价实例、弹性与混部]({{base}}/project/inference-deployment/cloud-cost/)。选型层面如果还在纠结托管与自建，回看 [托管推理服务与自建对比]({{base}}/project/inference-deployment/cloud-managed/)；指标定义与 SLA 口径见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)。
