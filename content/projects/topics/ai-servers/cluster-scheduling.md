---
title: 集群调度：Slurm、K8s、容器与设备插件
summary: 单机跑起来之后，第一件事是把卡「记进账」。Slurm 用 GRES 把整卡分给作业，Kubernetes 用扩展资源加设备插件把卡分给容器；推理服务要的不是最大吞吐，而是副本数、拓扑和可预测的延迟。
points:
  - 两种调度方式的差别
  - 容器与设备插件
  - 推理服务的资源申请方式
src: "[Kubernetes 设备插件文档](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/) · [Kubernetes DRA 文档](https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/) · [Kubernetes 1.37 DRA 进展](https://kubernetes.io/zh-cn/blog/2026/09/03/kubernetes-v1-37-dra-updates) · [Slurm GRES 文档](https://slurm.schedmd.com/gres.html) · [NVIDIA k8s-device-plugin](https://github.com/NVIDIA/k8s-device-plugin)"
verified: 2026-12-23
updated: 2026-12-23
math: false
see_also: [ai-servers/failure-domain, ai-servers/monitoring, inference-deployment/deploy-planning, inference-deployment/nvidia-production, llm-inference/serving, inference-deployment/cloud-k8s]
tags: [Slurm, Kubernetes, 设备插件, DRA, 调度]
---

## 一个具体问题：8 张卡，先给谁

一台 8 卡服务器要同时服务三件事：一个常驻的推理 API、一个每周跑一次的微调作业、一个产品团队想试的小模型。谁先用卡、用几张、用完怎么还、还了怎么确定卡是干净的——这就是集群调度要回答的全部问题。

调度器不直接管卡，它管的是「账」。**只要账记得准、分配得对，上层就能把 GPU 当成一种可以申请的资源；账记错了，轻则空转，重则两个容器抢同一张卡。**

业界有两套成熟的记账方式：Slurm 把卡按 GRES（通用资源）记在节点上，作业跑完就还；Kubernetes 把卡按扩展资源记在节点上，容器（Pod）声明要几个，调度器挑一台节点塞进去。下面把两套栈放在一起看。

{{fig:cluster-scheduling-layers|同一个三层结构：提交 → 调度决策 → 落到卡上。左边 Slurm 是「一次性分给作业」，右边 Kubernetes 是「每个 Pod 分一次、长期运行」。}}

## Slurm：按作业分整卡

Slurm 的 GPU 管理围绕三个东西：`slurm.conf` 里的 `GresTypes=gpu` 与每台节点的 `Gres=gpu:型号:数量`，节点上的 `gres.conf`，以及提交时的 `--gres` / `--gpus-per-node`。

- `gres.conf` 可以手写，也可以用 `AutoDetect=nvml` 让 Slurm 通过 NVML 自动发现型号与数量；[Slurm GRES 文档](https://slurm.schedmd.com/gres.html)注明 `AutoDetect=nvidia`（24.11 新增）不依赖 NVML，但检测不到 MIG 与 NVLink。想按 MIG 切片调度，只能走 NVML 路径或显式配置。
- 配置量必须与实测一致：文档写得很直接——**发现到的资源少于配置量的节点会被置为 DRAIN**。所以换卡、掉卡之后，第一件事是核对 `scontrol show node` 里的 GRES 计数。
- `--gpus-per-node` 这类选项只由 `select/cons_tres` 插件支持；用别的插件提交会直接被拒。这一点在迁移老集群时最容易踩到。

除了数量，Slurm 还能表达绑定：`--gpu-bind` 决定任务与卡的亲和关系，`--cpus-per-gpu` 按卡配 CPU，cgroup 层面把卡写进设备白名单。对训练作业，这是天然匹配：**作业独占整卡，跑完即还，不存在共享干扰。**

## Kubernetes：按 Pod 分卡，靠设备插件落地

Kubernetes 的起点很朴素：GPU 在 API 里就是 `nvidia.com/gpu` 这么一种「扩展资源」。它在 Pod spec 里写成 `resources.limits` 的一个条目，调度器只把它当成整数计数，扣减节点剩余量。

问题在于：kubelet 自己不认识 CUDA，也不认识 NVML。它怎么知道一台节点上「有 8 张可用的卡」并且在分配后让容器能看到它们？答案是[设备插件（device plugin）](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)这套进程外协议。

{{fig:cluster-scheduling-device-plugin|GPU 进入 Kubernetes 的四步：设备插件向 kubelet 注册、上报健康设备、在 Pod 调度到本节点时执行 Allocate 注入设备，容器启动后看到设备与驱动。}}

拆开看四个动作：

1. **注册**：节点上的插件以 gRPC 服务形式暴露在 `/var/lib/kubelet/device-plugins/` 下的 unix socket，启动后向 kubelet 注册自己，声明资源名 `nvidia.com/gpu`。
2. **ListAndWatch**：插件持续把「当前可分配的设备列表」推给 kubelet。kubelet 据此把它算进节点可分配资源，调度器才能看得到。
3. **Allocate**：调度器把 Pod 绑到节点后，kubelet 调用插件的 `Allocate`，传入要哪几个 device ID；插件返回的环境变量、挂载路径与设备节点（`/dev/nvidia*`）。
4. **启动容器**：kubelet 把结果写进容器配置与 cgroup 设备白名单，容器里的进程才能打开卡。

关键结论：**调度器只认「整数个 `nvidia.com/gpu`」，它不知道这些卡是哪几张、是不是同一颗 NUMA、之间有没有 NVLink。** 这是后面要引入 DRA 的根本原因，也是很多「明明有 8 张卡，却把两个 TP=8 的 Pod 塞进同一台机器」事故的来源——扩展资源只记账，不表达拓扑，除非插件把拓扑编码成不同的资源名或属性。

[NVIDIA k8s-device-plugin](https://github.com/NVIDIA/k8s-device-plugin) 在此之上加了两件事实上的标准能力：

- **MIG 策略**（`single` / `mixed`）：把每张卡切成若干个 MIG 设备，作为独立的 `nvidia.com/gpu`（或带 profile 的资源名）上报。
- **时间片共享**（`replicas`）：把一个物理 GPU 上报成 N 份可分配资源，N 个容器共享同一张卡的时间。它提高利用率，但不提供显存或延迟隔离。

## 需求变了：为什么会有 DRA

设备插件路径有三个结构性限制：资源名固定、只支持整数计数、设备属性（型号、MIG profile、NUMA、与网卡的亲和）大多无法进入调度决策。DRA（Dynamic Resource Allocation）把这套模型重做了一遍：用 `DeviceClass` 定义一类设备，用 `ResourceSlice` 让驱动上报设备与属性，用 `ResourceClaim` 在 Pod 里按属性要设备，再用 CEL 表达式做选择。

按 [Kubernetes 官方博客](https://kubernetes.io/zh-cn/blog/2026/09/03/kubernetes-v1-37-dra-updates)的说法，DRA 主体在 1.34 转入 GA，而「让传统扩展资源请求走 DRA 后端」的能力在 1.35 Alpha、1.36 Beta、1.37 GA：管理员在 `DeviceClass` 上设置扩展资源名，现有 `nvidia.com/gpu: 2` 的 Pod 不用改，底下已经换成 DRA 分配。1.37 还带来了设备污点与容忍度（可把单张卡标成待维护）、标准化 NUMA 属性，以及 ResourceClaim 的设备状态上报。

对推理集群意味着什么？**多卡拓扑敏感的服务（TP=8、PD 分离的两组卡要挨着）终于可以把约束写进申请，而不是靠人肉贴标签。** 代价是清单更长，运维要开始管 `DeviceClass` 和驱动版本。

## 推理服务的三种申请方式

{{fig:cluster-scheduling-request-modes|同一个需求（要两张卡或切片），三种申请方式的表达力与代价。选择依据是「要不要拓扑、要不要共享」。}}

把推理服务的常见形态摆进这张表：

| 场景 | 推荐申请方式 | 每副本声明 | 代价 |
| --- | --- | --- | --- |
| 整卡 TP=2 / TP=8 | 扩展资源 | `nvidia.com/gpu: 8` | 调度器不保证 8 张卡在同一含 NVLink 的域 |
| 拓扑敏感的多卡 | DRA（属性 + 配对） | ResourceClaim，带 NUMA / 型号条件 | 配置复杂，依赖驱动与 K8s ≥ 1.34 |
| 小模型、共享开发 | MIG 切片 | `nvidia.com/mig-1g.10gb: 1` | 算力按台阶分，显存也切；大模型切不动 |
| 突发批处理、评测 | 时间片 `replicas` | `nvidia.com/gpu: 1`（共享） | 延迟互相干扰，不适合 SLO 服务 |
| 需要固定卡数与拓扑的推理 | 扩展资源 + 节点标签/污点 | 每节点放一组副本 | 要靠控制器或人工维护标签 |

一个务实的原则：**先用「每副本固定卡数 + 节点标签 + 整机独占」把推理服务管住**，这是成本最低、可预测性最好的方式；只有真的需要按属性选卡、按 NUMA 配对时才引入 DRA。

## 迭代改进点

这类系统的演进方向很清楚，每一步都是在补前一版的洞：

1. **设备插件补了「容器能看到卡」的洞**，但留下「只算数量」的洞。早期推理集群因此出现「两台 TP=4 挤在一台 8 卡机、跨两跳 PCIe」的问题。
2. **上游插件补了「资源名」的洞**：MIG 切片能作为独立资源名上报，一个 Pod 可以只拿 1/7 张卡。
3. **DRA 补了「属性与拓扑」的洞**：设备可以有属性、污点、状态，调度器能用 CEL 条件做选择。
4. **gang 调度补了「一组 Pod 必须一起走」的洞**：PD 分离、TP 组这类需要多组资源同时到位的负载，单 Pod 调度会出现「预填充起来了、解码没地方放」的死锁。Kubernetes 自身仍在迭代多 Pod 的资源申请（1.37 的 `DRAWorkloadResourceClaims` 还在 Beta、默认关闭）；生产中常见做法是用上层队列（Kueue、Volcano 这类）实现整组提交与排队。

## 常见误区

- **以为 `limits` 是共享额度**：`nvidia.com/gpu: 1` 是整数独占，不会让两个 Pod 平分一张卡；要共享就用 MIG 或时间片，并接受它们的隔离代价。
- **只看 GPU 不看 CPU 和内存**：推理副本要宿主内存做分词、采样、加载权重，`cpu` 与 `memory` 的 request 配太小会出现「卡闲着、Pod 卡在 CPU」。
- **用 `livenessProbe` 打大模型**：带生成的健康探针会真算一次推理，超时设短了就是自己打自己。探活与就绪要分开设计，下一页和故障域页会展开。
- **时间片当生产方案**：两三个延迟敏感的服务共享一张卡，P99 会互相拖，监控上也分不清是谁慢。
- **忘掉 MIG 下监控的视角**：切片后单卡指标仍是整卡的，需要按切片维度看（见下一页）。

## 接下一页

调度把卡分出去了，但「分出去之后跑得好不好」还没人看。下一页：[监控与告警]({{base}}/project/ai-servers/monitoring/)，把调度器的账本、GPU 的硬件指标和 vLLM 引擎暴露的四类指标接成一条线。
