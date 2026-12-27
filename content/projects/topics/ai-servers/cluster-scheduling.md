---
title: 集群调度：Slurm、K8s、容器与设备插件
summary: 集群显示空闲四张卡，为什么申请四张还在排队？用同一份设备清单区分整卡、逻辑份额与拓扑约束，再从调度决定追到容器实际拿到的卡。
points:
  - 两种调度方式的差别
  - 容器与设备插件
  - 推理服务的资源申请方式
src: "[Kubernetes 设备插件文档](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/) · [Kubernetes DRA 文档](https://kubernetes.io/docs/concepts/scheduling-eviction/dynamic-resource-allocation/) · [Kubernetes 1.37 DRA 进展](https://kubernetes.io/zh-cn/blog/2026/09/03/kubernetes-v1-37-dra-updates) · [Slurm GRES 文档](https://slurm.schedmd.com/gres.html) · [NVIDIA k8s-device-plugin](https://github.com/NVIDIA/k8s-device-plugin)"
verified: 2026-12-27
updated: 2026-12-27
ran: Python 3.12
math: false
see_also: [ai-servers/failure-domain, ai-servers/monitoring, inference-deployment/deploy-planning, inference-deployment/nvidia-production, llm-inference/serving, inference-deployment/cloud-k8s]
tags: [Slurm, Kubernetes, 设备插件, DRA, 调度]
---

## 一个具体问题：8 张卡，先给谁

一台八卡服务器要同时容纳推理服务、微调和开发调试。假设有两个四卡高速互联域，常驻 API 占四张，另一个作业要在同一域内拿到四张。API 占用的是 0、1、2、3 号卡，还是 0、1、4、5 号卡？两种放法的空闲数完全一样，第二个作业的命运却不同。

要判断能否启动，按顺序看三件事。**调度器**先决定某个节点能否接单，**节点上的设备管理器**把份额映射到设备，**应用**最后用实际分到的卡建立通信组。只有第三步完成，才有条件验收这组卡的并行效率。

{{fig:cluster-scheduling-layers|同一个三层结构：提交 → 调度决策 → 落到卡上。左边用 Slurm 的整卡作业，右边用 Kubernetes 传统设备插件。两者都可以运行长服务或批任务。}}

## Slurm：按作业分整卡

Slurm 的 GPU 管理围绕三个东西：`slurm.conf` 里的 `GresTypes=gpu` 与每台节点的 `Gres=gpu:型号:数量`，节点上的 `gres.conf`，以及提交时的 `--gres` / `--gpus-per-node`。

- `gres.conf` 可以手写，也可以用 `AutoDetect=nvml` 让 Slurm 通过 NVML 自动发现型号与数量；[Slurm GRES 文档](https://slurm.schedmd.com/gres.html)注明 `AutoDetect=nvidia`（24.11 新增）不依赖 NVML，但检测不到 MIG 与 NVLink。想按 MIG 切片调度，只能走 NVML 路径或显式配置。
- 配置量必须与实测一致：文档写得很直接——**发现到的资源少于配置量的节点会被置为 DRAIN**。所以换卡、掉卡之后，第一件事是核对 `scontrol show node` 里的 GRES 计数。
- `--gpus-per-node` 这类选项只由 `select/cons_tres` 插件支持；用别的插件提交会直接被拒。这一点在迁移老集群时最容易踩到。

在启用设备约束的集群中，cgroup 可以限制进程访问的设备。任务与卡的绑定由 `--gpu-bind` 等选项控制，`--cpus-per-gpu` 指定每卡的 CPU 配额。申请整张 GPU 能避开同卡争用，相邻任务仍可能共用 CPU、PCIe 上行链路或网卡。Slurm 还支持把 MPS 作为独立的 GRES 调度，读资源清单时先核实本次拿到的是整卡还是共享配额。

## Kubernetes：按 Pod 分卡，靠设备插件落地

Kubernetes 的起点很朴素：GPU 在 API 里就是 `nvidia.com/gpu` 这么一种「扩展资源」。它在 Pod spec 里写成 `resources.limits` 的一个条目，调度器只把它当成整数计数，扣减节点剩余量。

问题在于：kubelet 自己不认识 CUDA，也不认识 NVML。它怎么知道一台节点上「有 8 张可用的卡」并且在分配后让容器能看到它们？答案是[设备插件（device plugin）](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/)这套进程外协议。

{{fig:cluster-scheduling-device-plugin|GPU 进入 Kubernetes 的四步：设备插件向 kubelet 注册、上报健康设备、在 Pod 调度到本节点时执行 Allocate 注入设备，容器启动后看到设备与驱动。}}

拆开看四个动作：

1. **注册**：节点上的插件以 gRPC 服务形式暴露在 `/var/lib/kubelet/device-plugins/` 下的 unix socket，启动后向 kubelet 注册自己，声明资源名 `nvidia.com/gpu`。
2. **ListAndWatch**：插件持续把「当前可分配的设备列表」推给 kubelet。kubelet 据此把它算进节点可分配资源，调度器才能看得到。
3. **Allocate**：调度器把 Pod 绑到节点后，kubelet 调用插件的 `Allocate`，传入要哪几个 device ID；插件返回的环境变量、挂载路径与设备节点（`/dev/nvidia*`）。
4. **启动容器**：kubelet 把结果写进容器配置与 cgroup 设备白名单，容器里的进程才能打开卡。

若插件按物理整卡上报八个单位，两个 Pod 各申请八份，且没有其他可用节点，第二个只能等待。**若两个都进去了**，先比对实际的 Pod 模板、已绑定节点和设备插件的共享配置。推理进程的 `--tensor-parallel-size 8` 不会自动替你向 Kubernetes 申请八张卡。

设备不健康也会让两本账分开。按[设备插件对异常设备的处理](https://kubernetes.io/docs/concepts/extend-kubernetes/compute-storage-net/device-plugins/#device-plugin-and-unhealthy-devices)，一张正常上报的卡被标为故障，节点的 `capacity` 可以仍为 8，`allocatable` 降为 7。原先持有这张卡的 Pod 仍绑定原设备，未必自动迁走。查空闲量还要扣除节点上已分配的请求，别把 `allocatable` 直接当作空闲数。

[NVIDIA k8s-device-plugin](https://github.com/NVIDIA/k8s-device-plugin) 在此之上加了两件事实上的标准能力：

- **MIG 策略**（`single` / `mixed`）：将已经切好的 MIG 实例作为独立的 `nvidia.com/gpu`（或带 profile 的资源名）上报。
- **时间片共享**（`replicas`）：把一个物理 GPU 上报成 N 份可分配资源，N 个容器共享同一张卡的时间。它提高利用率，但不提供显存或延迟隔离。

## 四张卡空着，怎么还凑不齐一个副本

回到开头。把 0–3、4–7 分别视为高速域 A、B。假设跨域互联达不到业务目标，要求四张卡在同一域，且没有其他资源瓶颈。这里的域划分是**合成拓扑**，用于检查放置策略，真实机器要读互联矩阵。

```python
from itertools import combinations

def fit(busy, size=4):
    free = sorted(set(range(8)) - set(busy))
    # 同一域才可跑。小机器枚举便于检查每种解。
    valid = [ids for ids in combinations(free, size)
             if len({i // 4 for i in ids}) == 1]
    return len(free), valid

for busy in [(0, 1, 2, 3), (0, 1, 4, 5), (0, 1)]:
    n, valid = fit(busy)
    print("占用", busy, "空闲", n, "合格组合", valid)

assert fit((0, 1, 4, 5))[1] == []
assert fit((0, 1, 2, 3))[1] == [(4, 5, 6, 7)]
```

```output
占用 (0, 1, 2, 3) 空闲 4 合格组合 [(4, 5, 6, 7)]
占用 (0, 1, 4, 5) 空闲 4 合格组合 []
占用 (0, 1) 空闲 6 合格组合 [(4, 5, 6, 7)]
```

第二种状态下，普通整数请求可以调度，进程也可能正常启动，代价是集合通信必须跨域。只有把同域条件落实为硬约束，放置才会被拒绝。第三行则揭示另一个问题：存在合格组合，仍需要分配器选中它。只做节点过滤无法决定最后拿到哪四张卡。

一个可证伪的解释是「延迟升高来自跨域通信」。保留相同模型、并行度、消息大小和负载，分别在两组拓扑上做[集合通信复测]({{base}}/project/ai-servers/collective-audit/)。用设备 UUID 或总线地址核对进程到物理卡的映射，容器里的 0 号卡未必是宿主的 0 号。若跨域组的通信没有变慢，就回到排队时间、CPU 配额和批次构成继续查。

## 把拓扑条件放在哪一层

传统扩展资源主要按名字与数量调度。设备插件可以提供 NUMA 拓扑信息，配合 kubelet 的 Topology Manager 在节点侧做对齐，但 NUMA 相同并不保证 GPU 间有直连。维护固定整机池时，节点标签和单副本占满节点容易验收。需要节点内精细配对时，可以检查[动态资源分配 DRA](https://kubernetes.io/docs/concepts/resource-management/dynamic-resource-allocation/)。

在 DRA 中，设备驱动用 `ResourceSlice` 上报资源和属性，`DeviceClass` 归类设备，`ResourceClaim` 描述申请。先在实际集群查看驱动有没有暴露所需属性。若只有产品名和显存容量，单靠一个选择表达式推不出高速域。还要确认同域规则约束的是整个集合，分别选出四张「具有域编号」的卡仍可能跨域。

DRA 核心在 1.34 转入稳定版，[1.37 发布说明](https://kubernetes.io/zh-cn/blog/2026/09/03/kubernetes-v1-37-dra-updates)列出扩展资源接入的进展。版本支持与集群当前使用的分配路径要分开查。

## 推理服务的三种申请方式

{{fig:cluster-scheduling-request-modes|同一个需求（要两张卡或切片），三种申请方式的表达力与代价。选择依据是「要不要拓扑、要不要共享」。}}

把推理服务的常见形态摆进这张表：

| 场景 | 推荐申请方式 | 每副本声明 | 代价 |
| --- | --- | --- | --- |
| 单节点整卡 TP=8 | 扩展资源 | `nvidia.com/gpu: 8` | 调度器不保证 8 张卡在同一含 NVLink 的域 |
| 拓扑敏感的多卡 | DRA（属性 + 配对） | ResourceClaim，带 NUMA / 型号条件 | 配置复杂，依赖驱动与 K8s ≥ 1.34 |
| 小模型、共享开发 | MIG 切片 | `nvidia.com/mig-1g.10gb: 1` | 算力按台阶分，显存也切；大模型切不动 |
| 突发批处理、评测 | 时间片 `replicas` | `nvidia.com/gpu: 1`（共享） | 延迟互相干扰，不适合 SLO 服务 |
| 需要固定卡数与拓扑的推理 | 扩展资源 + 节点标签/污点 | 每节点放一组副本 | 要靠控制器或人工维护标签 |

一个务实的原则：**先用「每副本固定卡数 + 节点标签 + 整机独占」把推理服务管住**，这是成本最低、可预测性最好的方式；只有真的需要按属性选卡、按 NUMA 配对时才引入 DRA。

## 从 Pending 定位到应用

| 现场 | 先核对 | 能排除什么 |
| --- | --- | --- |
| `FailedScheduling`，报告 GPU 不足 | 逐节点对照资源名、可分配总数、已请求量、标签和污点 | 全集群合计空闲足够，无法说明单节点足够 |
| 已绑定节点，容器未启动 | kubelet 事件中的分配、拓扑准入、卷和镜像错误 | 继续改调度优先级通常无效 |
| 进程可见四卡，吞吐低 | UUID 到互联域的映射、实际通信时间、计算与传输重合度 | 有四个设备编号，无法证明它们是独立整卡 |
| 预填充组已就绪，解码组长期排队 | 两组的资源申请、整组准入策略与失败释放条件 | 单个 Pod 能运行，无法证明整条链路能服务 |

最后一类故障要从逐个放置转向整组准入。先明确最少要一起到位的成员数、等待上限，以及超时后如何退还已经占住的卡。整组放置成功后仍要等进程会合、权重加载和服务探针通过。

## 常见误区

- **以为 `limits` 是共享额度**：它表示一个上报单位。默认整卡、MIG single 策略和时间片配置下，同名资源可能对应不同的硬件份额。
- **只看 GPU 不看 CPU 和内存**：推理副本要宿主内存做分词、采样、加载权重，`cpu` 与 `memory` 的 request 配太小会出现「卡闲着、Pod 卡在 CPU」。
- **用 `livenessProbe` 打大模型**：带生成的健康探针会真算一次推理，超时设短了就是自己打自己。探活与就绪要分开设计，下一页和故障域页会展开。
- **时间片当生产方案**：两三个延迟敏感的服务共享一张卡，P99 会互相拖，监控上也分不清是谁慢。
- **忘掉 MIG 下监控的视角**：切片后单卡指标仍是整卡的，需要按切片维度看（见下一页）。

## 接下一页

调度把卡分出去了，但「分出去之后跑得好不好」还没人看。下一页：[监控与告警]({{base}}/project/ai-servers/monitoring/)，把调度器的账本、GPU 的硬件指标和 vLLM 引擎暴露的四类指标接成一条线。
