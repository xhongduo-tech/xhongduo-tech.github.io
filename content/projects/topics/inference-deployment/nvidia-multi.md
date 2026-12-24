---
title: 单机多卡与多机：并行配置
summary: 张量并行切每层权重、流水线并行切层，两者对通信的要求差一个数量级。这一页给出单机多卡与多机（mp 与 Ray）的启动脚本、NCCL 环境变量、把链路走对与走错的判据，以及一份启动前后都能勾的检查点。
points:
  - 张量并行与流水线并行的配置
  - 多机需要什么网络条件
  - 启动脚本与检查点
src: "[并行与扩展文档](https://github.com/vllm-project/vllm/blob/main/docs/serving/parallelism_scaling.md) · [分布式部署排错](https://github.com/vllm-project/vllm/blob/main/docs/serving/distributed_troubleshooting.md) · [NCCL 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) · [NVIDIA 拓扑工具 nvidia-smi topo](https://docs.nvidia.com/deploy/nvidia-smi/index.html)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [inference-deployment/nvidia-single, inference-deployment/nvidia-production, inference-deployment/nvidia-tuning, inference-deployment/env-basics, llm-inference/parallelism, llm-inference/parallel-comm, ai-servers/nvlink-nvswitch, ai-servers/infiniband-roce]
tags: [张量并行, 流水线并行, NCCL, InfiniBand, RoCE, 多机, vLLM]
---

## 先问三个问题：真的需要并行吗

单卡跑通之后（见 [单机部署]({{base}}/project/inference-deployment/nvidia-single/)），加卡的理由只有三类，每一类对应不同的切法：

1. **装不下**：权重 + 激活在一张卡上放不下，或 KV 池小到只能放一两条请求。→ 切权重，用张量并行（TP）；一张卡放不下整个模型就再叠流水线并行（PP）。
2. **一个实例的 KV 不够**：权重装得下，但并发一上来就排队、抢占。→ 优先加副本（横向扩展，不动模型）；要单实例更大 KV，才用 TP 把权重摊薄。
3. **想要更低的 TPOT**：解码受权重读取的带宽限制，TP 把权重分到多张卡，每张卡读的字节变少。→ 但每层都要做集合通信，通信能不能藏在计算里决定收益。

vLLM 官方文档给的选型起点很直接（`docs/serving/parallelism_scaling.md`）：单卡装得下就用单卡；单机装得下多卡用 TP；单机装不下就 TP 乘 PP——例如 2 节点 × 8 卡，`--tensor-parallel-size 8 --pipeline-parallel-size 2`。这条建议背后的理由是通信量，下面先把它算清楚，再谈命令。

## TP 与 PP 切的不是同一个东西

{{fig:nvidia-multi-topology|左边 TP=4：每层权重切四份、每层结束一次集合通信；右边 PP=2：按层切两半、只在边界传一次激活。}}

**张量并行（TP）**：把每层的权重按列或按行切到多张卡，每张卡算一部分，算完做一次 all-reduce 把结果拼回来。vLLM 用的是 Megatron-LM 那套 TP 算法（`docs/serving/parallelism_scaling.md` 引的是 arXiv:1909.08053）。它的性质是：**每一层、每一个 token 都要通信**。所以 TP 的通信量随 token 数线性涨、随层数线性涨，延迟藏在每层计算后面才有收益。

**流水线并行（PP）**：把层切成连续几段，每张卡/每个节点只放一段，边界上把激活传给下一个 stage。通信量小得多（每个 micro-batch 一次点对点），代价是**气泡**：同一时刻只有一个 stage 在算，要凑够 micro-batch 才能把流水线填满。源码里对应的旋钮是 `--pp-microbatch-min-tokens`（`vllm/config/scheduler.py:124`，默认 4096）：PP 下每步预填充的 token 上限下限被它托住，注释说这个上限由“未缓存的预填充积压 ÷ stage 数”算出来再向上取整——这就是在跟气泡做交易。

**两个硬约束**，报错都很直白：

- TP 必须整除注意力头数：`Total number of attention heads (32) must be divisible by tensor parallel size (3).`（`vllm/config/model.py:1726`）。所以 TP 只能取头数的因数；PP 没有这条，可以各 stage 层数不均。
- 没有 NVLink 的机器上，TP 的集合通信很贵，文档建议“在目标并发下对比 TP 与 PP 的吞吐与延迟”，而不是默认 TP 更好（`docs/serving/parallelism_scaling.md` 的 tip）。

## 复算：TP 的通信量有多贵

拿一个 32 层、隐藏维 4096、bf16 的模型（7B～8B 量级）做量级估算。按标准 Megatron 式 TP，每层在 attention 之后、MLP 之后各有一次 all-reduce；ring all-reduce 的每卡通信量是 $\frac{2(N-1)}{N} \times \text{数据量}$（$N$ 为 TP 大小）：

```python
# 量级估算：TP 的 all-reduce 流量（ring all-reduce：2(N-1)/N × 数据量）
N, hidden, layers, bpe = 8, 4096, 32, 2          # TP=8、隐藏维 4096、32 层、bf16
per_ar = 2 * (N - 1) / N * hidden * bpe          # 一次 all-reduce 每 token 的字节数
per_token = per_ar * 2 * layers                  # 每层 2 次：attention 与 MLP 各一次
print(f"每 token 的 TP 集合通信量：{per_token} 字节 ≈ {per_token/1024:.0f} KiB")

links = [("NVLink 4（900 GB/s 量级）", 900e9), ("IB NDR 单端口（约 50 GB/s）", 50e9), ("25G 以太（3.1 GB/s）", 3.1e9)]
for name, bw in links:
    for batch in (1, 256, 8192):
        ms = per_token * batch / bw * 1000
        print(f"  {name:26s} 本步 {batch:5d} token：通信约 {ms:8.2f} ms")
```

```output
每 token 的 TP 集合通信量：917504.0 字节 ≈ 896 KiB
  NVLink 4（900 GB/s 量级）      本步     1 token：通信约     0.00 ms
  NVLink 4（900 GB/s 量级）      本步   256 token：通信约     0.26 ms
  NVLink 4（900 GB/s 量级）      本步  8192 token：通信约     8.35 ms
  IB NDR 单端口（约 50 GB/s）      本步     1 token：通信约     0.02 ms
  IB NDR 单端口（约 50 GB/s）      本步   256 token：通信约     4.70 ms
  IB NDR 单端口（约 50 GB/s）      本步  8192 token：通信约   150.32 ms
  25G 以太（3.1 GB/s）           本步     1 token：通信约     0.30 ms
  25G 以太（3.1 GB/s）           本步   256 token：通信约    75.77 ms
  25G 以太（3.1 GB/s）           本步  8192 token：通信约  2424.58 ms
```

读这张表要注意三行代表的三种负载：

- **batch=1**：一条请求单独解码。通信在千分之一毫秒到十分之几毫秒，TP 的通信几乎全藏在计算里——这就是“单流解码加 TP 能降 TPOT”的原因。
- **batch=256**：256 条请求一起解码（每步 256 个 token）。NVLink 上 0.26 ms，IB NDR 上约 4.7 ms。如果 TPOT 目标是 20 ms，跨机 TP 的通信已经吃掉约四分之一。
- **batch=8192**：一个满的预填充步（H100 在线默认预算就是 8192，见 `vllm/engine/arg_utils.py:3133` 的分档）。跨机 IB 上仅集合通信就约 150 ms，25G 以太上两秒多——**预填充是跨机 TP 最痛的场景**，这解释了为什么长上下文场景宁愿用 PP 或数据并行。

这张表是“把集合通信单独拎出来”的量级估计，不含协议开销、握手延迟与带宽利用率，也不是任何实测值；真实数值以 `vllm bench serve` 与 NCCL 日志为准。但它足以回答选型问题：**跨机 TP 需要 IB/RoCE 级别的互联；只有以太网就不要跨机 TP。**

## 单机多卡：一条命令，后端由规则选

{{fig:nvidia-multi-launch|三种启动方式：单机多卡、多机 mp（head + headless）、多机 Ray。每条命令后面写明了要看的检查点。}}

单机多卡就是一条命令：

```bash
vllm serve /models/qwen3-32b --tensor-parallel-size 8
```

不需要写 `--distributed-executor-backend`。源码里后端的默认值是按规则选的（`vllm/config/parallel.py` 的 `distributed_executor_backend` 字段注释）：

- 单张 GPU → `uni`；
- CUDA 且 `nnodes > 1` → `mp`（multiprocessing）；
- CUDA 且 `nnodes = 1`：如果请求的 world size 超过本机卡数，**直接报错**，要 Ray 得显式选 `ray`；
- 在 Ray placement group 里、或 `data_parallel_backend` 是 `ray` 时 → `ray`；
- 其余 → `mp`。

单机要注意的不是命令，而是**卡之间的互联**。8 卡 SXM 机器一般在同一个 NVLink 域里，TP=8 在域内通信；PCIe 机型上的卡间通信走 PCIe 桥，带宽低一个量级，这时文档建议对比 TP 与 PP，别照搬“TP 越大越好”。卡间到底是 NVLink 还是 PCIe，用一条命令就能看到：

```bash
nvidia-smi topo -m
```

看 `topo -m` 表里的两两关系：`NV#` 表示同一 NVLink 域，`PIX` / `PXB` 是 PCIe 同桥/同交换，`PHB` 是同 CPU，`SYS` 是跨 NUMA。拓扑的含义与 NVLink/NVSwitch 的结构见 [NVLink 与 NVSwitch]({{base}}/project/ai-servers/nvlink-nvswitch/)，PCIe 那一条见 [PCIe 与 CXL]({{base}}/project/ai-servers/pcie-cxl/)。

## 多机：mp 后端的两个进程组

多机 mp 模式的要求是：每个节点各起一条命令，只有 rank 0 对外提供 HTTP，其余加 `--headless`。flag 与默认值（`vllm/config/parallel.py:507-516`）：

| flag | 默认 | 说明 |
| --- | --- | --- |
| `--nnodes` | 1 | 节点数 |
| `--node-rank` | 0 | 本节点编号（0 是 head） |
| `--master-addr` | `127.0.0.1` | rank 0 的地址，多机必须显式给 |
| `--master-port` | 29501 | 分布式 rendezvous 端口 |

rank 0 上：

```bash
vllm serve /models/ds-v4 --tp 8 --pp 2 --nnodes 2 --node-rank 0 --master-addr 10.0.0.1
```

rank 1（其它节点）上：

```bash
vllm serve /models/ds-v4 --tp 8 --pp 2 --nnodes 2 --node-rank 1 --master-addr 10.0.0.1 --headless
```

几个容易漏的点：

- **`--headless` 不能省**。worker 不加它就会自己起一个 API server，于是 8000 端口重复监听、日志里出现两套“Uvicorn running”，客户端打到哪个节点全靠运气。
- **`--master-addr` 必须是 rank 0 上其它节点能连到的地址**，不是 `127.0.0.1`、也不是容器内网地址。
- **模型路径与镜像必须在所有节点上一致**。文档原话是 “Ensure that every node provides an identical execution environment, including the model path and Python packages”，并推荐用容器镜像来保证一致（`docs/serving/parallelism_scaling.md`）。每台机器各下一份权重时，用同一份哈希校验，别只对文件名。
- **master_port 与 HTTP 端口都要通**。多机 mp 的 rendezvous 走 master_port（默认 29501），服务走 8000；防火墙只开一个是不够的。
- **`VLLM_HOST_IP`**：多机与数据并行下用来决定本机上报哪个 IP（`vllm/envs.py:14`，`vllm/utils/network_utils.py:54` 起读取）。节点有多块网卡时，不设它就会出现“master 找得到别人、别人连不上 master”的现象，典型报错是 `Error: No available node types can fulfill resource request`（`docs/serving/distributed_troubleshooting.md` 里对 Ray 的描述，根因相同：选错了 IP）。

## 多机：Ray 后端

多机也可以用 Ray 调度。文档给了辅助脚本 `examples/ray_serving/run_cluster.sh`（`docs/serving/parallelism_scaling.md`）：head 节点跑 `--head`，worker 节点跑 `--worker`，每个节点用 `-e VLLM_HOST_IP=<本机 IP>` 指定自己上报的地址；脚本里的命令要一直开着，关掉 shell 集群就散。Ray 是可选依赖，要先 `pip install ray`。

```bash
# head 节点
bash run_cluster.sh vllm/vllm-openai <HEAD_IP> --head /path/to/models -e VLLM_HOST_IP=<HEAD_IP>
# 每个 worker 节点
bash run_cluster.sh vllm/vllm-openai <HEAD_IP> --worker /path/to/models -e VLLM_HOST_IP=<WORKER_IP>
# 然后在任意节点的容器里：
ray status && ray list nodes
vllm serve /models/ds-v4 --tp 8 --pp 2 --distributed-executor-backend ray
```

两个安全/运维要点，文档都写明了：

- **`VLLM_HOST_IP` 要设在内网地址上**。文档的 warning 是很重的话：这条链路上流量不加密，端点交换的数据格式“若被对手拿到网络访问权，可以执行任意代码”。所以多机集群必须是隔离网段。
- **环境变量要在建集群时传**（`-e NCCL_SOCKET_IFNAME=eth0` 这类），才会传播到所有节点；只在某个 shell 里 export，只影响本机（`docs/serving/distributed_troubleshooting.md` 的建议）。

## 多机网络条件与 NCCL 环境变量

跨节点 TP 的性能几乎完全由互联决定。需要准备的东西按顺序是：

1. **物理层**：IB 或 RoCE。文档建议 TP 用 InfiniBand 这类高速网卡；示例是在启动脚本里追加 `--privileged -e NCCL_IB_HCA=mlx5`（`docs/serving/parallelism_scaling.md`）。RoCE 的配置（PFC、ECN、VLAN）属于网络侧，超出本页范围，互联层面的原理见 [InfiniBand 与 RoCE]({{base}}/project/ai-servers/infiniband-roce/)。
2. **GPUDirect RDMA**：网卡直接读写 GPU 显存，绕过 CPU 与系统内存。文档要求容器具备 `IPC_LOCK` capability 并挂载 `/dev/shm`（`docs/serving/parallelism_scaling.md` 的 “Enabling GPUDirect RDMA”）。Docker 的写法：
   ```bash
   docker run --gpus all --ipc=host --shm-size=16G -v /dev/shm:/dev/shm vllm/vllm-openai:v0.35.0 ...
   ```
   K8s 里对应 `securityContext.capabilities.add: ["IPC_LOCK"]` 与一个 `emptyDir: {medium: Memory}` 挂在 `/dev/shm`。这两条不配，跑是能跑，但很可能悄悄回退到 TCP（下面有判据）。
3. **环境变量**：常用的一组，含义都出自 NCCL 官方环境变量文档：

| 变量 | 作用 | 什么时候设 | 常见错法 |
| --- | --- | --- | --- |
| `NCCL_SOCKET_IFNAME` | 指定引导/控制面走哪块网卡 | 多网卡主机几乎必设 | 设成不存在的网卡名或管理网卡：挂住或极慢 |
| `NCCL_IB_HCA` | 指定用哪些 IB/RoCE 设备（如 `mlx5_0`） | 有多张 IB 卡，或要用 RoCE 时 | 写了前缀不匹配的设备名 |
| `GLOO_SOCKET_IFNAME` | `gloo` 后端的网卡（CPU 侧控制面） | 与上一项成对设置 | 只设 NCCL 不设 GLOO，仍然走错网卡 |
| `NCCL_DEBUG` | `INFO` / `TRACE` 打开日志 | 排查与首次验收时 | 长期留在 `TRACE`：日志暴涨、性能受影响 |
| `NCCL_IB_DISABLE` | 设为 `1` 强制不用 IB | 只在隔离排障时临时用 | 环境里被别处设成 1，导致回退 TCP |
| `VLLM_HOST_IP` | 本机对内上报的地址 | 多机/DP，多网卡时必设 | 设成公网或不可达地址 |

4. **别照抄旧文章的 `NCCL_CUMEM_ENABLE=0`**。vLLM 文档说明了这段历史：0.4.3～0.10.1.1 为了绕开旧 NCCL 的内存开销 bug 会设这个变量，外部进程连 vLLM 也要跟着设；NCCL 2.22.3 修掉之后这个覆盖被移除了。现在的镜像钉的是 NCCL 2.32.3（`docker/Dockerfile:81`），不需要它。另一条相关经验：`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 配 NCCL < 2.32.3 会与 CUDA graph 注册冲突（文档给了 `NCCL_GRAPH_REGISTER=0` 或升级 NCCL 两个选项）——镜像里 NCCL 已经 ≥ 2.32.3，这属于旧环境的坑。

## 怎么确认通信真的走对了链路

{{fig:nvidia-multi-nccl|四步确认：看拓扑 → 开 NCCL 日志 → 找关键字 → 判读。走对了是 NET/IB/GDRDMA，回退了是 NET/Socket。}}

判据只有一行日志。文档给的验证方法（`docs/serving/parallelism_scaling.md` 的 “Confirm GPUDirect RDMA operation”）：

```bash
NCCL_DEBUG=TRACE vllm serve /models/ds-v4 --tp 8 --pp 2 --nnodes 2 --node-rank 0 --master-addr 10.0.0.1 2>&1 | grep -i 'via NET/'
```

- 看到 `[send] via NET/IB/GDRDMA`：NCCL 走的是 InfiniBand 且开了 GPUDirect RDMA，这是要的状态。
- 看到 `[send] via NET/Socket`：NCCL 回退成 TCP socket。跨机 TP 在这种链路上基本没有意义——回到上一节的算例，8192 token 的预填充步仅通信就要几秒。

回退到 Socket 的排查顺序（从最常见到最少见）：

1. `NCCL_SOCKET_IFNAME` / `VLLM_HOST_IP` 指错网卡 → 在同一块网卡上做 rendezvous。
2. 环境里有 `NCCL_IB_DISABLE=1`（镜像、CI 模板、旧脚本都可能带进来）→ 打出来核对：`docker exec <容器> env | grep NCCL`。
3. 容器里没有 IB 设备：`ls /dev/infiniband` 为空 → 容器没有 `--privileged` 或没映射设备，或宿主没装 `ibverbs` 提供者 / RDMA 设备没插好。宿主机上 `ibstat`、`ibv_devices` 先确认设备存在。
4. 没有 `IPC_LOCK` 或 `/dev/shm` 太小 → GPUDirect RDMA 不可用。
5. 网卡固件/驱动版本不匹配 → 属于主机侧问题，找系统管理员。

**硬件本身通不通**，要单独测一次。vLLM 文档给的最小做法是：写一个只做一次 all-reduce 并校验结果的测试脚本，用 `NCCL_DEBUG=TRACE torchrun --nproc-per-node=<GPU 数> test.py`（单机）或 `torchrun --nnodes 2 ...`（多机）跑（`docs/usage/troubleshooting.md`）。脚本内容这里**未核实**，实践中常用 `nccl-tests` 里的 `all_reduce_perf`（外部仓库，本页未打开核对）。如果测试脚本本身挂住或崩溃，文档的建议很直接：通常是硬件/驱动问题，`NCCL_P2P_DISABLE=1` 这类变量只能当临时绕过，长期还是修硬件。

## 一份能落地的多机启动脚本

把上面的东西收拢成一个脚本（先在你的环境里把变量改对再跑）：

```bash
#!/usr/bin/env bash
# 两节点、每节点 8 卡：TP=8、PP=2。在每台机器上各跑一次，NODE_RANK 取 0/1。
set -euo pipefail

MODEL=/models/ds-v4
HEAD_IP=${HEAD_IP:?先 export HEAD_IP=<rank0 的内网 IP>}
NODE_RANK=${NODE_RANK:?先 export NODE_RANK=0 或 1}
IMAGE=vllm/vllm-openai:v0.35.0

export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME=eth0        # 管理网卡，按节点实际网卡名改
export NCCL_IB_HCA=mlx5_0             # IB/RoCE 设备名，按 ibv_devices 输出的前缀改
export GLOO_SOCKET_IFNAME=eth0
export VLLM_HOST_IP=$(hostname -I | awk '{print $1}')

ARGS=(
  "$MODEL"
  --served-model-name chat
  --tensor-parallel-size 8 --pipeline-parallel-size 2
  --nnodes 2 --node-rank "$NODE_RANK"
  --master-addr "$HEAD_IP" --master-port 29501
)
[ "$NODE_RANK" = "0" ] || ARGS+=(--headless)

exec docker run --rm --gpus all --network host --ipc=host --shm-size=16G \
  --cap-add IPC_LOCK \
  -v /models:/models:ro \
  -v /var/lib/vllm-cache:/root/.cache/vllm \
  -e NCCL_DEBUG -e NCCL_SOCKET_IFNAME -e NCCL_IB_HCA -e GLOO_SOCKET_IFNAME -e VLLM_HOST_IP \
  "$IMAGE" "${ARGS[@]}"
```

这段脚本里每个决定都有原因：`--network host` 让 `master_port` 与 HTTP 端口在节点间可达；`--cap-add IPC_LOCK` 与 `--shm-size` 是 GPUDirect RDMA 的要求；`-v .../.cache/vllm` 让第二次启动复用编译产物；`--headless` 只给 worker；`NCCL_DEBUG=INFO` 足够看走哪条链路，不用一上来就 `TRACE`。

## 检查点：启动前与启动后

{{fig:nvidia-multi-checkpoints|左边是每台机器启动前都要过一遍的六项，右边是启动后要看的六个数。把这张表写成脚本，不过就不发流量。}}

启动前（每台都要过）：

1. 镜像 digest、驱动版本一致——用 `docker image inspect --format '{{.Id}}' <镜像>` 与 `nvidia-smi --query-gpu=driver_version --format=csv` 对齐。
2. 模型路径、文件数、哈希一致；每台尽量放本地盘（文档提醒共享文件系统可能很慢，`docs/usage/troubleshooting.md`）。
3. `NCCL_SOCKET_IFNAME` 指的那块网卡存在、有 IP；`VLLM_HOST_IP` 是内网可达地址。
4. `master_port`（默认 29501）与 8000 在两个方向都通（`nc -vz <HEAD_IP> 29501` 这类检查）。
5. `/dev/shm` 在容器里够大（`df -h /dev/shm`），`IPC_LOCK` 已加。
6. 暴露的 IB/RoCE 设备能在容器里看到（`ls /dev/infiniband`）。

启动后（看这几个数）：

1. 每个 rank 的 `GPU KV cache size` 一致——不一致说明某台卡的有空闲显存不同（有遮挡进程），会导致调度按最小者来的浪费。
2. 日志里的 world size 与 `TP × PP × 节点数` 对上（2 节点 × 8 卡、TP=8 PP=2 应是 16 个 worker，但 `world_size` 的呈现方式随后端不同，对着日志里每个 rank 的 `world_size=` 读）。
3. `/health_generate` 返回 200（不是只看 `/health`：`/health_generate` 会让每个 rank 确认能跑一次前向，`docs/serving/online_serving/README.md`）。
4. NCCL 日志里出现 `via NET/IB/GDRDMA`，没有 `NET/Socket`。
5. 一次同口径压测：与单机 TP=8 的 goodput/延迟对比，确认多机真的划得来（口径见 [调参实战]({{base}}/project/inference-deployment/nvidia-tuning/)）。
6. 日志里没有 preemption 警告；出现就按 [调参实战]({{base}}/project/inference-deployment/nvidia-tuning/) 的顺序处置。

## 多卡/多机之后：怎么判断并行划不划算

三种配置（TP=8 单机、TP=4 单机、TP=8+PP=2 两机）不要凭“卡多应该更快”来选，用同一口径比：

```bash
# 对每个配置各跑一次，口径完全相同：数据集、长度、到达率、客户端并发、SLO 都不变
vllm bench serve \
  --model chat --host <服务地址> --port 8000 \
  --dataset-name random --random-input-len 1024 --random-output-len 128 \
  --num-prompts 1000 --request-rate 20 --max-concurrency 128 --ignore-eos \
  --percentile-metrics ttft,tpot,itl --metric-percentiles 99,95 \
  --goodput ttft:2000 tpot:30
```

读法（`vllm bench serve` 的参数含义见 [性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/)）：

- **goodput 是主指标**：同时满足 TTFT 与 TPOT 的请求占比与速率。并行让吞吐涨了但 TPOT 破了 SLO，goodput 可能反而跌。
- **看 P99 的 ITL**：并行带来的集合通信抖动最直接地反映在 ITL 的尾部，而不是均值。
- **固定客户端并发**（`--max-concurrency`）：客户端不限并发时，你测的是服务端的排队，不同配置之间不可比。
- **每档跑两次**：两次差异大于你想比较的差值，就加 `--num-prompts` 再跑。

从“并行”到“生产”还差几件事：镜像怎么分层、探针怎么配、指标看哪几个、怎么滚动升级与回滚。见 [生产化]({{base}}/project/inference-deployment/nvidia-production/)。

## 常见误区

1. **跨机 TP 但没有 IB/RoCE**。算例里 8192 token 的预填充步在 25G 以太上仅通信就要两秒多——先确认走的是 NET/IB/GDRDMA，再谈优化。
2. **worker 忘了 `--headless`**。两个节点都起 HTTP，看起来“都起来了”，实际是两套端点在抢同一个端口。
3. **`--master-addr` 沿用默认 `127.0.0.1`**。单机没事，多机连不上；默认值见 `vllm/config/parallel.py:507`。
4. **一台权重换了、一台没换**。最像“玄学”的挂住来源；用哈希校验，别用文件大小。
5. **把 `NCCL_DEBUG=TRACE` 留在生产**。日志量与性能都有代价，验证完就关掉。
6. **照抄旧版 NCCL 变量**（`NCCL_CUMEM_ENABLE=0` 或 `NCCL_P2P_DISABLE=1`）：前者是 NCCL < 2.22.3 的历史补丁，后者只是硬件问题时的临时绕过。
7. **以为 TP 越大 TPOT 一定越低**。到通信占比超过计算收益后，TP 越大越慢；单机上 TP=2/4/8 都要实测。
8. **用默认端口跑多租户**。`--api-key` 只保护 `/v1` 等前缀，且多机流量不加密（文档 warning），别把集群暴露在不可信网络。

## 下一步

并行配置定下来之后，[生产化]({{base}}/project/inference-deployment/nvidia-production/) 处理镜像分层、健康检查与滚动升级；[调参实战]({{base}}/project/inference-deployment/nvidia-tuning/) 在固定口径下把显存、批大小与调度开关调到位。并行策略的一般理论在 [并行策略]({{base}}/project/llm-inference/parallelism/) 与 [并行通信]({{base}}/project/llm-inference/parallel-comm/)；集群层的调度与网络规划在 [集群调度]({{base}}/project/ai-servers/cluster-scheduling/) 与 [InfiniBand 与 RoCE]({{base}}/project/ai-servers/infiniband-roce/)。
