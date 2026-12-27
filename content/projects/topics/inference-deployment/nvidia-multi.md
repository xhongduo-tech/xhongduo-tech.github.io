---
title: 单机多卡与多机：并行配置
summary: 两台八卡服务器上，TP 为 8、PP 为 2，到底启动多少个工作进程？把通信模型、每台机器的启动参数、实际链路与同负载验收逐项对齐。
points:
  - 张量并行与流水线并行的配置
  - 多机需要什么网络条件
  - 启动脚本与检查点
src: "[并行与扩展文档](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/serving/parallelism_scaling.md) · [分布式部署排错](https://github.com/vllm-project/vllm/blob/v0.35.0/docs/serving/distributed_troubleshooting.md) · [NCCL 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) · [NVIDIA 拓扑工具 nvidia-smi topo](https://docs.nvidia.com/deploy/nvidia-smi/index.html) · [vLLM v0.35.0 并行组配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/parallel.py) · [nccl-tests 口径](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md)"
verified: 2026-12-27
updated: 2026-12-27
math: true
ran: Python 3.12.16
see_also: [inference-deployment/nvidia-single, inference-deployment/nvidia-production, inference-deployment/nvidia-tuning, inference-deployment/env-basics, llm-inference/parallelism, llm-inference/parallel-comm, ai-servers/nvlink-nvswitch, ai-servers/infiniband-roce]
tags: [张量并行, 流水线并行, NCCL, InfiniBand, RoCE, 多机, vLLM]
---

## 哪个瓶颈值得再借八张卡

一台八卡服务器上已经有一份能工作的服务。再借一台，最容易踩的坑是把所有新卡都塞进同一份模型，然后只看总吞吐有没有上涨。若单台已经能放下权重与目标上下文，两台各自起一个副本同样值得测。两种方案都用了十六张卡，能解决的问题不同。

| 现场现象 | 第一组对照 | 什么结果会改变判断 |
| --- | --- | --- |
| 单卡无法装载模型 | 单机内按层或张量切分 | 单机仍装不下，继续测跨机分层 |
| 单条长请求放不下 | 固定最长输入，核对每卡 KV 余量 | 多加完整副本仍无法容纳同一条长请求 |
| 单请求能完成，高峰时排队 | 两个八卡副本与一个十六卡实例 | 如果主要时间在排队，独立副本可能更划算 |
| 空载解码已经太慢 | 单机比较张量并行度 2、4、8 | 集合通信可能抵消分摊权重读取的好处 |

下面固定 vLLM v0.35.0、每个工作进程一张 GPU、一个数据并行副本，预填充上下文并行度为 1。假定两台机器各有八张可用卡。使用支持流水线并行的 [Qwen3 实现](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/models/qwen3.py)举例，目录 `/models/qwen3-32b` 要换成已核验的本地快照。命令用于目标集群验收，本文没有在十六张卡上跑过该模型。

## 先排座位，再数通信

{{fig:nvidia-multi-topology|左边演示四路张量并行，右边演示两段流水线。图中采用普通稠密层的计算路径，未包含专家路由、序列并行和额外同步。}}

**张量并行。** 同层矩阵由多个进程一起计算。普通 [Megatron 风格](https://arxiv.org/abs/1909.08053)的稠密模型前向中，注意力输出投影和前馈下投影分别需要汇总部分结果。本页按每层两次 all-reduce 估算。若使用归约分散、算子融合、专家并行或其他实现，应从实际调用跟踪重建次数。

**流水线并行。** 每段承担一部分层，激活从一段交给下一段。同一份输入前后有依赖，但不同微批可以交叠。假设两段各花 5 毫秒、传递免费，两份独立微批依次进入。第 5 至 10 毫秒内，第一段处理第二份，第二段处理第一份，合计 15 毫秒即可完成两份。若只有一个请求且下个词元依赖当前输出，就未必有第二份工作填空。扩充流水线的代价也可能出在阶段不均衡。

**工作进程总数。** 在上述限制下，`world_size` 等于张量并行度乘流水线并行度。两台主机是安放这组进程的地方，不能再把节点数乘一遍。下面用连续编号做一份预期布局，只有在后端实际按这种规则排放时才能直接套用。

```python
from collections import Counter

def plan(tp, pp, hosts, local_cards):
    world = tp * pp
    if min(tp, pp, hosts, local_cards) <= 0 or world != hosts * local_cards:
        raise ValueError("本例要求各节点等量且所有卡都参与")
    stages = [list(range(i * tp, (i+1) * tp)) for i in range(pp)]
    placement = [dict(Counter(rank // local_cards for rank in stage))
                 for stage in stages]
    exchanges = [(j, j+tp) for j in range(world-tp)]
    cross = sum(a // local_cards != b // local_cards for a,b in exchanges)
    return world, placement, cross

print("八路两段", plan(8, 2, 2, 8))
print("十六路一段", plan(16, 1, 2, 8))
print("四路四段", plan(4, 4, 2, 8))
assert plan(8, 2, 2, 8)[0] == 16
```
```output
八路两段 (16, [{0: 8}, {1: 8}], 8)
十六路一段 (16, [{0: 8, 1: 8}], 0)
四路四段 (16, [{0: 4}, {0: 4}, {1: 4}, {1: 4}], 4)
```

每行依次是进程总数、各段在两台主机各用了几张卡、按相同张量分片编号交接时跨主机的流水线配对数。第一行两组 TP 都留在机内，八对流水线邻居跨机。第二行跨机流水线配对为零，却把十六个进程放进同一个跨机 TP 组。第三行四段中只有中间的边界跨机。这个配对数无法直接当成数据包数量，运行时还可能发送残差或做额外广播。

## 小批看固定开销，大批看可用带宽

另取一个假想的 32 层稠密模型，隐藏维 4096、BF16。TP 为 8。每步处理 $b$ 个位置，一次归约的逻辑消息为 $S=b\times4096\times2$ 字节。环形 all-reduce 每个进程发送的总量是 $2(N-1)S/N$，接收另有一份。下面用**单方向有效发送带宽**，不能直接把双向峰值填进来。

假设每次集合调用有 6 微秒固定开销，随消息增长的部分用两档假想有效带宽估算。固定开销按整次调用计算，已经涵盖本例假定的环内多轮启动。各次完全串行、不与计算重叠。

```python
tp, layers, hidden = 8, 32, 4096
calls = 2 * layers
factor = 2 * (tp - 1) / tp
for batch in [1, 256, 8192]:
    payload = batch * hidden * 2
    sent = calls * payload * factor
    print("位置", batch, "每卡发送 KiB", int(sent / 1024))
    for bw in (300, 30):
        startup = calls * 6 / 1000
        transfer = 1000 * sent / (bw * 1e9)
        print(bw, "GB/s", round(transfer, 4), "加上启动", round(transfer + startup, 4))
assert calls * hidden * 2 * factor == 896 * 1024
```
```output
位置 1 每卡发送 KiB 896
300 GB/s 0.0031 加上启动 0.3871
30 GB/s 0.0306 加上启动 0.4146
位置 256 每卡发送 KiB 229376
300 GB/s 0.7829 加上启动 1.1669
30 GB/s 7.8294 加上启动 8.2134
位置 8192 每卡发送 KiB 7340032
300 GB/s 25.054 加上启动 25.438
30 GB/s 250.5398 加上启动 250.9238
```

每次只处理一个位置时，每卡共发送 896 KiB，64 次固定开销已经占 0.384 毫秒。带宽提高十倍也不能将总通信时间缩短十倍。一次处理 8192 个位置时，仅单次归约的逻辑消息就有 64 MiB，结论发生变化。这里的 8192 是**同一步实际处理的位置数**。一个 8192 词元的长提示若被切成四步，需要分别计算四次的启动和传输。

要把假设换成测量值，可以在独占测试机上复现 [NVIDIA nccl-tests](https://github.com/NVIDIA/nccl-tests) 的本机测试。以下命令假定已按环境编译好测试程序并位于仓库根目录。先看校验错误，再读 8 KiB、2 MiB、64 MiB 附近对应的时间。

```bash
./build/all_reduce_perf -b 8K -e 64M -f 2 -g 8
```

使用实测单次调用时间就直接乘次数，不再另加 6 微秒。若只读带宽，`algbw` 用逻辑消息作分子，`busbw` 已乘归约系数，不能拿放大过的字节数再除以 `algbw`。一条单机命令只覆盖本机八卡。多机要编译支持 MPI 的版本并通过调度器在各机安排进程，复核实际参与的卡数、进程绑定和流量路径。[集合通信验收]({{base}}/project/ai-servers/collective-audit/)给出逐条对照方法。

## 单机、两机和 Ray 的启动边界

{{fig:nvidia-multi-launch|同一模型的三种启动拓扑。单机对照只启动一个服务。多机 mp 在每个节点启动一次。Ray 先建集群，再提交服务。}}

单机基线假设八张卡足够，先查拓扑，再明确使用本机多进程。

```bash
nvidia-smi topo -m
vllm serve /models/qwen3-32b --served-model-name chat \
  --host 127.0.0.1 --tensor-parallel-size 8 --distributed-executor-backend mp
```

看 `topo -m` 的本机路径。`NV#` 表示经由相应数量的 NVLink，`PIX` 与 `PXB` 分别经过一个、多个 PCIe 交换机，`PHB` 经过 PCIe 主桥，`SYS` 经过本机 NUMA 节点间互联。**SYS 不是另一台服务器。** 确定跨机通信还要查各个进程所在主机、绑定的设备和实际数据通道。

以下两机示例用 [v0.35.0 的完整参数名](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/engine/arg_utils.py)。该版本提供的短选项是 `-tp` 和 `-pp`，只有一个连字符。`--node-rank` 是节点序号，不是全局进程编号。两个节点要在同一个隔离且可信的网络内，分别把 `HEAD_IP` 设为主节点地址，`VLLM_HOST_IP` 设为各自可达地址，`NODE_RANK` 依次取 0 和 1。事先核对权重、分词器、驱动兼容性、镜像摘要和可见设备。

```bash
#!/usr/bin/env bash
set -euo pipefail
: "${HEAD_IP:?设置主节点地址}"
: "${VLLM_HOST_IP:?设置本节点分布式通信地址}"
: "${NODE_RANK:?设置节点序号}"
case "$NODE_RANK" in
    0) [[ "$VLLM_HOST_IP" == "$HEAD_IP" ]] || exit 2 ;;
    1) [[ "$VLLM_HOST_IP" != "$HEAD_IP" ]] || exit 2 ;;
    *) echo "两节点只能用 0 或 1" >&2; exit 2 ;;
esac
export VLLM_HOST_IP
args=(/models/qwen3-32b --served-model-name chat
      --distributed-executor-backend mp
      --tensor-parallel-size 8 --pipeline-parallel-size 2
      --nnodes 2 --node-rank "$NODE_RANK"
      --master-addr "$HEAD_IP" --master-port 29501)
if [[ "$NODE_RANK" == 0 ]]; then
    args+=(--host 127.0.0.1 --port 8000)
else
    args+=(--headless)
fi
exec docker run --rm --gpus all --network host --shm-size=16g \
  --mount type=bind,src=/models/qwen3-32b,dst=/models/qwen3-32b,readonly \
  -v qwen3-compile:/root/.cache/vllm -e VLLM_HOST_IP \
  -e NCCL_DEBUG -e NCCL_SOCKET_IFNAME -e GLOO_SOCKET_IFNAME \
  vllm/vllm-openai:v0.35.0 "${args[@]}"
```

这是 Linux 主机网络下的基础配置，用于先验证两个节点能否加入同一作业。它没有映射 RDMA 设备，也不宣称已启用 GPU 直连。脚本假定主节点使用同一内网地址做会合和分布式通信，主节点 HTTP 只监听本机，后续从主节点验收。第二台用 `--headless`，不另开 API。两个不同主机各监听 8000 并不会天然端口冲突，但这样会违背这里单入口的部署计划。

会合地址与 HTTP 是两条路径。29501 是这里指定的会合端口。先排查占用，再在作业启动后确认所有进程完成会合。两台机器互相能访问一个 HTTP 端口，不等于 Gloo、NCCL 等通信所需的网络通路都已具备。vLLM 的分布式通信不能直接放在不可信网络中，`--network host` 也不提供隔离。不要为排障临时向公网开放集群。

若改走 Ray，按[官方建群步骤](https://docs.vllm.ai/en/v0.35.0/serving/parallelism_scaling/)先在每台节点启动带 Ray 依赖的容器。`run_cluster.sh` 的第四个位置参数是 Hugging Face 家目录，不会自动把任意宿主机模型目录映射成 `/models`。另行在每个节点挂载同一路径，逐节点传入自己的 `VLLM_HOST_IP`。确认节点和 GPU 都齐全后，只在一个容器里启动服务。

```bash
ray status
ray list nodes
vllm serve /models/qwen3-32b --served-model-name chat --host 127.0.0.1 \
  --tensor-parallel-size 8 --pipeline-parallel-size 2 \
  --distributed-executor-backend ray
```

## 传输路径到底经过哪里

{{fig:nvidia-multi-nccl|只判断同一进程对的数据通道。会合使用套接字与数据经由 RDMA 可以同时发生，一条日志不能代表整个作业。}}

首次诊断可在两端启动前设置 `NCCL_DEBUG=INFO`，需要逐通道细节时在短时受控复测中切到 `TRACE`。记录进程、主机、对端、通道和消息尺寸。示例日志中若对应发送路径写着 `via NET/IB/GDRDMA`，说明这条路径使用 NCCL 的 IB 传输与 GPU 直连。物理层究竟是 InfiniBand 还是 RoCE，再核对网卡和端口。`via NET/Socket` 表示该数据路径走套接字。控制面出现 Socket 字样并不能单独证明数据回退。

| 检查项 | 如何取证 | 哪个结论还不能下 |
| --- | --- | --- |
| IP 接口 | 核对 `NCCL_SOCKET_IFNAME`，需要精确匹配时用 `export NCCL_SOCKET_IFNAME='=ens5'` | 选了 IP 接口不代表选中了 RDMA 端口 |
| Gloo 进程组 | 逐节点核对 `GLOO_SOCKET_IFNAME` 对应的本地接口 | 两台主机不要求同名网卡 |
| RDMA 设备 | 查容器可见设备、驱动与端口。按需把 `NCCL_IB_HCA` 显式传进容器 | `mlx5_1` 是前缀，可能还选中 `mlx5_10`。限定端口可用 `=mlx5_1:1` |
| GPU 直连 | 核对页锁定权限、共享内存、驱动与实际发送通道 | 增加 `IPC_LOCK` 或看到设备文件都不能单独证明生效 |
| 临时开关 | 核对 `NCCL_IB_DISABLE` 等诊断变量，保存原值并在对照后恢复 | 一次绕过生效不等于定位到硬件损坏 |

例如漏掉 RDMA 设备映射时，基本服务可能仍能通过探针。接着应把容器内外同一组卡、同一消息尺寸的通信结果放在一起，先排查映射、权限、网络和库版本的差异，再比较目标服务的首词元与逐词元延迟。不要用全特权容器掩盖到底缺了哪项资源。

## 十六张卡是否值得保留

{{fig:nvidia-multi-checkpoints|先核对节点底稿，再查实际拓扑和生成结果。容量、带宽与服务质量分别留证据。}}

在主节点上依次确认 `/health`、`/health_generate`、`/v1/models` 和固定问答，详见[单卡验收]({{base}}/project/inference-deployment/nvidia-single/)。核对十六个工作进程的角色、每个 TP 组是否跨机和各阶段实际占用。流水线两段可能分别承担嵌入、输出投影或不同层数，单看某张卡的空闲显存不能推出整个实例的有效 KV 容量。

再按[该版压测参数](https://docs.vllm.ai/en/v0.35.0/cli/bench/serve/)运行同负载对照。客户端要能读取对应的分词器。这里用模型目录指明分词器来源，用服务别名指明请求的模型。随机数据集和固定输出长度用于性能对比，不能检验业务回答质量。

```bash
vllm bench serve \
  --model /models/qwen3-32b --served-model-name chat \
  --host 127.0.0.1 --port 8000 --seed 17 \
  --dataset-name random --random-input-len 1024 --random-output-len 128 \
  --num-prompts 1000 --request-rate 20 --max-concurrency 128 --ignore-eos \
  --percentile-metrics ttft,tpot,itl --metric-percentiles 99,95 \
  --goodput ttft:2000 tpot:30 --save-result --save-detailed
```

一次只启用一套服务配置，固定请求清单、预热过程和统计口径。先看客户端真实发出多少请求，再同时报告完成、失败和满足首词元及平均后续词元门槛的速率。单独核对 ITL 尾部，平均后续间隔合格仍可能有长停顿。若实际发送速率已经被客户端并发上限压低，无从证明服务器能接下目标负载。

举个算账反例。八卡实例每秒完成 12 条达标请求，十六卡实例做到 18 条。单实例速率提高一半，每卡却从 1.5 降到 1.125 条。若八卡已经能满足最长请求，下一轮还要实测两个副本经负载均衡后的达标吞吐。共享队列、缓存局部性和流量偏斜都可能使两份副本偏离简单翻倍。若八卡根本装不下目标请求，则应在同样具备交付能力的配置间比较。以上数字仅用于说明决策口径。

## 下一步

并行配置定下来之后，[生产化]({{base}}/project/inference-deployment/nvidia-production/) 处理镜像分层、健康检查与滚动升级；[调参实战]({{base}}/project/inference-deployment/nvidia-tuning/) 在固定口径下把显存、批大小与调度开关调到位。并行策略的一般理论在 [并行策略]({{base}}/project/llm-inference/parallelism/) 与 [并行通信]({{base}}/project/llm-inference/parallel-comm/)；集群层的调度与网络规划在 [集群调度]({{base}}/project/ai-servers/cluster-scheduling/) 与 [InfiniBand 与 RoCE]({{base}}/project/ai-servers/infiniband-roce/)。
