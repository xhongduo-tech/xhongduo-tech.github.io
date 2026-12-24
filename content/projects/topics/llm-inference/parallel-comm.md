---
title: 并行与通信：all-reduce、all-to-all 与重叠
summary: 集合通信的时间 = 步数 × 延迟项 + 每卡字节 ÷ 带宽。Ring all-reduce 要 2(N−1) 步、每卡传 2(N−1)/N·S；N=8、消息 16 KiB 时它几乎全是延迟项（约 70 µs），而 4 MiB 起带宽项才接棒。重叠能省下的上限是 min(C, K)/2，前提是通信确实比计算小。机内 NVLink 与机间 IB 差约一个量级，决定了 TP 留机内、EP/PP/DP 跨机。
points:
  - 集合通信的基本开销模型
  - 通信与计算重叠的条件
  - 拓扑：机内与机间
src: "[vLLM 并行状态](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/parallel_state.py) · [vLLM 通信算子](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/communication_op.py) · [vLLM all2all 后端](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/device_communicators/all2all.py) · [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437) · [NVIDIA H100 规格](https://www.nvidia.com/en-us/data-center/h100/) · [nccl-tests](https://github.com/NVIDIA/nccl-tests)"
verified: 2026-12-24
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [ai-servers/infiniband-roce, llm-inference/moe-inference, llm-inference/parallelism, llm-inference/roofline, inference-deployment/nvidia-multi]
tags: [all-reduce, all-to-all, ring, NCCL, NVLink, InfiniBand, 通信重叠]
---

## 一层算 16 µs，一次 all-reduce 要 70 µs

拿一个 8B 模型、TP=8 在 H100 上做解码：hidden=4096、bf16，每 token 每层的两次 all-reduce 合起来是 $2 \times 4096 \times 2 = 16$ KiB（[分布式并行]({{base}}/project/llm-inference/parallelism/) 里算过这笔）。看上去「才 16 KiB」，但 N=8 的环一次 all-reduce 要走 14 步，每步都有一次固定的启动与跨卡延迟。按 α=5 µs 的量级估计，光延迟项就是 $14 \times 5 = 70$ µs——而同一层在 TP=8 下分给每张卡的算力工作，往往只有十几到几十微秒。

这说明集合通信的开销**不是用带宽除法就能算完的**：小消息时它由「步数 × 延迟」决定，加带宽没用；大消息时带宽项才接棒。这一页先把这笔账写成公式并把 ring all-reduce 的步数与传输量推出来，再谈重叠的条件与拓扑约束。TP/PP/DP/EP 在 vLLM 里怎么切、怎么配，[并行]({{base}}/project/llm-inference/parallelism/)那页已经讲过；这里只讲底层的通信模型。

## 集合通信的开销模型

任何一次集合通信的时间都可以拆成两项（α-β 模型）：

$$T = \text{步数} \times \alpha \;+\; \frac{\text{每个 rank 收发的字节}}{\beta}$$

$\alpha$ 是一次「握手 / 启动 + 网络传播」的固定延迟，$\beta$ 是单向链路带宽。消息小的时候第一项主导，消息大的时候第二项主导，两条项的交点就是「带宽项开始有用的消息大小」。要拿到自己机器上的 $(\alpha, \beta)$，标准做法是跑 NVIDIA 的 [nccl-tests](https://github.com/NVIDIA/nccl-tests)（`all_reduce_perf` 等）：曲线在左边是平的、高度就是 $\alpha \times$ 步数，往右抬起后的斜率就是 $1/\beta$。

### Ring all-reduce：为什么是 2(N−1) 步、每卡 2(N−1)/N·S

把总消息 $S$ 切成 $N$ 个分片（$N$ 是 rank 数）。Ring all-reduce 分成两段：

- **Reduce-scatter**（$N-1$ 步）：每个 rank 手上每个分片都是局部和；每步把当前分片推给右邻，同时把收到的分片累加进本地副本。绕完一圈后，每个 rank 手里的某一个分片是完整和；
- **All-gather**（$N-1$ 步）：把各自持有的完整分片再沿环传一圈，所有人拿到全部。

{{fig:parallel-comm-ring|N=4 的环：上半是 reduce-scatter（蓝），下半是 all-gather（紫），每格是某一步某个 rank 发出去的分片。数一数：总共 6 步、每卡收发 1.5S。}}

由此得到经典结果：

$$T_{\text{ring}} = 2(N-1)\alpha + \frac{2(N-1)}{N}\cdot\frac{S}{\beta}, \qquad \text{每卡发送量} = \frac{2(N-1)}{N}S$$

全网总流量是 $2(N-1)S$（每份数据被每个 rank 发一次），所以环并不是「流量最优」的，它最优的是**每个 rank 的出入口只用到一条链路**——每卡稳态发送量 $2(N-1)/N \cdot S \approx 2S$，与 N 几乎无关。

其他几种常用集合操作在这套模型下的对账：

| 操作 | 步数（环） | 每卡发送量 | 说明 |
| --- | --- | --- | --- |
| all-reduce | 2(N−1) | 2(N−1)/N · S | 每卡约 2S；延迟项最大 |
| all-gather | N−1 | (N−1)/N · S | 每卡约 S |
| reduce-scatter | N−1 | (N−1)/N · S | 与 all-gather 镜像 |
| all-to-all（每个目标不同） | N−1 | (N−1)/N · S | 每卡把 S/N 发给每个对端 |
| all-gather + reduce-scatter | 2(N−1) | 2(N−1)/N · S | 与 all-reduce 等量，但分两个操作 |

最后一行就是 vLLM 的 `allgather_reducescatter` 后端：它用两个通用集合操作代替真正稀疏的 all-to-all，量与环上的 all-reduce 相同。后续如果要用 MoE 的 EP（见 [MoE 推理]({{base}}/project/llm-inference/moe-inference/) 那页），dispatch 和 combine 各算一趟，所以每 token 每层的通信量要乘二。

### 延迟项与带宽项的交点

命令两项相等：$2(N-1)\alpha = \frac{2(N-1)}{N}\cdot\frac{S}{\beta}$，两边约掉 $2(N-1)$ 得

$$S^{*} = N\,\alpha\,\beta$$

$N=8$、$\alpha=5$ µs 时：NVLink 单向 450 GB/s 给出 $S^* \approx 18$ MB，IB 单向 50 GB/s 给出 $S^* \approx 2$ MB。比它小的消息，增加带宽没有任何用；只能减步数（减 rank、换集合算法）或换更「内联」的实现（vLLM 的 custom all-reduce 就是这条路，条件见并行页）。

{{fig:parallel-comm-cost|两条曲线是 N=8 的 ring all-reduce 在 NVLink 与 IB 上的时间（对数坐标），虚线是 70 µs 的延迟地板。16 KiB 时两条线几乎贴在地板上；4 MiB 时 IB 已经升到 217 µs。}}

### 怎么把环放到你的硬件上

真实库不会只用一种算法。NCCL 与 HCCL 都提供 Ring 与 Tree 等实现，按拓扑与消息大小选择；所以上面的公式是**下限与量级模型**，不是实测值。建模的意义在于告诉你三个量级方向：

1. 步数由算法和 N 决定，与消息大小无关；
2. 每卡字节由算法与 N 决定，环家族都是 $\sim 2S$（all-reduce）；
3. $\alpha$ 与 $\beta$ 是硬件与拓扑给定的，跨机时 $\beta$ 掉一个量级，$S^*$ 也跟着掉。

## 通信与计算重叠的条件

把一步的总计算记作 $C$、对应的通信记作 $K$。不重叠时这一步是 $C + K$。如果把批切成两个微批、各算各的通信：

{{fig:parallel-comm-overlap|上面是串行（算完再通、通完再算），下面是两个微批：通信 mb1 落在计算 mb2 里，通信 mb2 落在最后收尾。末尾能省下的刚好是 K/2。}}

$$T_{\text{串行}} = C + K, \qquad T_{\text{重叠}} = \frac{C}{2} + \max\left(\frac{C}{2}, \frac{K}{2}\right) + \frac{K}{2}$$

展开就是两条结论：

- $K \le C$ 时 $T_{\text{重叠}} = C + K/2$，**最多省 $K/2$**；
- $K > C$ 时 $T_{\text{重叠}} = C/2 + K$，最多省 $C/2$，而且此时整体已经被通信拖住。

所以「要不要做重叠」的判断顺序是：**先看 K 与 C 的比例**。如果 $K \ll C$，重叠的收益只有 $K/2$，可能抵不上切微批带来的额外发射、padding 与调度开销；如果 $K \gtrsim C$，先想办法把 K 压下去（换后端、用层级化、FP8 分发、减 rank），再谈重叠。

### vLLM 里重叠是怎么落地的

具体实现细节在[并行]({{base}}/project/llm-inference/parallelism/)那页（DBO 的两种调度、门槛、限制），这里只把和模型相关的部分对齐：

- **DBO 的门槛**：`dbo_decode_token_threshold` 默认 32、`dbo_prefill_token_threshold` 默认 512（`vllm/config/parallel.py` 的字段）。门槛的含义正是上面那句：微批太小，$C$ 也小，省下的 $K/2$ 不够覆盖开销，干脆不切。
- **两种调度**：`dispatch-combine-overlap` 把切点放在 MoE 的 all-to-all；`all-reduce-overlap` 把切点放在 TP 每层的 all-reduce。前者要求通信之间互不依赖（两个微批的 token 不重合），后者靠 `dbo_yield` 在通信点交出控制。
- **DeepSeek-V3 的预填充**是同一思路的硬件版本：同时处理两个微批，用一个微批的注意力 / MoE 盖住另一个微批的 dispatch / combine（报告第 3.4.1 节）。

### 三个容易踩的实现条件

1. **同一 communicator 上的集合操作默认有序**。PyTorch/NCCL 的集合操作发在当前 stream 上排队；要让两组通信与计算真正并行，必须让它们落在不同的 stream（或不同的 communicator/进程组），并显式做事件同步。常见做法是把 TP all-reduce 交给专门的通信 stream，并在内核结束后再等它。
2. **CUDA Graph 与通信内核**。捕获的图里如果包含 NCCL 内核，捕获与回放要求形状稳定、不可动态改 communicator；而 custom all-reduce 在捕获期要用预注册缓冲（并行页提过）。DBO 因此要求 CUDA Graph 是 Full 或关闭。
3. **对称性与 padding**。重叠把「两个微批独立推进」变成前提，但 EP/DP 的同步要求所有 rank 每步 token 数对齐；padding 进微批会让某一边的 $C$ 变短、$K$ 相对变长，收益变差。

## 拓扑：机内与机间

{{fig:parallel-comm-topology|上半是节点内 NVLink 全互联与节点间 IB 的连接；下半把常见互连的带宽放在同一对数刻度上。NVLink 4 双向 900 GB/s ≈ 单向 450 GB/s，NDR 单端口 50 GB/s，差了 9 倍。}}

看一眼官方规格（[H100 数据表](https://www.nvidia.com/en-us/data-center/h100/) 与 NVIDIA 网络产品页）：

| 互连 | 规格口径 | 单向折算 |
| --- | --- | --- |
| NVLink 4（H100 每 GPU） | 900 GB/s 双向 | 450 GB/s |
| PCIe Gen5 ×16 | 128 GB/s 双向 | 64 GB/s |
| IB NDR（单端口） | 400 Gb/s | 50 GB/s |
| 100 GbE | 100 Gb/s | 12.5 GB/s |

口径要对齐：NVLink 与 PCIe 的规格通常标**双向**，InfiniBand 通常标**单向 / 端口**。把它们都折成单向后，NVLink 4 约是 NDR 的 9 倍、PCIe Gen5 约是 NDR 的 1.3 倍。而 DeepSeek-V3 报告在该训练集群上的实测口径是 NVLink 160 GB/s vs IB 50 GB/s（约 3.2 倍）——差异来自硬件代数、访问模式与内核效率，所以引用时要写清口径与条件。

### 拓扑如何改变集合通信

把上一节的模型和拓扑乘起来看：

- **机内** $\beta$ 大、$\alpha$ 小（走 NVLink 或 NVSwitch），延迟地板低、交点 $S^*$ 远（18 MB），所以两条路：要么 message 足够大走带宽，要么很小走 custom all-reduce 之类的内联内核。TP 的每层两次 all-reduce 就是典型的小消息高频操作，只适合待在 NVLink 域里。
- **机间** $\beta$ 小、还多一次转发：DeepSeek-V3 的做法是「先经 IB 把 token 发到目标节点的同号 GPU，再在节点内经 NVLink 转给具体持有专家的 GPU」。$S^*$ 掉到 2 MB，同样大小的集合通信会立刻从带宽受限变回延迟受限。
- **分层**：跨机的集合通信一般按「节点内 NVLink + 节点间 IB」分层做（先把节点内归约完，再跨机，再散开），代价是多一轮同步；好处是把 IB 流量压到最少。节点受限路由（每 token 最多 4 个节点）是同一个思路在 MoE 路由层的应用。
- **PCIe 机器**：如果卡间只有 PCIe（无 NVLink/NVSwitch），$\beta$ 只剩 64 GB/s 单向，TP=8 的每层 all-reduce 会被放大 7 倍左右。这类机器上通常优先用 PP/DP，而不是开大 TP。

另外两个与拓扑相关但容易被忽略的点：

- **KV 传输与 PD 分离**也是同一套账（IB/RDMA 或 NIXL），[拓扑与成本]({{base}}/project/ai-servers/topology-cost/) 与 [InfiniBand 与 RoCE]({{base}}/project/ai-servers/infiniband-roce/) 有硬件侧的细节；
- **共享点对点能力**：IBGDA 这类「网卡直接读 GPU 显存」的技术把 CPU 从数据路径上拿掉，是 DeepSeek-V3 解码单元压低 all-to-all 延迟的手段之一（报告第 3.4.2 节）。

## 把数算一遍

下面把本页的公式都算成数：ring all-reduce 在两种互连、两种消息大小下的时间；N 对步数与延迟地板的影响；以及重叠的收益上限。

```python
def ring_allreduce_us(S, n, alpha_us=5.0, beta_GBs=450.0):
    """Ring all-reduce 的 α-β 模型：步数×α + 每卡字节/β。"""
    steps = 2 * (n - 1)
    per_rank = 2 * (n - 1) / n * S
    return steps * alpha_us + per_rank / (beta_GBs * 1e9) * 1e6, steps, per_rank

for fabric, beta in (("NVLink 450 GB/s 单向", 450.0), ("IB NDR 50 GB/s 单向", 50.0)):
    for S, tag in ((16 * 1024, "16 KiB（批 1 每层）"), (4 * 1024 ** 2, "4 MiB（批 256 每层）")):
        t, steps, pr = ring_allreduce_us(S, 8, 5.0, beta)
        print(f"{fabric:20s} {tag:20s}: {t:7.1f} µs（{steps} 步，每卡 {pr / 1024:.0f} KiB）")
    print(f"  -> 交叉点 S* = N·α·β = {8 * 5e-6 * beta * 1e9 / 1024 ** 2:.1f} MiB")

print()
for n in (2, 4, 8):
    print(f"N={n}: 步数 {2 * (n - 1):2d}，每卡系数 2(N−1)/N = {2 * (n - 1) / n:.2f}，延迟地板 {2 * (n - 1) * 5.0:.0f} µs")

print()
C, K = 100.0, 40.0
seq = C + K
ovl = C / 2 + max(C / 2, K / 2) + K / 2
print(f"C={C:.0f}, K={K:.0f}: 串行 {seq:.0f} -> 重叠 {ovl:.0f}，省 {seq - ovl:.0f}（= K/2）")
K2 = 150.0
seq2 = C + K2
ovl2 = C / 2 + max(C / 2, K2 / 2) + K2 / 2
print(f"C={C:.0f}, K={K2:.0f}（K>C）: 串行 {seq2:.0f} -> 重叠 {ovl2:.0f}，省 {seq2 - ovl2:.0f}（= C/2）")

# all-to-all（每卡把 S/N 发给每个对端）的一次环状交换：N-1 步，每卡 (N-1)/N·S
t_a2a, steps, pr = ring_allreduce_us(4 * 1024 ** 2, 8, 5.0, 450.0)
a2a = (8 - 1) * 5.0 + (7 / 8) * 4 * 1024 ** 2 / 450e9 * 1e6
print(f"4 MiB 的 all-to-all（N=8, NVLink）: {a2a:.1f} µs，每卡 {7 / 8 * 4 * 1024 ** 2 / 1024:.0f} KiB")
```

```output
NVLink 450 GB/s 单向   16 KiB（批 1 每层）      :    70.1 µs（14 步，每卡 28 KiB）
NVLink 450 GB/s 单向   4 MiB（批 256 每层）     :    86.3 µs（14 步，每卡 7168 KiB）
  -> 交叉点 S* = N·α·β = 17.2 MiB
IB NDR 50 GB/s 单向    16 KiB（批 1 每层）      :    70.6 µs（14 步，每卡 28 KiB）
IB NDR 50 GB/s 单向    4 MiB（批 256 每层）     :   216.8 µs（14 步，每卡 7168 KiB）
  -> 交叉点 S* = N·α·β = 1.9 MiB

N=2: 步数  2，每卡系数 2(N−1)/N = 1.00，延迟地板 10 µs
N=4: 步数  6，每卡系数 2(N−1)/N = 1.50，延迟地板 30 µs
N=8: 步数 14，每卡系数 2(N−1)/N = 1.75，延迟地板 70 µs

C=100, K=40: 串行 140 -> 重叠 120，省 20（= K/2）
C=100, K=150（K>C）: 串行 250 -> 重叠 200，省 50（= C/2）
4 MiB 的 all-to-all（N=8, NVLink）: 43.2 µs，每卡 3584 KiB
```

读法：批 1 的 16 KiB 消息在两种互连上都只有约 70 µs，且 99% 来自延迟项；这正是「每层两次 all-reduce 是延迟瓶颈」的量化版本。批 256 的 4 MiB 在 IB 上要 217 µs，是 NVLink 的 2.5 倍——跨机 TP 不划算的原因。

## 常见误区

1. **「all-reduce 的时间 ≈ 消息大小 ÷ 带宽」。** 那只在 $S \gg S^*$ 时成立；小消息时步数×$\alpha$ 是主角，而你多数时候就在这个区间（TP 每层消息、MoE 每层 dispatch）。
2. **把 ring all-reduce 的每卡字节当成总流量。** 每卡发 $2(N-1)/N\cdot S$，全网合计 $2(N-1)S$；两者不同，做规模估算时别混。
3. **以为加了 overlap 就能把通信时间全藏掉。** 两个微批的重叠上限是 $\min(C, K)/2$；而且切微批有固定开销，$K \ll C$ 时不值得。
4. **跨机开大 TP。** $S^*$ 从 18 MB 掉到 2 MB，每层同步都要走一次 IB，延迟地板（步数×α）也更大；跨机用 PP/EP/DP。
5. **拿双向带宽去对单向的 IB 规格。** NVLink 4 的 900 GB/s 是双向，单向 450；IB 的 400 Gb/s 是单向口径。对齐口径后比较。
6. **把模型当实测。** $\alpha$ 取 5 µs 只是量级估计，换你的机器要跑 nccl-tests 重新取。

下一步：[MoE 推理]({{base}}/project/llm-inference/moe-inference/) 里 EP 的两次 all-to-all 正好是这里模型的一个具体应用——每 token 112 KiB 的 dispatch，放在环上就是一笔可算的账。
