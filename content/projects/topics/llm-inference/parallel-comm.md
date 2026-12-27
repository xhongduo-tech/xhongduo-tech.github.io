---
title: 并行与通信：all-reduce、all-to-all 与重叠
summary: 把两次 8 KiB 归约当成一次 16 KiB，发送量没变，等待时间却可能少算一半。用环形算法和两次测量反推单步延迟，检验跨机传输与微批重叠何时值得。
points:
  - 集合通信的基本开销模型
  - 通信与计算重叠的条件
  - 拓扑：机内与机间
src: "[vLLM 并行状态](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/parallel_state.py) · [vLLM 通信算子](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/communication_op.py) · [vLLM all2all 后端](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/device_communicators/all2all.py) · [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437) · [NVIDIA H100 规格](https://www.nvidia.com/en-us/data-center/h100/) · [nccl-tests](https://github.com/NVIDIA/nccl-tests) · [NCCL Tests 带宽定义](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md) · [流语义](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/streams.html) · [DBO 设计](https://docs.vllm.ai/en/v0.35.0/design/dbo/)"
verified: 2026-12-27
updated: 2026-12-27
math: true
ran: Python 3.12.16
see_also: [ai-servers/infiniband-roce, llm-inference/moe-inference, llm-inference/parallelism, llm-inference/roofline, inference-deployment/nvidia-multi]
tags: [all-reduce, all-to-all, ring, NCCL, NVLink, InfiniBand, 通信重叠]
---

## 一层算 16 µs，一次 all-reduce 要 70 µs

标题是一组教学条件。假设 TP=8，每张卡一层纯计算耗时 16 µs。沿用[分布式并行]({{base}}/project/llm-inference/parallelism/)的形状，隐藏维 4096、bf16、每步一个词元。注意力输出投影之后和前馈下投影之后各调用一次 all-reduce。每次输入 8 KiB，整层合计 16 KiB。

若两次调用均用标准环，每个通信步骤的固定延迟取 5 µs。一次归约要走 14 步，固定项共 70 µs。忽略重叠、融合和带宽项，一层粗估为 $16+2\times70=156$ µs。若把整层字节送进一次归约，算出来只有 86 µs。**调用次数和字节数必须分别保留。** 以下数字来自模型，不能当成某款 GPU 的实测。

## 集合通信的开销模型

在不重叠、每步时间相同且收发可全双工并行的假设下，用简化的 α-β 模型估算一次调用。

$$T = \text{步数} \times \alpha \;+\; \frac{\text{每个 rank 发送的字节}}{\beta}$$

这里把 $\alpha$ 定义为**每个通信步骤**的固定时间，$\beta$ 为单向有效带宽。也有课本用 $\beta$ 表示每字节耗时，套用前先核对量纲。收、发各占一组链路资源，二者能同时推进时，用较慢方向估算，不能把两边的字节相加后只除以单向带宽。

### Ring all-reduce：为什么是 2(N−1) 步、每卡 2(N−1)/N·S

把总消息 $S$ 切成 $N$ 个分片（$N$ 是 rank 数）。Ring all-reduce 分成两段：

- **Reduce-scatter**（$N-1$ 步）：每个 rank 手上每个分片都是局部和；每步把当前分片推给右邻，同时把收到的分片累加进本地副本。绕完一圈后，每个 rank 手里的某一个分片是完整和；
- **All-gather**（$N-1$ 步）：把各自持有的完整分片再沿环传一圈，所有人拿到全部。

{{fig:parallel-comm-ring|N=4 的环：上半是 reduce-scatter（蓝），下半是 all-gather（紫），每格是某一步某个 rank 发出去的分片。数一数：总共 6 步、每卡发出 1.5S，也收到 1.5S。}}

由此得到经典结果：

$$T_{\text{ring}} = 2(N-1)\alpha + \frac{2(N-1)}{N}\cdot\frac{S}{\beta}, \qquad \text{每卡发送量} = \frac{2(N-1)}{N}S$$

按所有 rank 的发送端相加，总计 $2(N-1)S$。接收端看到的是同一批传输，不再算一次。若中间有多级交换，逐物理链路加总还要考虑实际路径与转发次数。

各操作的 $S$ 必须先对齐。all-reduce 和 reduce-scatter 取每卡输入，all-gather 取每卡**汇集后的输出**，均匀 all-to-all 取每卡发往全部目的地的逻辑输入（含本地一份）。以下前三行用环，第四行用每轮直达不同对端的均匀配对交换。

| 操作 | 步数（上述假设） | 每卡发送量 | 说明 |
| --- | --- | --- | --- |
| all-reduce | 2(N−1) | 2(N−1)/N · S | 每卡约 2S；延迟项最大 |
| all-gather | N−1 | (N−1)/N · S | 每卡约 S |
| reduce-scatter | N−1 | (N−1)/N · S | 与 all-gather 镜像 |
| all-to-all（每个目标不同） | N−1 | (N−1)/N · S | 每卡把 S/N 发给每个对端 |
| all-gather + reduce-scatter | 2(N−1) | 2(N−1)/N · S | 与 all-reduce 等量，但分两个操作 |

vLLM v0.35.0 的 `AgRsAll2AllManager` 用 all-gather 做 dispatch、reduce-scatter 做 combine。若每卡各有等长的 $s$ 字节原始激活，汇集后每卡有 $S=Ns$。忽略路由元数据且返回张量同形，两步合计每卡发送 $2(N-1)s$，最后一行已经包括往返。若改成专用的稀疏路由，应按远端目的地、去重、精度和各卡最重负载重算，不能沿用这个放大系数。

### 延迟项与带宽项的交点

令两项相等：$2(N-1)\alpha = \frac{2(N-1)}{N}\cdot\frac{S}{\beta}$，两边约掉 $2(N-1)$ 得

$$S^{*} = N\,\alpha\,\beta$$

取 $N=8$、$\alpha=5$ µs。单向 450 GB/s 时交点是 18 MB，单向 50 GB/s 时交点是 2 MB。两者都用十进制，折合约 17.17 MiB、1.91 MiB。小于交点意味着延迟项较大，带宽项仍然存在。

{{fig:parallel-comm-cost|横轴是单次调用的逻辑输入。批内 256 个词元对应的两次 2 MiB 调用，须分别查曲线再相加。固定项相同是为了单独观察带宽的影响。}}

### 怎么把环放到你的硬件上

在相同拓扑与消息区间内固定算法、协议、rank 数和计时方式，扫描 [nccl-tests 的 all_reduce_perf]({{base}}/project/ai-servers/collective-audit/)。先画耗时对输入字节数的线性图。令 $q=2(N-1)/N$，有 $T=a+kS$，截距 $a=2(N-1)\alpha$，斜率 $k=q/\beta$。如果横轴已经换成了每卡发送量 $qS$，斜率才是 $1/\beta$。

以下合成两条 8 卡测量记录，用第三个点做独立检查。输入用十进制 MB，耗时用 µs。单位换算要乘 1000，因为 1 MB/µs 等于 1000 GB/s。

```python
n = 8
q = 2*(n-1)/n
(s1, t1), (s2, t2) = (2, 140), (6, 280)
k = (t2-t1)/(s2-s1)
a = t1-k*s1
print("每步固定项 µs", a/(2*(n-1)), "有效带宽 GB/s", 1000*q/k)
for observed in (210, 315):
    predicted = a+k*4
    print("4 MB 预测与观察 µs", predicted, observed,
          "相对预测偏差", f"{(observed/predicted-1):.0%}")
```

```output
每步固定项 µs 5.0 有效带宽 GB/s 50.0
4 MB 预测与观察 µs 210.0 210 相对预测偏差 0%
4 MB 预测与观察 µs 210.0 315 相对预测偏差 50%
```

第二种观测比预测高出 50%。只有两个点，总能画出直线。第三点暴露出模型失配，却不能直接断言是哪一段坏了。先重复采样并查算法切换、并发竞争和数据放置。若截距为负或不同尺寸区间斜率明显不同，改做分段分析。

## 通信与计算重叠的条件

把一步的总计算记作 $C$、对应的通信记作 $K$。不重叠时耗时 $C+K$。先假设一分为二后每段计算和通信都恰好减半，两个微批相互独立，且设备计算与通信不争用资源。

{{fig:parallel-comm-overlap|上面是串行（算完再通、通完再算），下面是两个微批：通信 mb1 落在计算 mb2 里，通信 mb2 落在最后收尾。图中 K 小于 C，理想可省 K/2。}}

$$T_{\text{串行}} = C + K, \qquad T_{\text{重叠}} = \frac{C}{2} + \max\left(\frac{C}{2}, \frac{K}{2}\right) + \frac{K}{2}$$

展开就是两条结论：

- $K \le C$ 时 $T_{\text{重叠}} = C + K/2$，**最多省 $K/2$**；
- $K > C$ 时 $T_{\text{重叠}} = C/2 + K$，最多省 $C/2$，而且此时整体已经被通信拖住。

所以「要不要做重叠」的判断顺序是：**先看 K 与 C 的比例**。如果 $K \ll C$，重叠的收益只有 $K/2$，可能抵不上切微批带来的额外发射、padding 与调度开销；如果 $K \gtrsim C$，先想办法把 K 压下去（换后端、用层级化、FP8 分发、减 rank），再谈重叠。

**固定开销能让重叠变慢。** 设 $C=100$ µs，原来一次通信是固定 70 µs 加传输 10 µs，串行共 180 µs。若微批化后调用两次，单次通信为 $70+5=75$ µs。时间线变成 $50+\max(50,75)+75=200$ µs。第一段通信确实盖住了后续计算，但总耗时反而增加 20 µs。

### vLLM 里重叠是怎么落地的

具体实现细节在[并行]({{base}}/project/llm-inference/parallelism/)那页（DBO 的两种调度、门槛、限制），这里只把和模型相关的部分对齐：

- **DBO 的门槛**：`dbo_decode_token_threshold` 默认 32、`dbo_prefill_token_threshold` 默认 512（`vllm/config/parallel.py` 的字段）。门槛的含义正是上面那句：微批太小，$C$ 也小，省下的 $K/2$ 不够覆盖开销，干脆不切。
- **两种调度**：`dispatch-combine-overlap` 把切点放在 MoE 的 all-to-all；`all-reduce-overlap` 把切点放在 TP 每层的 all-reduce。前者要求通信之间互不依赖（两个微批的 token 不重合），后者靠 `dbo_yield` 在通信点交出控制。
- **DeepSeek-V3 的预填充**是同一思路的硬件版本：同时处理两个微批，用一个微批的注意力 / MoE 盖住另一个微批的 dispatch / combine（报告第 3.4.1 节）。

### 三个容易踩的实现条件

1. **同步边界**。NCCL 操作提交到指定流后，主机端返回不代表设备完成。让独立计算进入另一条流，在真正用到结果之前建立事件依赖。不同通信组并不自动保证并行。
2. **图捕获**。按 vLLM v0.35.0 的 DBO 文档检查 Full 或关闭 CUDA Graph 的限制。TP 的 `all-reduce-overlap` 在切分步走 eager，和专家通信调度的条件不同。
3. **对称性与填充**。EP 的双微批路径可能统一形状、补齐甚至运行空批。对齐后的词元数和每个微批的实际耗时都要重新测。

## 拓扑：机内与机间

{{fig:parallel-comm-topology|上半是节点内 NVLink 全互联与节点间 IB 的连接；下半把常见互连的带宽放在同一对数刻度上。NVLink 4 双向 900 GB/s ≈ 单向 450 GB/s，NDR 单端口 50 GB/s，差了 9 倍。}}

看一眼官方规格（[H100 数据表](https://www.nvidia.com/en-us/data-center/h100/) 与 NVIDIA 网络产品页）：

| 互连 | 规格口径 | 单向折算 |
| --- | --- | --- |
| NVLink 4（H100 每 GPU） | 900 GB/s 双向 | 450 GB/s |
| PCIe Gen5 ×16 | 128 GB/s 双向 | 64 GB/s |
| IB NDR（单端口） | 400 Gb/s | 50 GB/s |
| 100 GbE | 100 Gb/s | 12.5 GB/s |

单向规格只能提供理想上界。PCIe 表内为编码前近似值，400 Gb/s 是一个端口的额定比特率。DeepSeek-V3 技术报告在讨论节点受限路由时用 NVLink 160 GB/s 与 IB 50 GB/s 作比较，比例为 3.2 倍。不要把这一工作负载下采用的数直接替换为设备规格的 9 倍。

### 拓扑如何改变集合通信

把上一节的模型和拓扑乘起来看：

- **同一消息跨过交点**。取一次 4 MiB 调用，保持 $\alpha$ 不变。在 450 GB/s 的例子里，固定项 70 µs 大于传输项 16.31 µs。在 50 GB/s 的例子里，传输项升至 146.80 µs，反而变成**带宽占主导**。换机器后还要实测 $\alpha$，两地固定项相等只是假设。
- **域内与域外分开**。跨域聚合可先局部归约，再跨域交换，最后分发。只有当省下的域外传输多于额外同步成本时才受益。一台机器也可能包含多个通信域，多个节点也可能同处一个 NVLink 域。
- **路由能改变流量**。DeepSeek-V3 将单个词元限制在至多 4 个目标节点，并利用节点内转发。相同目的节点的多个专家可共享一次跨节点传输，预算应按目的节点与本地扇出分别计数。
- **比较 PCIe 时别照搬比例**。单向标称带宽差七倍，不代表 8 KiB 小消息的延迟也差七倍。用真实调用列表查各自的延迟曲线，再看[机间网络]({{base}}/project/ai-servers/infiniband-roce/)与[拓扑成本]({{base}}/project/ai-servers/topology-cost/)。

## 把数算一遍

保留每层两个归约的边界，与错误合并的估算对照。若模型改成隐藏维 8192，可以直接和[NVLink 章节]({{base}}/project/ai-servers/nvlink-nvswitch/)的解码算例比较。

```python
def ring_us(s, n, alpha_us, gbps):
    steps = 2*(n-1)
    sent = steps*s/n
    return steps*alpha_us + sent/(gbps*1000)

for gbps in (450, 50):
    print("单向 GB/s", gbps, "交点 MiB", round(8*5*gbps*1000/2**20, 2))
    for tokens in (1, 256):
        size = tokens*4096*2
        one = ring_us(size, 8, 5, gbps)
        wrong = ring_us(2*size, 8, 5, gbps)
        print(tokens, "词元：单次、整层、误合并 µs",
              *(round(t, 2) for t in (one, 2*one, wrong)))
        assert abs(2*one-wrong-70) < 1e-9

for compute, fixed, transfer in [(100,0,40), (100,0,150), (100,70,10)]:
    micro = fixed+transfer/2
    serial = compute+fixed+transfer
    overlap = compute/2 + max(compute/2, micro) + micro
    print("串行、切分重叠、节约 µs", serial, overlap, serial-overlap)
```

```output
单向 GB/s 450 交点 MiB 17.17
1 词元：单次、整层、误合并 µs 70.03 140.06 70.06
256 词元：单次、整层、误合并 µs 78.16 156.31 86.31
单向 GB/s 50 交点 MiB 1.91
1 词元：单次、整层、误合并 µs 70.29 140.57 70.57
256 词元：单次、整层、误合并 µs 143.4 286.8 216.8
串行、切分重叠、节约 µs 140 120.0 20.0
串行、切分重叠、节约 µs 250 200.0 50.0
串行、切分重叠、节约 µs 180 200.0 -20.0
```

第一组的发送量是两份 14 KiB，另一种算法若真能融合调用，延迟项才可能减少。本例单卡的第二次计算依赖第一次归约，直接错误合并会固定漏算 70 µs。最后一行重现了时间线有重叠、总耗时反而上升的反例。

## 常见误区

1. **只用逻辑字节除以带宽。** 即使消息很大，仍要乘每卡发送系数。
2. **把 ring all-reduce 的每卡字节当成总流量。** 每卡发 $2(N-1)/N\cdot S$，全网合计 $2(N-1)S$；两者不同，做规模估算时别混。
3. **以为加了 overlap 就能把通信时间全藏掉。** 两个微批的重叠上限是 $\min(C, K)/2$；而且切微批有固定开销，$K \ll C$ 时不值得。
4. **把跨机视为同一条较慢的线。** 需要检查层级化算法、出域卡数、热点与固定延迟。
5. **拿双向带宽去对单向的 IB 规格。** NVLink 4 的 900 GB/s 是双向，单向 450；IB 的 400 Gb/s 是单向口径。对齐口径后比较。
6. **把模型当实测。** $\alpha$ 取 5 µs 只是量级估计，换你的机器要跑 nccl-tests 重新取。

下一步看 [MoE 推理]({{base}}/project/llm-inference/moe-inference/)。路由到八个专家不等于八次跨节点发送，先从路由记录恢复真实的目标分布。
