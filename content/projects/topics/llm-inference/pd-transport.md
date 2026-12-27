---
title: KV 传输：RDMA、NIXL、传输引擎与拓扑
summary: 4096 个词元的 GQA 缓存有 512 MiB，单口 400G 即使跑满也要约 10.7 ms。复算不同模型的字节数，辨别 NIXL 日志中的吞吐分母，再看并发、接收缓冲就绪时间如何改变传输与计算的重叠。
points:
  - KV 块有多大，传输要多久
  - RDMA、RoCE、NVLink、HCCL 的差别
  - NIXL 的抽象与实现
  - 传输与计算的重叠
src: "[KVConnectorBase_V1](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/vllm/distributed/kv_transfer/kv_connector/v1/base.py) · [NIXL 仓库](https://github.com/ai-dynamo/nixl) · [NIXL 设计文档](https://github.com/ai-dynamo/nixl/blob/main/docs/nixl.md) · [vLLM NIXL 指南](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/docs/features/nixl_connector_usage.md) · [vLLM Mooncake 指南](https://github.com/vllm-project/vllm/blob/15ed2a49b51113cbb94e5f10b1c2ad35ef31a034/docs/features/mooncake_connector_usage.md) · [Mooncake 传输引擎](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/index.md) · [Mooncake 论文（FAST'25）](https://www.usenix.org/system/files/fast25-qin.pdf) · [NIXL 日志实现 v0.35.0](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/distributed/kv_transfer/kv_connector/v1/nixl/stats.py)"
verified: 2026-12-27
updated: 2026-12-27
math: true
ran: Python 3.12.16
see_also: [ai-servers/infiniband-roce, ai-servers/topology-cost, llm-inference/ascend-pd, llm-inference/memory-ledger, llm-inference/pd-capacity, llm-inference/pd-vllm, llm-inference/mooncake, ai-servers/kv-offload-path]
tags: [PD 分离, KV 传输, NIXL, Mooncake, RDMA, RoCE, NVLink]
---

## 先把问题拆成三步

「P 侧算完 4096 token 的 KV，搬到 D 要多久？」——这个问题必须分三步算，跳过任何一步都会得出离谱结论：

1. **字节数**：由模型结构（层数、KV 头数、头维、精度、token 数）决定，与网络无关。
2. **路径带宽**。从给定方向的速率上界出发，检查主机总线、两端网卡和中间交换链路。多流能否并行取决于是否共享瓶颈。
3. **协议与库的开销**：握手、内存注册、描述符提交、通知；小消息时这些比带宽项大得多。

示例采用 32 层、8 个 KV 头、头维 128、FP16，每个词元 128 KiB。4096 个词元恰好是 512 MiB。400 Gb/s 除以 8 是 50 GB/s，按标称速率算需要 10.7 ms。若同机走 8 卡 HGX H100 上的 NVLink 4，单 GPU 按单向合计上界 450 GB/s 算是 1.2 ms。实际有效载荷带宽必须另测。下文用 CPU 复算字节和时序，未跑网卡基准。

连接器行为对齐[相邻章节]({{base}}/project/llm-inference/pd-vllm/)的 vLLM 开发快照 `15ed2a49`。日志计算另注明发布版。

## KV 块有多大

沿用 [显存账本]({{base}}/project/llm-inference/memory-ledger/) 的公式：

$$\text{KV}_{\text{每 token}} = 2 \times L \times H_{kv} \times d \times b$$

其中 $L$ 是层数，$H_{kv}$ 是 KV 头数，$d$ 是每头维度，$b$ 是每元素字节数，前面的 2 表示各存一份 K 和 V。以下选 64 个词元为一块，计算该逻辑块跨全部层的净数据量。实际块长要读本次服务的有效配置。

$$\text{KV}_{\text{块}} = \text{KV}_{\text{每 token}} \times 64$$

{{fig:pd-transport-bytes|四种 KV 形状。最后一列按单个词元计容量，实际按完整块分配时还要向下取整。}}

把几种形状代进去：

```python
def kv_per_token(layers, kv_heads, head_dim, elem_bytes, k_and_v=2):
    return k_and_v * layers * kv_heads * head_dim * elem_bytes

shapes = [
    ("GQA 32L/8H/128d/fp16", 32, 8, 128, 2, 2),
    ("GQA 64L/8H/128d/fp16", 64, 8, 128, 2, 2),
    ("MHA 32L/32H/128d/fp16", 32, 32, 128, 2, 2),
    ("MLA 61L/576d/bf16", 61, 1, 576, 2, 1),   # 示例存 512 维潜变量和 64 维位置分量
]
block = 64
for name, L, H, D, b, kv in shapes:
    per_tok = kv_per_token(L, H, D, b, kv)
    print(f"{name:24s} {per_tok/1024:6.1f} KiB/token | 块 {per_tok*block/1024**2:5.1f} MiB | 4096t {per_tok*4096/1024**2:7.1f} MiB")
```

```output
GQA 32L/8H/128d/fp16      128.0 KiB/token | 块   8.0 MiB | 4096t   512.0 MiB
GQA 64L/8H/128d/fp16      256.0 KiB/token | 块  16.0 MiB | 4096t  1024.0 MiB
MHA 32L/32H/128d/fp16     512.0 KiB/token | 块  32.0 MiB | 4096t  2048.0 MiB
MLA 61L/576d/bf16          68.6 KiB/token | 块   4.3 MiB | 4096t   274.5 MiB
```

- 在这两种 32 层形状中，把 32 个 KV 头减少到 8 个，净字节数降至四分之一。常数开销不会跟着缩小，不能直接承诺耗时也降至四分之一。
- 最后一行假设每层保存 512 维压缩表征与 64 维位置分量，不额外展开 K 和 V。每个词元恰占 70272 B。4 GiB 按单词元能装 61119 个，按 64 词元一块只能装 954 块，共 61056 个。另加量化尺度、对齐或分片副本会改变结果。
- 4096 个词元在第一行对应 64 块 × 32 层 = 2048 份逻辑切片。连续区间可合并，K、V 也可能分开注册。别拿切片数直接预测描述符数。`Avg number of descriptors` 是按传输操作统计的，先对齐工作进程、分片与操作数，再看碎片化。
- `NixlConnector` 在能读取模型配置时对非 MLA 返回 `LBHNC`，MLA 返回 `None`。若两端布局不同，还要核对是否支持本地换序及其额外开销。

## 传输要多久

一次传输的时间可以写成

$$T = \alpha + \frac{S}{B}$$

$S$ 是字节数，$B$ 是单位时间的有效传输字节数，$\alpha$ 是不能与数据移动重叠的固定开销。若 $B$ 已经按整次操作的端到端时间求得，再加一次提交时间就会重复计费。先将 $\alpha$ 设为零，求乐观下界。

{{fig:pd-transport-time|同样的 8 MiB、512 MiB 与 4 GiB 在七种路径下的搬运时间。每秒带宽用十进制，内存容量用二进制。}}

用代码把这七条链路复算一遍：

```python
links = [("NVLink 4", 450), ("8×400G 聚合", 400), ("4×400G 聚合", 200), ("IB 800G", 100),
         ("PCIe 5.0 x16", 63), ("IB 400G", 50), ("200GbE", 25)]
sizes = [("1 块 8 MiB", 8 * 1024**2), ("4K 512 MiB", 512 * 1024**2), ("32K 4 GiB", 4 * 1024**3)]
print(f"{'链路':12s} {'GB/s':>5s} " + " ".join(f"{n:>13s}" for n, _ in sizes))
for name, gbs in links:
    cells = []
    for _, nb in sizes:
        t = nb / (gbs * 1e9) * 1e3
        cells.append(f"{t:7.2f} ms" if t < 1 else f"{t:7.1f} ms")
    print(f"{name:12s} {gbs:5d} " + "  ".join(cells))
```

```output
链路            GB/s     1 块 8 MiB    4K 512 MiB     32K 4 GiB
NVLink 4       450    0.02 ms      1.2 ms      9.5 ms
8×400G 聚合      400    0.02 ms      1.3 ms     10.7 ms
4×400G 聚合      200    0.04 ms      2.7 ms     21.5 ms
IB 800G        100    0.08 ms      5.4 ms     42.9 ms
PCIe 5.0 x16    63    0.13 ms      8.5 ms     68.2 ms
IB 400G         50    0.17 ms     10.7 ms     85.9 ms
200GbE          25    0.34 ms     21.5 ms    171.8 ms
```

32K 输入经 200GbE 单口发送 4 GiB，即使满速也要 171.8 ms。若搬运全部发生在对外首段发送前且未与计算重叠，这一项会用掉 2 秒首段预算的 8.6%。若 P 能直接回传首个词元，就要改看首段之后的等待。

8 口 400G 均衡分摊，4 GiB 的理论时间为 10.7 ms。若入站数据都要经过同一条约 63 GB/s 的 PCIe 5.0 x16，时间又回到至少 68.2 ms，详见[拓扑代价]({{base}}/project/ai-servers/topology-cost/)。按单口 400G 的有效载荷效率 80% 做灵敏度分析，时间为 107.4 ms。80% 是算例输入。

### 小传输被固定开销卡住

NIXL 使用指南的一段示例日志包含以下字段。数值来自官方样例。

```text
Avg xfer time (ms)=1.381, Avg post time (ms)=0.672,
Avg MB per transfer=2.25, Throughput (MB/s)=1629.549, Avg number of descriptors=72.0
```

**先查时间包含关系。** 从提交到后端报完成的 `xfer` 已包含 `post`。两项均值相除约为 49%。这提示可以检查提交成本，不能把二者相加成 2.053 ms，也不能推出每次操作的时间占比都一样。

**再查分母。** vLLM v0.35.0 的 `nixl/stats.py` 用 $2^{20}$ 将字节转为 MiB，日志标签仍写 MB。成功传输的字节总量除以每次传输耗时之和，得到的 1629.549 相当于约 1.71 GB/s。两个请求若并行，时长求和会重叠计时。

```python
def rates(starts_ms):
    # 两次成功操作，每次 8 MiB，耗时 10 ms（已含 2 ms 提交）
    intervals = [(t, t + 10) for t in starts_ms]
    payload = 8 * len(intervals)
    duration_sum = sum(b - a for a, b in intervals)
    wall = max(b for _, b in intervals) - min(a for a, _ in intervals)
    return payload * 1000 / duration_sum, payload * 1000 / wall

for starts in [(0, 10), (0, 0)]:
    logged, window = rates(starts)
    print(starts, f"日志 {logged:.0f} MiB/s，区间汇总 {window:.0f} MiB/s")
```

```output
(0, 10) 日志 800 MiB/s，区间汇总 800 MiB/s
(0, 0) 日志 800 MiB/s，区间汇总 1600 MiB/s
```

仅改变起始时间，日志不变，区间里的有效吞吐却翻倍。拿这个日志字段直接除以网卡线速，不能得到网卡利用率。要用相同时间窗的端口字节增量查链路，再把方向、分片、其他流量和重试对齐到连接器记录。没有成功样本时，先查成功计数与失败计数，别把零值直接解读为链路阻塞。

## 四层东西不要混

{{fig:pd-transport-links|一张表分清物理链路、传输协议、集合通信库与 KV 传输库各自管什么。}}

很多人把「RDMA」「RoCE」「NVLink」「HCCL」并列比较，其实它们不在同一层：

1. **硬件路径**。同机 GPU 对可能走 NVLink 或 PCIe。跨机 GPU 与网卡之间也可能先走 PCIe，再进入 InfiniBand 或以太网络。详见 [InfiniBand 与 RoCE]({{base}}/project/ai-servers/infiniband-roce/)。
2. **传输语义与协议**。RDMA 允许在授权内存区间之间读写。RoCEv2 用 UDP/IP 封装，拥塞控制与无损策略取决于网络配置。GPUDirect RDMA 在受支持的路径上省去主机内存中转。
3. **通信库**。NCCL、HCCL 提供集合通信，也有点对点接口。只知道集合通信的吞吐，还无法推出散布的 KV 块逐段提交时的开销。
4. **缓存与搬运**。连接器决定块的归属和时机，可将传输委托给 NIXL 或 Mooncake Transfer Engine。LMCache 等缓存系统还涉及存放和复用策略。昇腾路径另见[昇腾上的 PD 分离]({{base}}/project/llm-inference/ascend-pd/)。

例如每秒 50 个请求，每个请求都要搬 8192 个词元，每词元 128 KiB，持续需求为 53.69 GB/s。单口 400G 即使无损耗也无法承载这个方向的全部流量。

## NIXL 的抽象与实现

{{fig:pd-transport-nixl|NIXL 的三件套（内存段、后端插件、元数据与通知）与 vLLM、Mooncake Transfer Engine 的对应关系。}}

NIXL（NVIDIA Inference Xfer Library）是点对点数据面库，官方文档（`docs/nixl.md`）把它拆成三个实体：

- **Memory Section**。描述并注册本地地址区间，例如主机内存与显存。vLLM 的 `register_kv_caches` 提供缓存内存信息。注册开销通常可跨请求摊销。
- **Transfer Backend Interface**。按内存类型与两端可用能力选择插件。此处 vLLM 的 `backends` 默认是 `["UCX"]`。是否实际走 `cuda_ipc`、RDMA 或 TCP，要查构建选项、设备和运行日志。`UCX_TLS` 与 `UCX_NET_DEVICES` 影响 UCX，`NCCL_IB_HCA` 不能替它选卡。
- **Metadata Handler**。负责对端访问所需的代理元数据。vLLM 的 `kv_transfer_params` 携带引擎标识、地址、端口与块信息，worker 另经侧信道取回元数据，再调用 `add_remote_agent`。不要把请求 JSON 大小当成搬运的数据量。

在 vLLM 的拉取路径中，先用 `prep_xfer_dlist` 准备可复用的描述符表。`make_prepped_xfer` 生成句柄，`transfer` 提交读操作。通过 `check_xfer_state` 查完成状态，最后用 `release_xfer_handle` 释放句柄。心跳与完成通知可借助 NIXL 的通知通道。

拆开监控 `vllm:nixl_bytes_transferred`、`vllm:nixl_num_descriptors` 与 `vllm:nixl_post_time_seconds`。在相近总字节下改变块表连续程度，若描述符数与提交时间一起上升，再追踪每次操作的 CPU 开销。只有字节数下降，还要排除前缀复用、分片数变化和单次操作拆分。

### Mooncake Transfer Engine：同一层的另一个实现

Mooncake 的传输引擎在 `mooncake-transfer-engine/`，抽象是两个词（`docs/source/design/transfer-engine/index.md`）：

- **Segment**：一段可被远端读写的连续地址空间。每个进程启动时自动创建一个以主机名为名字的 RAM Segment，内部再切 Buffer（可跨 DRAM/VRAM，不要求连续）；另外支持 NVMe-oF Segment。
- **BatchTransfer**：一组请求的异步批，指定 READ/WRITE、长度与本地/远端地址；用 `getTransferStatus` 轮询完成。相当于更灵活的 AllScatter/AllGather。

它的工程加强在三处：

1. **拓扑感知选路**。为内存区间选择可达的 NIC，同一请求的切片可分给不同网卡。FAST’25 论文 `5.4.1 图 12 的 190 GB/s 对应两机间 8 条 400 Gb/s 链路的实验。论文的并发、切片和设备条件见[链路专题]({{base}}/project/ai-servers/infiniband-roce/)，不能把它当成在线单请求带宽。
2. **元数据服务**：etcd / redis / http 集中管理，或 `P2PHANDSHAKE` 点对点交换、不依赖外部服务（`architecture.md`）。vLLM 的 `MooncakeConnector` 走 `te` 或 `tent` 两种引擎；`tent` 把就绪区间以三个 `uint64` 数组一次 `transfer_sync_arrays` 提交，超时会取消并排空（`mooncake_connector_usage.md`）。
3. **端点池与故障绕行**：连接按需建立、端点池用 SIEVE 淘汰；连接失败时从两端端点池移除下次重连，多 NIC 环境下会自动换一条可达路径重投（`transfer-engine/index.md`「Fault Handling」）。

vLLM 的两条接入路径要分清：`MooncakeConnector` 直接用 Transfer Engine 做 P↔D 的块搬运；`mooncake_store/` 与 `MooncakeStoreConnector` 则把 KV 放进 Store（Master 管元数据、Client 直接互传字节），对应的原理与调度在 [Mooncake 页]({{base}}/project/llm-inference/mooncake/)；缓存感知路由里的 Conductor 与服务端在 [替代方案]({{base}}/project/llm-inference/pd-alternatives/) 里讲。

## 传输与计算的重叠

{{fig:pd-transport-overlap|在两个阶段都使用 Mooncake 逐层模式的例子里，前几层传输可与后续层计算重叠。D 仍要等所需 KV 全部到位。}}

开发快照 `15ed2a49` 的 `MooncakeConnector` 有整段与逐层两种模式。v0.35.0 的该连接器不支持这一逐层路径。整段模式下，源端等预填充完成后再发送。逐层模式下，两侧都要配置 `transfer_mode="layerwise"`，代理并发提交 P 与 D，P 只生成一个词元。D 及时提供目标缓冲，P 的逐层保存钩子才有机会在计算期间发起传输。缺少钩子的融合实现要回到最终前向的时机。

**重叠了几毫秒，取决于最后一层交接何时结束。** 假设 32 层，每层就绪间隔 5.12 ms，每个请求每层 16 MiB。多路独立的 P 同步产出，共用一条单向 50 GB/s 出口。每一轮把该层的所有请求发完，再发下一层。先忽略通知、握手和抢占。固定产出间隔是为了隔离出口争用，不能据此推断一张 GPU 增加并发后的速度。

```python
def timeline(n, dest_ms):
    step, layers = 5.12, 32
    wave = n * 16 * 2**20 / 50e9 * 1000
    prefill = layers * step
    whole = max(prefill, dest_ms) + layers * wave
    finish = 0
    for i in range(1, layers + 1):
        finish = max(i * step, dest_ms, finish) + wave
    print(n, dest_ms, f"整段 {whole:.2f}，逐层 {finish:.2f}，"
          f"预填充结束后仍需 {finish-prefill:.2f} ms")

for streams, dest_ready_ms in [(1, 0), (16, 0), (1, 160), (1, 180)]:
    timeline(streams, dest_ready_ms)
```

```output
1 0 整段 174.58，逐层 164.18，预填充结束后仍需 0.34 ms
16 0 整段 335.64，逐层 176.92，预填充结束后仍需 13.08 ms
1 160 整段 174.58，逐层 170.74，预填充结束后仍需 6.90 ms
1 180 整段 190.74，逐层 190.74，预填充结束后仍需 26.90 ms
```

- 单路且目标就绪，首层从 5.12 ms 开始搬。前 31 次几乎完全被后续计算覆盖。末层没有下一层可借，仍留下约 0.34 ms。
- 16 路时每轮要 5.37 ms，超过 5.12 ms，积压逐层增长。逐层发送仍然有收益，不能从「无法完全隐藏」推断「毫无收益」。
- 单路若到 180 ms 才拿到目标地址，两种时序完全相同。此时先查代理是否串行、D 是否排队、缓冲何时注册，再决定是否需要更快的网卡。

实验比较的是最后一份数据到齐的时刻。验收还应量 D 的实际解码起点与用户收到首段的时刻。若 P 已向用户返回首段，交接延迟可能主要体现在首个词元间隔。

## 常见误区

1. **把标称线速当成有效载荷速率。** 只有比特率要先除以 8，已经按 GB/s 报告的数字无需再除。
2. **把一次传输当成一个请求。** TP 分片、逐层提交和多路径可能把一条请求拆成多个传输。按请求聚合时保留并发时间轴。
3. **用机箱边界推定 NVLink 可达范围。** 应查实际互联域、设备配对、P2P 能力和选路。
4. **忽视共享网卡竞争。** 先记录独占时的方向和字节数，再叠加跨机归约或专家通信。最后以同一时间窗的完成量和排队分位数复验。

## 接到下一页

字节与时间只是单请求账本；真正决定系统能不能跑的是「多少请求同时在飞、P 与 D 各分几张卡、排队与故障时钱花在哪」。下一站：[容量规划、调度与故障恢复]({{base}}/project/llm-inference/pd-capacity/)。连接器怎么接在 [vLLM 的 PD 实现]({{base}}/project/llm-inference/pd-vllm/)；想回头判断「值不值得分离」，看 [替代方案]({{base}}/project/llm-inference/pd-alternatives/)。
