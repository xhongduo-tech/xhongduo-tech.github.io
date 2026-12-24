---
title: KV 传输：RDMA、NIXL、传输引擎与拓扑
summary: 一块 64-token 的 KV 在 8B GQA 形状下是 8 MiB，4096 token 的请求是 512 MiB。除以有效带宽才得到时间：单口 400G 约 10.7 ms、200GE 约 21.5 ms、同机 NVLink 约 1.2 ms。NIXL 用 Agent、内存段与后端插件把「怎么搬」抽象掉，Mooncake 传输引擎再加拓扑选路与多网卡切片；逐层搬运只有在单层传输小于单层计算、且并发没把链路占满时才藏得住。
points:
  - KV 块有多大，传输要多久
  - RDMA、RoCE、NVLink、HCCL 的差别
  - NIXL 的抽象与实现
  - 传输与计算的重叠
src: "[KVConnectorBase_V1](https://github.com/vllm-project/vllm/blob/main/vllm/distributed/kv_transfer/kv_connector/v1/base.py) · [NIXL 仓库](https://github.com/ai-dynamo/nixl) · [NIXL 设计文档](https://github.com/ai-dynamo/nixl/blob/main/docs/nixl.md) · [vLLM NIXL 指南](https://github.com/vllm-project/vllm/blob/main/docs/features/nixl_connector_usage.md) · [vLLM Mooncake 指南](https://github.com/vllm-project/vllm/blob/main/docs/features/mooncake_connector_usage.md) · [Mooncake 传输引擎](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/transfer-engine/index.md) · [Mooncake 论文（FAST'25）](https://arxiv.org/abs/2407.00079)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [ai-servers/infiniband-roce, ai-servers/topology-cost, llm-inference/ascend-pd, llm-inference/memory-ledger, llm-inference/pd-capacity, llm-inference/pd-vllm, llm-inference/mooncake, ai-servers/kv-offload-path]
tags: [PD 分离, KV 传输, NIXL, Mooncake, RDMA, RoCE, NVLink]
---

## 先把问题拆成三步

「P 侧算完 4096 token 的 KV，搬到 D 要多久？」——这个问题必须分三步算，跳过任何一步都会得出离谱结论：

1. **字节数**：由模型结构（层数、KV 头数、头维、精度、token 数）决定，与网络无关。
2. **有效带宽**：链路标称带宽除以 8、再扣协议开销；跨机还要看是单口还是多网卡聚合。
3. **协议与库的开销**：握手、内存注册、描述符提交、通知；小消息时这些比带宽项大得多。

先给结论：一个 8B GQA 形状（32 层、8 个 KV 头、头维 128、fp16）每 token 是 128 KiB，4096 token 就是 512 MiB；除以单口 400G 的有效带宽（50 GB/s）得到 10.7 ms，除以同机 NVLink（450 GB/s）是 1.2 ms，除以 200GE 单口（25 GB/s）是 21.5 ms。下一页再算容量与配比；这一页把字节、时间、链路与重叠讲清楚。KV 字节数的完整账本见 [显存账本]({{base}}/project/llm-inference/memory-ledger/)。

## KV 块有多大

沿用 [显存账本]({{base}}/project/llm-inference/memory-ledger/) 的公式：

$$\text{KV}_{\text{每 token}} = 2 \times L \times H_{kv} \times d \times b$$

其中 $L$ 是层数，$H_{kv}$ 是 KV 头数，$d$ 是头维，$b$ 是每元素字节数（fp16/bf16 为 2），前面的 2 是 K 和 V 各一份。传输的粒度是**块**而不是 token：框架层默认 `block_size = 64`（`vllm/config/cache.py` 的 `DEFAULT_BLOCK_SIZE`，第 201 行），所以

$$\text{KV}_{\text{块}} = \text{KV}_{\text{每 token}} \times 64$$

{{fig:pd-transport-bytes|四种典型 KV 形状的每 token 字节、每块字节与 4096 token 总量：GQA 比 MHA 小 4 倍，MLA 又比 GQA 小近一半。}}

把几种形状代进去：

```python
def kv_per_token(layers, kv_heads, head_dim, elem_bytes, k_and_v=2):
    return k_and_v * layers * kv_heads * head_dim * elem_bytes

shapes = [
    ("GQA 32L/8H/128d/fp16", 32, 8, 128, 2, 2),
    ("GQA 64L/8H/128d/fp16", 64, 8, 128, 2, 2),
    ("MHA 32L/32H/128d/fp16", 32, 32, 128, 2, 2),
    ("MLA 61L/576d/bf16", 61, 1, 576, 2, 1),   # K/V 压缩成一个 576 维潜向量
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

读法：

- **GQA 比 MHA 省 4 倍**：8 组 KV 头共享给 32 个查询头。字节数少 4 倍，传输时间也就少 4 倍。
- **MLA 不是一个真正意义上的「头」**：每层每 token 存的是压缩后的 576 维潜向量（512 潜维 + 64 RoPE 维，DeepSeek-V2 论文的 `kv_lora_rank` 与 `qk_rope_head_dim`），这里把 576 维当成「1 个头」来算，得到约 68.6 KiB/token。这是示例假设，不是某一个具体模型的出厂配置。
- **块大小决定描述符数量**：4096 token 的请求在 32 层模型上是 64 块 × 32 层 = 2048 个块级切片；每个切片都要一个传输描述符。NIXL 指标里的 `Avg number of descriptors` 就是平均每请求提交了多少描述符——它越大，post 开销越高。
- **布局有要求**：`NixlConnector` 对非 MLA 模型要求 `LBHNC` 布局以获得更好的传输性能，MLA 返回 `None` 走默认（`nixl/connector.py:183-190`）；`enable_permute_local_kv` 用来在主机缓冲里把 `LBNHC` 换序成 `LBHNC`。

## 传输要多久

一次传输的时间可以写成

$$T = \alpha + \frac{S}{B}$$

$S$ 是字节数，$B$ 是有效带宽，$\alpha$ 是固定开销（握手、描述符提交、通知往返）。KV 传输的 $S$ 通常在 MB 级以上，所以**带宽项主导**；但 $\alpha$ 在小请求上照样能翻盘，后面单独说。

{{fig:pd-transport-time|同样的 8 MiB 一块 / 512 MiB 4K / 4 GiB 32K，在七种链路下的算术下界：跨机单口到 4 GiB 已经要 85.9 ms。}}

用代码把这七条链路复算一遍：

```python
links = [("NVLink 4", 450), ("HCCS 392", 392), ("8×400G 聚合", 400), ("IB 800G", 100),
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
HCCS 392       392    0.02 ms      1.4 ms     11.0 ms
8×400G 聚合      400    0.02 ms      1.3 ms     10.7 ms
IB 800G        100    0.08 ms      5.4 ms     42.9 ms
PCIe 5.0 x16    63    0.13 ms      8.5 ms     68.2 ms
IB 400G         50    0.17 ms     10.7 ms     85.9 ms
200GbE          25    0.34 ms     21.5 ms    171.8 ms
```

怎么读这张表：

- **一条 200GE 单口搬 4 GiB 要 171.8 ms**。如果 32K 提示词的 TTFT 预算是 2 秒，这一项占 8.6%；如果预算 1 秒，占 17%。**单口跨机搬长上下文不可接受，要么 8 卡聚合，要么 P/D 放在同一台机或同一超节点里。**
- **8 × 400G 聚合下 4 GiB 是 10.7 ms**，与同机 NVLink 的 9.5 ms 只差一个量级内的比例——前提是你的传输真的能同时喂满 8 张网卡（多流并行，见 [拓扑代价]({{base}}/project/ai-servers/topology-cost/)）。
- **这些都还是算术下界**：没扣协议开销（实际约 70–85%）、握手、描述符提交与多流竞争。按 80% 效率估，4 GiB 单口 400G 要 107 ms。

### 小传输被固定开销卡住

vLLM NIXL 使用指南里给了一段示例日志：

```text
Avg xfer time (ms)=1.381, Avg post time (ms)=0.672,
Avg MB per transfer=2.25, Throughput (MB/s)=1629.549, Avg number of descriptors=72.0
```

2.25 MB 走 1.629 GB/s 的有效吞吐，只是 50 GB/s 链路的约 3%；post time 0.672 ms 占了 xfer 时间的一半。也就是说对 2 MB 量级的传输，**提交工作到 NIC 的开销与传输本身同量级**。每请求才搬几 MB 的场景（短提示词、碎片化块表），不要指望「带宽够就快」。

固定开销的另一半在控制面：侧信道握手（NIXL 默认端口 5600）、`kv_transfer_params` 的 JSON 交换、心跳通知，以及代理的两跳 HTTP。它们加起来的量级是毫秒；对几毫秒级的预填充来说就是主要成本（见 [替代方案]({{base}}/project/llm-inference/pd-alternatives/)）。

## 四层东西不要混

{{fig:pd-transport-links|一张表分清物理链路、传输协议、集合通信库与 KV 传输库各自管什么。}}

很多人把「RDMA」「RoCE」「NVLink」「HCCL」并列比较，其实它们不在同一层：

1. **物理链路**：NVLink（机内/NVL 域，450 GB/s 级，约 1 µs）、InfiniBand NDR/XDR（跨机专用网，单口 50/100 GB/s，约 1–2 µs）、RoCEv2（跑在以太网上的 RDMA，单口 25/50 GB/s，约 2–5 µs）、PCIe 5.0 x16（机内 GPU↔Host/NIC，63 GB/s，约 2 µs）、HCCS（昇腾机内，392–784 GB/s）。详细的规格与运维取舍在 [InfiniBand 与 RoCE]({{base}}/project/ai-servers/infiniband-roce/)。
2. **传输语义**：RDMA verbs（内存注册拿 rkey、队列对 QP、单边 READ/WRITE、完成队列）；GPUDirect RDMA 让网卡直接读 GPU 显存，不经过主机内存；RoCEv2 用同一套 verbs 但跑在 UDP/IP 上，要靠 PFC/ECN 把丢包挡住。没有 RDMA 时的兜底是 TCP，带宽与延迟都差一个档次。
3. **集合通信库**：NCCL（NVIDIA）/ HCCL（昇腾）服务于 all-reduce、all-to-all 这类集合操作，不是为「搬某一段 KV」设计的。HCCL 建立在 HCCS 链路上，但把 HCCL 当 KV 传输层用是错位。
4. **KV 传输库**：NIXL、Mooncake Transfer Engine、LMCache；它们封装内存注册、选链路、批量提交与完成通知。昇腾侧的 KV 搬运由 Mooncake Ascend Direct Transport 建在 CANN 的 ADXL 上（见 [昇腾上的 PD 分离]({{base}}/project/llm-inference/ascend-pd/)）。

一句话选型：**小消息频繁的同步留在 NVLink 域；大块可编排的 KV 才跨机，跨机用 IB 还是 RoCE 看运维与规模。** 这也是 [拓扑代价]({{base}}/project/ai-servers/topology-cost/) 页的结论；该页还给了 PD 分离的全集群带宽账：50 QPS × 8K token 需要约 54 GB/s 的持续 KV 带宽，超过一张 400G 网卡的 80% 有效带宽。

## NIXL 的抽象与实现

{{fig:pd-transport-nixl|NIXL 的三件套（内存段、后端插件、元数据与通知）与 vLLM、Mooncake Transfer Engine 的对应关系。}}

NIXL（NVIDIA Inference Xfer Library）是点对点数据面库，官方文档（`docs/nixl.md`）把它拆成三个实体：

- **Memory Section**：注册给 Agent 的地址区间集合，支持 DRAM、VRAM、NVMe-oF、对象存储与文件。vLLM 在 worker 的 `register_kv_caches` 里按层/块算出描述符范围，调用 `nixl_wrapper.register_memory(descs, backends=self.nixl_backends)`（`nixl/base_worker.py:1514`、`:1713-1714`）。传之前必须注册，因为网卡要拿 rkey 才能单边读写。
- **Transfer Backend Interface**：插件化后端。NIXL 根据内存类型与两端共有能力选：`UCX`（默认，覆盖 RDMA / `cuda_ipc` / TCP）、`GDS`（GPUDirect Storage）、`LIBFABRIC`、`Mooncake`、`POSIX` 等。vLLM 的 `backends` 默认 `["UCX"]`（`base_worker.py:632-633`）；同一台机优先走 `cuda_ipc`，跨机走 IB/RoCE，没有 RDMA 网卡时 UCX 回退到主机中转的 TCP。注意 UCX 用自己的环境变量（`UCX_TLS`、`UCX_NET_DEVICES`），**NCCL 的 `NCCL_IB_HCA` 这些变量对它不生效**（`nixl_connector_usage.md` 的提示）。
- **Metadata Handler**：把「我的 agent 名、注册了哪些段、rkey 是什么」编码成元数据，通过侧信道或 etcd/Redis 交给对端。vLLM 的侧信道是 `VLLM_NIXL_SIDE_CHANNEL_PORT`（默认 5600）与 `HOST`；worker 用 `add_remote_agent(metadata)` 把对端加进来；`kv_transfer_params` 里就带着这些字段（`nixl/base_worker.py:2029`、`:2164`）。

在 vLLM 的拉取 worker 里，一次读的调用链是：`prep_xfer_dlist` 准备远端描述符表（按请求缓存复用）→ `make_prepped_xfer` 生成句柄 → `transfer(handle)` 异步提交 → 主循环里 `check_xfer_state(handle)` 轮询完成 → `release_xfer_handle`（`nixl/pull_worker.py:520-530`、`base_worker.py:2718-2774`）。完成与心跳复用 NIXL 的通知通道（`send_notif` / `get_new_notifs`），不另开连接。

指标也来自这套调用：`vllm:nixl_xfer_time_seconds`、`vllm:nixl_post_time_seconds`、`vllm:nixl_bytes_transferred`、`vllm:nixl_num_descriptors`、`vllm:nixl_num_failed_transfers`、`vllm:nixl_num_kv_expired_reqs`（`nixl_connector_usage.md` 的 Prometheus 表）。判读顺序：先看 `Avg MB per transfer` 是否符合你的提示词长度分布；若远小于预期，说明命中了大量前缀或请求太短；再看 `Avg post time` 与 `Avg xfer time` 的比例，判断是控制面还是带宽瓶颈。

### Mooncake Transfer Engine：同一层的另一个实现

Mooncake 的传输引擎在 `mooncake-transfer-engine/`，抽象是两个词（`docs/source/design/transfer-engine/index.md`）：

- **Segment**：一段可被远端读写的连续地址空间。每个进程启动时自动创建一个以主机名为名字的 RAM Segment，内部再切 Buffer（可跨 DRAM/VRAM，不要求连续）；另外支持 NVMe-oF Segment。
- **BatchTransfer**：一组请求的异步批，指定 READ/WRITE、长度与本地/远端地址；用 `getTransferStatus` 轮询完成。相当于更灵活的 AllScatter/AllGather。

它的工程加强在三处：

1. **拓扑感知选路**：每台机生成拓扑矩阵并广播，为每类内存标出首选/备选 NIC；一个请求内部按 64 KB 切片，切片可以走不同 NIC 并行，把多张网卡的带宽叠起来（`index.md`）。这也是 FAST'25 论文里在 8 条 400G 链路上跑到 190 GB/s 的原因（数字来自论文，口径见 [拓扑代价]({{base}}/project/ai-servers/topology-cost/)）。
2. **元数据服务**：etcd / redis / http 集中管理，或 `P2PHANDSHAKE` 点对点交换、不依赖外部服务（`architecture.md`）。vLLM 的 `MooncakeConnector` 走 `te` 或 `tent` 两种引擎；`tent` 把就绪区间以三个 `uint64` 数组一次 `transfer_sync_arrays` 提交，超时会取消并排空（`mooncake_connector_usage.md`）。
3. **端点池与故障绕行**：连接按需建立、端点池用 SIEVE 淘汰；连接失败时从两端端点池移除下次重连，多 NIC 环境下会自动换一条可达路径重投（`transfer-engine/index.md`「Fault Handling」）。

vLLM 的两条接入路径要分清：`MooncakeConnector` 直接用 Transfer Engine 做 P↔D 的块搬运；`mooncake_store/` 与 `MooncakeStoreConnector` 则把 KV 放进 Store（Master 管元数据、Client 直接互传字节），对应的原理与调度在 [Mooncake 页]({{base}}/project/llm-inference/mooncake/)；缓存感知路由里的 Conductor 与服务端在 [替代方案]({{base}}/project/llm-inference/pd-alternatives/) 里讲。

## 传输与计算的重叠

{{fig:pd-transport-overlap|request 模式、layerwise 模式与重叠成立的条件：整段传让 D 干等，逐层传把搬运藏进 P 的 prefill。}}

接口层面，重叠靠两个 worker 侧钩子（`base.py:475-511`）：

- `save_kv_layer(layer_name, kv_layer, attn_metadata, **kwargs)`：从**注意力层内部**调用，把当前层 KV 导出到连接器，可以是异步的；
- `wait_for_layer_load(layer_name)`：从注意力层内部调用，阻塞到某一层的加载完成。

框架按层调用它们，所以连接器**有机会**在第 $i$ 层算完时就发第 $i$ 层的搬运，而不是等整段算完。但「有机会」不等于「一定发生」：

- **request 模式**（`MooncakeConnector` 默认）：P 算完整个预填充才整段搬运，D 等全部传完再解码，时间线是三段串行。TTFT $= T_{\text{prefill}} + T_{\text{xfer}} + T_{\text{queue}}$。
- **layerwise 模式**（`transfer_mode="layerwise"`，两侧都配）：P 的每层/每块算完就传，D 在后台接收；文档仍写「两种模式都等所需 KV 全部传完才开始解码」，所以省掉的是「传输排在 prefill 之后」的那段串行时间，总时间约为 $T_{\text{prefill}} + T_{\text{xfer,最后一层}} + \text{同步开销}$。每步开始时还可以先把已完整的前缀块推过去（`mooncake_connector_usage.md`「Mode comparison」）。
- **条件**：单层能藏住需要 $T_{\text{xfer},1} < T_{\text{comp},1}$；当 $N$ 个请求并发共用一条出口时需要 $N \cdot T_{\text{xfer},1} < T_{\text{comp},1}$，否则链路本身就成了排队点。

把 4096 token、32 层、8B GQA 形状代进去算：

```python
L, layers = 4096, 32
kv_per_tok = 128 * 1024                   # GQA 8B 形状
kv_total = L * kv_per_tok                 # 512 MiB
per_layer = kv_total / layers             # 每层 16 MiB
params = 8e9
prefill_flops = 2 * params * L            # 每参数每 token 约 2 FLOPs
eff = 400e12                              # 有效算力，量级假设
t_comp_layer = prefill_flops / eff / layers
print(f"总 KV {kv_total/1024**2:.0f} MiB，每层 {per_layer/1024**2:.0f} MiB，单层计算约 {t_comp_layer*1e3:.2f} ms")
for gbs in (50, 25, 400):
    t_xfer_layer = per_layer / (gbs * 1e9)
    print(f"{gbs:>3d} GB/s: 单层搬运 {t_xfer_layer*1e3:5.2f} ms → 约可藏 {int(t_comp_layer / t_xfer_layer):>3d} 路并发")
print(f"整段搬运 @50 GB/s = {kv_total / 50e9 * 1e3:.1f} ms，prefill 计算约 {prefill_flops / eff * 1e3:.0f} ms")
```

```output
总 KV 512 MiB，每层 16 MiB，单层计算约 5.12 ms
 50 GB/s: 单层搬运  0.34 ms → 约可藏  15 路并发
 25 GB/s: 单层搬运  0.67 ms → 约可藏   7 路并发
400 GB/s: 单层搬运  0.04 ms → 约可藏 122 路并发
整段搬运 @50 GB/s = 10.7 ms，prefill 计算约 164 ms
```

这张算例给出两个结论：

1. **单请求下 layerwise 的理论余量很大**：50 GB/s 时单层搬运 0.34 ms，而单层 prefill 约 5 ms，能藏下 15 路。这就是 DistServe / Splitwise 把「传输与计算重叠」当核心优化点的原因。
2. **并发一上来余量就没了**：16 个并发请求同时传，每层需要 5.4 ms，已经超过 5 ms 的单层计算。这时无论 layerwise 还是 request，D 都要等。要做高并发长上下文 PD，必须多网卡聚合（400 GB/s 下能藏 100 多路）或限制在飞请求数。

三层叠加的代价要在设计时一起算：层数切得越细，通知与同步越频繁；P 侧若有前缀缓存命中，只有完整的前缀块能提前推；某些融合注意力路径没有逐层钩子（Mooncake 文档列了 AMD 的 DeepSeek V3.2 与 MiniMax M3），只能等最后一次前向；`LMCacheConnectorV1` 开 `use_layerwise` 时必须退出整图 CUDA graph 改用 PIECEWISE（`lmcache_connector.py:75-81`）；`kv_buffer_device="cpu"` 的主机暂存会多一次拷贝，重叠加倍打折。

## 常见误区

1. **把 Gb/s 当 GB/s**：400G 是 400 Gb/s = 50 GB/s；200G 是 25 GB/s。所有「每端口带宽」都要除以 8，再乘 0.7–0.85 的效率。
2. **只按带宽估时间**：2 MB 量级的传输，post time（示例 0.672 ms）与握手可能占一半以上；碎片化的块表会把描述符数推高。
3. **以为 NVLink 能跨机**：NVLink 是 scale-up 域内的直连；跨机只能走 IB/RoCE，或者把域做到机柜级（NVL72 这类超节点）。昇腾的 HCCS 与超节点同理。
4. **以为 NCCL 环境变量对 NIXL 生效**：NIXL 走 UCX，配 `UCX_TLS` / `UCX_NET_DEVICES`；只有一个例外是昇腾侧复用 Mooncake ADXL。
5. **以为 layerwise 能让 D 提前解码**：vLLM Mooncake 文档明确两种模式都等所需 KV 全部传完才开始解码；重叠发生在「传输与 P 计算」之间。
6. **把 HCCL 当 KV 传输层**：HCCL 是集合通信库，KV 搬运由连接器 + 传输引擎（昇腾上是 Mooncake Ascend Direct）完成。
7. **忽视共享网卡竞争**：EP 的 all-to-all、TP 的跨机归约、KV 搬运都走同一批 NIC；PD 高并发时三者会互相抢占。

## 接到下一页

字节与时间只是单请求账本；真正决定系统能不能跑的是「多少请求同时在飞、P 与 D 各分几张卡、排队与故障时钱花在哪」。下一站：[容量规划、调度与故障恢复]({{base}}/project/llm-inference/pd-capacity/)。连接器怎么接在 [vLLM 的 PD 实现]({{base}}/project/llm-inference/pd-vllm/)；想回头判断「值不值得分离」，看 [替代方案]({{base}}/project/llm-inference/pd-alternatives/)。
