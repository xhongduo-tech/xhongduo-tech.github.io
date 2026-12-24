---
title: KV cache 卸载走哪条路
summary: KV 卸载有四条路——主机内存、本地 SSD、远端内存、对象存储，带宽从 64 GB/s 到 0.1 GB/s，差三个数量级；vLLM 用 OffloadingConnector 把 CPU 主层、FS 直通与二级层统一起来，值不值得卸载取决于前缀复用率与回填带宽。
points:
  - 主机内存、SSD 与远端存储
  - 带宽瓶颈在哪里
  - 什么场景值得卸载
src: "[vLLM KV 卸载架构文档](https://github.com/vllm-project/vllm/blob/main/vllm/v1/kv_offload/ARCHITECTURE.md) · [vLLM CacheConfig](https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py) · [vLLM 分布式 KV 传输](https://github.com/vllm-project/vllm/tree/main/vllm/distributed/kv_transfer) · [Mooncake 仓库](https://github.com/kvcache-ai/Mooncake)"
verified: 2026-12-23
updated: 2026-12-23
math: false
ran: Python 3.14
see_also: [ai-servers/storage-io, ai-servers/pcie-cxl, llm-inference/kv-advanced, llm-inference/pd-transport]
tags: [KV cache, 卸载, PCIe, RDMA, OffloadingConnector]
---

## 显存放不下 KV 时，往哪里放

一台机器的显存放满了权重和 KV。下一条长上下文请求进来，调度器只有三个选择：排队等、驱逐别人的 KV、或者把 KV 卸载到别处再按需回填。卸载看起来简单——找个地方存就行——但**「存到哪」直接决定了回填要多久**：从主机内存回填 0.5 GiB 要十几毫秒，从 NVMe 要几十毫秒，从 25G 以太网对端要几百毫秒，从对象存储要几秒。而重算这 0.5 GiB 对应的 4096 token 预填充，可能是几百毫秒。这三个数字放在一起，「值不值得卸载」才有答案。

{{fig:kv-offload-path-ladder|KV 搬运经过的每一级：HBM 8 TB/s、NVLink-C2C 900 GB/s、PCIe Gen5 x16 单向 64 GB/s、40/800G 网卡 50/100 GB/s、NVMe Gen5 14 GB/s、对象存储约 0.1 GB/s。}}

## vLLM 的实现：一个连接器，三层介质

vLLM 把 KV 卸载做在 `vllm/v1/kv_offload/` 与新版的 `OffloadingConnector` 里。配置入口在 `vllm/config/cache.py`：

- `kv_offloading_size`（float | None，单位 GiB）：卸载缓冲大小；TP > 1 时是所有 TP rank 的合计。默认 None，即不启用。
- `kv_offloading_backend`：`"native"` 或 `"lmcache"`，默认 native。

`vllm/config/vllm.py` 的 `_post_init_kv_transfer_config` 在设置了 `kv_offloading_size` 时把它落到 `KVTransferConfig`：native 且未设置环境变量 `VLLM_USE_SIMPLE_KV_OFFLOAD` 时，连接器选 `OffloadingConnector`，并把 `cpu_bytes_to_use = size × 2^30` 写进 extra config；若该环境变量为真，则选 `SimpleCPUOffloadConnector`；选 lmcache 则用 `LMCacheMPConnector`（默认连 `tcp://localhost:5555` 的独立进程）。最后 `kv_role` 统一设为 `kv_both`。

{{fig:kv-offload-path-arch|vLLM 的 KV 卸载分层：core 只认识连接器接口；OffloadingConnector 管调度与事件；OffloadingSpec 造出 Manager 与 Worker；CPU 主层是所有读写的入口；二级层只能经主层搬数据；FS 直通路径可以绕过 CPU 暂存。}}

架构文档（`vllm/v1/kv_offload/ARCHITECTURE.md`）给的边界很值得读：

- **core 不认识卸载**：Scheduler、KVCacheManager、BlockPool 只管准入、GPU 块分配、前缀缓存与请求生命周期，看不到 tier、容量与 offload key。
- **Manager 不碰显存**：`OffloadingManager` 处理 key 的生命周期、引用计数、lookup/commit/prepare；`CachePolicy` 只做淘汰决策。
- **只有 Worker 碰设备内存**：`OffloadingWorker` 执行异步搬运；二级层（secondary tier）不允许直接访问 GPU，只能经 CPU 主层中转。
- **FS 直通**：`FSOffloadingSpec` 让 KV 直接在显存与文件之间搬，不经过 CPU 暂存；`fs_backend` 默认 `"gds"`（NVIDIA cuFile），也可选 `"hipfile"`（AMD）。
- **二级层的种类**：`vllm/v1/kv_offload/tiering/` 下注册了 `fs`、`obj`、`p2p`、`nixl`、`kvcr` 等类型；`TieringOffloadingSpec` 的配置里有 `cpu_bytes_to_use`、`eviction_policy`（默认 `lru`，也支持 `arc`）、`secondary_tiers` 列表。

## 一次请求的卸载与回填：六个动作

{{fig:kv-offload-path-request|一次请求经过卸载连接器的六个动作：建状态、查命中、建回填任务、打包元数据、预取/回填、完成后上报；store trigger 决定什么时候存。}}

1. `add_request` → `on_new_request` 建每请求状态，并调用 `manager.on_new_request`。
2. `get_num_new_matched_tokens` → 连接器 lookup，命中则 `commit_hits`；**调度器只拿到「命中多少 token」，看不到存储细节**。
3. `allocate_slots` 之后 → `prepare_load`，生成「目标块 id」的 load spec。
4. `build_connector_meta` 打包 load/store 任务，并调用 `manager.on_schedule_end`。
5. 模型执行前 `pre_forward` 绑定元数据并调用 `start_load_kv`：同步 load 与当前步一起完成，异步 load 则让请求等 `finished_recving`。被抢占时 `handle_preemptions` 先提交必须完成的 store 并对完成做 fence。
6. 完成事件经 `update_connector_output`、`manager.on_step_end` 回收，事件与统计从连接器里取。

**什么时候存**由 store trigger 决定：`ON_COMPUTE`（算完的块入队）、`ON_HANDOFF`（交接给别的实例）、`ON_PREEMPTION`（被抢占、块要被复用之前必须完成）。架构文档还特别说明：连接器按 `kv_both` 运行，但它是一个「best-effort cache」——丢一次 store 只是未来少一次命中，所以不阻塞请求。

## 带宽瓶颈：回填 0.5 GiB 要多久

先算一份 KV 有多大。以 8B 模型（32 层、8 个 KV 头、头维 128、GQA、fp16）为例，每 token 每层 2（K/V）× 8 × 128 × 2 字节 = 4 KiB，32 层是 128 KiB；4096 token 就是 0.5 GiB。

```python
def kv_bytes(layers, kv_heads, head_dim, tokens, dtype_bytes=2):
    per_token = 2 * layers * kv_heads * head_dim * dtype_bytes
    return per_token, per_token * tokens

per_token, total = kv_bytes(32, 8, 128, 4096)
print(f"每 token KV: {per_token} 字节 = {per_token / 1024:.0f} KiB")
print(f"4096 token KV: {total / 1024**3:.2f} GiB")
print()
paths = [
    ("PCIe Gen5 回填主机内存（有效 40 GB/s）", 40.0),
    ("400G RDMA 回填远端（有效 35 GB/s）", 35.0),
    ("NVMe Gen5 带宽回填（有效 10 GB/s）", 10.0),
    ("25G 以太网回填（有效 2.5 GB/s）", 2.5),
    ("对象存储单流回填（0.1 GB/s）", 0.1),
]
gb = total / 1024**3
for name, bw in paths:
    print(f"{name}: {gb / bw * 1000:8.1f} ms")
print()
prefill_tok_s = 10000
print(f"重算 4096 token 的预填充（假设 {prefill_tok_s} tok/s）: {4096 / prefill_tok_s * 1000:.0f} ms")
```

```output
每 token KV: 131072 字节 = 128 KiB
4096 token KV: 0.50 GiB

PCIe Gen5 回填主机内存（有效 40 GB/s）:     12.5 ms
400G RDMA 回填远端（有效 35 GB/s）:     14.3 ms
NVMe Gen5 带宽回填（有效 10 GB/s）:     50.0 ms
25G 以太网回填（有效 2.5 GB/s）:    200.0 ms
对象存储单流回填（0.1 GB/s）:   5000.0 ms

重算 4096 token 的预填充（假设 10000 tok/s）: 410 ms
```

{{fig:kv-offload-path-when|回填 0.5 GiB 与重算 4096 token 预填充的对比：PCIe 主机内存（约 13 ms）与 400G RDMA（约 14 ms）比 25G 与对象存储快一个数量级，但收益来自「避免重算」与「跨请求命中」。}}

结论分两层：

- **单看一次回填**：主机内存与 RDMA 级（十几毫秒）通常值得；25G 以太网（约 200 ms）与重算（约 410 ms）比，快得有限；对象存储（秒级）基本只适合做离线缓存，不适合在请求路径上回填。
- **真正的收益来自复用**：一份前缀被 10 个请求共享时，回填一次 0.5 GiB 换来 10 次不重算；如果每个请求的前缀都不同（前缀复用率低），卸载只是在把重算换成搬运。

## 四种介质的对照表

| 介质 | 路径 | 带宽量级 | 典型用途 | 注意 |
| --- | --- | --- | --- | --- |
| 主机内存 | GPU ↔ pinned RAM，PCIe 或 NVLink-C2C | 64 GB/s（PCIe 5.0 x16 单向）到 900 GB/s | 抢占暂存、前缀缓存 | 容量受主机内存限制 |
| 本地 NVMe | GPU ↔ 文件，GDS / hipFile 直写 | 约 14 GB/s 每盘 | 大容量前缀缓存、落盘 | 需要 cuFile/hipFile 与兼容文件系统 |
| 远端内存 | 经 RDMA（NIXL、Mooncake、LMCache） | 50 GB/s（400G）到 100 GB/s（800G） | 多实例共享 KV 池、PD 传输 | 依赖集群已有 RDMA 与连接器 |
| 对象存储 | 经 NIXL OBJ 等 | 单流约 0.1 GB/s | 离线缓存、冷数据 | 首个字节延迟高，不适合请求路径 |

## PD 分离与共享 KV 池不是一回事

PD 分离把一次请求的预填充与解码拆到两个实例，KV 必须从预填充实例传到解码实例（NIXL、Mooncake、LMCache 等连接器）；共享 KV 池（Mooncake Store、LMCache）则让多实例共用一个更大容量的 KV 缓存，靠前缀哈希命中。前者的带宽需求集中在「一次传输」，后者集中在「命中率与容量」。vLLM 的 `kv_connector/v1` 目录里同时提供了 nixl、mooncake、lmcache、moriio、hf3fs、flexkv、multi_connector 等连接器，选哪个取决于集群里已经有什么传输层。

## 什么场景值得卸载

1. **长系统提示 / RAG 共享上下文**：同一份前缀被多请求命中，卸载到主机内存或远端池（Mooncake Store、LMCache）能显著提命中率。
2. **抢占频繁**：显存紧张时，把被抢占请求的 KV 暂存到主机内存或 SSD，比直接丢掉再重算便宜。
3. **多轮 Agent**：每轮只追加少量 token，历史 KV 复用率高；卸载让更大并发共享显存。
4. **PD 分离**：预填充与解码跨实例，KV 必须经 NIXL / Mooncake 这类连接器传一次——这属于「必传」，不是「可选卸载」。

**不该用的场景**：短提示词、前缀复用率低、只有 25G 网络、或者重算比回填还便宜（预填充算力富余时）。另外，卸载是异步的，它会和计算争抢 PCIe 与 DMA 通道；在高负载下，卸载本身也会拖慢解码。

## 迭代改进点：从「简单 CPU 卸载」到分层与远端

- **第一代：SimpleCPUOffloadConnector**（`vllm/v1/simple_kv_offload/`，host_buffer + disk_backend + cuda_mem_ops）：主机内存 buffer 与一个可选的磁盘后端，够用但能力有限。
- **第二代：CPU 主层 + LRU/ARC**（`kv_offload/cpu/`）：`OffloadingConnector` 统一调度，主层按块淘汰，支持共享 offload 区域（`shared_offload_region.py`），事件与统计可观测。
- **第三代：FS 直通（GDS / hipFile）**：KV 直接写文件，绕过 CPU 暂存，省一次拷贝与一份内存；代价是需要 cuFile 或 hipFile 驱动与兼容的文件系统。
- **第四代：分层（CPU 主层 + 二级层）**：`tiering/` 下 `fs / obj / p2p / nixl / kvcr` 作为二级层，主层做缓存、二级层做容量，支持提升（promotion）与背压。
- **跨实例共享**：Mooncake Store（2026-05 起被 vLLM 官方介绍）与 LMCache 把 KV 池化到多实例共享；Mooncake 的 README 称其架构让 Kimi 在满足 SLO 的前提下多处理 75% 请求，并在 2026 年接入 TensorRT-LLM、SGLang、LMDeploy 等。

## 卸载与抢占的配合

卸载不是调度器的替代品。显存紧张时，调度器仍会抢占请求、释放 KV 以后重算；卸载连接器做的是「在释放之前把 KV 存下来，下次命中时读回」。启用之后，被抢占请求的 KV 有机会从 offload store 恢复，但恢复要等 transfer 完成；如果 offload store 的带宽或容量太小、命中率低，收益会被回填延迟吃掉。所以实践上先看两个指标——命中长度（多少 token 来自 offload）与回填耗时——再决定加内存还是加盘。

## 常见误区

1. **把卸载当成「省显存」的免费午餐**：显存省了，换来的是 PCIe/DMA 争用与回填延迟；复用率低时总吞吐反而下降。
2. **忽略回填路径**：卸载容易（写），回填难（要在请求到达时读回）；评估时要看回填带宽而不是写带宽。
3. **把二级层当直通显存**：按架构约束，二级层只能经 CPU 主层中转；只有 FS 直通（GDS/hipFile）才真正绕开 CPU。
4. **忽略块哈希与布局一致性**：文档写明「实例只有在模型、dtype 与并行布局一致时才共享 KV」；改 TP 或 dtype 会让共享失效。

## 接下一页

存储与数据通路这一组到这里结束。往前一步是 [模型文件怎么加载]({{base}}/project/ai-servers/storage-io/) 的存储选型，再往前是[权重加载路径]({{base}}/project/ai-servers/checkpoint-loading/)。想看 KV 卸载在更大系统里的位置（PD 分离、KV 池化），回到推理专题的 [PD 分离概览]({{base}}/project/llm-inference/pd-why/) 与 [KV 进阶]({{base}}/project/llm-inference/kv-advanced/)。

---

**来源与核对**：vLLM 行为来自仓库源码与文档：`vllm/v1/kv_offload/ARCHITECTURE.md`、`vllm/config/cache.py`（`kv_offloading_size` / `kv_offloading_backend`）、`vllm/config/vllm.py`（`_post_init_kv_transfer_config`）、`vllm/v1/kv_offload/factory.py`（CPUOffloadingSpec / TieringOffloadingSpec / FSOffloadingSpec 注册）、`fs/factory.py`（fs_backend 默认 gds，可选 hipfile）、`tiering/spec.py`（cpu_bytes_to_use / eviction_policy / secondary_tiers）、`offloading_connector.py`，版本 vLLM main @ 2bf3418（2026-12-23）。Mooncake 的 75% 请求提升与集成列表来自 Mooncake README（0.3.12.post1 @ f12044d）。带宽、延迟与「10k tok/s 预填充」为量级估计与算例假设，不是实测值。
