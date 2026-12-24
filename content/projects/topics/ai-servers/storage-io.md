---
title: 模型文件怎么加载：本地盘、并行文件系统与对象存储
summary: 冷启动读权重的速度由三类存储的带宽与延迟决定，而多节点同时加载会把读取量放大 N 倍；vLLM 的 prefetch、分片与页缓存释放，就是围绕这两件事设计的。
points:
  - 三类存储的带宽与延迟
  - 多机同时加载的放大效应
  - 缓存与预热策略
src: "[vLLM 权重加载源码](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/model_loader/weight_utils.py) · [vLLM LoadConfig](https://github.com/vllm-project/vllm/blob/main/vllm/config/load.py) · [DeepSeek 3FS 仓库](https://github.com/deepseek-ai/3FS) · [NVIDIA Magnum IO GPUDirect Storage](https://docs.nvidia.com/gpudirect-storage/)"
verified: 2026-12-23
updated: 2026-12-23
math: false
ran: Python 3.14
see_also: [ai-servers/checkpoint-loading, ai-servers/kv-offload-path, ai-servers/host-cpu-mem, llm-inference/vllm-arch]
tags: [存储, 3FS, 对象存储, 页缓存, 冷启动]
---

## 一个场景：8 个节点同时重启

集群里有 8 台推理节点，模型是 70B 的 FP16（权重约 140 GB）。每台都要把 140 GB 读一遍，一共 **1.12 TB**；如果共享的 NFS 只有 10 GB/s 的聚合带宽，光读权重就要 112 秒，还没算解析、拷卡与编译。反过来，如果权重就在本地 NVMe（8 盘 Gen5 约 80 GB/s），或者页缓存里已经有上一轮留下的副本，这几秒就能省下来。

这一页讲三件事：三类存储的带宽与延迟差多少、多机加载怎样放大、以及 vLLM 源码里已经内置了哪些对策。

{{fig:storage-io-tiers|三类存储的量级对比：本地盘胜在带宽与延迟，并行文件系统胜在共享与聚合，对象存储胜在容量与成本但延迟高。}}

## 三类存储：带宽与延迟的量级

| 存储 | 单客户端带宽（量级） | 首个字节延迟 | 共享范围 | 适合 |
| --- | --- | --- | --- | --- |
| 本地 NVMe | Gen4 约 7 GB/s，Gen5 约 14 GB/s 每盘 | 几十到几百微秒 | 单机 | 单机缓存、镜像层、KV 落盘 |
| 并行文件系统 | 受网卡限制：400G 约 50 GB/s、800G 约 100 GB/s | 百微秒到毫秒 | 全集群 | 多机同时读同一份权重 |
| 对象存储 | 单连接约 0.1 GB/s，并发 Range GET 可叠加 | 10–100 ms | 全集群/跨区 | 模型仓库、归档、跨区分发 |

并行文件系统值得看一个真实数字：DeepSeek 开源的 3FS 在 README 里给出的大规模读压测——180 个存储节点（每节点 2×200Gbps InfiniBand 网卡、16 块 14 TiB NVMe），500 多个客户端节点（各 1×200Gbps 网卡），聚合读带宽约 **6.6 TiB/s**。换算下来，180×16 块盘与 360 条 200G 链路被汇成了一个共享的读出口：单客户端仍受自己网卡限制，但整体出口可以很大。

!!! warning "这些数字是量级，不是承诺"
    微秒/毫秒、GB/s 都是量级估计。实际取决于盘的型号、RAID 与文件系统配置、网络协议（RDMA 与否）、以及是否有其他任务在抢。对象存储的单流带宽尤其看服务商与实例规格。

## 放大效应：N 个节点 × 一份模型

{{fig:storage-io-amplification|读取量的放大：1 个节点 0.14 TB，8 个节点 1.12 TB，64 个节点 8.96 TB；没有页缓存命中时，存储要真的读出这么多。}}

两条对策：**节点内共享一份页缓存**（同一台机器上的多个 rank 不必各读一遍），以及**跨节点分片或错峰**（每个 rank 只读自己要的张量，或把启动时间打散）。下面的代码把放大与读时间算一遍：

```python
model_gb = 140.0
for n in (1, 8, 64):
    total = model_gb * n
    print(f"{n:>2} 节点 × {model_gb:.0f} GB = {total:8.1f} GB = {total / 1000:.2f} TB")
print()
for name, bw in (("本地 8×NVMe Gen5", 80), ("节点 400G 网卡", 50), ("共享 NFS 10 GB/s", 10), ("对象存储单流", 0.1)):
    print(f"{name:<14} 读 140 GB: {model_gb / bw:8.1f} s")
print()
avail_ram_gib = 1024
print(f"自动 prefetch 门槛（90% 可用内存）: {0.9 * avail_ram_gib:.0f} GiB ≈ {0.9 * avail_ram_gib * 1.0737:.0f} GB")
```

```output
 1 节点 × 140 GB =    140.0 GB = 0.14 TB
 8 节点 × 140 GB =   1120.0 GB = 1.12 TB
64 节点 × 140 GB =   8960.0 GB = 8.96 TB

本地 8×NVMe Gen5 读 140 GB:      1.8 s
节点 400G 网卡     读 140 GB:      2.8 s
共享 NFS 10 GB/s 读 140 GB:     14.0 s
对象存储单流         读 140 GB:   1400.0 s

自动 prefetch 门槛（90% 可用内存）: 922 GiB ≈ 990 GB
```

第三段是 vLLM 的阈值：自动 prefetch 只在模型大小不超过可用内存 90% 时开启，否则会把主机内存吃爆。

## 源码佐证：vLLM 已经内置了什么

打开 `vllm/model_executor/model_loader/weight_utils.py`，`safetensors_weights_iterator` 把三类存储的差异写进了代码：

1. **识别网络文件系统**。`_get_fs_type(sorted_files)` 判断文件系统类型，`is_net_fs = fs_type in ("nfs", "nfs4", "lustre", "wekafs")`。
2. **自动 prefetch**。当 `safetensors_load_strategy` 为 None、文件系统是上述网络文件系统、且模型总大小 `total_bytes <= 90% × 可用内存` 时，`should_prefetch = True`，调用 `_prefetch_all_checkpoints`。这是一个后台线程，按块顺序读文件把页面灌进 OS 页缓存；并且它**按本机 rank 分摊文件**：`paths_to_prefetch = sorted_files[local_rank::local_world_size]`，因为页缓存是每节点共享的。
3. **惰性读（lazy）**。默认走 `safe_open(st_file, framework="pt")` 再逐张量 `get_tensor`，也就是 mmap + 按需读；`eager` 则把整份文件 `f.read()` 进内存再切张量，文档建议网络文件系统用 eager 避开随机读。
4. **读之前就跳过**。MoE 开启专家并行时，`local_expert_ids` 在读盘之前跳过不属于本 rank 的专家张量；`shuffle_safetensors_files` 让不同 rank 按自己的顺序读分片，减少同时争抢同一个文件。
5. **加载完释放页缓存**。`release_checkpoint_page_cache()` 对每个文件调用 `posix_fadvise(POSIX_FADV_DONTNEED)`，把干净的页缓存还给系统；`LoadConfig.release_weight_page_cache` 默认关闭，因为代价是下次启动冷读。

另外几种 loader 也是为存储路径准备的：

- `RunaiModelStreamerLoader`（`load_format=runai_streamer`）能直接从本地 FS、S3、GCS 或 Azure Blob **流式**读 safetensors，不必先下载整份；它还会按 checkpoint index 过滤掉不含所需张量的分片。
- `ShardedStateLoader`（`sharded_state`）读预先按 TP/PP 切好的分片，每个 worker 只读自己那一份，把 N 倍放大压成 1 倍。
- `IpcWeightCacheLoader`（`ipc_cache`）从一个本地常驻的权重缓存进程通过 CUDA IPC 映射已后处理的权重，用于反复重启引擎时跳过读盘与后处理。

{{fig:storage-io-path|模型文件到显存的路径与各处旋钮：对象存储直读（runai_streamer）、页缓存预热（prefetch）、按 rank 跳过与打乱、加载完释放页缓存。}}

## 缓存与预热策略

- **页缓存预热**（prefetch）：适合「模型 ≤ 90% 可用内存」的网络文件系统；一次性读盘换后续所有 rank 的命中。
- **预分片**（sharded_state）：把「每 rank 读全量再筛」变成「每 rank 只读自己那份」，既省 I/O 也省页缓存。
- **本地盘副本**：把权重提前拉到每节点 NVMe，冷启动就变成 80 GB/s 的本地读；代价是每节点 140 GB 的盘位。
- **常驻权重缓存**（ipc_cache / model_share）：前者跳过读盘与后处理，后者从对端引擎通过 RDMA 拷权重。
- **错峰与限速**：多节点同时拉起会打满存储出口；把启动分批、或在编排层做并发限制，往往比换存储便宜。

{{fig:storage-io-read-time|加载 140 GB 的复算：从本地 Gen5 阵列的 1.8 秒到对象存储单流的 1400 秒，带宽决定冷启动的量级。}}

## 评估一套存储的三道题

1. **出口带宽**：节点数 × 模型大小 ÷ 目标启动时间。8 台读 140 GB、想在 20 秒内完成，存储出口就要 56 GB/s 级；64 台就是 448 GB/s 级。
2. **首字节延迟**：分片越多、元数据操作越多，延迟越被放大。对象存储的 HEAD/GET 延迟在 10–100 ms 量级，打开上千个分片就是另一种账。
3. **并发元数据**：启动时打开几万个文件、列目录、比对 index；元数据服务扛不住时，带宽再大也起不来。

## 镜像与权重怎么分发

模型镜像通常分两处：容器镜像走 registry，权重走对象存储或共享文件系统。常见做法是「镜像里只放引擎与配置，权重单独拉取并缓存」，配合三层缓存：区域镜像仓库缓存、节点本地 NVMe 缓存、节点页缓存。从 Hugging Face 这类仓库首次下载权重时，单连接带宽往往有限，并发下载或提前拉到本地缓存是缩短冷启动最直接的办法（并发下载工具与实测数值不在本文范围，属量级估计）。

## 把出口带宽倒推出来

再算一个具体的账：64 个节点、每节点 8 卡、模型 140 GB。如果每个节点都冷读，总读出 8.96 TB；想在 60 秒内完成，存储出口需要 8.96 TB ÷ 60 s ≈ 150 GB/s。换成 3FS 这类聚合读 6.6 TiB/s 的系统，出口不再是瓶颈，瓶颈回到每节点 400G 网卡的 50 GB/s：每个节点读 140 GB 最少 2.8 秒，加排队与协议开销按 5 秒估。这就是为什么在「并行文件系统 + 400G 网卡」的组合里，先看单节点网卡带宽，再看存储聚合带宽。

对象存储的读放大还会变成费用放大：同一分片被 N 个节点各读一次，按请求计费时账单也乘 N。用区域缓存或 CDN 把热点复制到近端，是常见做法。

## 常见误区

1. **以为对象存储也能很快**：单连接约 0.1 GB/s 量级；要快必须并发 Range GET，或者先拉到本地/并行文件系统。
2. **忽略放大效应**：64 个节点同时读 140 GB 就是 8.96 TB；评估存储时按「节点数 × 模型大小 ÷ 预期启动时间」算出口带宽。
3. **页缓存被其它任务挤掉**：prefetch 灌进页缓存后，其他大内存任务可能把它挤出去；内存紧时先算余量。
4. **只优化读盘，不优化后面的步骤**：读盘只占冷启动的一部分；下一页会看到编译与图捕获可能是更大的尾巴。

## 接下一页

读完文件只是开始：[权重加载路径与首字节延迟]({{base}}/project/ai-servers/checkpoint-loading/) 把加载过程拆成六步，看时间真正花在哪。KV 落盘与远端存储走哪条路，见 [KV cache 卸载走哪条路]({{base}}/project/ai-servers/kv-offload-path/)。

---

**来源与核对**：vLLM 行为以仓库 `vllm/model_executor/model_loader/weight_utils.py`（`safetensors_weights_iterator`、`_prefetch_checkpoint`、`_prefetch_all_checkpoints`、`release_checkpoint_page_cache`）、`vllm/config/load.py`（LoadConfig 文档字符串）、`runai_streamer_loader.py`、`sharded_state_loader.py`、`ipc_weight_cache_loader.py` 为准（vLLM main @ 2bf3418，2026-12-23）；3FS 的 6.6 TiB/s 与集群配置来自 3FS README；存储带宽与延迟为量级估计（NVMe Gen4/Gen5 顺序读、400G/800G 网卡线速、S3 类单流带宽），未逐一实测。
