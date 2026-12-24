---
title: 宿主 CPU 与主机内存：为什么显存不够要借内存
summary: 显存不够时可以把权重或 KV 放进主机内存，但这条借来的容量要跨 PCIe 取用：主机内存比显存慢约 8 倍，PCIe 又比主机内存慢约 10 倍；每卸 1 GB 权重，每步解码多花约 25 ms。
points:
  - 权重加载、预处理与采样在 CPU 上的位置
  - 主机内存带宽与容量
  - 显存不足时的卸载路径
src: "[vLLM 卸载配置源码](https://github.com/vllm-project/vllm/blob/main/vllm/config/offload.py) · [vLLM 卸载基类](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/offloader/base.py) · [vLLM KV 卸载到 CPU](https://github.com/vllm-project/vllm/blob/main/vllm/v1/kv_offload/cpu/spec.py) · [vLLM-Ascend NPU KV 卸载](https://github.com/vllm-project/vllm-ascend/blob/main/vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/cpu_npu.py) · [AMD EPYC 9184X 规格](https://www.amd.com/zh-cn/products/processors/server/epyc/4th-generation-9004-and-8004-series/amd-epyc-9184x.html) · [NVIDIA Grace CPU](https://www.nvidia.cn/data-center/grace-cpu-superchip/) · [NVIDIA DGX H100/H200 用户指南](https://docs.nvidia.com/dgx/dgxh100-user-guide/introduction-to-dgxh100.html)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [ai-servers/accelerator-card, ai-servers/server-anatomy, llm-inference/memory-ledger, ai-servers/edge-workstations, ai-servers/storage-io]
tags: [主机内存, CPU 卸载, KV 卸载, PCIe, 分词]
---

## 24 GB 的卡怎样放 26 GB 的模型

先看 vLLM 源码里对 `--cpu-offload-gb` 的官方说明（`vllm/config/offload.py`）：如果你有一张 24 GB 的 GPU 并把它设为 10，可以「虚拟地」认为你有了一张 34 GB 的 GPU，于是能加载一个 13B 模型（BF16 权重至少需要 26 GB 显存）。同页的 `vllm/entrypoints/llm.py` 把代价写在同一句里：**以每次前向都要做 CPU-GPU 数据传输为代价**。

「虚拟地」三个字是这一页的全部重点：借来的 10 GB 没有显存的带宽，它躺在一根比显存慢 76 倍的 PCIe 后面。这一页分三件事讲清楚：CPU 在推理里到底做哪些事、主机内存的带宽处在哪一档、显存不足时有哪些卸载路径以及它们的代价。

## CPU 在推理里做什么

{{fig:host-cpu-mem-cpu-role|一次请求里 CPU 与 GPU 的分工（示意）：CPU 在分词、调度发射、去分词三段出现在关键路径上，GPU 承担预填充与解码；采样本身也在 GPU。}}

按 vLLM V1 的实际布局，宿主 CPU 承担五类工作：

1. **分词（每请求一次）**。`vllm/v1/engine/input_processor.py` 持有 tokenizer，把文本变成 token id。它决定首字延迟里那一段几十微秒到毫秒级的固定开销，以 CPU 单核为主。
2. **去分词（每输出 token 一次）**。`vllm/v1/engine/output_processor.py` 里每个请求挂一个 `IncrementalDetokenizer`（`detokenizer.py`），把新采样出的 token 增量拼成文本再流式发走。单次很便宜，但它贴在每一个 token 的返回路径上。
3. **调度与内核发射**。EngineCore 在 CPU 上每步决定跑哪些请求、各给多少 token；worker 每步把算子发射到 GPU。步数一多，发射开销会累积成可观的每步延迟，CUDA graph 这类做法就是把这段发射固化下来（第 2 组展开）。
4. **权重加载**。`vllm/model_executor/model_loader/default_loader.py` 通过 safetensors 迭代器把权重从文件读进主机内存、再拷入显存；迭代器有单线程、多线程和 fastsafetensors 几种实现。文件已在页缓存里时读得最快，所以冷启动与热启动能差很多。
5. **卸载与换页时的搬运**。权重或 KV 放在主机内存时，CPU 侧或 DMA 引擎负责按需把它们搬上搬下——下一节就是这三条路。

明确一个容易搞错的点：**采样在 GPU 上**。vLLM 的采样实现位于 `vllm/v1/worker/gpu/sample/sampler.py`（含 `gumbel_sample`、`flashinfer_sample` 以及 penalties、bad words、logit bias 等状态）。CPU 只在采样之后拿到 token id，不参与 logits 计算。

## 主机内存：容量大，带宽低一档

主机内存的带宽算法和显存一样：**通道数 × 每通道位宽 × 速率**。DDR5 每通道 64 bit（8 字节），于是：

- 单路 8 通道 DDR5-4800：8 × 8 B × 4.8 GT/s ≈ 307 GB/s；双路约 614 GB/s（按 Xeon 8480C 规格页的 8 通道推算）；
- 单路 12 通道 DDR5-4800：460.8 GB/s（AMD EPYC 9184X 规格页直接给出）；
- NVIDIA Grace：72 个 Neoverse V2 核心，LPDDR5X 最高 500 GB/s；两颗 Grace 组成的 Grace 超级芯片 144 核、最高 1 TB/s，芯片间 NVLink-C2C 900 GB/s（NVIDIA Grace 页面）。

容量上，DGX H100/H200 是 32 条 DIMM 共 2 TB（用户指南），DGX B200 同样 2 TB、可扩到 4 TB。对比一台 8 卡 H200 的 1.1 TB 显存：主机内存容量约为显存的 1.8 倍，但带宽只有显存的 1/7.8。

{{fig:host-cpu-mem-bandwidth-ladder|主机内存在层级里的位置（对数刻度）：双路 DDR5 约 614 GB/s，比 HBM3e 的 4.8 TB/s 慢约 8 倍，比 PCIe 5.0 x16 单向下行快约 10 倍。}}

注意 Grace 这条线：LPDDR5X 的 500 GB/s 低于双路 DDR5，但 Grace 与 Blackwell 之间用 NVLink-C2C 以 900 GB/s 相连，是 PCIe 5.0 的 14 倍。这就是 GB200 把 CPU 与 GPU 做成「超级芯片」的原因——让主机内存到显存这一段不再走 PCIe，CPU 与 GPU 还能共享统一地址空间。

## 显存不足时的三条卸载路径

{{fig:host-cpu-mem-offload-paths|三条借内存的路径：① UVA 零拷贝读权重；② 按层分组的异步预取；③ KV cache 块级换入换出。}}

### ① 权重 UVA：`--cpu-offload-gb`

`vllm/config/offload.py` 里的 `UVAOffloadConfig` 写得很直接：使用 CPU pinned 内存的零拷贝访问，实现简单，但要求快的 CPU-GPU 互连——模型的一部分会在每一次前向里从 CPU 内存搬到 GPU。它靠统一虚拟地址（UVA）让 GPU 直接跨 PCIe 读 pinned 页，好处是不用显式发起拷贝、代码改动最小；坏处是每次读都要跨 PCIe，且访问是细粒度的，有效带宽比整块拷贝更低。

### ② 权重预取：按层分组的异步 H2D

同一个文件里的 `PrefetchOffloadConfig` 是第二代方案，思路是「把搬运提前，用计算盖住」：

- `offload_group_size = N`：每 N 层分一组；
- `offload_num_in_group = k`：每组卸掉最后 k 层（源码注释的例子：`group_size=8, num_in_group=2` 会卸第 6、7、14、15、22、23……层）；
- `offload_prefetch_step`：提前几步发起预取（默认 1；调大能隐藏更多延迟，但要多占显存做缓冲）；
- `offload_params`：按参数名段选择性卸载，例如 MoE 的专家权重 `w13_weight` / `w2_weight`。

后端选择在 `OffloadConfig` 里：`offload_backend = "auto"` 时，设了 `offload_group_size > 0` 就走 prefetch，设了 `cpu_offload_gb > 0` 就走 uva，两者都设会警告并优先 prefetch。GPU worker 在初始化时调用 `create_offloader(...)`（`vllm/v1/worker/gpu/model_runner.py:413`）。`vllm/model_executor/offloader/base.py` 的 `should_pin_memory()` 还有个细节：统一内存机型（如 GH200）上 pinned 内存会挤占 GPU 显存，可用环境变量 `VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY` 关掉。

### ③ KV cache 卸载到主机内存

KV 卸载与权重卸载是两本账。vLLM 的 CPU 卸载层在 `vllm/v1/kv_offload/cpu/`：`spec.py` 定义 `CPUOffloadingSpec`，支持 `cpu_bytes_to_use`、`store_threshold`、`async_init`、`eviction_policy` 等额外配置项；`manager.py` 是 `CPUOffloadingManager` 做块级生命周期管理；`worker.py` 是平台无关的拷贝队列与规划。主机侧缓冲在 `vllm/v1/simple_kv_offload/host_buffer.py`：用 `mmap` 申请匿名内存，可选 2 MB / 1 GB 的 HugeTLB 大页，并调用 `MADV_DONTFORK`、排除 core dump，避免 fork 与转储把大页拖慢。`spec.py` 里还暴露了 `CPU_CACHE_USAGE_PERC` 指标：pinned 占用长期偏高就意味着传输会因容量不足被丢弃——这是运维要盯的信号。

昇腾侧走的是同一套接口下的 NPU 实现：`vllm_ascend/distributed/kv_transfer/kv_pool/kv_offload/native/cpu_npu.py` 的 `NPUOffloadingWorker`（源码注释：由昇腾批量 DMA 支撑的原生 CPU 卸载 worker）用 NPU 的 DMA 流按块搬运；MoE 专家卸载在 `vllm_ascend/distributed/expert_transfer/expert_offload_config.py`，它要求 `top_k <= num_device_experts < num_experts`，即只把一部分不那么热的专家放到主机内存。

## 代价：可复算的一笔账

把 8B 模型（bf16，权重约 15 GB）放在一张 H200 上：权重全在显存时，每 token 读 15 GB / 4.8 TB/s ≈ 3.1 ms；一旦有部分权重放在主机内存，每步就要额外跨一次 PCIe。

```python
HBM = 4.8e12
PCIE5_PEAK = 32e9 * 16 * 128 / 130 / 8   # PCIe 5.0 x16 单向峰值约 63 GB/s
eff = 0.635                               # 有效带宽按峰值的约 64% 估（量级）
PCIE5_EFF = PCIE5_PEAK * eff

def ddr5_bw(channels, mt_s=4800):
    return channels * 8 * mt_s * 1e6  # 通道 × 8 字节 × (mt_s × 1e6) 次/秒

print(f"DDR5-4800：单通道 {ddr5_bw(1)/1e9:.1f} GB/s，8 通道 {ddr5_bw(8)/1e9:.1f} GB/s，12 通道 {ddr5_bw(12)/1e9:.1f} GB/s")
print(f"双路 8 通道：{2*ddr5_bw(8)/1e9:.1f} GB/s")
print(f"PCIe 5.0 x16 单向峰值 {PCIE5_PEAK/1e9:.1f} GB/s，按 {eff:.0%} 有效 → {PCIE5_EFF/1e9:.1f} GB/s")
print(f"每 GB 卸载权重每步的搬运时间：{1e9/PCIE5_EFF*1e3:.1f} ms")

W = 15e9  # 8B bf16 权重
base = W / HBM
print(f"权重全在 HBM：每 token {base*1e3:.1f} ms → 上限 {1/base:.0f} tok/s")
for off_gb in (4, 8, 15):
    t = (W - off_gb * 1e9) / HBM + off_gb * 1e9 / PCIE5_EFF
    print(f"卸载 {off_gb:2d} GB：每 token {t*1e3:6.1f} ms → 上限 {1/t:6.1f} tok/s")
```

```output
DDR5-4800：单通道 38.4 GB/s，8 通道 307.2 GB/s，12 通道 460.8 GB/s
双路 8 通道：614.4 GB/s
PCIe 5.0 x16 单向峰值 63.0 GB/s，按 64% 有效 → 40.0 GB/s
每 GB 卸载权重每步的搬运时间：25.0 ms
权重全在 HBM：每 token 3.1 ms → 上限 320 tok/s
卸载  4 GB：每 token  102.3 ms → 上限    9.8 tok/s
卸载  8 GB：每 token  201.4 ms → 上限    5.0 tok/s
卸载 15 GB：每 token  374.9 ms → 上限    2.7 tok/s
```

结果很刺眼：卸 4 GB 让每 token 从 3.1 ms 变成约 100 ms，解码上限从 320 tok/s 掉到 10 tok/s 以下；每多卸 1 GB 就多约 25 ms。**预取能救多少？** 解码时一层的计算时间在微秒到几十微秒量级（量级估计），而搬 1 GB 过 PCIe 要 25 ms——差了三四个数量级，异步预取只能盖住很小一部分。它真正有用的场景是预填充（一次前向里有大量计算，搬运可以和计算重叠）和只卸少量层。

{{fig:host-cpu-mem-offload-cost|每 token 时间：权重全在 HBM 约 3 ms；卸 4 GB 到内存后即使按有效 40 GB/s 也要 100 ms，比 HBM 慢两个数量级。}}

所以工程上的顺序通常是：**先量化**（15 GB → int8 8 GB → int4 4 GB，仍全在显存，不用卸载）→ 换显存更大的卡 → 最后才考虑卸载。这条顺序没有任何调度技巧能绕过去。

## 什么时候该用，什么时候不该

**该用**：

- 模型只超显存一点点（例如超出 10%–20%），少量卸载加预取就能跑起来；
- MoE 模型专家多、激活稀疏，按 `offload_params` 只卸冷专家，热专家留在显存；
- 多轮会话、共享长前缀的在线服务，把 KV 卸到主机内存做前缀缓存，换入换出走块级调度而不是逐 token；
- GB200 这类 NVLink-C2C 900 GB/s 的统一内存机型，主机内存到显存的距离比 PCIe 近得多。

**不该用**：

- 高 QPS 在线解码——权重每步跨 PCIe，TPOT 直接崩；
- 主机内存已被其他进程或页缓存占满——pin 不住就抖动，甚至被 OOM；
- 老平台（PCIe 4.0 x16 单向只有约 32 GB/s），卸载代价再翻倍。

**运维要盯的指标**：PCIe 收发吞吐、主机内存可用量与 page cache、CPU 单核使用率（分词与调度）、`CPU_CACHE_USAGE_PERC` 与未命中率。这些指标怎么对上服务指标，在[监控与告警]({{base}}/project/ai-servers/monitoring/) 一页展开。

<details class="deep" markdown="1">
<summary>统一内存机型（Grace Hopper / GB200）改变了什么</summary>

NVIDIA 的 Grace 超级芯片把 CPU 与 GPU 通过 NVLink-C2C（900 GB/s）连起来，主机侧 LPDDR5X 与 GPU 侧 HBM 在同一个地址空间里可见。对「借内存」有两件事变了：通道从 PCIe 5.0 的 63 GB/s 变成 900 GB/s，搬移代价缩小到约 1/14；同时 pinned 内存策略要调整——源码注释明确说统一内存系统上 pinned 页会挤占 GPU 显存，可以关掉 pin。但它仍然不是显存：LPDDR5X 最高 500 GB/s 与 HBM 3e 的 4.8 TB/s 差约 10 倍，把权重放主机内存依然要付带宽代价。

</details>

## 常见误区

1. **把「虚拟显存」当真实显存**。24 GB + 10 GB = 34 GB 只是容量视角，带宽仍是那张 24 GB 卡的显存带宽加一根 PCIe。
2. **把 KV 卸载当扩容**。解码每步要读全部 KV，频繁换页会让每步都要等 PCIe；KV 卸载的收益在前缀复用与预填充，而不是逐 token 读。
3. **忽略 pinned 内存的两面性**。UVA 与预取都要求把主机内存 pin 住，不可换出，容量要预留够；统一内存机型上还会挤占显存。
4. **在 CPU 上做采样/后处理**。vLLM 的采样与坏词表、logit bias 状态都在 GPU 路径里；把逻辑塞回 CPU 只会拖慢每步。

## 下一步

理解了「借内存」的代价，再看这些功率都变成了什么：[供电与散热]({{base}}/project/ai-servers/power-cooling/) 从单卡 0.4 kW 算到单柜 120 kW。
