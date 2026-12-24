---
title: 图模式与显存管理
summary: 昇腾的图模式分两段：编译期用 npugraph_ex 在 FX 图上做融合，运行期用 ACLGraph（torch.npu.NPUGraph）按 batch descriptor 捕获与回放；上游决定模式与分桶，vllm-ascend 提供 ACLGraphWrapper 与 attention 参数刷新。显存一侧的关键事实是 KV 容量靠 profile 量出来、块大小固定 128、图池与捕获缓冲要预先扣掉——图开不开与 KV 装得下装不下是同一笔账。
points:
  - 图模式解决什么：消除逐算子下发开销
  - 动态形状与分桶
  - 显存池与碎片控制
src: "[ACL Graph 设计文档](https://docs.vllm.ai/projects/ascend/en/latest/developer_guide/Design_Documents/ACL_Graph.html) · [vllm-ascend 图模式指南](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/graph_mode.html) · [vLLM CUDA Graphs 设计](https://docs.vllm.ai/en/latest/design/cuda_graphs/) · [vllm-ascend 源码](https://github.com/vllm-project/vllm-ascend)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/ascend-attention, llm-inference/memory-ledger, llm-inference/paged-attention, llm-inference/vllm-arch, llm-inference/ascend-tuning, llm-inference/ascend-quant]
tags: [昇腾, ACLGraph, npugraph_ex, 图模式, 显存, 分桶, KV cache]
---

## 场景：先别急着开图，先看显存够不够

一个 8B 模型在 64 GiB 卡上启动，默认就会开图模式（`cudagraph_mode` 不为 `NONE` 时，ACLGraph 自动启用，不用手配）。第一次启动的人常常遇到两个相反的问题：不开图，解码每步慢两三成；开了图，KV cache 容量少了几个 GiB，并发直接掉一档。

这两个问题其实是一笔账：图池（graph pool）、捕获的输入输出缓冲、为分桶准备的各种尺寸，全部要从同一块显存预算里扣，而这块预算原本是要给 KV cache 的。这一页把图模式的两段机制和这笔账一起算。

## 为什么非要图：逐算子下发的开销

{{fig:ascend-graph-why|上图是逐算子下发：host 一段段发、设备一段段等；下图是图回放：host 发一次，设备连续跑。省掉的是中间那些空隙。}}

decode 一步的计算量不大，但算子很多：每层有注意力的 QKV 投影、RoPE、KV 写回、注意力、输出投影、MLP 三个矩阵乘、norm、残差，一共十几到二十个；32 层就是几百个算子。每个算子都要经过 Python → torch_npu → aclnn 的封装，最后由 host 提交到设备队列。

用一个最简单的量级估算：

```python
for layers in (32, 61):
    for ops in (12, 20):
        n = layers * ops
        print(f"{layers:2d} 层 × {ops:2d} 算子 = {n:4d} 次下发，按 8 µs/次 → {n * 8 / 1000:5.2f} ms")
```

```output
32 层 × 12 算子 =  384 次下发，按 8 µs/次 →  3.07 ms
32 层 × 20 算子 =  640 次下发，按 8 µs/次 →  5.12 ms
61 层 × 12 算子 =  732 次下发，按 8 µs/次 →  5.86 ms
61 层 × 20 算子 = 1220 次下发，按 8 µs/次 →  9.76 ms
```

**四件事**：**解决什么问题**——把「几百次下发」压成「一次录制、每次回放一次提交」；**怎么实现**——ACLGraph 用 `torch.npu.NPUGraph` 把一段计算录成图，回放时直接提交整图；**代价**——形状必须固定（所以要分桶 + padding）、要预留图池、捕获本身有启动时间；**什么时候不该用**——形状发散（变长输入、频繁变化的 batch）、启动时间敏感（短生命周期任务）、或显存已经吃紧到 KV 装不下时，`enforce_eager=True` 更划算。

这句估算里的两个数（每次下发 8 µs、每层 12–20 个算子）都是**量级估计**，不是测出来的；真实的 host 开销取决于 Python 层封装、aclnn 参数检查与设备队列深度。它只用来判断「值不值得开图」：如果算出 2–5 ms、而一步 decode 只有 20 ms，那必须有图。

## 分工：上游决定模式，昇腾负责录与放

这个边界值得先划清，否则读源码会找不到「分桶逻辑在哪」：

- **上游 vLLM 负责**：什么时候用图（`CUDAGraphMode` 的 `NONE / PIECEWISE / FULL / FULL_DECODE_ONLY / FULL_AND_PIECEWISE`）、按 `BatchDescriptor` 派发、捕获尺寸的桶、padding 策略、全图与分段图的语义。`docs/source/developer_guide/Design_Documents/ACL_Graph.md` 开头就把这些排除在本文档之外，理由是「上游已经定义」。
- **vllm-ascend 负责**：`NPUPlatform.get_static_graph_wrapper_cls()` 返回 `vllm_ascend.compilation.acl_graph.ACLGraphWrapper`；由它读 forward context 里的 `runtime_mode` 与 `batch_descriptor`，决定「直接跑 eager / 捕获 / 回放」；再加上平台侧的模式归一化、捕获尺寸裁剪、以及注意力后端的参数刷新。

所以 `vllm_ascend/compilation/acl_graph.py` 只有 300 行，但它是整条图路径的枢轴：`ACLGraphWrapper.__call__()` 的逻辑可以逐条对上源码——

1. 没有 forward context（独立模块被调用）→ 直接跑 `self.runnable`；
2. `aclgraph_runtime_mode == NONE` 或与自己的 `runtime_mode` 不一致 → 直接跑（嵌套不同模式的 wrapper 靠这条分流）；
3. 当前 `batch_descriptor` 没有 entry → 建 entry，`with torch.npu.graph(aclgraph, pool=self.graph_pool)` 捕获；
4. 已有 entry → 回放（`entry.aclgraph.replay()` 或走带任务刷新的 `_updatable_graph_replay()`）。

## 编译期：npugraph_ex、static kernel 与 breakable graph

图模式的另一半在编译期。官方图模式指南给了现状：**ACLGraph（+ Npugraph_ex）是默认路径**（Npugraph_ex 自 v0.15.0rc1 起默认开启），**XliteGraph 是可选的替代路径**（v0.11.0 起，需另装 `xlite`）。而 `torch.compile` 的模型编译路径与所有 compiler fusion pass 已被标为 deprecated，计划下个版本移除。

- **Npugraph_ex**：编译期的 FX 图优化层，和 ACLGraph 配合——ACLGraph 负责运行期捕获回放，Npugraph_ex 在捕获前优化 FX 图。收益来自把多个算子融成一个核（官方举的例子是 `add + rms_norm → npu_add_rms_norm`），本质上还是减少核启动与搬运。
- **Static kernel 与 Super Kernel**：可选。静态核（`enable_static_kernel`）默认关；它开着且没显式设 `enable_super_kernel` 时，Super Kernel 跟着开；Super Kernel 不允许在静态核关闭时打开。它针对的是**编译后的核二进制**：把子核合成更大核并插入同步，以牺牲一部分覆盖率为代价减少调度等待。注意「不是所有算子都可融，不支持的算子会切断融合范围」，所以收益随模型与算子序列变化。
- **Breakable ACLGraph**：官方指南注明 GLM-5.3-Flash、DeepSeek V4、DeepSeek V4.1 Flash 默认用 Breakable ACLGraph，且**不再支持 torch.compile 的模型编译**；其他模型可用 `VLLM_USE_BREAKABLE_CUDAGRAPH=1`（实验性）在不开模型编译的前提下捕获回放。这条是迭代痕迹：从「编译+图」退到「只留图」，因为编译路径在融合收益与稳定性之间没站稳。
- **平台归一化**：`check_and_update_config` 会收窄请求的模式——encoder-decoder 模型请求全图时回退到 `PIECEWISE`（没开编译则 `NONE`）；`use_inductor` 被关掉；Xlite 全模式与 ACLGraph 全图有互斥。

## 运行期：覆盖哪些形状，全图回放怎么刷新参数

{{fig:ascend-graph-flow|一次 forward 的三种去向，以及 FULL 与 PIECEWISE 的差别：全图回放前必须先刷新 attention 的长度与块表。}}

**分桶**：图回放要求形状稳定，所以上游不尝试捕获所有形状，而是准备一组有限的 `cudagraph_capture_sizes`，把运行时批派到最近的桶；比最大桶还大就直接退回 eager。在昇腾上这组桶还可能被平台进一步裁剪（序列并行的过滤、运行时资源上限），`refresh` 之后由 `update_cudagraph_capture_sizes()` 写回配置并提醒「你的设置被覆盖了」。

**全图回放的参数刷新**是昇腾特有问题，也是 ACLGraph 文档的重点：上游文档不会告诉你「注意力算子在静态图里怎么更新长度」。做法是：

1. 捕获期，注意力后端记录每张图的任务句柄、事件、workspace 与需要刷新的张量/元数据的弱引用；
2. 回放前，`update_full_graph_params()` 调后端的 `update_graph_params()`；
3. 该实现在 update stream 上，用 `torch.npu.graph_task_update_begin(...)` / `end(...)` 包住底层注意力算子的启动；
4. 用 `torch.npu.ExternalEvent` 保证 host 侧更新与回放流之间的顺序。

{{fig:ascend-graph-replay|全图回放的排序：host 解析任务并刷新参数，update stream 写参数，replay stream 跑整图，两者靠 ExternalEvent 排序；顺序错了就是长度错位。}}

**为什么顺序这么要紧**（源码注释写得很直白）：在异步调度或多线程下，第 `i` 步的 host 侧事件登记可能先于第 `i-1` 步的图回放完成，于是第 `i-1` 步的回放会读到第 `i` 步的参数，或者第 `i` 步回放抢在自己的参数刷新之前——结果可能是算错、精度问题，甚至卡死。因此 `ACLGraphWrapper` 在 FULL 回放前会 `torch.npu.current_stream().synchronize()`（EAGLE 草稿那一支不需要这个屏障，代码里专门留了窄路径）；可选的 `enable_enpu` 改用 update stream 显式排序（`graph.update(...)` 与 `graph.replay()` 的先后顺序可切换）。调试模式下还会断言「回放时的输入张量地址与捕获时一致」，这条断言是排查「形状命中但数据没进来」的第一道防线。

**模式会被能力位再收窄一次**：官方图模式指南列了后端支持级别——`attention_v1` 是 `ALWAYS`（混合批也能图执行），`mla_v1`、`sfa_v1` 及其 CP 变体都是 `UNIFORM_BATCH`。所以「请求 FULL，最后生效的是 PIECEWISE 或 FULL_DECODE_ONLY」不是 bug，是兼容性检查做的降级。再叠上**模型级硬约束**：MLA 与图模式同时开时 `num_heads / num_kv_heads` 必须是 {32, 64, 128}（FAQ 13）。

**捕获失败最常见的原因**是运行时资源不够，典型报错是 `207008` + `Stream resources are insufficient` / `Insufficient_Stream_Resources`：官方给的处理顺序是升级 HDK/CANN、减少 `cudagraph_capture_sizes` 或 `max_cudagraph_capture_size`、偏解码的负载改用 `FULL` / `FULL_DECODE_ONLY`、仍不行就先关图确认问题出在捕获。旧的 HDK 还有另一种签名（`Alloc sq cq fail`），提示升到 25.5.1+。PIECEWISE 最容易触发，因为**捕获的图数量随模型深度增长**。

**XliteGraph** 是另一条路：按批的 token 数路由（默认 decode-only 的预算 `max_num_seqs × (1 + num_speculative_tokens)`，`full_mode` 时是 `max_num_batched_tokens`），预算以内的批交给 xlite 运行时，超出才回退 ACLGraph。v0.28.0 起路由依据从「注意力状态」改成「token 数」。官方态度很保守：把它看作替代路径而不是 drop-in 替换。

## 显存管理：KV 是量出来的，图池要先扣

{{fig:ascend-graph-memory|64 GiB 卡、0.92 预算下的一次分配示例：权重 14.9 GiB、激活与图池 8.0 GiB 先扣，剩下的 35.98 GiB 才是 KV，按 block=128 算约 2302 块。}}

启动期的顺序与上游一致：`NPUWorker.determine_available_memory()` 先跑一次 `profile_run()`（假输入前向）测峰值，再把 `requested_memory`（`gpu_memory_utilization` 比例 × 总显存）减去非 KV 部分，得到 KV 预算；随后把预算换算成块数。昇腾在中间多了一步 `_scale_kv_cache_memory_for_multi_group()`——多组 cache（混合 Attention + Mamba 等）要按组重算，不能简单整除。图捕获又在这个之后（`compile_or_warm_up_model()`），所以**图池占用与 KV 容量互相挤**，想同时要「图大」和「并发高」是不可能的。用 `--kv-cache-memory` 显式指定 KV 字节数时，源码会明确提示「这会跳过显存 profiling，且不遵守 `gpu_memory_utilization`」。

```python
GIB = 1024 ** 3
total, util = 64 * GIB, 0.92            # 64 GiB 卡，默认利用率上限
weights = 14.9 * GIB                    # 8B 模型 FP16 权重（含余量的量级）
other = 8.0 * GIB                       # 峰值激活 + 工作区 + 图池（示例）
kv = total * util - weights - other
layers, kv_heads, head_dim, elem, block = 32, 8, 128, 2, 128
per_block = 2 * layers * kv_heads * head_dim * block * elem
blocks = int(kv // per_block)
print(f"KV 预算 {kv / GIB:.2f} GiB，每块 {per_block / 1024 ** 2:.0f} MiB → {blocks} 块")
print(f"token 容量 {blocks * block:,}（{blocks * block / 1024:.1f}K）")
print(f"若 block=64：{int(kv // (per_block // 2))} 块，token 容量相同")
```

```output
KV 预算 35.98 GiB，每块 16 MiB → 2302 块
token 容量 294,656（287.8K）
若 block=64：4605 块，token 容量相同
```

**碎片控制**有三条在手：`PYTORCH_NPU_ALLOC_CONF=expandable_segments:True`（官方调优文档给的虚拟内存分段方案，用来缓解频繁尺寸变化导致的碎片）、`max_split_size_mb`（限制大块被切分）、以及 vllm-ascend 自己的 `CaMemAllocator`（`device_allocator/camem.py`，实现 sleep mode：池内张量可被卸载/丢弃，平台用 `is_cumem_allocator_available()` 报可用）。**非连续 KV 视图**则是另一个方向的省：混合 Attention + Mamba 模型把二者放进同一个页对齐的池里，逻辑块用带 stride 的视图描述（页内有 padding，下一块起点按整页算），不把 padding 拷贝成密集张量——`docs/source/developer_guide/Design_Documents/non_contiguous_kv_cache.md` 里那个 48 元素 payload 落在 128 字节页上的例子，正是为了说明 stride 怎么算。

**图池本身也有节省手段**：`ACLGraphWrapper` 捕获时对后面的图关掉 `gc.collect` 与 `torch.npu.empty_cache`（注释：每层都 gc 会让捕获非常慢）；输出用 `weak_ref_tensors` 存弱引用，只为最后一张图保留强引用（这样前面图的输出能立刻释放）。

## 代价与什么时候不该开图

- **该开**：稳定 decode 负载（形状落桶）、并发高、模型层数多——这时省下的下发开销占比最高。
- **不该开或用不了**：形状发散且无法分桶（超长变长输入）、`KVPP` 这类只支持 eager / `PIECEWISE` 的特性组合、MLA 头数不满足 {32,64,128}、捕获时资源耗尽（`207008`）、或需要在启动几秒内就绪的任务。此时 `enforce_eager=True` / `cudagraph_mode="NONE"` 不是退步，是正确配置。
- **误差提醒**：图与非图两条路径的浮点累加顺序不同，输出可能有极小的数值差异；对比精度时必须两条路各自固定。

## 常见误区

1. **「图模式就是 CUDA Graph 换个名字」**——机制上确实同源，但昇腾多了一层：全图回放的 attention 参数刷新、`UNIFORM_BATCH` 的能力限制、捕获尺寸被平台裁剪。
2. **「开了图就自动更快」**——开销目标是 host 下发；如果瓶颈在带宽（batch=1 的解码），图能省下的比例有限，反而吃掉 KV 预算。
3. **「块大小可以随手改」**——内核块 128 由注意力后端声明，改它要同时改缓存布局与账本。
4. **「捕获失败多半是显存不够」**——最常见的是流资源（`207008`），先降桶再考虑显存。

下一步：图与显存决定了「怎么跑快」，但权重本身能不能装下、每一步读多少字节，取决于用什么精度——[昇腾量化路径]({{base}}/project/llm-inference/ascend-quant/)接着讲 W8A8、W4A8 与精度对齐。
