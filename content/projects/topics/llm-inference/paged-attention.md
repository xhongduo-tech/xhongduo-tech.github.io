---
title: PagedAttention：把 KV cache 当成虚拟内存
summary: KV cache 的长度事先不知道，按最长序列预留会浪费大半显存；PagedAttention 把显存切成固定大小的物理块，用一张每请求的块表拼接，让逻辑上连续的序列落在任意物理块上，代价是内核多一次间接寻址。
points:
  - 连续显存分配的浪费从哪来
  - 逻辑块与物理块、块表、按块寻址
  - 非连续 KV 上的注意力内核怎么写
  - 写时复制：共享前缀时什么时候才真拷贝
  - 换出与换入：显存不够时的两条退路
src: "论文 [PagedAttention (SOSP'23)](https://arxiv.org/abs/2309.06180) · 源码 [vllm/v1/core/block_pool.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/block_pool.py) · [vllm/v1/core/kv_cache_manager.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py) · [vllm/v1/attention/ops/triton_unified_attention.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/attention/ops/triton_unified_attention.py)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/attention-backends, llm-inference/memory-ledger, llm-inference/prefix-caching, llm-inference/scheduler, llm-inference/vllm-arch, llm-inference/llama-vs-vllm, llm-inference/ascend-graph, llm-inference/ascend-attention]
tags: [PagedAttention, KV cache, 块表, 写时复制, 换出, vLLM]
---

## 浪费从哪来：把 KV cache 想成操作系统里的内存

一个请求进来时，引擎并不知道它最终会生成多少 token。解码阶段每步多一个 token，KV cache 跟着涨一步。如果按「每个请求占一段连续显存」来管，工程上只剩两条路：

1. **按最长序列预留**：来一个请求就给它 `max_model_len` 那么大的连续显存。安全，但极端浪费。
2. **不够再扩**：检测到快写满时申请一段更大的、拷贝过去。看似省，但一旦显存里已经排了好几个请求的连续段，中间的空隙（外部碎片，external fragmentation）根本拼不出一个更大的连续段。

PagedAttention 的论文（Kwon 等，SOSP'23）摘要里给出的定位很克制：KV cache「很大且动态增缩，管理不当时会因碎片与重复拷贝被大量浪费」，它做的是**让 KV cache 的浪费接近零，并支持请求内与跨请求的 KV 共享**；论文报告的吞吐提升是同延迟下相对 FasterTransformer、Orca 的 2–4 倍。网上常流传的「现有系统浪费 60%–80% 显存」出自论文正文的观察，本页只逐字核对了摘要，这个百分比仍算「常见引用」（未逐字核对）。

{{fig:paged-attention-fragmentation|两种分法放在一起看。上半是连续分配：请求占住整段，用不到的部分先冻结；下半是按块分配：三个请求交错占块，只有每条的最后一个块有不足一块的尾巴。}}

分块之后仍然有浪费，但性质变了：

- **内部碎片只剩块尾**：若请求长度除以块长 `B` 的余数均匀分布，末块的空槽数就是 0 到 `B − 1`，平均为 `(B − 1) / 2`。长度总是整块的请求没有这项浪费。
- **预留浪费几乎消失**：块是「用到了才给」，不是「按最长长度先占」。
- **外部碎片只剩「单块级」**：因为分配单位就是块，任意空闲块都能满足任意新请求——这正是操作系统虚拟内存用分页解决碎片的那一招。

## 三个名词：逻辑块、物理块、块表

vLLM 的实现里（V1，2026-12-23 的 main）有三个对象，务必分清：

- **逻辑块**：请求视角的块号 `0, 1, 2, …`，第 `i` 个逻辑块装 token `[i·B, (i+1)·B)`，`B` 是块大小。默认 `B = 64`（`vllm/config/cache.py` 里的 `DEFAULT_BLOCK_SIZE`）。
- **物理块**：显存池里的一格，编号 `0 … num_gpu_blocks-1`。物理块总数在启动期由显存实测决定（见[架构总览]({{base}}/project/llm-inference/vllm-arch/)），之后不变。
- **块表**：每个请求一张一维整数数组，`块表[i]` = 装第 `i` 个逻辑块的物理块号。这就是操作系统页表的最小版本。

{{fig:paged-attention-block-table|块表把逻辑块映射到物理块。请求 A 的 L0 落在 P4：逻辑上相邻的块在显存里可以隔得很远，这是「非连续」的全部含义。}}

vLLM 的实现有两个细节值得注意：

- **块表在 worker 侧**。`BlockTables`（`vllm/v1/worker/gpu/block_table.py`）给每个 KV cache 组维护一张 `[max_num_reqs, max_num_blocks]` 的 int32 张量（`StagedWriteTensor`，写入先暂存再统一提交，避免每追加一块就同步一次主机到设备）。调度器只发「新分配了哪些块 id」，worker 用 `append_block_ids()` **追加**：块表是只增不改的。这一点在设计上被特别强调——`BlockHashToBlockMap` 的注释专门写了「不对重复块去重，就是为了保证已分配的块 id 不变，块表可以只追加」。
- **`null_block` 是 0 号块**。`BlockPool` 初始化时把 0 号块留作占位（`is_null=True`，不参与引用计数、永不缓存），滑动窗口跳过前缀、空洞位置都填它。它让「块表长度」与「序列长度」保持线性关系，内核不用处理变长表。

## 写 KV：slot mapping 是同一张表的另一种写法

注意力内核算完 K、V 之后要写回显存，写哪里由 `slot_mapping` 给出。只看从 0 编号、没有填充和滑动窗口的有效位置 `t`。设块长为 `B`，把物理块号与块内偏移合成一个槽号就得到

```text
slot_mapping(t) = block_table[t // B] * B + (t % B)
```

取 `B = 16`，块表为 `[4, 1]`。第 16 个 token 位于 `t = 15`，写到物理槽 `4 × 16 + 15 = 79`。第 17 个 token 位于 `t = 16`，查表后跳到 `1 × 16 + 0 = 16`。下一次写到槽 17。跨块时如果继续用上一个槽号加一，就会误写到槽 80。

算完之后，`reshape_and_cache` 一类的内核把每个 token 的 K、V 写到 `KV池[物理块, 槽]`。注意 KV 池的形状是 `[num_blocks, …]`：块是池里的一行，块内槽是行内的偏移。读和写共用同一套寻址，只是读的时候要回填「块内偏移不变、基址换了」这个事实。

## 读 KV：非连续 KV 上的注意力内核怎么写

这是 PagedAttention 真正花力气的地方。标准 FlashAttention 假设 K、V 是 `[seq, head, dim]` 的连续张量，可以直接按偏移切 tile；分页之后不行，`t` 位置的物理地址要先查表。做法是在 tile 循环里插一次间接 load：

{{fig:paged-attention-kernel|内核的两层寻址：外层查块表拿物理块号，内层按 `off % B` 取块内偏移。K/V 池本身不需要连续。}}

以 `vllm/v1/attention/ops/triton_unified_attention.py` 为例，tile 循环里对每个序列取一次块表偏移 `block_table_offset = seq_idx * block_table_stride`，然后：

```text
for j in tiles:
    seq_offset = j * TILE_SIZE + lane
    phys = block_table[block_table_offset + seq_offset // BLOCK_SIZE]
    K/V ← KV池[phys, (seq_offset % BLOCK_SIZE), head]
```

几个工程后果，值得说清楚：

- **多出来的一次 load**。每个 tile 一次 32 位读，通常命中 L2；相对 K/V 本身的数据量，这个开销很小，但它让「把 K/V 当连续张量」的工具（比如某些 cuBLAS 路径、某些后端）没法直接用，所以 vLLM 的注意力后端必须自己支持 `block_table` 参数。
- **块大小要能整除 tile**。源码里有静态断言（`BLOCK_SIZE % TILE_SIZE == 0`）：一个 tile 不能被块边界切开，否则一次 load 拿不到整块基址。这条约束把「块大小」和「内核 tile 大小」绑在了一起——这是 `block_size` 不能随便改的一个技术原因。
- **softmax 的在线累加不受影响**。分页只改变「去哪里取 K/V」，不改变 `FlashAttention` 分块在线 softmax 的数学；所以分块与分页是可以叠加的两件事。
- **实现已经换过一代**。`docs/design/paged_attention.md` 自己挂着 warning：早期那套专用 `csrc/attention/attention_kernels.cu` 内核是论文时代的实现，「已不再描述今天的代码」，文件也已从代码库里消失；今天分页由各注意力后端（Triton、FlashAttention、FlashInfer 等）各自实现，`vllm/v1/attention/ops/paged_attn.py` 只剩 KV 布局与写入的辅助函数。这是典型的迭代改进：**把「分页」从专用内核下沉为后端接口的一部分**，于是新内核可以一起享受前缀缓存，而不用各自复制一份寻址逻辑。

## 写时复制：共享前缀时什么时候才真拷贝

块表带来的第二个能力是共享：两条请求的前缀一样，就让它们的块表前几项指向同一批物理块。`KVCacheBlock` 有一个 `ref_cnt`，`touch()` 时加一、`free_blocks()` 时减一，减到零才回到空闲队列。

那什么时候必须拷贝？答案只有一句：**一条请求要往一个还被别人共享的块里写的时候**。这就是写时复制（copy-on-write，CoW）。

{{fig:paged-attention-cow|左：两条请求的第三块都指向块 4（ref_cnt = 2）。右：B 要写第三块，于是拷出一份私有块 9，之后只改自己那份。}}

这里有个 V1 与 V0 的重要差别，源码能直接对上：

- **常规 decode 路径不触发 CoW**。因为只有**满块**才会被哈希、进入共享（`cache_full_blocks()` 只在块满时登记哈希），而解码时新 token 永远写进一个新分配的块。所以 V1 的日常运行里，`ref_cnt > 1` 的情况主要来自前缀缓存命中，而命中后要写的那一块已经是满的、下一个 token 另起一块。
- **CoW 出现在「块内细粒度命中」的尾块上**。当哈希粒度小于块大小、或提示词尾部落在块中间时，请求会命中一个**未满的共享尾块**，并且接下来要就地写它。此时 `allocate_new_blocks()` 会先拿一个私有块：`_apply_cow()` 把请求块表里那一项换成私有块，把「源块、目标块」这一对记进 `_pending_cow_copies`，再由 worker 做一次 device copy。源码里还有一条断言：源块必须是「已物化」的（`is_block_unmaterialized` 为假），防止拷贝到还没写完的数据。
- **代价**：拷一个块（64 token 的 KV，8B 模型是 8 MiB）加一个额外物理块；拷贝完成前源块与目标块各多保持一个引用，不能被回收。V0 时期 CoW 更常见——分叉（`n > 1`、beam search）时多条序列共用块，任何一次 append 都可能触发拷贝（V0 代码已不在 main 中，这里作历史对照）。

## 显存不够时的两条退路：换出，还是重算

块池耗尽时，调度器不能凭空变出显存。历史上和现在共有三条路：

| 退路 | 做法 | 代价 | vLLM 里的位置 |
| --- | --- | --- | --- |
| 等 | 新请求不进批，等老请求结束 | 排队延迟 | 默认行为 |
| 重算 | 抢占一个运行中请求，丢块、`num_computed_tokens=0`、回 waiting 队头 | 重算 token 数 × 每 token 预填充时间 | V1 调度器默认 |
| 换出 / 换入 | 把块拷到 CPU 内存（或盘），要用时拷回来 | 块字节 ÷ 传输带宽；占用主机内存 | V0 有 swap；V1 在 `vllm/v1/kv_offload`、`vllm/v1/simple_kv_offload` 里以可选卸载存在 |

三者的账可以用代码算一遍。取一个 8192 token 的请求，KV 每 token 128 KiB（32 层、8 个 KV 头、头维 128、fp16），换出走 PCIe 约 25 GB/s（PCIe 4.0 x16 单向量级，规格值），重算按 8B 模型、`2 × P × N` FLOPs 估，A100 的 312 TFLOPS（fp16 稠密规格值）按 50% 有效率算：

```python
TOK = 2 * 32 * 8 * 128 * 2            # 每 token 128 KiB
seq, blk = 8192, 64
kv = seq * TOK
print(f"8192 token 的 KV = {kv / 1024**3:.2f} GiB（{kv // (TOK * blk)} 块 × {TOK * blk / 1024**2:.0f} MiB）")
bw = 25e9                             # 换出带宽 B/s（PCIe 4.0 x16 单向量级）
print(f"换出一次: {kv / bw * 1000:.0f} ms；换出再换入: {2 * kv / bw * 1000:.0f} ms")
P, flops, mfu = 8e9, 312e12, 0.5      # 参数量、A100 fp16 稠密算力、有效率
t = 2 * P * seq / (flops * mfu)
print(f"重算 8192 token 的预填充: {t * 1000:.0f} ms（理想算力上限）")
```

```output
8192 token 的 KV = 1.00 GiB（128 块 × 8 MiB）
换出一次: 43 ms；换出再换入: 86 ms
重算 8192 token 的预填充: 840 ms（理想算力上限）
```

算出来的顺序是：重算（数百毫秒）比换出（几十毫秒）慢一个数量级。那为什么 V1 还是选重算？三个原因都在代码里：

1. **换出需要主机内存**：8192 token 的请求是 1 GiB 的 KV，并发一高，CPU 侧的内存与 PCIe 带宽都是稀缺资源，且抢占往往发生在显存压力最大的时候。
2. **重算能吃到前缀缓存**：被抢占请求释放的块若是满块，哈希还在、块还在空闲队列里；只要没被驱逐，重算时 `get_computed_blocks()` 就能命中，真正要重算的可能只有尾巴。`KVCacheManager.free()` 的注释也写了「按尾块先淘汰的顺序释放」，正是为了保住前缀。
3. **重算不引入新的失败模式**：换出要回答「换到哪、什么时候换回、换回时显存又满了怎么办」；重算只依赖调度器已有的 `waiting` 队列。

什么时候该考虑卸载：**前缀复用高、请求长、且显存确实装不下**的场景（多轮对话、长文档问答），`kv_offload` 把块搬到主机内存换一个便宜的「下一次命中」；这时它更像「扩展的前缀缓存」而不是「抢占的备份」。

## 代价清单：什么时候这套东西不划算

- **块表与查表开销**：`max_model_len / 64` 项 × 4 字节，8192 上下文每请求只要 512 字节，128 并发 64 KiB——可以忽略；真正的开销是内核每 tile 一次间接 load，以及「块大小必须整除 tile」的约束。
- **块大小是个两端受挤的选择**：块小 → 块表长、块尾浪费小、内核 tile 受限；块大 → 块表短、共享粒度粗（前缀命中要按块对齐）、块尾浪费大。默认 64 是在 128 维头的模型上取的折中，不是普适最优。
- **极短、单请求的负载**：分页的全部收益来自「多请求共享一个池 + 按需增长」。如果一次只有一个请求、输出只有几十个 token，这套机制的收益接近零，复杂度却照付。
- **写 KV 的随机性**：块被打散后，写 KV 的地址不再单调；`slot_mapping` 每次都要从块表算，对写带宽敏感的场景要注意这点。

## 自己算一遍：预热制、分块、块表各占多少

```python
import random

BLOCK = 64
LAYERS, KV_HEADS, HEAD_DIM, ELEM = 32, 8, 128, 2
tok = 2 * LAYERS * KV_HEADS * HEAD_DIM * ELEM
blk = tok * BLOCK
print(f"每 token KV = {tok / 1024:.0f} KiB；每块（{BLOCK} token）= {blk / 1024**2:.0f} MiB")

random.seed(7)
MAX_LEN, N = 4096, 1000
lens = [random.randint(128, MAX_LEN) for _ in range(N)]
reserved = N * MAX_LEN
print(f"[预留制] 预留 {reserved * tok / 1024**3:.2f} GiB，实际用到 {sum(lens) * tok / 1024**3:.2f} GiB，"
      f"利用率 {sum(lens) / reserved:.0%}")
blocks = sum(-(-n // BLOCK) for n in lens)
used_tok = sum(lens)
print(f"[分块] 需要 {blocks} 块 = {blocks * blk / 1024**3:.2f} GiB，"
      f"块内浪费 {blocks * BLOCK - used_tok} token（{(blocks * BLOCK - used_tok) / (blocks * BLOCK):.1%}）")
print(f"[块表] 每请求 {MAX_LEN // BLOCK} 项 × 4 B = {MAX_LEN // BLOCK * 4} B；"
      f"128 并发共 {128 * MAX_LEN // BLOCK * 4 / 1024:.0f} KiB")
```

```output
每 token KV = 128 KiB；每块（64 token）= 8 MiB
[预留制] 预留 500.00 GiB，实际用到 249.77 GiB，利用率 50%
[分块] 需要 32459 块 = 253.59 GiB，块内浪费 31294 token（1.5%）
[块表] 每请求 64 项 × 4 B = 256 B；128 并发共 32 KiB
```

上面的「预留制」是把每个请求都按 4096 预留；现实系统会做更聪明的预留（按长度分桶、按需增长），但「按最长长度预留」这一项浪费是分页要解决的核心问题：**用块把「可能的长度」和「已分配的空间」解耦**。

## 常见误区

1. **「逻辑相邻 = 物理相邻」**——只有块内连续，跨块没有顺序保证；内核与写 KV 都必须查表。
2. **「分块之后没有浪费」**——块尾平均浪费半个块，滑动窗口跳过的前缀用 `null_block` 占着位置；论文说的是「接近零」，不是零。
3. **「CoW 是日常操作」**——V1 里满块才共享、新 token 总开新块，CoW 是细粒度命中的专有路径。
4. **「换出一定比重算快」**——单看传输时间是的，但换出要主机内存、要 PCIe 带宽，且重算能命中前缀缓存。

下一步：块表里「同一块可以被多条请求指向」这件事，放大到全系统就是[前缀缓存]({{base}}/project/llm-inference/prefix-caching/)：块怎么哈希、怎么判命中、怎么淘汰。
$$\text{slot}(t) = \text{块表}\big[\lfloor t / B \rfloor\big] \times B + (t \bmod B)$$