---
title: 前缀缓存：块哈希、复用与淘汰
summary: 前缀相同的请求，KV 可以直接复用；vLLM 用「链式块哈希」给每个满块算指纹，从第 0 块起逐块查表，遇到第一个未命中就停。复用靠引用计数保护，淘汰就发生在分配的那一刻（空闲队列队头出、哈希块排到队尾），没有后台线程。
points:
  - 前缀相同为什么能省：KV 可以直接复用
  - 块哈希怎么算，为什么要用链式哈希
  - 命中判定、部分命中与边界
  - 淘汰策略与显存水线
  - 多轮对话与系统提示词的实际收益
src: "源码 [vllm/v1/core/block_pool.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/block_pool.py) · [vllm/v1/core/kv_cache_utils.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_utils.py) · [vllm/v1/core/single_type_kv_cache_manager.py](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/single_type_kv_cache_manager.py) · [Automatic Prefix Caching 文档](https://github.com/vllm-project/vllm/blob/main/docs/features/automatic_prefix_caching.md)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/kv-advanced, llm-inference/memory-ledger, llm-inference/paged-attention, llm-inference/scheduler, inference-deployment/nvidia-tuning, llm-inference/serving, llm-inference/vllm-v1, inference-deployment/case-studies]
tags: [前缀缓存, APC, 块哈希, LRU, 淘汰, vLLM]
---

## 先看一眼收益从哪来

一个企业内部助手，每轮对话都在同一段 512 token 的系统提示词后面追加。第 10 轮时，提示词是 512 + 10×120 = 1712 token。朴素做法每次把 1712 token 的 KV 全算一遍；而实际上前 1711 token 的 KV 与上一轮**完全一样**——注意力是因果的，token 的 KV 只取决于它前面（含自己）的 token，后面的生成不影响前面的 KV。

于是第 10 轮只需要算新增的 120 token。这就是自动前缀缓存（Automatic Prefix Caching，APC）：vLLM V1 里默认打开（`enable_prefix_caching` 默认 `True`，`vllm/config/cache.py`）。

但「一样」要能被程序判断出来。判断的依据就是**块哈希**。

## 块哈希：内容 + 父哈希 + 额外键

`vllm/v1/core/kv_cache_utils.py` 里的 `hash_block_tokens()` 只有一行实质逻辑：

```text
BlockHash = hash_fn((parent_block_hash, tuple(该块 64 个 token id), extra_keys))
```

三个输入各有分工：

- `parent_block_hash`：上一块的哈希；第 0 块用 `NONE_HASH`（由一个种子算出来的常量）。
- 块内 token id：这一块自己的 64 个 token。
- `extra_keys`：任何会让「同样 token 却对应不同 KV」的东西。`generate_block_hash_extra_keys()` 拼的是：LoRA 的额外键、多模态特征的位置键、`cache_salt`（只加在第 0 块上）、prompt embeddings 的摘要。没有这些，多租户或换 LoRA 的场景就会出现「哈希相同、KV 不同」的错误命中。

哈希函数默认是 `sha256`（`prefix_caching_hash_algo` 默认值；可选 `sha256_cbor` 做跨语言可复现、`xxhash` 换速度）。

{{fig:prefix-caching-chain-hash|链式哈希：箭头表示「子哈希的输入里含父哈希」。h_i 是「从请求开头到第 i 块末尾」的指纹，不是这一块自己的指纹。}}

**为什么要链式？** 三个理由，缺一不可：

1. **区分相同内容、不同前文**。文本里重复的段落、多个请求相同的开场白，块内容可能完全一样，但它们前面的 KV 不同。若只哈希块内容，会把「前文不同」的块当成同一个块复用，输出直接错。
2. **命中必须是连续前缀**。前缀缓存只能复用「从第 0 个 token 开始的一段」。链式哈希把「到第 i 块为止的整个前缀」编码进 h_i，于是「h_i 在表里」天然等价于「前 i+1 块都命中」。
3. **查表可以提前结束**。因为 h_{i+1} 依赖 h_i，第 i 块 miss 意味着后面所有块的哈希都不可能在这条链上命中，`find_longest_cache_hit()` 的注释直接写了这一点（"A missing block implies every later block misses too (chained hashes)"），查到第一个 miss 就 break。

哈希的时机也值得说：`get_request_block_hasher()` 生成的函数在 `Request` 上随 token 追加**增量**计算——只对满块算，已经算过的块不重算，因此每来一个 token 的开销是 O(1)，每满 64 token 才做一次 sha256。`num_hash_lookahead_tokens` 大于 0 时（投机解码的草稿器需要提前看下一个 token 的 KV），哈希会把块后 L 个 token 也纳入，并等它们出现后才登记。

## 命中判定：从第 0 块起逐块查

一次请求被调度时的顺序（`vllm/v1/core/sched/scheduler.py` 的 waiting 分支）：

1. `KVCacheManager.get_computed_blocks(request)` → `coordinator.find_longest_cache_hit(block_hashes, max_cache_hit_length, num_tokens)`；
2. 对全注意力组，`FullAttentionManager.find_longest_cache_hit()` 从第 0 块开始循环：`cached_block = block_pool.get_cached_block(hash)`，查不到就 break；
3. 查到的块 `touch()`（`ref_cnt += 1`，如果它在空闲队列里还要把它移出去）；
4. 返回命中 token 数，交给 `allocate_slots()` 把那部分块挂到请求的块表前面；剩下的 token 才分配新块、本步计算。

{{fig:prefix-caching-hit-boundary|命中判定的形状：块 0–2 命中、块 3 未命中，于是后面两块不再查。命中的 192 token 直接复用，只需要为剩下的 token 分配块并前向。}}

几个边界，源码里都有明确处理：

- **命中上限是 `prompt_len - 1`**。即使整段都在缓存里，也必须重算最后一个 token，否则拿不到 logits。而且因为 `allocate_slots()` 要求 `num_computed_tokens` 按块对齐，`get_computed_blocks()` 的注释直说了：这会导致「重算整个块」而不是只算一个 token，未来可以优化。
- **部分命中（partial hit）**：当哈希粒度（`hash_block_size`）小于块大小、或提示词尾部落在块中间时，`cache_partial_block()` 会在一个已有块上登记「块内某个前缀边界」的哈希条目，使细粒度命中成为可能。这条路径与写时复制绑定——见 [PagedAttention]({{base}}/project/llm-inference/paged-attention/)。
- **有些请求不查缓存**：`get_computed_blocks()` 开头写着，当请求需要 prompt logprobs（要逐 token 的 logprob，必须重新前向）或是全池化的 pooling 请求时，跳过前缀查找。
- **只缓存「确定」的 token**：`allocate_slots()` 末尾的 `cache_blocks()` 用的是 `min(已算 + 新算, request.num_tokens)`，投机解码里还没被验证的草稿 token 不参与，避免把可能被拒绝的 KV 写进缓存。
- **租户隔离**：第 0 块的 `cache_salt` 让不同租户的前缀即使 token 完全相同也落在不同的哈希上。

## 淘汰：分配的那一刻就是淘汰

前缀缓存的命中率不只取决于「哈希对不对」，更取决于「块还在不在显存里」。vLLM 的做法是把淘汰做进 `BlockPool` 的空闲队列里，没有独立的驱逐器：

{{fig:prefix-caching-evict-queue|空闲块队列的排序：队头先被取走。未缓存的块被 prepend 到队头（LIFO 复用同一段显存），带哈希的缓存块被 append 到队尾（最久没被 touch 的最先走）。}}

三处代码决定了这套行为：

- **释放**（`BlockPool.free_blocks()`）：块引用计数减到 0 时，`block.block_hash is None`（没被缓存）→ prepend 到队头，下一轮优先复用同一段显存（注释写的是 LIFO reuse for better GPU locality）；有哈希 → append 到队尾（FIFO 复用 → 表现成 LRU 淘汰）。`KVCacheManager.free()` 还按「尾块先淘汰」的顺序释放，尽量保住长前缀。
- **分配即淘汰**（`get_new_blocks()`）：从队头 `popleft_n` 取块；若取到的块带哈希，立刻 `_maybe_evict_cached_block()` 把它从哈希表摘掉并 reset 哈希。这里没有扫描，也没有后台线程，单次操作 O(1)。`BlockHashToBlockMap` 还专门不为重复块去重，以保证已分配块 id 不变（块表只追加）。
- **水线**（`watermark`）：`KVCacheManager.__init__` 里 `watermark_blocks = int(watermark × num_blocks)`；调度器在给 waiting / preempted 请求分配时要求还剩这么多空块（`has_scheduled_reqs` 为真时），默认 0 即关闭。它是「别刚进来就被抢占」的保险丝。
- **外部块可以插队**：`deprioritize_blocks()` 把 KV 连接器声明可丢的块插到「未缓存块之后、普通缓存块之前」，让外部缓存先被淘汰。

## 自己算一遍：多轮对话的命中率与块大小的关系

```python
import hashlib

def block_hashes(tokens, block):
    out, h = [], b"NONE_HASH"
    for i in range(0, len(tokens) - block + 1, block):
        h = hashlib.sha256(h + bytes(t % 251 for t in tokens[i:i + block])).digest()
        out.append(h)
    return out

def run(block, system=512, turn=120, turns=8):
    cache, conv, hit_tok, seen, per_turn = set(), [7] * system, 0, 0, []
    for t in range(1, turns + 1):
        conv += [(t * 131 + i) % 7919 for i in range(turn)]
        hs = block_hashes(conv, block)
        n = 0
        for h in hs:
            if h not in cache:
                break
            n += 1
        hit = n * block
        hit_tok += hit
        seen += len(conv)
        per_turn.append((len(conv), hit))
        cache.update(hs)
    return per_turn, hit_tok, seen

per_turn, hit, seen = run(64)
for t, (prompt, h) in enumerate(per_turn, 1):
    if t in (1, 2, 4, 8):
        print(f"块 64·第 {t} 轮：prompt {prompt} token，命中 {h}（{h / prompt:.0%}）")
print(f"块 64·8 轮合计：{seen} token 里命中 {hit}（{hit / seen:.0%}）")
for b in (16, 64, 256):
    _, h, s = run(b)
    print(f"块大小 {b:3d}：命中率 {h / s:.1%}")
```

```output
块 64·第 1 轮：prompt 632 token，命中 0（0%）
块 64·第 2 轮：prompt 752 token，命中 576（77%）
块 64·第 4 轮：prompt 992 token，命中 832（84%）
块 64·第 8 轮：prompt 1472 token，命中 1344（91%）
块 64·8 轮合计：8416 token 里命中 6720（80%）
块大小  16：命中率 82.1%
块大小  64：命中率 79.8%
块大小 256：命中率 70.0%
```

读这张输出要注意三件事：

1. **第一轮零命中**：缓存是空的。命中率是「暖起来之后」的指标，冷启动时前缀缓存只会增加开销。
2. **命中率随轮数上升**：系统提示词与更早的轮次都在缓存里。这也是为什么多轮对话、长系统提示词的场景收益最大。
3. **块越小命中率越高**：块 256 时第 10 轮之后只差 64 token，要浪费 192 token 的重算；块 16 几乎不浪费。但块越小块表越长、哈希次数越多，内核 tile 也可能被迫变小——所以默认取 64。

## 命中之后：省下的是哪一段

把命中换算成时间，一条粗算就够：预填充的算力大约是每 token $2P$ FLOPs（$P$ 为参数量）。命中 192 token，等于省掉 $2 \times 8\text{e}9 \times 192 \approx 3.1 \times 10^{12}$ FLOPs；在 312 TFLOPS 的卡上按 50% 有效率，是几毫秒的量级。单看这个数不惊人，它的意义在于**把 TTFT 从「随提示词长度线性增长」改成「只随未命中的那部分增长」**：上面代码里第 8 轮 prompt 1472 token、命中 1344 token，真正要算的只剩 128 token，预填充算力降到原来的 1/11 左右。

另外两个工程细节：

- **外部消费者也能看见命中**。打开 `enable_kv_cache_events` 后，块池会发 `BlockStored` / `BlockRemoved` / `AllBlocksCleared` 事件；`kv_cache_report_mode="full"` 时复用的命中块也会补发 `BlockStored`（`emit_cached_block_events()`）。这让网关或外部缓存知道「哪些前缀的块已经在某台机器上」，是缓存感知路由与跨实例复用的基础（见 [PD 分离的替代方案]({{base}}/project/llm-inference/pd-alternatives/)）。
- **`BlockHashToBlockMap` 的重复项**。同一个哈希可能挂着多个块，`_dup_ids` 记着它们，`pop()` 删掉首项时会换成下一个。这个结构的存在说明「不去重」是刻意选择：宁可多留一个同内容的块，也不改写已有块的 id，否则块表的只追加性质就破坏了。

## 代价与边界：什么时候这套东西不划算

- **哈希与查表的 CPU 开销**：每次满块一次 sha256、每次入队一次遍历查表（命中 k 块就是 k 次字典查找）。长提示词、高命中率时这笔开销远小于省下的前向；但提示词彼此完全不同时，它是纯成本。
- **缓存块占着显存**：被释放的块虽然回到空闲队列，但只在「被取走」那一刻才真正失效。**占用率看起来是满的，可能只是缓存**；`reset_prefix_cache()` 要求所有块都空闲（只剩 null 块）才能清空，RLHF 更新权重后必须重置（否则用旧权重算的 KV 还在）。
- **不该用的场景**：每条提示词都不同的负载（比如一次性的长文档摘要、随机内容生成）；显存极紧、连缓存都装不下的场景；以及需要重新计算 prompt logprobs 或全池化的请求（代码里直接跳过查找）。
- **缓存抖动**：并发很高、工作集大于显存时，块被频繁淘汰，命中率会掉到接近零，这时前缀缓存从「省算力」变成「白做哈希」。

## 迭代改进点

- **哈希从「块内容」升级到「链式 + 额外键」**：V1 的 `hash_block_tokens()` 把父哈希与 LoRA、多模态、cache_salt、prompt_embeds 一起纳入，解决了 V0 时期「相同 token 不同 KV」与多租户隔离的问题。
- **从「前缀缓存是可选插件」变成默认开**：`enable_prefix_caching=True` 是默认值，块哈希在 `Request` 创建时就算好，几乎不增加额外延迟。
- **淘汰从显式策略变成队列不变量**：V0 的块管理要在 `free` / `can_allocate` 里显式判断能不能复用；V1 把它压成「队头出、哈希块排尾」一个规则，状态更少、可测性更好。
- **细粒度命中与写时复制**：`hash_block_size < block_size` 时允许在块内边界命中，代价是引入 `_apply_cow()` 的私有拷贝路径（见上一页）。

## 常见误区

1. **「命中就够了，不用管引用计数」**——命中的块必须 `touch()`，否则它在空闲队列里会被下一次分配淘汰掉。
2. **「缓存是额外的内存」**——缓存就在同一块池里，块被释放后还留着 KV；代价是可用空块看起来变少。
3. **「命中粒度是 token」**——默认是 64 token 一块，一条 30 token 的公共前缀不会被复用。
4. **「重启后缓存还在」**——除非接上外部 KV 存储（`kv_offload` / KV 连接器），进程内重建的只有哈希表。

下一步：这些块的分配、复用、抢占由谁在一个迭代里做决定？[调度器]({{base}}/project/llm-inference/scheduler/)一页把它拆开。
