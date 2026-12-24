---
title: 显存账本：权重、KV cache、激活与碎片
summary: 一张卡能开多少并发，先看显存里装了什么：权重固定，KV cache 随并发线性增长，激活和碎片吃掉余量。
points:
  - 权重、KV cache、激活、预留四本账怎么算
  - KV cache 的字节数由层数、KV 头数、头维、精度、序列长度决定
  - MHA、GQA、MLA 对账本的影响
  - 为什么并发上限往往由 KV 决定
  - 拿一个真实形状把账算一遍
src: "[vLLM 缓存配置源码](https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py) · [Llama 3 模型卡](https://huggingface.co/meta-llama/Meta-Llama-3-8B)"
verified: 2026-12-23
updated: 2026-12-24
math: true
ran: Python 3.14
see_also: [ai-servers/accelerator-card, llm-inference/paged-attention, llm-inference/roofline, llm-inference/quantization, llm-inference/pd-why, inference-deployment/nvidia-tuning, llm-inference/prefix-caching, ai-servers/sizing]
tags: [显存, KV cache, 并发]
---

## 先算一笔：80 GiB 的卡能开多少并发

拿一个常见形状举例：32 层、32 个查询头、8 个 KV 头、头维 128 的 8B 模型，权重用 fp16，请求的提示词长度 4096 token。卡上标称 80 GiB。

直觉会说「80 GiB 减去权重，剩下的都是 KV」。这句话方向对，但漏了两本账：激活与临时缓冲、预留与碎片。四个数字加起来，才是你真正能用来放 KV 的空间。

## 第一本账：权重

权重占用 = 参数量 × 每参数字节数。8B 参数、fp16（2 字节）就是约 15 GiB。

这一项有个好性质：**它不随并发变化**。所以调并发时它是个常数，真正决定并发上限的是剩下的部分。

## 第二本账：KV cache

KV cache 存的是每个 token 在每一层的 Key 和 Value。字节数是：

$$\text{KV}_{\text{每 token}} = 2 \times L \times H_{kv} \times d \times b$$

其中 $L$ 是层数，$H_{kv}$ 是 KV 头数，$d$ 是头维，$b$ 是每个元素的字节数（fp16 为 2）。前面的 2 是因为 K 和 V 各存一份。

{{fig:memory-kv-shape|一层 KV cache 的形状：每一行是一个 token；下半部分比较三种注意力结构每层每 token 要存多少。}}

同样是 32 层、头维 128、fp16，三种结构的差别很大：

| 结构 | 每层每 token 存什么 | 每层每 token | 32 层合计 |
| --- | --- | --- | --- |
| MHA（32 个 KV 头） | 2 × 32 × 128 | 16 KiB | 512 KiB |
| GQA（8 个 KV 头） | 2 × 8 × 128 | 4 KiB | 128 KiB |
| MLA（512 + 64 维） | 576 个数 | 1.13 KiB | 36 KiB |

GQA 让多个查询头共享一组 KV 头，直接把 KV 砍到四分之一；MLA 更进一步，每层只存一个压缩后的潜向量，字节数与头数无关。这也是为什么现在的模型大多不再用标准 MHA——**不是为了算得快，是为了 KV 存得下**。

!!! hint "为什么 KV 会比权重大"
    权重只存一份，KV 却要按「每个请求 × 每个 token」各存一份。一个 8B 模型权重 15 GiB，32 个并发、每个 4096 token 的 KV 就是 16 GiB，已经超过权重。上下文越长、并发越高，这个差距越悬殊。

## 第三本账：激活与临时缓冲

前向计算时的中间结果也要占显存：预填充阶段一次处理整段提示词，激活随序列长度增长；解码阶段每次只有一行，但要读全部 KV，中间缓冲与批大小相关。

这一项的量级通常远小于权重，但两个场景会明显抬升：长提示词预填充、大批量的 MoE 模型（专家激活）。引擎一般会在启动时实测一次峰值，据此决定给 KV cache 留多少。

## 第四本账：预留与碎片

引擎不会把显存用满，原因有两个：分配器有碎片，运行时还要留出通信缓冲和内核工作区。

vLLM 用 `gpu_memory_utilization` 控制这个比例。在 2026-12-23 的 main 上，它的默认值是 `None`，解析规则写在 `vllm/config/cache.py` 的 `resolved_gpu_memory_utilization`（第 555–561 行）：显式设了值就用这个值；否则 `enable_extensible_kv_cache` 为真时按 1.0，否则按 `DEFAULT_GPU_MEMORY_UTILIZATION = 0.92`（第 202 行）。也就是说，不设这个参数时，引擎会先实测权重和激活的峰值，再把剩下的一部分显存划给 KV cache。

把这几个数代入 80 GiB 的卡，账就具体了：

- **预算**：`0.92 × 80 = 73.6 GiB` 进入引擎预算；预算外的 `0.08 × 80 = 6.4 GiB` 不进 KV 账，留给其它进程、通信缓冲与分配器碎片。
- **预算里怎么分**：权重实测 14.9 GiB、激活峰值按 6 GiB 估（量级估计），剩下 `73.6 − 14.9 − 6 = 52.7 GiB` 给 KV。前面手算用「预留 8 GiB」得到 51.1 GiB，两者差 1.6 GiB：8 GiB 的预留里包含 6.4 GiB 的预算外部分，余下 1.6 GiB 是激活估值的取整。
- **可扩展 KV 模式下**：`enable_extensible_kv_cache`（`vllm/config/cache.py` 第 420 行）在 CUDA / ROCm 上默认开启，先用设备虚拟内存占住地址范围、预热后按实测空闲页提交物理页，此时解析值为 1.0，KV 池约 `80 − 14.9 − 6 = 59.1 GiB`，比估算模式多 6.4 GiB，约等于多放 13 个 4096-token 请求。驱动不支持 VMM 时退回 0.92 的估算。

{{fig:memory-reserve-breakdown|两种解析下的 80 GiB：估算 0.92 把 6.4 GiB 留在预算外，可扩展 KV 按实测空闲显存提交页，KV 池多出约 6.4 GiB。}}

启动日志会把这份账本打印出来：`Available KV cache memory: X GiB`（`vllm/v1/worker/gpu_worker.py` 第 970 行）和 `GPU KV cache size: N tokens, Maximum concurrency for M tokens per request: Kx`（`vllm/v1/core/kv_cache_utils.py` 第 1201 行起）。前者就是这一节算的 KV 池，后者是块池能装多少 token。两个数对不上时，要查的是 `kv_cache_memory_bytes`、量化后的权重体积或 `max_model_len`，而不是并发参数。

## 把四本账加起来

{{fig:memory-ledger-bar|同一个模型在并发 1 与并发 32 时的显存账本（80 GiB 卡，fp16 权重，每请求 4096 token）。}}

两张图对比就能看出规律：权重那条不变，KV 那条从 0.5 GiB 涨到 16 GiB。**并发上限是被 KV 顶住的，不是被权重。**

## 自己算一遍

把下面的数字换成你的模型形状：

{{rwidget:kvcache|拖动层数、KV 头数、头维、序列长度和并发，看 KV cache 与权重各占多少；切换 MHA / GQA / MLA 看结构的影响。}}

再用代码复算一遍，确保手算没漏项：

```python
def kv_bytes(layers, kv_heads, head_dim, seq_len, batch=1, dtype_bytes=2):
    """一个批的 KV cache 字节数：2(K 和 V) × 层 × KV头 × 头维 × 序列 × 批 × 每元素字节"""
    return 2 * layers * kv_heads * head_dim * seq_len * batch * dtype_bytes

per_token = kv_bytes(32, 8, 128, 1)
print(f"每 token {per_token} 字节 = {per_token / 1024:.0f} KiB")
print(f"单请求 4096 token: {kv_bytes(32, 8, 128, 4096) / 1024**3:.2f} GiB")
print(f"32 并发 × 4096 token: {kv_bytes(32, 8, 128, 4096, 32) / 1024**3:.2f} GiB")
print(f"8B 参数 fp16 权重: {8e9 * 2 / 1024**3:.2f} GiB")
print(f"MLA（512+64 维）单请求: {32 * (512 + 64) * 2 * 4096 / 1024**3:.2f} GiB")
```

```output
每 token 131072 字节 = 128 KiB
单请求 4096 token: 0.50 GiB
32 并发 × 4096 token: 16.00 GiB
8B 参数 fp16 权重: 14.90 GiB
MLA（512+64 维）单请求: 0.14 GiB
```

## 从账本反推并发上限

把四本账加起来，就能回答「这张卡最多能开多少并发」。设留给 KV 的显存为 $M_{kv}$，每请求 KV 字节为 $K$，则：

$$\text{最大并发} = \left\lfloor \frac{M_{kv}}{K} \right\rfloor$$

以 80 GiB 卡、8B fp16 模型、每请求 4096 token、GQA（8 个 KV 头）为例：权重 14.9 GiB，激活与临时缓冲按 6 GiB 估，预留按 8 GiB 估，剩下约 51 GiB 给 KV；单请求 KV 0.5 GiB，并发上限约 102。

这个数字有三个现实修正：

1. **按最长的序列预留。** 除非引擎做了分块与抢占，否则一个请求按 `max_model_len` 预留。真实负载长短不一，按平均长度估会低估。
2. **块粒度带来内部碎片。** KV 按块分配（框架层默认块大小 64 个 token，见 `vllm/config/cache.py` 的 `DEFAULT_BLOCK_SIZE`；部分注意力后端会按内核要求改用 16/32/64 的倍数），每个请求的最后一块通常没用满。序列越短，浪费比例越高。
3. **前缀缓存改变账本。** 共享前缀的块只存一份，多个请求共用，于是并发上限不再只由显存决定，还取决于命中率。

```python
def max_concurrency(card_gib, weights_gib, act_gib, reserve_gib, kv_per_req_gib):
    """留给 KV 的显存 ÷ 每请求 KV 字节 = 并发上限。"""
    kv_pool = card_gib - weights_gib - act_gib - reserve_gib
    return int(kv_pool // kv_per_req_gib), kv_pool


n, pool = max_concurrency(80, 14.9, 6, 8, 0.5)
print(f"留给 KV 的显存 {pool:.1f} GiB → 并发上限 {n}")
print(f"KV 量化到 fp8（每请求 0.25 GiB）：并发上限 {int(pool // 0.25)}")
print(f"换成 MLA（每请求 0.14 GiB）：并发上限 {int(pool // 0.14)}")
print("改 KV 的结构比改权重的精度更能提高并发上限。")
```

```output
留给 KV 的显存 51.1 GiB → 并发上限 102
KV 量化到 fp8（每请求 0.25 GiB）：并发上限 204
换成 MLA（每请求 0.14 GiB）：并发上限 364
改 KV 的结构比改权重的精度更能提高并发上限。
```

## 两类碎片

碎片有两种，处理方式完全不同：

- **外部碎片**：显存被切得七零八落，总量够却拿不出连续的一大块。PagedAttention 用固定大小的块直接消掉了它。
- **内部碎片**：块内没用满的部分。这是块化的代价，只能靠更小的块或更长的序列摊薄。

所以「显存利用率 92%」和「能开多少并发」是两回事：前者是分配器口径，后者是有效字节口径。

## 块粒度：内部碎片有多大

块化消掉了外部碎片，代价是块内空隙。默认块大小是 64 个 token（`CacheConfig.DEFAULT_BLOCK_SIZE = 64`，`vllm/config/cache.py` 第 201 行；`block_size` 不设时由第 521–528 行的 `_apply_block_size_default` 填上）。用前面的示例模型算：

- 每块字节 = 64 token × 128 KiB/token = 8 MiB；
- 一个请求要 `n` 个 token，就占 `ceil(n / 64)` 块；
- 最后一块平均空多少？余数在 0–63 之间均匀分布时，平均浪费 `(64 − 1) ÷ 2 = 31.5` 个 token。

所以平均浪费比例是 `31.5 ÷ (序列长度 + 31.5)`：

| 序列长度 | 平均浪费 token | 平均浪费比例 |
| --- | --- | --- |
| 128 | 31.5 | 19.7% |
| 512 | 31.5 | 5.8% |
| 2048 | 31.5 | 1.5% |
| 4096 | 31.5 | 0.8% |
| 8192 | 31.5 | 0.4% |

{{fig:memory-block-waste|序列越短浪费越高：块大小 64 token 时，128 token 的请求平均浪费 19.7%，4096 token 只有 0.76%。}}

块大小因此是个两难：块大，元数据少、内核好写，但短请求吃亏；块小，浪费小，但块表更长、块头开销更大。部分注意力后端还有自己的块大小要求（常见是 16/32/64 的倍数），改 `block_size` 之前先看后端内核的兼容性。另外，块是估算的单位：KV 量化到 fp8 后每块从 8 MiB 变成 4 MiB，浪费的字节减半，但浪费的**比例**不变。

## MLA 账本复算：DeepSeek-V2 的 576 个数

前面的表里 MLA 那一行写的是「512 + 64 维、每层每 token 576 个数」，展开算是这样的。以 DeepSeek-V2 的公开配置为准（Hugging Face `deepseek-ai/DeepSeek-V2` 的 `config.json`）：`num_hidden_layers = 60`、`kv_lora_rank = 512`、`qk_rope_head_dim = 64`、`qk_nope_head_dim = 128`、`num_attention_heads = 128`、`num_key_value_heads = 128`、`v_head_dim = 128`、`torch_dtype = bfloat16`。

MLA 每层每个 token 只存两样东西：**压缩后的潜向量**（`kv_lora_rank = 512` 个数）和**解耦的 RoPE key**（`qk_rope_head_dim = 64` 个数），一共 576 个数。源码对得上：`vllm/model_executor/models/deepseek_v2.py` 第 523 行把 `kv_a_proj` 建在宽度 `kv_lora_rank + qk_rope_head_dim` 上，第 610–616 行再把它切成 `kv_a`（512）与 `k_pe`（64）。于是：

- 每 token 字节 = `60 × 576 × 2 = 69,120 B` = 67.5 KiB；
- 4096 token = 270 MiB，约 0.26 GiB；
- 同一个模型如果退回 MHA 存法（128 个 KV 头、头维 128、K 与 V 各一份）：`2 × 60 × 128 × 128 × 2 = 3,932,160 B` = 3.75 MiB/token，4096 token 要 15 GiB——MLA 把它压到 1/57。

留一句上下文：DeepSeek-V2 是 MoE，论文口径 236B 总参数、每 token 激活 21B（arXiv 2405.04434 摘要），整模型装不进一张 80 GiB 卡（bf16 权重本身约 440 GiB，量级）。上面只算 KV 这一侧，是为了说明「KV 头数」这一维在 MLA 里消失了，显存账不再随查询头数增长。

```python
# DeepSeek-V2 的 MLA 账本：60 层、kv_lora_rank=512、qk_rope_head_dim=64、bf16（每元素 2 字节）
L, lora, rope, elem = 60, 512, 64, 2
per_tok = L * (lora + rope) * elem
print(f"MLA 每 token：{L} × ({lora} + {rope}) × {elem} = {per_tok} B = {per_tok / 1024:.1f} KiB")
print(f"4096 token：{per_tok * 4096 / 1024**2:.0f} MiB")
mha = 2 * L * 128 * 128 * elem          # 同一个模型如果按 MHA 存：128 个 KV 头、头维 128
print(f"MHA 口径：{mha / 1024**2:.2f} MiB/token → 4096 token {mha * 4096 / 1024**3:.1f} GiB")
print(f"MLA / MHA = 1/{mha / per_tok:.0f}；64-token 块：MLA {per_tok * 64 / 1024**2:.1f} MiB / MHA {mha * 64 / 1024**2:.0f} MiB")
```

```output
MLA 每 token：60 × (512 + 64) × 2 = 69120 B = 67.5 KiB
4096 token：270 MiB
MHA 口径：3.75 MiB/token → 4096 token 15.0 GiB
MLA / MHA = 1/57；64-token 块：MLA 4.2 MiB / MHA 240 MiB
```

## 常见误区

1. **只减权重就估并发**——忘了激活和预留，结果启动就 OOM。
2. **按平均长度估 KV**——KV 按最长的序列预留（除非引擎做了分块与抢占），平均值会低估。
3. **以为量化权重就能多开很多并发**——权重量化省的是固定那一块，KV 不动的话并发上限几乎不变。要提并发，先看 KV 量化或 MLA。

下一步：算清了显存，再算时间——[Roofline]({{base}}/project/llm-inference/roofline/) 解释为什么解码阶段「读得多、算得少」。
