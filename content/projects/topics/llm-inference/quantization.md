---
title: 量化：FP8、AWQ、GPTQ 与 KV cache 量化
summary: 量化有三个对象、三本账：权重量化省显存和解码带宽，激活量化换算力，KV 量化省 KV 容量与长上下文的读取。vLLM 用「方法—方案—内核」三层把三者接起来；量化常常更快，但不是总是更快。
points:
  - 权重量化、激活量化、KV 量化的目标各自不同
  - vLLM 支持的量化格式与加载路径
  - 量化内核怎么算，为什么常常反而更快
  - 精度损失怎么测，什么时候不能省
src: "[vLLM 量化文档](https://docs.vllm.ai/) · [量化源码目录](https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization) · [在线量化文档](https://github.com/vllm-project/vllm/blob/main/docs/features/quantization/online.md) · [量化 KV cache 文档](https://github.com/vllm-project/vllm/blob/main/docs/features/quantization/quantized_kvcache.md) · [AWQ 论文](https://arxiv.org/abs/2306.00978) · [GPTQ 论文](https://arxiv.org/abs/2210.17323)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/attention-backends, llm-inference/memory-ledger, llm-inference/quant-algos, llm-inference/roofline, llm-inference/vllm-perf, llm-inference/quantization-families, llm-inference/kv-advanced, llm-inference/mla-dsa]
tags: [量化, FP8, AWQ, GPTQ, KV cache, Marlin, 推理]
---

## 一个具体问题：同一张 80GB 卡，为什么 70B 模型必须量化

70B 参数的 bf16 模型要 130 GiB 显存，一张 80GB 卡连权重都放不下。这不是「快一点慢一点」的问题，是能不能启动的问题。量化到 fp8 之后权重 65 GiB，卡放得下了——但这时第二本账才露出来：剩下十几 GiB 要同时装 KV cache、激活和临时缓冲，能放几条并发请求、能开多长上下文，全由这几个数字决定。

{{fig:quantization-size-bar|把 70B 模型、80 层、8 个 KV 头、头维 128 的字节账直接算出来：bf16 权重 130 GiB，fp8 65 GiB，int4（g128 加 fp16 尺度）34 GiB；一条 32K 请求的 KV 在 bf16 下就要 10 GiB。}}

不过「量化更快」是个被过度简化的说法。同一张卡上，量化可能让你**跑得起来**（省权重显存）、**解码更快**（每步少读一半字节）、**预填充更快**（fp8 张量核算力翻倍），也可能**什么都没变**（预填充算力受限时权重量化几乎不省时间）。要分清这些情况，得先把三个量化对象拆开。

## 三个对象，三本账

{{fig:quantization-targets|量化有三个对象：权重、激活、KV cache。它们改的不是同一本账，代价也不同，所以不能用一个「量化了没有」来概括。}}

| 对象 | 省什么 | 作用在哪个阶段 | vLLM 里的典型开关 |
| --- | --- | --- | --- |
| 权重 W4/W8 | 权重显存；每步读权重的字节 | 解码（带宽受限） | `--quantization awq/augptq/fp8/...` |
| 激活 A8 | 换算力（fp8 张量核） | 预填充（算力受限） | checkpoint 的 `activation_scheme` 或在线方案 |
| KV cache | KV 容量；读 KV 的字节 | 解码 + 长上下文预填充 | `--kv-cache-dtype fp8` |

三者的数学形态也不一样。权重有大量离线时间可以校准，所以用**静态** scale：每个张量（per-tensor）、每个输出通道（per-channel），或者每 128×128 一块（per-block）一个尺度，随 checkpoint 一起存下来。激活是每层、每 token 现算的，没有校准数据可用，所以用**动态**尺度：每次前向对张量求一个 amax 再量化。KV cache 是逐层、逐头写入的，尺度来自 checkpoint 或内核现算，并且和某个注意力后端绑定。

这一个差别解释了后面大部分现象：**权重量化是加载期的一次性动作，激活量化是每次前向的额外动作，KV 量化是注意力和缓存之间的一个接口动作**。

## 加载路径：方法、方案、内核三层

vLLM 的量化文档把这套东西分成了三个术语：**method** 是「怎么加载一个 checkpoint」（`compressed-tensors`、`modelopt`、`quark`、`awq`…）；**scheme** 是「一个张量的数值格式」（数据格式 + scale 格式 + 谁共享 scale）；**kernel** 是「某个 scheme 在某个设备上真正跑的算子」（`--linear-backend` 可以钉死它）。一个 checkpoint 里不同层可以是不同 scheme，内核按层选。

{{fig:quantization-load-path|从 config.json 到一次 kernel.apply 的七个步骤。注意第 ① 到 ⑥ 步只在启动时各发生一次，每次前向只重复第 ⑦ 步。}}

这条路径在源码里对应得很清楚：

- **method 的解析**在 `vllm/model_executor/model_loader/weight_utils.py:174` 的 `get_quant_config()`：先看模型 `config.json` 里的 `quantization_config`（vision 模型会看 `text_config`，compressed-tensors 看 `compression_config`），没有再看命令行 `--quantization`。到具体的类由 `vllm/model_executor/layers/quantization/__init__.py` 的 `get_quantization_config()` 负责，那张 `method_to_config` 表把 `auto_awq`、`auto_gptq`、`fp8`、`compressed-tensors`、`quark`、`mxfp4` 等名字映射到配置类。
- **每个层选方法**是 `QuantizationConfig.get_quant_method(layer, prefix)`（基类在 `vllm/model_executor/layers/quantization/base_config.py:121`）。它按层类型返回 `LinearMethodBase` 或 `FusedMoEMethodBase`；前缀命中 `ignored_layers` / `modules_to_not_convert` 的层返回 `UnquantizedLinearMethod`，也就是这些层保留原精度——`lm_head`、embedding 和部分注意力投影通常就是这样被排除的。
- **建参数**在 `create_weights()`：权重不是裸矩阵，而是打包格式（AWQ/GPTQ 用 `pack_factor = 32 // weight_bits`，一个 int32 里塞 4 个 4-bit 或 2 个 8-bit），再加上 scale（有 block 量化时是 `weight_scale_inv`），以及静态激活时的 `input_scale`。
- **读权重**走各家的 `weight_loader`，张量并行下在这里按 rank 切分；最后 `process_weights_after_loading()` 做一次全局重排：转置、打包顺序转换（AWQ 的位序和 GPTQ 不一样，`auto_awq.py:76` 那个 `_REVERSE_AWQ_PACK_ORDER` 就是干这个）、把多个逻辑分片的 scale 合并成一个。

### AWQ 与 GPTQ：名字是算法，加载的是同一类打包

vLLM 里 `awq`、`awq_marlin`、`auto_awq` 都落到 `AutoAWQConfig`，`gptq`、`gptq_marlin`、`auto_gptq` 都落到 `AutoGPTQConfig`——方法名只影响允许哪些名字通过，内核由平台能力决定。两者的差别在支持的组合上：

- `AutoGPTQConfig.TYPE_MAP` 只认 `(4, True)` 和 `(8, True)`（4/8 bit 对称），`get_min_capability()` 是 60；
- `AutoAWQConfig.TYPE_MAP` 只认 4 bit，`get_min_capability()` 是 75；传 8-bit AWQ 会直接报错，错误信息里直言「8-bit AWQ 请用 Marlin 后端」（`auto_awq.py:221` 起）；
- 真正决定跑哪种内核的是 `get_quant_method` 里的一个判断：`not envs.VLLM_BATCH_INVARIANT and current_platform.is_cuda_alike() and check_marlin_supported(...)` 才走 Marlin（`auto_awq.py:330`）。也就是说，**老卡上能加载不等于有内核**，能加载但要回退到 WNA16 这类慢路径时，`check_marlin_supports_layer` 还会逐层降级。

而 GPTQ 的 `desc_act`（按激活顺序的误差补偿）在推理时几乎总是被关掉——因为按激活顺序做需要动态重排权重，和批量推理不兼容。源码里 `normalize_and_validate_gptq_desc_act` 会处理这种组合，这是「训练时重要、推理时不可用」的典型。

### 在线量化：同一套接口，另一个入口

预量化 checkpoint 的问题是「你得先有它」。在线量化允许拿一个 bf16 权重，在加载时直接量化，不需要校准数据：`--quantization fp8_per_tensor`、`fp8_per_block`、`mxfp8`、`nvfp4_weight_only` 这些【捷径名】在 `vllm/config/quantization.py:296` 的 `_ONLINE_SHORTHANDS` 里定义，每个把权重和（可选的）激活 scheme 摊成一个 `QuantizationConfigArgs`；更细的控制用 `--quantization-config`，可以按 `linear` / `moe` / `lm_head` 分开设，也可以用 `targets` 按正则给某些层单独指定。

这里有一个值得单独指出的迭代点：**`--quantization fp8` 现在不再接受在线量化**。`Fp8Config.__init__`（`vllm/model_executor/layers/quantization/fp8.py:106` 附近）在 `is_checkpoint_fp8_serialized=False` 时直接抛错，提示改用 `--quantization fp8_per_tensor`。原因不难理解：名字 `fp8` 过去同时指「读 fp8 checkpoint」和「就地量化成 fp8」，两者的语义、可用的 scheme、日志和报错都不一样，拆成「方法 = 按 checkpoint 格式」与「online 捷径 = 按方案」两块之后，用户不会再误以为自己在改一个已量化的模型。

在线量化的代价写在文档里：权重在加载时逐层量化，激活每次前向动态算 scale；`--cpu-offload-gb` 也不会卸载在线量化造出来的权重（它们留在 GPU 上）。所以它适合「模型不大、想省显存但不想到处找 checkpoint」，不适合「想压到 4-bit 跑大模型」——那是 AWQ/GPTQ/compressed-tensors 的活。

### 先把字节账算一遍

```python
GB = 1024**3
W = 70e9            # 70B 参数
LAYERS, KV_HEADS, HEAD_DIM = 80, 8, 128


def weight_gib(params, bits, scale_bits=0, group=1):
    """权重字节：payload 加上每 group 个权重一个 scale（scale_bits=0 表示没有）。"""
    payload = params * bits / 8
    scales = params / group * scale_bits / 8 if scale_bits else 0.0
    return (payload + scales) / GB


print(f"bf16      : {weight_gib(W, 16):6.1f} GiB")
print(f"fp8       : {weight_gib(W, 8):6.1f} GiB")
print(f"int4 g128 : {weight_gib(W, 4, 16, 128):6.1f} GiB  (有效 {4 + 16 / 128:.3f} bit/参数)")

kv_per_token = 2 * LAYERS * KV_HEADS * HEAD_DIM * 2     # K 和 V，bf16
print(f"\n每 token KV：{kv_per_token} 字节")
for seq in (8192, 32768):
    kv = kv_per_token * seq / GB
    print(f"{seq:5d} token：bf16 {kv:5.2f} GiB，fp8 {kv / 2:5.2f} GiB")
```

```output
bf16      :  130.4 GiB
fp8       :   65.2 GiB
int4 g128 :   33.6 GiB  (有效 4.125 bit/参数)

每 token KV：327680 字节
 8192 token：bf16  2.50 GiB，fp8  1.25 GiB
32768 token：bf16 10.00 GiB，fp8  5.00 GiB
```

## 内核怎么算：一个 FP8 线性层的完整数据流

{{fig:quantization-fp8-kernel|同一层线性变换的两种走法。fp8 路径多了一步量化（对激活求 per-token scale），换来一半的权重读取和翻倍的张量核算力。}}

`Fp8LinearMethod.__init__`（`vllm/model_executor/layers/quantization/fp8.py:249`）在构造时就把 scheme 定死了，判断分两条：

1. **是不是块量化**：checkpoint 带了 `weight_block_size`（DeepSeek 系常见 128×128）就是块量化，此时激活只能是动态（`Fp8Config` 里对「块量化 + 静态激活」直接拒绝）；权重 key 是 `kFp8Static128BlockSym`，激活 key 是每 1×128 一块。
2. **不是块量化**：权重是 per-tensor 静态，激活在 `activation_scheme == "static"` 时也用静态 per-tensor；动态时，如果 `cutlass_fp8_supported()` 或 XPU，就用 **per-token** 动态（精度更好），否则退回 per-tensor 动态。

每次前向的算子在 `vllm/model_executor/kernels/linear/fp8/base.py:68` 的 `apply_weights()` 里：先 `quant_fp8(x, x_s, x_s_ub)` 把激活量化成 fp8 并得到（或沿用静态的）scale，再 `apply_scaled_mm(A=x_q, B=w, As=x_s, Bs=w_s)`。`apply_scaled_mm` 是抽象方法，实现在 cutlass / deepgemm / triton / marlin / flashinfer 等子类里，由 `init_fp8_linear_kernel()`（`vllm/model_executor/kernels/linear/__init__.py:700`）在建参数时选一次。

**为什么常常更快**，可以拆成三条互补的账：

- **解码是带宽受限的**。解码一步要把权重读一遍，fp8 权重每个参数 1 字节，读的字节减半，这一步的上限就是 2×（`roofline` 页算过：8B 模型、批 1 时从 4.8 ms 降到 2.4 ms 量级）。
- **预填充是算力受限的**。这时权重重读不重读并不重要，重要的是 fp8 张量核的峰值算力是 bf16 的两倍（H100 SXM：bf16 989 TFLOPS、fp8 1979 TFLOPS，取自 NVIDIA 规格）。所以 fp8 在预填充上也有收益，靠的是**激活也量化**（W8A8），而不是只把权重压低。
- **回退路径仍然走张量核**。硬件没有原生 fp8 的卡上，vLLM 会选 Marlin 这类内核：把 fp8 权重整成张量核能吃的排列，在 GEMM 里带上尺度做反量化。这时省的是显存和带宽，算力还按 bf16 走。

**什么时候不该用（或者用了不划算）**：

- **只压权重、又处在预填充为主的负载**（长输入、短输出）：权重量化只省一遍权重读取，几乎不省时间，却要吃精度损失。
- **批很大且上下文很长**：每步时间里 KV 读取的占比上升，权重字节减半带来的加速被摊薄。这时更有价值的是 KV 量化或者 MLA。
- **4-bit W4A16**：GEMM 每次都要先反量化，小 batch 下反量化本身可能吃掉带宽优势；而且它只在硬件上张量核 shape 对齐时快，`--linear-backend` 选错会退回通用实现。
- **开了 `VLLM_BATCH_INVARIANT`**：Marlin 的 tiling 依赖批量，不能让每行的结果与批里其他行无关，所以源码在 batch-invariant 模式下会走 bf16 反量化 + 批不变 matmul（`auto_gptq.py:326` 与 `fp8.py:435` 两处都有这个分支），速度会掉。

## KV cache 量化的位置和坑

KV cache 量化不是权重问题，也不是激活问题，它插在「注意力写缓存」和「注意力读缓存」之间。

{{fig:quantization-kv-cache|KV cache 的字节数和权重量级无关：fp8 把每元素 2 字节降到 1 字节，同样的显存能存两倍 token；但 scale 从哪来、怎么校准，决定了它能不能用。}}

具体机制在 `vllm/model_executor/layers/quantization/kv_cache.py` 的 `BaseKVCacheMethod` 里，几个细节值得记住：

- 注意力层在 `create_weights` 时注册 `q_scale`、`k_scale`、`v_scale`、`prob_scale`，初值是 `-1.0`（无效哨兵）。加载权重时 checkpoint 里有就覆盖；没有就在 `process_weights_after_loading` 里落到 1.0，并**打印警告**（`kv_cache.py:157` 起，措辞是「使用 1.0 的缩放因子，如果这不是有意为之，请检查 checkpoint」）。这就是「未校准 KV 量化」的样子：不报错，只警告，精度可能已经掉了一片。
- 只支持 per-tensor scale（`kv_cache.py:135`，非单一 float 直接抛错）；per-token / per-head 的动态尺度走另一条路——`kv_cache_uses_per_token_head_scales()` 为真时内核在写缓存时现算（`kv_cache.py:99`），这时 `k_scale` 被置 1.0。
- FP8 有两种格式：`fp8_e4m3` 和 `fp8_e5m2`。`fp8` 等价于 e4m3（动态范围小、精度高），e5m2 动态范围大、精度低，注意力和量化的关系在 `vllm/model_executor/layers/attention/attention.py:235` 有专门判断（`q_scale` / `prob_scale` 的用途）。在 ROCm 那种 fp8_fnuz 平台上尺度还要乘 2（`kv_cache.py:115`）。
- 对精度敏感的层可以用 `--kv-cache-dtype-skip-layers` 跳过（可以写层号，也可以写 `sliding_window` 这类层类型），混合精度时会自动清理新分配的块。
- dense MLA 模型上还有更激进的格式：文档里给出 `kv_cache_dtype="nvfp4"` 把 512 个潜维存 NVFP4、64 个 RoPE 维存 FP8，**每 token 每层 352 字节**，而 FP8 是 576 字节（`vllm/docs/features/quantization/quantized_kvcache.md`）。这个数字可以直接反推容量收益：352/576 ≈ 0.61，同显存多存约 63%。

把 KV 量化的账和权重账放一起，才能看出它什么时候更值：

```python
GB = 1024**3
CARD = 80 * GB
W = 70e9
weights_fp8 = W * 1                  # 1 字节/参数
reserve = 2 * GB                     # 激活、临时缓冲、碎片
free = CARD - weights_fp8 - reserve
kv_token_bf16 = 2 * 80 * 8 * 128 * 2
print(f"80GB 卡：fp8 权重 {weights_fp8 / GB:.1f} GiB，预留 {reserve / GB:.0f} GiB，剩 {free / GB:.1f} GiB")
for name, b in (("bf16 KV", 2), ("fp8 KV", 1)):
    per_request = kv_token_bf16 / 2 * b * 32768
    print(f"{name}：一条 32K 请求 {per_request / GB:.2f} GiB → 装得下 {int(free // per_request)} 条")
```

```output
80GB 卡：fp8 权重 65.2 GiB，预留 2 GiB，剩 12.8 GiB
bf16 KV：一条 32K 请求 10.00 GiB → 装得下 1 条
fp8 KV：一条 32K 请求 5.00 GiB → 装得下 2 条
```

这组数字说明了一件事：**权重压到 fp8 之后，KV 量化对「能开多少并发」的作用往往比继续压权重更大**，因为剩下的显存里 KV 是唯一会随上下文长度线性增长的部分。

## 精度怎么测，什么时候不能省

精度不能靠「能跑通」判断。vLLM 仓库自己带了评测脚本：`tests/evals/gsm8k/`（文件头注释写着它是对 lm-eval-harness 的替代，为了更好控制和更快），用起来就是起一个服务端、跑同一套题、对比准确率。这个套路可以直接搬到你自己的选型里：

1. **同一份 checkpoint、同一组题、固定采样参数**（温度 0 或固定 seed）。量化前后各跑一遍，比任务准确率而不是只看困惑度——困惑度对 1% 级别的变化不敏感，但数学题会掉。
2. **分层测**：先只压权重（W8/W4），再压激活（W8A8），最后开 KV fp8。每加一层记录一次，否则出事时不知道是哪一层。
3. **看长上下文**：KV 量化的误差随序列长度累积，检索、多跳、长文档问答要单独测，不能用 512 token 的题代替。
4. **看尾延迟**：量化同样改变显存水位，进而改变抢占频率；容量能力也要进回归清单。

不能省的地方，可以按「错一个 token 代价多大」来分：

- **KV 量化最先放弃**：K 的尺度误差直接进 softmax 的指数，比 V 更敏感；检索/数学/代码这类需要长程精确的负载，宁可留着 bf16 KV 去调并发。
- **小模型叠加低比特不要做**：7B 以下的模型本来冗余就少，W4 再叠 KV fp8，掉点是常见的。
- **MoE 的路由层要谨慎**：路由是对 gate logits 做 top-k，一个很小的扰动就可能换专家；MoE 的量化设置通常按专家层单独调，而不是照搬 dense 的设置。
- **lm_head 和 embedding 默认别压**：它们占的参数比例不大，但错一个 logit 就改变采样分布。这就是为什么 `ignored_layers` / `modules_to_not_convert` 存在。
- **需要严格复现时不要开量化**：量化会引入另一个不确定性来源；要逐 token 可比，先确认后端支持批不变（见上面 `VLLM_BATCH_INVARIANT` 的讨论）。

!!! warning "三个最常见的踩坑"
    把 `--quantization` 传给一个已经量化好的 checkpoint：vLLM 会照着仓库里的说明覆盖或冲突，轻则报错「name not supported」，重则用错 scheme。已量化模型直接 `vllm serve <model>` 即可，方法从 `config.json` 读。

    给 `--kv-cache-dtype fp8` 却没做校准，日志里只有一条 warning，看着照常出结果，质量已经下降。上线前先确认 checkpoint 带 k/v scale，或者回头做校准。

    把「量化一定更快」当默认假设。先按 `roofline` 判断当前负载卡在带宽还是算力、批大小有没有吃满，再决定压哪个对象——这是量化页和性能页之间最重要的一条连接。

## 这一页的位置

量化在 vLLM 里是一条完整的链：checkpoint 格式（method）→ 每层方案（scheme）→ 内核（kernel）→ 前向里的一次调用。下一组页面会展开底层的算法本身（GPTQ 的逐层误差补偿、AWQ 的通道显著性、SmoothQuant 把难度从激活搬到权重），那里回答「怎么算出来的」；这一页回答的是「算出来之后怎么被 vLLM 用起来、在哪里会变快、在哪里会坏」。接着读 [性能调优与基准测试]({{base}}/project/llm-inference/vllm-perf/) 能把这里的假设换成实测；KV 量化的进一步压缩与卸载，见 [KV cache 进阶]({{base}}/project/llm-inference/kv-advanced/)。
