---
title: 采样与 logits 处理
summary: 一条 logits 出来之后，vLLM 按固定顺序改它：偏差、惩罚、禁词、强制，再除以温度，最后 min-p、top-k、top-p；采样用 Gumbel-max 而不是排序，随机性由 (seed, pos, token) 三个数决定。
points:
  - 温度、top-k、top-p、min-p 各自在做什么
  - 惩罚项：重复、频率、存在
  - logprobs 与结构化输出的约束解码
  - 随机数与可复现性：种子在批里怎么用
src: "[采样器源码](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/sample/sampler.py) · [SamplingParams](https://github.com/vllm-project/vllm/blob/main/vllm/sampling_params.py) · [top-k/top-p 内核](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/sample/topk_topp_sampler.py) · [min-p 内核](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/sample/min_p.py) · [Gumbel 采样](https://github.com/vllm-project/vllm/blob/main/vllm/v1/worker/gpu/sample/gumbel.py) · [结构化输出文档](https://docs.vllm.ai/en/latest/features/structured_outputs.html)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/lifecycle, llm-inference/lora-multimodal, llm-inference/vllm-codewalk, llm-inference/attention-backends, llm-inference/deepinfer-runtime, llm-inference/vllm-v1]
tags: [采样, temperature, top-p, min-p, logprobs, 结构化输出]
---

## 一个批里 32 条请求，采样参数各不相同

调度器把 32 条请求拼成一批，前向只算一次，出来的 logits 是一个 `[行数, 词表]` 的矩阵。接下来每一行要走各自的采样参数：这条温度 0.7、top-p 0.9，那条 greedy、带存在惩罚，还有一条开了 JSON 语法约束。

问题是：**采样参数是每请求的，内核是整批的**。vLLM V1 的做法是在 GPU 上放一张 per-request 状态表（`UvaBackedTensor`，CPU 改、GPU 读），内核按行索引自己的那一条。所有加工步骤都是这样一次把整批改完，不在 Python 里逐条循环。

本文按代码里的实际顺序拆开：先看流水线顺序为什么重要，再逐个看每一步的数学，最后讲随机性、logprobs 和约束解码。源码在 `vllm/v1/worker/gpu/sample/` 下（2026-12-23 的 main，`2bf3418`）。

{{fig:sampling-logits-pipeline|一条 logits 的加工顺序：bias 与惩罚在温度之前，min-p 在 top-k/top-p 之前，采样用 argmax 不用排序。}}

## 顺序就是语义：五步加工

`Sampler.__call__()` 只是按固定次序调用几个阶段。真正决定分布的是 `apply_sampling_params()`（`sampler.py` 第 226 行起），顺序如下：

1. **logits 处理器链**：`logit_bias → penalties → bad_words → 自定义`。`sampler.py` 第 71–72 行的注释把话说明白了：bias 是加法、penalties 是缩放，「两者不可交换」。所以顺序不是风格问题，写反了分布就不同。
2. **强制阶段**：thinking 预算的强制结束符放在最后（第 261–263 行），注释说得很直接——前面任何阶段都不能把强制出来的标记改掉或削弱。
3. **除以温度**：`logits / T`，原地改（第 266 行，核在 `gumbel.py`）。
4. **min-p**：在这份已经除过温度的 logits 上算阈值（第 271 行，核在 `min_p.py`）。
5. **top-k / top-p**：只在有人用了才跑（第 277 行，核在 `topk_topp_sampler.py`）。

还有一个容易忽略的短路：`apply_sampling_params` 开头判断 `needs_logits_processing`，整批都不需要加工时直接返回原 logits（第 238–239 行），连拷贝到 fp32 的步骤都跳过。全 greedy、无惩罚、无约束的批走的就是这条路。什么算「需要加工」？`states.py` 第 92–97 行给了判据：温度不为 0，并且至少一项偏离默认（温度不是 1、min_p 非 0、top_k 不等于词表大小、top_p 不等于 1）。

## 温度：先缩放 logits，再谈分布

温度为 $T$ 时，模型分布是

$$p_i=\frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}$$

$T \to 0$ 退化为 argmax；$T>1$ 把分布压平。vLLM 的实现是直接改 logits：`_temperature_kernel` 把 `logits` 除以 $T$，对 $T=0$ 或 $T=1$ 的行**提前返回**，连 load 都不做（`gumbel.py` 第 34–36 行）。所以「温度 0」不是一个特殊分支，而是这条核里 `temp == 0` 时直接取 argmax。

一个边界情况：`sampling_params.py` 第 33 行定义 `_MAX_TEMP = 1e-2`，`__post_init__` 把 `0 < T < 1e-2` 抬到 `1e-2` 并打警告（第 576–584 行），理由是再小容易出 nan/inf。这是**有意牺牲精度换数值安全**：想要「几乎贪心」应当直接给 0，而不是给一个极小的数。

## top-k：阈值法，不是排序截断

直觉写法是「排序、取前 k 个」。vLLM 的参考实现（`apply_top_k_top_p_pytorch`，`topk_topp_sampler.py` 第 248–256 行）更省一步：

- 先把整行**升序**排序；
- 取第 $k$ 大的值作为阈值（`logits_sort.size(1) - k` 位置的那个值）；
- `logits < 阈值` 的置 `-inf`，等于阈值的保留。

于是**实际保留数 ≥ k**：并列第 k 的 token 一个都不删。这个细节在温度低、多个 token 分数相同时会体现出来。

`top_k` 的默认值是 0，在 `states.py` 第 74–76 行被翻译成「词表大小」——不设就是全留；`top_k` 大于词表或为负同样按全留处理。

## top-p：升序掩尾巴，和「从顶部累加」等价

top-p 是核采样：只留累计概率达到 $p$ 的最小集合。vLLM 的实现是从**尾巴**切（`topk_topp_sampler.py` 第 258–265 行）：

1. 对升序排列的 logits 做 softmax（被 top-k 打过 `-inf` 的位置概率为 0）；
2. 沿升序做累积和 `probs_sum`；
3. `probs_sum <= 1 - p` 的位置置 `-inf`；
4. 至少留一个：`top_p_mask[:, -1] = False`。

为什么等价于常见定义？设降序概率 $q_1 \ge q_2 \ge \cdots$。升序累积和在 $q_k$ 处的值是 $1-\sum_{j<k} q_j$，被掩掉的条件 $1-\sum_{j<k}q_j \le 1-p$ 就是 $\sum_{j<k} q_j \ge p$——恰好是「排名更高的那批已经够 $p$ 了，这个可以扔」。两种定义只差不等于号的闭开边界，下面用代码对一遍。

{{fig:sampling-truncate-stages|同一个 8 token 例子：÷T 之后逐级过 min-p、top-k、top-p，灰色格子是被置为 −inf 的 token。}}

## min-p：一个相对阈值，位置很关键

min-p 的规则是「概率低于最大概率的 $\min_p$ 倍就扔」，即 $p_i \ge \min_p \cdot p_{\max}$。写在对数空间就是一条阈值线：

$$z_i \ge z_{\max} + \ln(\min_p)$$

`min_p.py` 第 35 行就是这一句：`threshold = max_val + tl.log(min_p)`。核扫两遍词表：第一遍求最大值，第二遍打掩码；`min_p == 0` 的行直接返回。

两个实现上的后果值得记住：

- **它在 ÷T 之后执行**。所以 min-p 作用在已经调过温度的分布上：$T$ 大一点，$z_{\max}$ 变小，阈值也随之平移，被扔掉的集合会变。
- **它和 top-p 的顺序不能换**。min-p 先砍掉低于相对阈值的尾部，top-p 再在这份分布上按质量切；先 top-p 后 min-p 会切出不同的集合。这也是页面上把它画成流水线独立一环的原因。

## 惩罚项：三个不同的东西，共享一份计数

这三个参数名字相近、机制完全不同（`penalties.py` 第 161–181 行）：

| 参数 | 作用范围 | 对 logits 做什么 | 默认值 |
| --- | --- | --- | --- |
| `repetition_penalty` | prompt + 已生成 | 出现过：正数除以它、负数乘以它 | 1.0 |
| `frequency_penalty` | 只算已生成 | 减去 $f \times$ 出现次数 | 0.0 |
| `presence_penalty` | 只算已生成 | 减去 $p \times$（出现过 ? 1 : 0） | 0.0 |

「出现过」的判定用两个结构：prompt 侧是按位压缩的 `prompt_bin_mask`（每 32 个 token 一个 int32），输出侧是整数计数表 `output_bin_counts`（`max_num_reqs × 词表大小` 个 int32）。后者是这份状态里最占显存的东西，源码注释自己承认「很少用到，但可以非常大，占几 GB」（第 43–47 行）。按 256 并发、词表 128000 算，这张表是 125 MB——**不开额外惩罚的部署，这笔显存是白付的**。

还有一个语义坑来自顺序：三个惩罚都在除以温度**之前**施加，所以实际看到的是 $(z_i - f\cdot c_i)/T$。同一个 `frequency_penalty=0.5`，在 $T=0.7$ 时比在 $T=1.2$ 时强得多。

## logprobs：在哪一步取分，决定了它是什么

`logprobs_mode` 有四个取值（`vllm/config/model.py` 第 129–136 行），默认 `raw_logprobs`（同文件第 330 行）：

| 模式 | 取分时机 | 含义 |
| --- | --- | --- |
| `raw_logits` | 惩罚/温度之前 | 原始 logits 值，不是对数概率 |
| `raw_logprobs` | 惩罚/温度之前 | 对原始 logits 做 log_softmax |
| `processed_logits` | top-k/top-p 之后 | 加工后的 logits |
| `processed_logprobs` | top-k/top-p 之后 | 加工后分布的对数概率 |

**默认值不是最终采样分布**。`raw_logprobs` 在温度与截断之前取分——如果这条请求 $T=0.8$ 又开了 top-p，返回的「概率」既不是模型原始分布，也不是采样分布。要让返回的概率与真正抽样的分布一致，得显式设 processed 系列；代价是这时不能走 fused 采样核（`sampler.py` 第 310–315 行把它列为退化条件之一）。

条数与校验：接口总返回被采样 token 的分数，所以 `logprobs=n` 可能出 $n+1$ 条（`sampling_params.py` 字段说明）；`logprobs=-1` 表示全词表；只需要少数几个 token 时用 `logprob_token_ids`，比 `-1` 省得多；上限由 `model_config.max_logprobs` 校验。输出里还带 `selected_token_ranks`（`vllm/v1/outputs.py` 的 `LogprobsTensors`），即被选中的 token 排在第几名——调试截断问题时比看分数直观。

## 约束解码：一张位掩码，在采样之前

结构化输出不动采样公式，只做一件事：**在算完 logits 之后、进采样器之前，把语法不允许的 token 置 `-inf`**。位置见 `vllm/v1/worker/gpu/model_runner.py` 第 1862–1872 行，`apply_grammar_bitmask` 就在 `compute_sample_logits` 之后、`self.sampler(...)` 之前。于是后续惩罚、温度、截断都作用在 `-inf` 上，禁止关系一路保持。

{{fig:sampling-grammar-mask|语法位掩码从调度器到 logits 的路径：每行 ⌈V/32⌉ 个 int32，置 −inf 后再进采样流水线。}}

职责分在两边：

- **调度器一侧**（CPU）：`Scheduler.get_grammar_bitmask()`（`vllm/v1/core/sched/scheduler.py` 第 2645 行）调用 `StructuredOutputManager.grammar_bitmask()`（`vllm/v1/structured_output/__init__.py` 第 353 行），由后端的 `grammar.fill_bitmask()` 逐行填位；后端可选 `xgrammar` / `guidance` / `outlines`，默认 `auto`（`vllm/config/structured_outputs.py` 第 10、17 行）。
- **worker 一侧**（GPU）：`StructuredOutputsWorker.apply_grammar_bitmask()`（`vllm/v1/worker/gpu/structured_outputs.py`）用 triton 核扫 logits，位掩码经 UVA 池读入，因为核里每个 32 位字只读一次。

代价是三笔：**每步的掩码体积**、**每步的拷贝**、**CPU 填掩码的延迟**。算体积：词表 128000 时一行是 4000 个 int32 = 16 KB；批里 256 条语法请求就是 4 MB/步。填掩码在 CPU 上做，请求数超过 128 时并行提交（`fill_bitmask_parallel_threshold = 128`，同文件第 78 行）。开了投机解码时，一个请求还要占 $1 + $ 投机位 行（`mask_stride`），掩码体积成倍上升。

什么时候不该用：需要模型自由发挥的场景（强约束会改变分布，这和投机解码的「无损」不是一回事）；以及语法极复杂、编译时间超过请求本身价值的一次性批处理。

同类的「改 logits」机制还有 `logit_bias`、`allowed_token_ids`、`bad_words`，它们与语法掩码走同一段路，只是施加点更靠前。

## 批内随机性：Gumbel-max 与三把钥匙

vLLM 的随机采样不排序、不构造 `probs`，而是加噪声再 argmax（Gumbel-max 恒等式）：

$$\arg\max_i \left( \frac{z_i}{T} + g_i \right) \sim \mathrm{softmax}(z/T), \qquad g_i = -\ln(-\ln u_i)$$

噪声不是从 RNG 队列里顺序取，而是**算出来**的：`murmur3_hash32(seed, pos, token)`（`gumbel.py` 第 105–116 行）给出 32 位随机数，再转成 $(0,1)$ 的均匀数。三个输入就是三把钥匙：

- **seed**：请求级种子，存在 per-request 状态里；未指定时用 `np.random.randint` 取一个 int64（`states.py` 第 81–83 行），同时用 `seeds_set` 记下「用户是否显式给了」。
- **pos**：当前 token 的位置。所以同一请求不同步的噪声互相独立；投机解码里草稿用 `pos + 2^{30}` 的加盐，避免草稿与验证共用同一份噪声（`gumbel.py` 第 15–19 行）。
- **token**：词表下标。同一个 token 在同一位置拿到的噪声相同，这让「按分布重放」成为可能。

{{fig:sampling-gumbel-key|噪声由 seed、pos、token 三个数哈希得到：批里加不加别的请求，不会改我这条请求的噪声。}}

这套设计直接带来三件事，也带来三个限制：

1. **批内独立**。噪声只依赖自己的三把钥匙，别的请求怎么变都不影响。但注意：批大小仍会改变 logits 本身（不同 batch shape 会选不同内核、不同归约顺序），所以「完全可复现」还需要 `VLLM_BATCH_INVARIANT`（`vllm/envs.py` 第 666–668 行，要求 SM ≥ 9.0）。
2. **fused 采样核与显式 seed 互斥**。FlashInfer 的采样核用自己的随机源，不读 per-request seed，所以 `fused_sampler_eligible` 在「批里有 greedy 请求」或「批里有显式 seed」时为 False（`sampler.py` 第 310–318 行），整批退回 `apply_top_k_top_p + gumbel_sample` 的通用路径。想要可复现，就得接受这条慢一点的路。
3. **n > 1 靠平移种子**。多个候选输出被拆成多个子请求，每个子请求 `seed = 父 seed + index`（`vllm/v1/engine/parallel_sampling.py` 第 85–90 行）；不指定 seed 时子请求共享同一份参数对象。

## 把数算一遍

先验证截断：复刻 `topk_topp_sampler.py` 的顺序，和「从顶部按 p 累加」的常见写法对比：

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def vllm_filter(z, min_p=0.0, k=None, p=None):
    """复刻 topk_topp_sampler.py + min_p.py：升序排序 → min_p → top-k 阈值 → 升序 cumsum 掩尾巴。"""
    idx = np.argsort(z)                # 升序下标
    zs = z[idx].astype(float).copy()
    if min_p > 0:
        thr = zs[-1] + np.log(min_p)   # min_p.py: max_val + log(min_p)
        zs = np.where(zs < thr, -np.inf, zs)
    if k is not None:
        kth = zs[-k]                   # 第 k 大的值，等于它的全留
        zs = np.where(zs < kth, -np.inf, zs)
    if p is not None:
        cum = np.cumsum(softmax(zs))
        drop = cum <= 1 - p
        drop[-1] = False               # 至少留一个
        zs = np.where(drop, -np.inf, zs)
    out = np.full_like(z, -np.inf, dtype=float)
    out[idx] = zs
    return out

def hf_style_top_p(z, p):
    """常见写法：降序累加，累积到 p 为止。"""
    order = np.argsort(-z)
    probs = softmax(z)[order]
    keep = np.cumsum(probs) - probs < p
    keep[0] = True
    out = np.full_like(z, -np.inf, dtype=float)
    out[order[keep]] = z[order[keep]]
    return out

z = np.array([3.0, 2.2, 1.5, 1.0, 0.2, -0.5, -1.2, -2.0])
zt = z / 0.8
kept_v = np.where(np.isfinite(vllm_filter(zt, 0.1, None, 0.9)))[0].tolist()
kept_h = np.where(np.isfinite(hf_style_top_p(zt, 0.9)))[0].tolist()
print("保留 token（min_p=0.1, top_p=0.9）:", kept_v)
print("与「从顶部累加」一致:", kept_v == kept_h)
print("先 min_p 后 top_p:", np.where(np.isfinite(vllm_filter(zt, 0.1, None, 0.9)))[0].tolist())
print("先 top_p 后 min_p:", np.where(np.isfinite(hf_style_top_p(vllm_filter(zt, 0.1), 0.9)))[0].tolist())
ties = np.array([2.0, 2.0, 2.0, 1.0, 0.5])
print("top_k=2 且并列全留:", np.where(np.isfinite(vllm_filter(ties, k=2)))[0].tolist())
```

```output
保留 token（min_p=0.1, top_p=0.9）: [0, 1, 2]
与「从顶部累加」一致: True
先 min_p 后 top_p: [0, 1, 2]
先 top_p 后 min_p: [0, 1, 2]
top_k=2 且并列全留: [0, 1, 2]
```

再验证噪声与内存账：

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def gumbel_draw(seed, pos, n):
    """模拟 gumbel.py 的 murmur3(seed, pos, token)：噪声只由这三件事决定。"""
    rng = np.random.default_rng((seed, pos, 0))
    u = rng.uniform(1e-12, 1.0, size=n)
    return -np.log(-np.log(u))

z = np.array([2.0, 1.5, 1.0, 0.4, -0.3, -1.0])
T = 0.7
zt = z / T
a = gumbel_draw(20261223, 17, len(z))
print("同 (seed,pos) 两次噪声相同:", bool(np.allclose(a, gumbel_draw(20261223, 17, len(z)))))
print("换 pos 噪声改变:", bool(not np.allclose(a, gumbel_draw(20261223, 18, len(z)))))

wins = np.zeros(len(z), dtype=int)
for pos in range(20000):
    wins[np.argmax(zt + gumbel_draw(1, pos, len(z)))] += 1
print("目标 softmax(z/T):", np.round(softmax(zt), 3).tolist())
print("Gumbel 采样频率:  ", np.round(wins / wins.sum(), 3).tolist())
print("温度 0 等价 argmax:", int(np.argmax(z)))
print("n=3 的子种子（seed=7）:", [7 + i for i in range(3)])

vocab, batch, max_reqs = 128000, 256, 256
print(f"语法掩码一行 {vocab // 32} 个 int32 = {vocab // 8 / 1024:.0f} KB；{batch} 行 = {vocab // 8 * batch / 1024**2:.1f} MB")
print(f"惩罚计数表：{max_reqs} × {vocab} × 4 B = {max_reqs * vocab * 4 / 1024**2:.0f} MB")
```

```output
同 (seed,pos) 两次噪声相同: True
换 pos 噪声改变: True
目标 softmax(z/T): [0.531, 0.26, 0.127, 0.054, 0.02, 0.007]
Gumbel 采样频率:   [0.531, 0.259, 0.127, 0.056, 0.02, 0.007]
温度 0 等价 argmax: 0
n=3 的子种子（seed=7）: [7, 8, 9]
语法掩码一行 4000 个 int32 = 16 KB；256 行 = 3.9 MB
惩罚计数表：256 × 128000 × 4 B = 125 MB
```

## 常见误区

1. **以为 `logprobs` 返回的是采样分布。** 默认 `raw_logprobs` 在温度和截断之前取分；要对上必须切到 processed 模式，并接受通用采样路径。
2. **把 top-k 当「严格留 k 个」。** 等于第 k 大值的 token 全留，实际数可能多于 k。
3. **以为 min-p 和 top-p 可以随便换序。** 两者都改集合，顺序不同集合不同；vLLM 的固定顺序是 min-p 在前。
4. **用极小温度代替 0。** `_MAX_TEMP = 1e-2` 会把它抬回去；要贪心就直接给 0。
5. **开了存在/频率惩罚却以为只多花时间。** 它要分配 `请求数 × 词表` 的 int32 计数表，按 256 并发、128k 词表是 125 MB。
6. **想复现却只固定 seed。** 显式 seed 会把整批踢出 fused 采样核，批大小还会改 logits 的归约顺序；严格复现要开 `VLLM_BATCH_INVARIANT`。

下一步：[Attention 后端全家桶]({{base}}/project/llm-inference/attention-backends/) 看这张 `[行数, 词表]` 矩阵之前那一步——注意力内核——为什么还要按硬件和 KV 布局分那么多家。
