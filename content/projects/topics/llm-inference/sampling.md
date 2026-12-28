---
title: 采样与 logits 处理
summary: 用八个词元逐步重算截断后的分布，构造一个交换 min-p 和 top-p 就改变候选的反例。沿 vLLM 的采样路径区分模型、语法约束与实际抽样三个取分位置。
points:
  - 截断顺序、并列分数与有效候选数
  - 重复、频率与存在惩罚的状态开销
  - 区分模型、语法约束与实际抽样的分数
  - 请求级噪声与可复现性
src: "[采样器源码](https://github.com/vllm-project/vllm/blob/2bf3418/vllm/v1/worker/gpu/sample/sampler.py) · [采样参数](https://github.com/vllm-project/vllm/blob/2bf3418/vllm/sampling_params.py) · [各项处理内核](https://github.com/vllm-project/vllm/tree/2bf3418/vllm/v1/worker/gpu/sample) · [语法掩码管理](https://github.com/vllm-project/vllm/blob/2bf3418/vllm/v1/structured_output/__init__.py) · [批组成无关性](https://docs.vllm.ai/en/latest/features/batch_invariance/)"
verified: 2026-12-28
updated: 2026-12-28
math: true
ran: Python 3.12.16
see_also: [llm-inference/lifecycle, llm-inference/lora-multimodal, llm-inference/vllm-codewalk, llm-inference/attention-backends, llm-inference/deepinfer-runtime, llm-inference/vllm-v1]
tags: [采样, temperature, top-p, min-p, logprobs, 结构化输出]
---

## 一个批里 32 条请求，采样参数各不相同

调度器把 32 条请求拼成一批，前向只算一次，出来的 logits 是一个 `[行数, 词表]` 的矩阵。接下来每一行要走各自的采样参数：这条温度 0.7、top-p 0.9，那条 greedy、带存在惩罚，还有一条开了 JSON 语法约束。

模型前向把多条请求合在一起，如何让不同的采样规则仍然各自生效？本文跟踪 vLLM 提交 `2bf3418` 的 `vllm/v1/worker/gpu/sample/` 路径。它按请求保存温度、截断参数和种子，再由行号映射找到对应记录。下文的手算和 NumPy 程序用于对照数学结果，未在 GPU 上运行 vLLM。

{{fig:sampling-logits-pipeline|通用采样路径中的分数处理和取分位置。语法位掩码在这条流程之前已经应用。图中省略了可选的自定义处理器。}}

## 顺序就是语义：五步加工

沿 `Sampler.sample` 读下去。它先让 `apply_sampling_params` 暂时跳过 top-k 和 top-p，再联合批内设置与后端能力决定最后两种截断由哪条路径执行。

1. 依次应用偏置、惩罚、禁词和自定义处理器。若一个出现过的词元得分为 2，偏置为 1，正值的重复惩罚系数为 2，先加再除得到 1.5，先除再加得到 2。
2. 在处理器之后应用思考预算的强制结束逻辑。冲突的约束必须在目标配置上验证，特别是强制标记是否同时符合外层语法。
3. 按请求的温度缩放 logits。温度为零时跳过除法。
4. 在温度处理之后，用 min-p 剔除相对概率过小的词元。
5. 需要 top-k 或 top-p 时，通用路径先做截断再运行 Gumbel 采样。符合条件的后端也可能将截断与采样合并。

`needs_logits_processing` 同时考虑基本采样参数、思考预算和各个处理器的返回值。只有整批都无需这部分加工时，才提前返回输入，跳过向连续 FP32 张量的复制。例如单纯的贪心请求可以走这条捷径，带惩罚项的贪心请求仍可能需要改分。跳过加工也不等于一定贪心，温度为 1 且不截断的普通随机采样也可以直接使用原始分数。

## 温度：先缩放 logits，再谈分布

温度为 $T$ 时，模型分布是

$$p_i=\frac{\exp(z_i/T)}{\sum_j \exp(z_j/T)}$$

在最大值唯一时，$T \to 0^+$ 的极限集中在最大项。若多个最高值并列，正温度的极限在并列项间平分概率，与程序直接取一个 argmax 可能不同。`gumbel.py` 的 `_temperature_kernel` 在温度为 0 或 1 时跳过缩放。后面的 `gumbel_noised_argmax` 对温度为 0 的行跳过加噪，才得到贪心结果。

`SamplingParams` 对 $0<T<0.01$ 的请求抬高到 0.01 并记录警告。需要贪心时直接给 0，尤其要用并列或近似并列的分数验证温度选择和最终策略。

## top-k 的阈值遇到并列时

[PyTorch 参考路径](https://github.com/vllm-project/vllm/blob/2bf3418/vllm/v1/worker/gpu/sample/topk_topp_sampler.py)先升序排序，然后取第 $k$ 大的值作为阈值。严格小于阈值的分数被置为负无穷，等于阈值的保留。要数的是**处理后仍为有限值的候选数**。

- 对 [2, 2, 2, 1] 取前二，第三个 2 也会保留，实际留下三个。
- 若前置掩码已经把四项中的三项设为负无穷，取前二的阈值就是负无穷。原先被屏蔽的项不会因此复活，实际只剩一个。

这两个例子只验证该参考实现。其他后端的并列处理要按实际内核另测。API 的 `top_k=0` 表示关闭，内部状态把不大于零或超过词表的 k 折算为词表大小。公共参数校验会拒绝小于 −1 的值，不要拿内部兼容分支代替入口校验。

## top-p：升序掩尾巴，和「从顶部累加」等价

top-p 是核采样：只留累计概率达到 $p$ 的最小集合。继续看上面的 PyTorch 参考路径。

1. 对升序排列的 logits 做 softmax（被 top-k 打过 `-inf` 的位置概率为 0）；
2. 沿升序做累积和 `probs_sum`；
3. `probs_sum <= 1 - p` 的位置置 `-inf`；
4. 至少留一个：`top_p_mask[:, -1] = False`。

为什么等价于常见定义？设降序概率 $q_1 \ge q_2 \ge \cdots$。升序累积和在 $q_k$ 处的值是 $1-\sum_{j<k} q_j$，被掩掉的条件 $1-\sum_{j<k}q_j \le 1-p$ 就是 $\sum_{j<k} q_j \ge p$——恰好是「排名更高的那批已经够 $p$ 了，这个可以扔」。在精确算术、相同并列顺序和同一份输入分布下，边界判断一致。浮点累加的误差和相等分数的排序方式仍可能改变临界处的结果。

{{fig:sampling-truncate-stages|同一组八个词元逐级经过 min-p、top-k 和 top-p。每行都在当前候选上重新归一化。灰格表示已经移除的词元，显示值取三位小数。}}

## min-p：一个相对阈值，位置很关键

取相对阈值 $0<m\leq1$。保留条件 $p_i\geq m p_{\max}$ 等价于

$$\frac{z_i}{T} \geq \frac{z_{\max}}{T}+\ln m,\qquad z_{\max}-z_i\leq -T\ln m.$$

这里 $z$ 为缩放前的分数，$T>0$。允许的分数差随温度升高而变大，和最大分数的正负无关。参数 m 为零时直接关闭这一环。举例说，取 $m=0.1$，一个落后最高分 1.5 的词元在 $T=0.5$ 时超过允许差值约 1.15，在 $T=1$ 时则处于约 2.30 的范围内。

再看一组会暴露顺序差异的权重 [60, 25, 10, 5]，令 m 为 0.2，top-p 为 0.68。先做 min-p，阈值为 12，只剩 60 和 25。重新归一化后第一项占 $60/85\approx0.706$，单独就够了。若先做 top-p，第一项在原分布只占 0.6，还得带上第二项。再做 min-p，两项都在阈值以上。文末用两段真正相反的调用顺序验证。

## 惩罚项：三个不同的东西，共享一份计数

这三个参数名字相近、机制完全不同（`penalties.py` 中计算重复与输出频次的部分）：

| 参数 | 作用范围 | 对 logits 做什么 | 默认值 |
| --- | --- | --- | --- |
| `repetition_penalty` | prompt + 已生成 | 出现过：正数除以它、负数乘以它 | 1.0 |
| `frequency_penalty` | 只算已生成 | 减去 $f \times$ 出现次数 | 0.0 |
| `presence_penalty` | 只算已生成 | 减去 $p \times$（出现过 ? 1 : 0） | 0.0 |

[惩罚状态](https://github.com/vllm-project/vllm/blob/2bf3418/vllm/v1/worker/gpu/sample/penalties.py)中，提示词记录 `prompt_bin_mask` 按位压缩，每 32 个词元编号占一个 int32。输出记录 `output_bin_counts` 对每个编号单独保存一个 int32。若最大请求槽数为 256、词表大小为 128000，输出计数表的数据区为 131072000 字节，恰好 125 MiB。这份实现初始化状态时已经分配两张表，当前只来一条请求或暂时不用惩罚也不能据此把表的容量扣掉。

还有一个语义坑来自顺序：三个惩罚都在除以温度**之前**施加，所以实际看到的是 $(z_i - f\cdot c_i)/T$。同一个 `frequency_penalty=0.5`，在 $T=0.7$ 时比在 $T=1.2$ 时强得多。

## logprobs：在哪一步取分，决定了它是什么

[模型配置](https://github.com/vllm-project/vllm/blob/2bf3418/vllm/config/model.py)默认使用 `raw_logprobs`。下表讨论新生成词元的分数。

| 模式 | 取分时机 | 含义 |
| --- | --- | --- |
| `raw_logits` | 惩罚/温度之前 | 采样器入口处的 logits 值 |
| `raw_logprobs` | 惩罚/温度之前 | 对采样器入口分数做 log_softmax |
| `processed_logits` | top-k/top-p 之后 | 加工后的 logits |
| `processed_logprobs` | top-k/top-p 之后 | 加工后分布的对数概率 |

分清「原始」是相对于哪一步。若采样器前没有约束，raw_logprobs 对应模型本来的对数概率，即使随后要除以温度并截断。若前面已经应用语法掩码，采样器入口看到的就是掩码后的向量。processed_logits 仍是分数，只有在它上面做归一化，才得到通用随机采样路径的候选概率。贪心策略则直接选最大项，不能把分数的 softmax 当成贪心选择频率。

做个不依赖框架的自测。取三个指数权重 6、3、1，语法禁止第三个词元。温度 0.5 会使未屏蔽的指数权重分别变成原来的平方。下面打印的是概率，实际 logprobs 字段还要取自然对数。

```python
from fractions import Fraction

def norm(weights):
    den = sum(weights)
    return [str(Fraction(w,den)) for w in weights]

raw = [6,3,1]
grammar = [6,3,0]
cold = [w*w for w in grammar]
for name, vals in [("模型", raw), ("采样器入口", grammar),
                   ("温度 0.5", cold), ("再取 top-k=1", [36,0,0])]:
    print(name, norm(vals))
```

```output
模型 ['3/5', '3/10', '1/10']
采样器入口 ['2/3', '1/3', '0']
温度 0.5 ['4/5', '1/5', '0']
再取 top-k=1 ['1', '0', '0']
```

第一项在四处依次占 0.6、约 0.667、0.8 和 1。若服务同时有语法与截断，拿某一次抽样的分数做[整条序列评分]({{base}}/project/llm-inference/sequence-scoring/)前，应先确认自己需要哪一处的分布。

条数与校验：接口总返回被采样 token 的分数，所以 `logprobs=n` 可能出 $n+1$ 条（`sampling_params.py` 字段说明）；`logprobs=-1` 表示全词表；只需要少数几个 token 时用 `logprob_token_ids`，比 `-1` 省得多；上限由 `model_config.max_logprobs` 校验。输出里还带 `selected_token_ranks`（`vllm/v1/outputs.py` 的 `LogprobsTensors`），即被选中的 token 排在第几名——调试截断问题时比看分数直观。

## 约束解码：一张位掩码，在采样之前

沿[模型运行器](https://github.com/vllm-project/vllm/blob/2bf3418/vllm/v1/worker/gpu/model_runner.py)查找 `compute_sample_logits`、`apply_grammar_bitmask` 和 `self.sampler`。常规语法约束发生在算出模型分数之后、送入采样器之前，当前不能接受的词元置为负无穷。普通的有限加法和正温度缩放会保持它们被屏蔽。能重写整行的自定义处理器和强制输出仍需要专门检查。

{{fig:sampling-grammar-mask|调度器按请求生成语法位掩码，工作进程在采样器入口前应用。图中按普通自回归请求计算。}}

调度端由语法后端填充掩码。该版本只有在结构化请求超过 128 条且投机验证位数为零时才进入对应的并行填充路径。工作端的 [StructuredOutputsWorker](https://github.com/vllm-project/vllm/blob/2bf3418/vllm/v1/worker/gpu/structured_outputs.py) 通过 UVA 缓冲准备索引与位图，设备内核按位应用掩码。

对词表大小 V，每行需要 $\lceil V/32\rceil$ 个 int32。V 为 128000 时每行 16000 字节，256 行共 4096000 字节，约 3.906 MiB。普通自回归投机验证若最多有 s 个草稿位置，每条结构化请求预留 $1+s$ 行，额外的一行用于奖励或常规词元。扩散模式的行跨度按 s 计算。这里是掩码有效区的容量，实际传输量和耗时还需分别观测。

什么时候不该用：需要模型自由发挥的场景（强约束会改变分布，这和投机解码的「无损」不是一回事）；以及语法极复杂、编译时间超过请求本身价值的一次性批处理。

还要分清偏置和禁词的位置。`logit_bias`、`allowed_token_ids` 和 `bad_words` 属于采样器内部的处理逻辑，发生在上述语法掩码之后。若多个允许集合的交集为空，需要在接口层明确错误处理，不能指望后面的 top-p 从全负无穷里选出一个合法词元。

## 批内随机性：Gumbel-max 与三把钥匙

沿通用路径查看最后的随机抽样。若每项独立取标准 Gumbel 噪声，加噪后取最大值就能按相应分布采样。前面的截断步骤仍有可能使用排序。

$$\arg\max_i \left( \frac{z_i}{T} + g_i \right) \sim \mathrm{softmax}(z/T), \qquad g_i = -\ln(-\ln u_i)$$

这里 $u_i$ 是开区间 $(0,1)$ 的均匀随机数。[Gumbel 核](https://github.com/vllm-project/vllm/blob/2bf3418/vllm/v1/worker/gpu/sample/gumbel.py)用种子、生成位置和词元编号构造伪随机值。不同精度路径对均匀数及其尾部处理有所区别。未显式指定种子时，[请求状态](https://github.com/vllm-project/vllm/blob/2bf3418/vllm/v1/worker/gpu/sample/states.py)为请求生成种子，并另外记录用户是否指定过它。

{{fig:sampling-gumbel-key|按请求定位噪声。下半部数值用 NumPy 演示温度为 1 时的加法和最大值选择，不对应某一次 GPU 内核输出。}}

**可以复现哪些东西？** 同一个实现和同一组输入下，批内多一条请求不会直接改变这三个索引。但换批大小可能改变模型前向的数值归约顺序，近似并列的候选尤其敏感。检查每个位置的分数和选择结果，必要时在支持的模型与硬件上测试 `VLLM_BATCH_INVARIANT`，再记录服务版本与所有采样选项。

**什么时候换路径？** 要使用这里的融合采样，还要满足后端支持、批中需要 top-k 或 top-p、没有贪心或显式种子的请求，并且没有要返回的 processed 分数。加入一条带种子的请求，可能把整批切回通用路径。仅凭采样参数不能事先断言哪种路径一定更快。

**多候选如何分开？** 在[并行采样实现](https://github.com/vllm-project/vllm/blob/2bf3418/vllm/v1/engine/parallel_sampling.py)中，若用户指定种子，多个候选按父种子加子序号分配。不同请求显式指定相同种子时，不能假定它们一定使用不同的随机流。

## 把数算一遍

下面用 Python 3.12.16 和 NumPy 2.3.5 复算图中的前三道截断。升序与降序两种 top-p 必须吃到同一份前处理结果。其后分别构造并列、掩码不足和交换顺序的反例。约定分数中至少有一个有限候选，且不含正无穷或 NaN。

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def keep(z):
    return np.flatnonzero(np.isfinite(z)).tolist()

def minp(z, m):
    if m == 0:
        return z.copy()
    return np.where(z < z.max()+np.log(m), -np.inf, z)

def topk(z, k):
    if k <= 0 or k >= len(z):
        return z.copy()
    return np.where(z < np.sort(z)[-k], -np.inf, z)

def topp(z, p):
    order = np.argsort(z)
    drop = softmax(z[order]).cumsum() <= 1-p
    drop[-1] = False
    out = z.copy()
    out[order[drop]] = -np.inf
    return out

def descending(z, p):
    order = np.argsort(-z)
    total = 0.0
    probs = softmax(z)
    out = np.full_like(z, -np.inf)
    for i in order:
        out[i] = z[i]
        total += probs[i]
        if total >= p:
            break
    return out

z = np.array([3., 2.2, 1.5, 1., 0.2, -0.5, -1.2, -2.])
a = minp(z/0.8, 0.025)
b = topk(a, 4)
c = topp(b, 0.9)
for stage in [a,b,c]:
    print(keep(stage), np.round(softmax(stage)[keep(stage)], 3).tolist())
assert keep(c) == keep(descending(b, 0.9))
for scores in [[2.,2.,2.,1.],[2.,-np.inf,-np.inf,-np.inf]]:
    print("k=2", keep(topk(np.array(scores),2)))

t = np.log([60.,25.,10.,5.])
print("先 min-p", keep(topp(minp(t, 0.2), 0.68)))
print("先 top-p", keep(minp(topp(t, 0.68), 0.2)))
```

```output
[0, 1, 2, 3, 4] [0.612, 0.225, 0.094, 0.05, 0.018]
[0, 1, 2, 3] [0.624, 0.229, 0.096, 0.051]
[0, 1, 2] [0.657, 0.242, 0.101]
k=2 [0, 1, 2]
k=2 [0]
先 min-p [0]
先 top-p [0, 1]
```

先观察三个保留集合，再核对各行概率是否在本行重新归一化。把最后一个例子的 p 改成 0.9，两种顺序都会留下词元 0 和 1。单独挑一个恰好相同的结果无法证明两个操作可交换。

下面用 NumPy 模拟按位置取噪声，检查频率是否接近理论值。它使用独立的随机数实现，不能复现 GPU 内核每一步的具体抽样。

```python
import numpy as np

def softmax(z):
    e = np.exp(z - z.max())
    return e / e.sum()

def gumbel_draw(seed, pos, n):
    """按种子与位置生成一行演示噪声，数组下标代表词元。"""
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
words = (vocab + 31) // 32
print(f"语法掩码一行 {words} 个 int32 = {words * 4} B")
print(f"{batch} 行 = {words * 4 * batch / 2**20:.3f} MiB")
print(f"惩罚计数表 {max_reqs * vocab * 4 / 2**20:.0f} MiB")
```

```output
同 (seed,pos) 两次噪声相同: True
换 pos 噪声改变: True
目标 softmax(z/T): [0.531, 0.26, 0.127, 0.054, 0.02, 0.007]
Gumbel 采样频率:   [0.531, 0.259, 0.127, 0.056, 0.02, 0.007]
温度 0 等价 argmax: 0
n=3 的子种子（seed=7）: [7, 8, 9]
语法掩码一行 4000 个 int32 = 16000 B
256 行 = 3.906 MiB
惩罚计数表 125 MiB
```

## 常见误区

1. 得到的分数与抽样频率不符，先查取分位置、语法约束与是否使用贪心。不要把未归一化的 logits 直接当概率。
2. 同一请求的有效候选数与 k 不同，先查前置掩码、阈值并列和实际截断内核。
3. 温度接近零与温度为零的输出不同，先查参数校正和并列最大值。
4. 固定种子仍无法复现，先确认批组成是否切换了融合路径，再对比模型前向的分数。若迁移后连第一步都不同，从[对话模板和词元编号]({{base}}/project/inference-deployment/chat-template/)开始查。

下一步：[Attention 后端全家桶]({{base}}/project/llm-inference/attention-backends/) 看这张 `[行数, 词表]` 矩阵之前那一步——注意力内核——为什么还要按硬件和 KV 布局分那么多家。
