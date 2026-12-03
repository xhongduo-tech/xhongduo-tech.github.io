---
title: "温度、Top-p 与随机种子：一次生成究竟怎样发生"
description: "从一个解码步出发，推导温度与 Top-p 如何改变输出分布，用标准 Python 实现采样器，并以固定种子的 CPU 抽样检查概率不变量、复现边界与常见误解。"
kind: article
status: published
topicId: decoding-output-distribution
evidence: simulation
date: 2026-12-02
prerequisites: []
notes:
  - title: 文章定位
    text: 聚焦自回归语言模型的单个解码步，以及 token 被选出来后如何进入下一步。不讨论训练过程，也不把采样参数解释为通用的“创造力开关”。
  - title: 证据类型
    text: 本文证据是公式推导与 Python 标准库 CPU 模拟。抽样频率用于检查实现，不是模型能力评测；文中没有 GPU 延迟或吞吐实测。
  - title: 阅读路径
    text: 先看图 1 建立数据流，再用图 2、图 3 理解分布变换，最后运行最小实现。已经熟悉公式的读者可直接跳到“验证与反例”。
  - title: 复现约定
    text: Python 3.9.6，logits 固定为 [2.0, 1.0, 0.1, -1.0]，随机种子为 20261202，每组独立抽样 10000 次。
  - title: 易混概念
    text: Top-p 的 0.9 是累计概率阈值，不是单 token 概率阈值；公式中的温度必须大于 0，工程 API 中的 temperature=0 通常另指贪心解码。
---

# 温度、Top-p 与随机种子：一次生成究竟怎样发生

调用大模型时，`temperature=0.7`、`top_p=0.9` 和 `seed=42` 经常被一起设置，但它们并不处在同一层：**温度改变 logits 的相对尺度，Top-p 改变候选集合，随机种子控制从最终分布中取样的伪随机数序列。** 停止条件则不负责塑造这个分布，而是决定已生成的 token 何时结束整条轨迹。

理解这条链路，才能解释为什么“只调低温度”仍可能产生不同答案，为什么同一个种子不能保证跨框架复现，以及为什么一次生成结果不能证明某个采样配置更好。

## 问题：一次解码到底经过哪些变换

本文只讨论自回归解码。给定已经生成的上下文 $c_t=(x_1,\ldots,x_{t-1})$，模型输出词表上的一组实数 $z_{t,i}$，称为 logits。解码器随后完成四件事：

1. 按温度缩放 logits，并通过 softmax 得到概率分布；
2. 按 Top-p 等规则截断候选集合，再对保留概率重新归一化；
3. 用伪随机数生成器从最终分布抽取一个 token；
4. 检查停止条件，若未结束，就把 token 接回上下文，计算下一步。

<figure class="article-figure">
  <img src="/images/decoding-sampling/decoding-loop.svg" alt="自回归解码数据流：上下文进入模型得到 logits，经温度与 Top-p 变换后采样，选中的 token 经过停止判断并接回上下文" loading="lazy">
  <figcaption>图 1　一个 token 的完整数据流。图中采用“温度 → Top-p → 采样”的顺序；使用真实框架时，应核对其 logits processor 的实际组合顺序。</figcaption>
</figure>

这里最容易混淆的是“分布”和“样本”。分布给出每个 token 被选择的概率；一次生成只是从这个分布得到的一条样本轨迹。相同分布可以产生不同文本，不同分布也可能碰巧产生相同文本。

| 配置 | 直接作用对象 | 不能保证的事情 |
| --- | --- | --- |
| 温度 $T$ | softmax 前的 logits | 事实性、逻辑质量或固定的“创造力”水平 |
| Top-p $p$ | 排序后的概率质量与候选集合 | 保留固定数量的 token，或保留 90% 的 token |
| 随机种子 | 伪随机数生成器的状态 | 跨依赖版本、跨硬件、跨请求并发方式的逐 token 一致 |
| 停止条件 | 已选 token 后的轨迹长度 | 让剩余候选分布更“合理” |

## 机制：分布如何一步步改变

### 温度：改变相对差距，不改变 logits 的名次

单个位置的原始概率为

$$
q_i=\operatorname{softmax}(z)_i=\frac{e^{z_i}}{\sum_j e^{z_j}}.
$$

加入温度 $T>0$ 后：

$$
q_i(T)=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}.
$$

因为 $1/T$ 是正数，softmax 不会改变 logits 的排序，所以温度不会改变贪心解码的 argmax 结果。它改变的是概率之间的差距：

- $0<T<1$：放大 logits 差距，分布更集中；
- $T=1$：保留模型原始 logits 对应的分布；
- $T>1$：缩小 logits 差距，分布更平坦；
- $T\to 0^+$：概率趋向集中到最大 logit 的 token 上。若最大值并列，则趋向在并列项之间均分。

因此，`temperature=0` 不能直接代入上式。许多 API 把它作为“改用贪心解码”的工程约定，而不是一次温度为数学零值的 softmax。

直接计算 $e^{z_i/T}$ 可能溢出。实现时先减去缩放后 logits 的最大值：

$$
q_i(T)=\frac{e^{z_i/T-m}}{\sum_j e^{z_j/T-m}},\qquad m=\max_j(z_j/T).
$$

分子和分母同乘 $e^{-m}$，数学结果不变，数值范围却稳定得多。

下面固定四个 token 的 logits 为 $[2.0,1.0,0.1,-1.0]$，只改变温度：

<figure class="article-figure">
  <img src="/images/decoding-sampling/temperature-distributions.svg" alt="同一组 logits 在温度 0.7、1.0 和 2.0 下的概率柱状图；温度越低分布越集中，温度越高分布越平坦" loading="lazy">
  <figcaption>图 2　同一组 logits 在三种温度下的分布。所有概率均由本文最小实现计算，四根柱的高度之和分别为 100%。</figcaption>
</figure>

精确到小数点后两位，结果如下。温度从 1.0 降到 0.7 时，A 的概率由 63.81% 升至 75.78%；升到 2.0 时，D 的概率由 3.18% 升至 10.07%。这不是随机性的直接增减，而是采样前分布已经不同。

| token | logit | $T=0.7$ | $T=1.0$ | $T=2.0$ |
| --- | ---: | ---: | ---: | ---: |
| A | 2.0 | 75.78% | 63.81% | 45.12% |
| B | 1.0 | 18.16% | 23.47% | 27.37% |
| C | 0.1 | 5.02% | 9.54% | 17.45% |
| D | -1.0 | 1.04% | 3.18% | 10.07% |

### Top-p：保留最小高概率集合，再重新归一化

Top-p 又称 nucleus sampling。先把概率按从大到小排成 $q_{(1)}\ge q_{(2)}\ge\cdots$，再寻找最小的保留数量 $k$：

$$
k^*=\min\left\{k:\sum_{i=1}^{k}q_{(i)}\ge p\right\}.
$$

保留集合是 $S_p=\{(1),\ldots,(k^\*)\}$。被截掉的概率直接置零，保留下来的概率必须除以集合总质量，否则它们的和会小于 1：

$$
\tilde q_i=
\begin{cases}
q_i/\sum_{j\in S_p}q_j,&i\in S_p,\\
0,&i\notin S_p.
\end{cases}
$$

“最小”与“重新归一化”都不可省略。前者意味着达到阈值的那个 token 也要保留；后者意味着 Top-p 不只是隐藏低概率项，还会提高保留项的实际抽样概率。

<figure class="article-figure">
  <img src="/images/decoding-sampling/top-p-renormalization.svg" alt="Top-p 0.9 示例：原分布依次保留 A、B、C，累计概率达到 96.82%，D 被截断，保留项重新归一化" loading="lazy">
  <figcaption>图 3　在 T = 1、p = 0.9 时，A 与 B 的累计概率只有 87.28%，所以 C 必须保留；D 被截断后，A、B、C 重新归一化。</figcaption>
</figure>

Top-p 的候选数量不是固定的。对同一组 logits：

| 温度 | 截断前的候选累计质量 | $p=0.9$ 保留集合 | 截断并归一化后的分布 |
| --- | --- | --- | --- |
| 0.7 | A + B = 93.94% | A、B | 80.67%、19.33%、0、0 |
| 1.0 | A + B + C = 96.82% | A、B、C | 65.90%、24.24%、9.86%、0 |
| 2.0 | A + B + C = 89.93% | A、B、C、D | 45.12%、27.37%、17.45%、10.07% |

这也说明处理顺序很重要：若本文先温度后 Top-p，那么温度不仅改变各项概率，也可能改变进入候选集合的 token 数量。Top-k 则采用另一条规则——固定最多保留 $k$ 项；两者可以同时使用，但组合结果取决于具体处理顺序与边界实现。

### 随机种子：复现取样路径，而不是改变分布

得到最终分布 $\tilde q$ 后，可以把单位区间按 token 概率切分，再抽取 $u\sim\operatorname{Uniform}(0,1)$，选择累计分布首次超过 $u$ 的索引：

$$
i(u)=\min\left\{i:\sum_{j\le i}\tilde q_j>u\right\}.
$$

工程实现不一定显式使用这段逆变换采样，也可能采用 Gumbel 技巧或框架自带的 multinomial 内核；但共同点是，**种子控制随机数流，不修改 $\tilde q$**。

在代码、输入、分布、随机数算法与调用次数都相同时，固定种子可以重放同一路径。只要换用另一种随机数实现，或者并发调度改变了各请求消耗随机数的顺序，相同数字 `42` 就不再意味着相同 token。固定种子也不等于关闭所有硬件与内核层面的非确定性。

### 停止与反馈：样本选完后，轨迹仍未结束

采样器给出 $x_t$ 后，生成循环通常检查 EOS token、最大新 token 数或其他停止规则。若未停止，则执行

$$
c_{t+1}=(c_t,x_t),
$$

并重新前向计算下一组 logits。于是，早期的一次抽样差异会改变后续上下文，最终文本差异往往大于单个位置的概率差异。反过来，`max_new_tokens` 只限制轨迹长度，并不会自动让当前步的概率分布更集中。

## 实现：用标准 Python 隔离解码阶段

下面的实现只依赖 Python 标准库。`step_logits` 是预先给出的各步 logits，用来隔离采样阶段；真实模型应在每步把选中的 token 接回上下文，再计算下一组 logits。

```python
import math
import random


def softmax(logits, temperature=1.0):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = [value / temperature for value in logits]
    peak = max(scaled)
    weights = [math.exp(value - peak) for value in scaled]
    total = sum(weights)
    return [weight / total for weight in weights]


def top_p_filter(probabilities, p):
    if not 0 < p <= 1:
        raise ValueError("p must be in (0, 1]")
    ranked = sorted(
        enumerate(probabilities),
        key=lambda item: (-item[1], item[0]),
    )
    kept = []
    cumulative = 0.0
    for index, probability in ranked:
        kept.append((index, probability))
        cumulative += probability
        if cumulative >= p:
            break

    kept_mass = sum(probability for _, probability in kept)
    result = [0.0] * len(probabilities)
    for index, probability in kept:
        result[index] = probability / kept_mass
    return result


def sample_token(logits, rng, temperature=1.0, top_p=1.0):
    probabilities = softmax(logits, temperature)
    if top_p < 1.0:
        probabilities = top_p_filter(probabilities, top_p)
    return rng.choices(
        range(len(logits)), weights=probabilities, k=1,
    )[0]


def generate(step_logits, seed, temperature=1.0, top_p=1.0,
             eos_id=None, max_new_tokens=16):
    rng = random.Random(seed)
    tokens = []
    for logits in step_logits[:max_new_tokens]:
        token = sample_token(logits, rng, temperature, top_p)
        tokens.append(token)
        if token == eos_id:
            break
    return tokens
```

这段代码保留了四个关键不变量：

- softmax 使用减最大值形式，避免不必要的指数溢出；
- Top-p 达到阈值后才停止，因此跨越阈值的 token 不会被误删；
- 截断后按 `kept_mass` 重新归一化；
- 随机数生成器实例贯穿整条轨迹，而不是每个 token 都重新用同一种子初始化。

最后一点是常见的复现错误。若每步都执行 `random.Random(seed)`，每个位置就会从随机数流的同一起点取样，既不等于复用一条正常轨迹，也可能制造系统性偏差。

在真实框架中，这些职责被拆到不同组件：Hugging Face Transformers 用 logits processor / warper 变换分布，用 stopping criteria 判断结束；PyTorch 的 `torch.multinomial` 提供按权重抽样。接入已有推理服务时，还要核对服务端的默认温度、默认 Top-p、是否启用贪心分支，以及流式输出是否做了缓冲，不能只看客户端请求里显式写出的字段。

## 验证：先检查不变量，再观察抽样频率

### 解析结果必须满足的检查

以下断言直接检查本文实现，而不是依赖肉眼观察几段文本：

```python
logits = [2.0, 1.0, 0.1, -1.0]
base = softmax(logits)
low = softmax(logits, 0.7)
filtered = top_p_filter(base, 0.9)

assert math.isclose(sum(base), 1.0)
assert all(0 <= probability <= 1 for probability in base)
assert max(range(4), key=base.__getitem__) == 0
assert max(range(4), key=low.__getitem__) == 0
assert low[0] > base[0]
assert filtered[3] == 0.0
assert math.isclose(sum(filtered), 1.0)
assert math.isclose(filtered[0] / filtered[1], base[0] / base[1])
assert generate([logits] * 8, 20261202, 0.7, 0.9) == \
       generate([logits] * 8, 20261202, 0.7, 0.9)
```

最后一项只证明**这段代码在同一运行条件下可以重放**。它不推出跨框架一致，更不证明输出质量稳定。倒数第二项检查保留集合内的相对比值不变，这是“只做截断与归一化”应当保持的性质。

### 固定种子的 10000 次 CPU 抽样

使用 Python 3.9.6，每组单独创建 `random.Random(20261202)`，从对应最终分布抽取 10000 次，再统计频率。结果如下；它们是可重放的模拟输出，不是从语言模型采样得到的文本质量指标。

| 温度 | Top-p | A 频率 | B 频率 | C 频率 | D 频率 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1.0 | 1.0 | 64.10% | 23.21% | 9.47% | 3.22% |
| 0.7 | 1.0 | 75.43% | 18.60% | 4.95% | 1.02% |
| 2.0 | 1.0 | 45.56% | 26.48% | 18.23% | 9.73% |
| 1.0 | 0.9 | 66.14% | 24.28% | 9.58% | 0.00% |

第一组经验频率接近原始理论值 63.81%、23.47%、9.54%、3.18%，但并不要求逐项完全相等；有限样本存在抽样误差。最后一组 D 的频率严格为零，不是因为“这次没抽到”，而是它已被 Top-p 从支持集中删除，理论概率就是零。

复现循环只有几行，关键是对每组使用相同协议，而不是把四组实验放进一个不断变化的随机数流：

```python
for temperature, top_p in [(1.0, 1.0), (0.7, 1.0),
                           (2.0, 1.0), (1.0, 0.9)]:
    probabilities = softmax(logits, temperature)
    if top_p < 1.0:
        probabilities = top_p_filter(probabilities, top_p)
    rng = random.Random(20261202)
    counts = [0] * len(logits)
    for _ in range(10000):
        token = rng.choices(range(4), weights=probabilities, k=1)[0]
        counts[token] += 1
    print(temperature, top_p, [count / 100 for count in counts])
```

### 四个不能由这些结果推出的结论

**“固定种子后，所有服务都会返回同一文本。”** 不成立。本文只固定了标准库随机数流；真实服务还包含模型权重、分词器、并行内核、请求调度和框架版本。

**“Top-p=0.9 会删除概率低于 0.9 的 token。”** 不成立。示例中 A 的原始概率也只有 63.81%，但它属于累计质量达到阈值所需的高概率集合。

**“温度越低，答案质量一定越高。”** 本文没有提供这种证据。低温只让给定分布更集中；若高概率 token 本身错误，低温同样会提高错误 token 的机会。

**“抽样频率接近理论值，证明真实模型生成正确。”** 不成立。这里的四分类实验只验证解码器是否按指定分布工作，没有覆盖模型前向、tokenizer、EOS 处理、长轨迹或服务端实现。

## 结论：把三个参数放回各自的位置

一次随机解码可以压缩成一条清晰的不变量链：

$$
\text{logits}\xrightarrow{\text{temperature}}
\text{distribution}\xrightarrow{\text{Top-p}}
\text{truncated distribution}\xrightarrow{\text{RNG}}
\text{token}\xrightarrow{\text{append / stop}}
\text{next context}.
$$

温度负责分布形状，Top-p 负责支持集与归一化，种子负责伪随机路径，停止条件负责轨迹终点。排错时应沿这条链逐层固定变量：先打印最终候选概率，再检查随机数流和停止原因，最后才比较完整文本。

本文的边界也很明确：最小实现验证了基本数学与采样逻辑，却没有证明任何模型的能力、事实性或生成速度。对真实系统做结论时，还需要固定模型与依赖版本，记录完整请求和输出，并用多输入、多种子实验报告分布，而不是挑选单次“看起来更好”的回答。

## 参考资料

1. Hugging Face Transformers，[TemperatureLogitsWarper](https://huggingface.co/docs/transformers/main/en/internal/generation_utils#transformers.TemperatureLogitsWarper)：框架中温度变换的接口与计算说明。
2. Hugging Face Transformers，[TopPLogitsWarper](https://huggingface.co/docs/transformers/main/en/internal/generation_utils#transformers.TopPLogitsWarper)：Top-p 截断及最小保留 token 数的实现说明。
3. Hugging Face Transformers，[GenerationConfig](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation#transformers.GenerationConfig)：`temperature`、`top_p`、`max_new_tokens` 与贪心分支等生成参数。
4. PyTorch，[torch.multinomial](https://docs.pytorch.org/docs/stable/generated/torch.multinomial.html)：按给定权重进行离散抽样的张量接口。
5. Holtzman 等，[The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751)：提出 Nucleus Sampling，并讨论截断高概率核心集合的动机。
