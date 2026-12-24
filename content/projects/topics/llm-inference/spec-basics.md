---
title: 投机解码基础：拒绝采样为什么无损
summary: 草稿模型猜 γ 个、目标模型一次前向验证 γ+1 个位置；接受规则用 min(1, p/q) 加残差重采样拼回目标分布，所以输出分布不变。加速比的完整形式是 S = τ/(1+γ·c)，τ 是平均接受长度、c 是草稿一步相对目标一步的耗时；只有 c 足够小时才赚。
points:
  - 草稿与验证的两个动作
  - 接受规则与输出分布不变性
  - 平均接受长度与加速比公式
  - 什么情况下投机解码反而更慢
src: "[Fast Inference from Transformers via Speculative Decoding (Leviathan et al., 2023)](https://arxiv.org/abs/2211.17192) · [Accelerating LLM Decoding with Speculative Sampling (Chen et al., 2023)](https://arxiv.org/abs/2302.01318) · [DSpark 论文](https://arxiv.org/abs/2607.05147) · [vLLM 源码](https://github.com/vllm-project/vllm)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/medusa-eagle, llm-inference/mtp, llm-inference/roofline, llm-inference/spec-engineering, llm-inference/dspark, llm-inference/dflash, llm-inference/history, llm-inference/llama-spec]
tags: [投机解码, 拒绝采样, 接受长度, 加速比, 无损, 草稿, 验证]
---

## 先看一块闲置的算力

[上一页 Roofline]({{base}}/project/llm-inference/roofline/) 算过一笔账：8B 模型 fp16 权重，解码一步要读 16 GB，耗时约 4.8 ms；而这一步要算的只是 16 GFLOP，不到 0.02 ms。GPU 的矩阵单元在这 4.8 ms 里几乎全程闲着。

第一根杠杆是批大小：权重只读一遍，同时给 B 个请求算 token。但批大小有天花板——显存被 KV 占满、或者请求本来就没那么多。投机解码提供第二根杠杆：**同一个请求，一次目标前向不只算 1 个 token，而是一次检查 γ+1 个候选位置**。只要草稿猜得够准，一次前向就能换回好几个 token。

马上会遇到一个原则性问题：**「猜」凭什么不改变输出？** 猜错的位置如果混进结果，这就是一个掉质量的加速器，不能用在线上。答案在拒绝采样：草稿只负责「提议」，目标模型负责「裁决」，裁决规则被设计成输出分布与目标模型逐 token 串行解码**完全一致**。

## 两个动作：草稿与验证

{{fig:spec-basics-cycle|一轮只有两个动作：草稿逐 token 猜出 γ 个候选，目标模型把「已确认前缀 + γ 个草稿 + 1 个空位」拼成一批查询，一次前向算出每个位置自己的分布，再从左到右逐个裁决。}}

- **草稿**：一个便宜的模型（或一条规则）对同一个上下文连猜 γ 个 token，记作 $d_1,\dots,d_\gamma$，同时留下每一步的草稿分布 $q_k$。
- **验证**：目标模型把「已确认的上下文 + γ 个草稿 + 1 个位置」拼成一批查询，一次前向算出每个位置的目标分布 $p_k$；然后从左到右逐个判断接不接受。

有两个容易被忽略的结构性事实：

1. **计算并行、判定串行。** γ+1 个位置是同一批算完的（注意力掩码让每个位置只看到自己之前的内容），但第 $k$ 个位置只有在 $1..k-1$ 都被接受时才有意义。
2. **第一次拒绝就收摊。** 位置 $k$ 被拒后，$d_k,d_{k+1},\dots,d_\gamma$ 全部作废；目标模型在该位置按自己的分布重新采一个 token（常叫 bonus 或纠正 token）作为这一轮的收尾。所以一轮最多产出 $\gamma+1$ 个 token，最少产出 1 个。

## 接受规则：一个位置怎么裁

设某个位置的目标分布是 $p$、草稿分布是 $q$，草稿 token $x\sim q$ 已经采好。规则只有两行：

- 以 $\min\left(1, p(x)/q(x)\right)$ 的概率**接受** $x$；
- 否则**拒绝**，并从**残差分布** $\mathrm{norm}\big(\max(0, p-q)\big)$ 重新采一个 token。

{{fig:spec-basics-reject|一个 4 词词表上的接受规则：接受概率是 min(1, p/q)，被拒时用 max(0, p−q) 归一化后重采。α=Σmin(p,q) 是接受率，1−α 才是要走重采分支的质量。}}

### 无损性推导

记 $\alpha = \sum_x \min(p(x), q(x))$ 为接受概率（对草稿 token 取期望），并且注意 $\sum_x \max(0, p(x)-q(x)) = 1-\alpha$。输出为某个 token $x$ 的概率是两条路径之和：

$$P(\text{out}=x) = \underbrace{q(x)\cdot\min\!\left(1, \frac{p(x)}{q(x)}\right)}_{\text{采到 } x \text{ 并被接受}} + \underbrace{(1-\alpha)\cdot\frac{\max(0, p(x)-q(x))}{1-\alpha}}_{\text{被拒后从残差重采到 } x}$$

第一项是 $\min(p(x), q(x))$，第二项是 $\max(0, p(x)-q(x))$，两项相加按定义就等于 $p(x)$：

$$P(\text{out}=x) = \min(p,q) + \max(0, p-q) = p(x).$$

也就是说，接受分支补上了 $p$ 与 $q$ 重叠的部分，拒绝重采分支补上了 $p$ 比 $q$ 多出来的部分；$q$ 比 $p$ 多出来的部分被 $\min(1, p/q)$ 的拒绝概率恰好削掉。**整个规则不需要对 $q$ 做任何正确性假设**——草稿可以很烂，它只会让 $\alpha$ 变小，不会让输出分布变样。这是投机解码最漂亮的地方，也是「无损」一词的准确含义。

### 多个位置为什么还能无损

看起来麻烦的地方在于：位置 $k$ 的分布是条件分布 $p_k(\cdot\mid x_{<k})$，依赖于**实际被接受的前缀** $x_{<k}$。而 $x_{<k}$ 是由前面的裁决决定的随机变量。

处理方式是把整条链写成自回归分解：$P(x_1,\dots,x_\gamma) = \prod_k P(x_k \mid x_{<k})$。在位置 $k$：前缀 $x_{<k}$ 一旦确定，位置 $k$ 的裁决规则就是一个作用在 $p_k(\cdot\mid x_{<k})$ 与 $q_k$ 上的单点规则，由上节的推导，它给出的边际分布就是 $p_k(\cdot\mid x_{<k})$。每次「首次拒绝」时用残差重采出的那个 bonus token，也正好服从拒绝位置上的 $p_k$。逐位置拼起来，整条输出的分布就是目标模型逐 token 采样时的分布。

这段论证有一个前提：**草稿和接受决策都不能依赖未来的 token**（non-anticipating）。位置 $k+1$ 的接受判定只能用到 $x_{\le k}$ 与已经确定的前缀。DSpark 论文（[2607.05147](https://arxiv.org/abs/2607.05147)）在 Appendix A 给了一个反例：如果调度器回看后续 token 来决定「验证到第几位」，就会引入选择偏差、破坏精确性。它们的工程解法是用两拍之前的置信度来定容量（见 [DSpark 页]({{base}}/project/llm-inference/dspark/)）。这个问题在实际系统里非常真实，不是数学洁癖。

!!! warning "「建议接受」不是无损"
    Medusa 提出的 typical acceptance 用目标概率的相对阈值放宽接受；工程实现里也常设一个 acceptance threshold。它们换的是接受率与质量容差，**不再保证输出分布等于目标分布**。要严格无损，必须走上面的标准拒绝采样；要放宽，就要在自己的业务评测上验证质量没有漂移。

## 接受长度 τ 与加速比

设位置 $i$ 的条件接受率是 $p_i$。它与分布的关系是

$$p_i = 1 - \mathrm{TV}(q_i, p_i) = 1 - \tfrac{1}{2}\lVert q_i - p_i\rVert_1,$$

即「1 减去两个分布的差异」。如果近似把各位置看成独立同分布、接受率都是 $p$，「前 $k$ 个都被接受」的概率就是 $p^k$，平均接受长度（含 bonus）是几何级数：

$$\tau = \sum_{k=0}^{\gamma}\prod_{i=1}^{k} p_i \;=\; 1 + p + p^2 + \dots + p^{\gamma} \;=\; \frac{1-p^{\gamma+1}}{1-p}.$$

一般情形要把位置彼此的依赖留住，写成 $\tau = \sum_{k=0}^\gamma \prod_{i\le k} p_i$ 即可——前面任何一位的接受率下降都会被后面连乘吃掉，这也是为什么**位置 1 的准确度最值钱**：它一错，整块作废。

### 加速比公式怎么来的

以「目标模型一次前向」为单位时间 1。一轮的成本是 1 次验证前向加 $\gamma$ 次草稿前向，设草稿一步相对成本为 $c = t_{\text{draft}} / t_{\text{step}}$：

$$T_{\text{轮}} = 1 + \gamma c, \qquad L_{\text{每 token}} = \frac{T_{\text{轮}}}{\tau} = \frac{1+\gamma c}{\tau}, \qquad S = \frac{\tau}{1+\gamma c}.$$

这个式子和 DSpark 论文式 (1) 的 $L = (T_{\text{draft}} + T_{\text{verify}})/\tau$ 是同一件事的两种写法：把分母 $T_{\text{verify}}$ 归一化成 1，就得到 $S$。**什么时候才划算**：$S>1 \iff \tau > 1+\gamma c \iff c < (\tau-1)/\gamma$。对 $\gamma=1$，$\tau = 1+p$，条件化简成极干净的一句：

$$c < p \quad(\gamma=1).$$

草稿那一步的耗时占比 $c$，必须小于它能多带来的接受概率 $p$。这句话可以直接拿来判断一个方案值不值得做。

{{fig:spec-basics-speedup|三条曲线分别对应 (p=0.9, c=0.10)、(p=0.8, c=0.15)、(p=0.6, c=0.15)：τ 随 γ 饱和而每轮成本线性涨，所以 S 有唯一峰。p 越高、c 越小，最优 γ 越长。}}

### 最优草稿长度在哪里

$\tau$ 随 $\gamma$ 指数饱和，分母随 $\gamma$ 线性增长，所以 $S(\gamma)$ 有唯一峰。对几何模型可以直接解析：把 $S=(1-p^{\gamma+1})/((1-p)(1+\gamma c))$ 对 $\gamma$ 求导，令其为零得

$$p^{\gamma+1}\,(1+\gamma c)\ln p - c\,(1-p^{\gamma+1}) = 0,$$

实践中直接数值搜 $\gamma=1..12$ 就够（代码见下）。几个常见点的最优解：$p=0.9, c=0.10$ 时 $\gamma^*=10$、$S=3.43$；$p=0.8, c=0.15$ 时 $\gamma^*=5$、$S=2.11$；$p=0.6, c=0.15$ 时 $\gamma^*=2$、$S=1.51$。

{{fig:spec-basics-region|(p, c) 平面上最优 γ 的加速比：绿色区域 S≥1.5，灰色区域 S≤1——那里投机连成本都收不回来。格内数字是该格最优的草稿长度。}}

这张图给出一句可操作的判断：**当每位置接受率低于 0.5 或草稿一步耗时超过目标的四分之一时，别开投机解码**。这两个阈值都很常见：开放式对话的接受率经常掉到 0.3–0.5，而 7B 草稿跑在 70B 目标旁边时，$c$ 有 0.15–0.3。

## 动手拖一拖

{{rwidget:specdec|拖三个滑块：草稿接受率 p、草稿长度 γ、草稿相对耗时 c。看 τ 怎么被 γ 推饱和，而每轮耗时怎么线性涨——最优 γ 就在两条曲线的张力里。}}

## 公式的五个适用条件

用 $S = \tau/(1+\gamma c)$ 判断收益前，先确认自己落在它的假设里：

1. **验证一步 ≈ 解码一步。** 实际验证要多算 $\gamma+1$ 个查询：注意力的算量、KV 的写入都随查询数增长。批量小、上下文短时这笔开销可以忽略；批量大时它会把 $c$ 顶上去（[工程落地页]({{base}}/project/llm-inference/spec-engineering/) 有算例）。
2. **草稿每步成本 $c$ 是常数。** 自回归草稿的 $c$ 主要来自内核启动与权重读取；并行草稿的 $t_{\text{draft}}$ 与 $\gamma$ 几乎无关。若 $t_{\text{draft}} \propto \gamma$，那 $c$ 的含义要从「每步」改成「每 token」。
3. **忽略固定开销。** 调度、回滚未接受的 KV、采样、跨进程通信都被当成 0；线上批量大时这些不是 0。
4. **几何模型假设各位置独立同分布。** 真实的接受率沿位置衰减（见 [DFlash 页]({{base}}/project/llm-inference/dflash/) 的后缀衰减），用平均 $p$ 代入会高估 $\tau$。
5. **非预知。** 草稿与「验证到第几位」的决策都不能看未来 token，否则精确性没了。

## 为什么会有人报 6 倍

公式给的是加速比，不是营销数字。两者的差距来自三处：报 6 倍的那次实验里目标模型本身就在带宽受限的深处（批 1、短上下文）；评测集是接受率高的结构化任务（代码、数学）；基线选的是不带任何批处理的单请求解码。把同样的草稿器放到高并发的线上，$c$ 被批量摊薄的同时验证位的边际成本变贵，「6 倍」会掉回 1.x–2.x。DSpark 论文在线上对 MTP-1 报的 60%–85% 就是在真实并发与 SLA 下测的，与论文离线表 1 的接受长度对比是两套口径——这一点在 [DSpark 页]({{base}}/project/llm-inference/dspark/) 会反复强调。

## 什么时候反而更慢

1. **$c \ge p$（γ=1）或 $c \ge (\tau-1)/\gamma$（一般 γ）。** 草稿成本吃掉全部收益。
2. **接受率随任务崩塌。** 自由对话、长链推理上 $p$ 常低于 0.4，此时代码里算出最优 $\gamma$ 只有 1–2，收益接近零。
3. **批已经很大。** 每多验证一个位置都要占批容量，而不只是「多算一点」；高并发下这部分会挤掉本该服务其它请求的算力。DSpark 论文指出这正是生产中静态 MTP-3/MTP-5 反而掉吞吐的原因。
4. **验证位排不满。** 决策树/多候选方案铺出的候选位数量远超实际接受数，$\tau$ 的涨速跟不上验证位的增长。
5. **草稿与目标分词/词表不一致。** 这是工程事故而非理论问题：草稿的词表必须能映射回目标词表（vLLM 的 `d2t` 映射就是干这个的），否则接受率会莫名很低。

## 常见误区

1. **「草稿必须很准才能加速」。** 不准确只影响 $\alpha$，不影响正确性；草稿模型再烂，输出分布也不会变。真正卡住收益的是 $c$。
2. **「接受长度越高加速越多，所以块越长越好」。** $S$ 有峰：$\gamma$ 超过最优值后每轮成本线性涨、$\tau$ 已经饱和。见上面的最优 γ 图。
3. **「验证是免费的」。** 验证比普通解码多算 $\gamma$ 个查询；在 batch 128 以上的 decode 里，这笔账会改写最优 γ（工程落地页有复算）。
4. **「lossless 意味着输出完全一样」。** 无损指**分布**一致，不是逐 token 相同——同样的随机种子下，带投机和不带投机的采样序列通常不同。
5. **「所有 spec decode 都无损」。** 只有标准拒绝采样（以及带精确校正的变体）无损；typical acceptance、阈值截断、`top-k` 树裁剪都只保证质量近似。

## 复算：拒绝采样真的把分布拼回去了吗

下面第一段做 40 万次单步蒙特卡洛：按 $q$ 采草稿、按 $\min(1,p/q)$ 接受、被拒则按残差重采，看输出频率是否等于 $p$。第二段算加速比表与「盈亏平衡」的 $c$ 阈值。

```python
import numpy as np

rng = np.random.default_rng(7)

# ---------- 1. 单步无损性：任意 p、q ----------
p = np.array([0.40, 0.25, 0.20, 0.15])   # 目标分布
q = np.array([0.10, 0.30, 0.30, 0.30])   # 草稿分布（故意和 p 差很多）
n = 400_000

x = rng.choice(len(p), size=n, p=q)                    # 草稿采 token
accept = rng.random(n) < np.minimum(1.0, p[x] / q[x])  # min(1, p/q)
out = np.empty(n, dtype=int)
out[accept] = x[accept]
res = np.maximum(0.0, p - q)
res = res / res.sum()                                  # 残差分布
out[~accept] = rng.choice(len(p), size=(~accept).sum(), p=res)

emp = np.bincount(out, minlength=len(p)) / n
alpha = np.minimum(p, q).sum()
tv = 0.5 * np.abs(p - q).sum()
print("目标 p        ", np.round(p, 3))
print("模拟 40 万次后  ", np.round(emp, 3))
print(f"最大偏差 {np.abs(emp - p).max():.4f}")
print(f"单步接受率 α = Σmin(p,q) = {alpha:.3f}，1−½‖p−q‖₁ = {1 - tv:.3f}")


# ---------- 2. 加速比与盈亏平衡 ----------
def tau(g, p):
    return sum(p ** k for k in range(g + 1))

print()
print("p=0.8, c=0.1 时不同 γ 的加速比：")
for g in (1, 2, 4, 6, 8, 12):
    t = tau(g, 0.8)
    print(f"  γ={g:2d}  τ={t:.3f}  每轮={1 + g * 0.1:.1f}  S={t / (1 + g * 0.1):.2f}×")

print()
print("p=0.8 时 S>1 需要的 c 上限 (τ−1)/γ：")
for g in (1, 4, 8):
    print(f"  γ={g}: c < {(tau(g, 0.8) - 1) / g:.3f}")

print()
print("γ=1 的盈亏平衡就是 c < p：")
for p0 in (0.5, 0.7, 0.9):
    print(f"  p={p0} → 草稿一步耗时必须 < 目标一步的 {p0:.0%}")
```

```output
目标 p         [0.4  0.25 0.2  0.15]
模拟 40 万次后   [0.399 0.25  0.2   0.151]
最大偏差 0.0011
单步接受率 α = Σmin(p,q) = 0.700，1−½‖p−q‖₁ = 0.700

p=0.8, c=0.1 时不同 γ 的加速比：
  γ= 1  τ=1.800  每轮=1.1  S=1.64×
  γ= 2  τ=2.440  每轮=1.2  S=2.03×
  γ= 4  τ=3.362  每轮=1.4  S=2.40×
  γ= 6  τ=3.951  每轮=1.6  S=2.47×
  γ= 8  τ=4.329  每轮=1.8  S=2.40×
  γ=12  τ=4.725  每轮=2.2  S=2.15×

p=0.8 时 S>1 需要的 c 上限 (τ−1)/γ：
  γ=1: c < 0.800
  γ=4: c < 0.590
  γ=8: c < 0.416

γ=1 的盈亏平衡就是 c < p：
  p=0.5 → 草稿一步耗时必须 < 目标一步的 50%
  p=0.7 → 草稿一步耗时必须 < 目标一步的 70%
  p=0.9 → 草稿一步耗时必须 < 目标一步的 90%
```

## 接下一页

基础打完之后，主线可以概括成一句话：**草稿怎么产生，决定了 $t_{\text{draft}}$ 与 $\tau$ 的交换比**。下一组页面按这条线展开：从 [MTP（主模型自带多 token 预测头）]({{base}}/project/llm-inference/mtp/) 到 [Medusa 与 EAGLE（解码头、特征级自回归）]({{base}}/project/llm-inference/medusa-eagle/)，再到 [DFlash（并行块扩散）]({{base}}/project/llm-inference/dflash/) 与 [DSpark（半自回归 + 置信度调度）]({{base}}/project/llm-inference/dspark/)；不想要模型的，还有 [零训练方案]({{base}}/project/llm-inference/ngram-lookahead/)。
