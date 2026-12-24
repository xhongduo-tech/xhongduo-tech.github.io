---
title: DFlash：并行草稿与后缀衰减
summary: DFlash 用一个轻量块扩散草稿模型，把目标模型若干中间层的特征投影后注入每一层的 K/V，一次前向产出整块草稿；代价是各位置独立预测，越靠后接受率越低（后缀衰减）。五个层、块长 16 能把接受长度拉到 EAGLE-3 的两倍级别，但这组离线数字有自己的口径。
points:
  - 一次前向产出整块草稿
  - 后缀衰减：后面的位置为什么越来越不准
  - 与自回归草稿的取舍
src: "[DFlash: Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036) · [DSpark 论文](https://arxiv.org/abs/2607.05147) · [DeepSpec 源码](https://github.com/deepseek-ai/DeepSpec) · [vLLM 源码](https://github.com/vllm-project/vllm)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/spec-basics, llm-inference/medusa-eagle, llm-inference/dspark, llm-inference/spec-engineering]
tags: [DFlash, 块扩散, 并行草稿, 后缀衰减, KV 注入]
---

## 并行草稿的诱惑与代价

[上一页]({{base}}/project/llm-inference/medusa-eagle/) 的结尾留了一个悬念：自回归草稿（EAGLE、MTP）后段不衰减，但 $T_{\text{draft}}\propto\gamma$，草稿只能做浅；并行草稿（Medusa 的多个头）一次前向就能出整块，却因为各位置独立预测而在后段掉得很快。

DFlash（[2602.06036](https://arxiv.org/abs/2602.06036)）把这两件事都推到了极限：**用一个轻量的块扩散（block diffusion）模型做草稿，一次前向产出整块，并且靠目标模型的多层隐状态把接受率抬上去**。

## DFlash 的结构：一次前向出整块

{{fig:dflash-arch|上半：目标模型在预填充时顺手搭出若干层的隐状态，拼接后经 W_c 与 RMSNorm 得到 H_ctx，再作为 K/V 注入草稿模型的每一层；下半：输入 anchor + 6 个 mask，一次前向产出 7 个位置的 logits。}}

### 上下文特征怎么进去：KV 注入

DFlash 的关键设计不是「用目标特征」，而是**怎么用**：

1. 目标模型做预填充时，从一组层（DeepSpec 的配置是 Qwen3-8B 的 `target_layer_ids=[1, 9, 17, 25, 33]`，从浅到深均匀取 5 层）取出隐状态；
2. 拼接后过一个共享投影与 RMSNorm：$H_{\text{ctx}} = \mathrm{RMSNorm}(W_c [H^{(l_1)}; \dots; H^{(l_m)}])$；
3. 把这个上下文特征**拼进每一层草稿注意力的 K 与 V**（论文式 3：$K_i = [W^K_i H_{\text{ctx}};\ W^K_i H_d]$），相当于草稿每一步都到一份持久的「目标特征记忆」里去查。

论文强调这与 EAGLE-3 的差别：EAGLE 把目标特征与 token 嵌入拼起来**当输入**，模型越深这份信息被稀释得越看着；DFlash 把它**存进每层的 KV**，所以堆层数能换来接受长度的增长（论文 §4.1）。

### 草稿为什么能一次算完

草稿模型是块扩散：一次看一整块（长度 $\gamma$），块内用的是**双向注意力**（每个 mask 位置都能看到块里其他位置），所以整块一次前向就出 logits。这就是 $T_{\text{draft}}$ 几乎不随 $\gamma$ 变的原因（论文式 3），也是它能相比自回归草稿多堆几层、把块拉长的底气。

{{fig:dflash-vs-ar|以「目标模型一步」为 1 个单位：自回归草稿的耗时随块长线性涨（每步 0.25 或 0.15 两档示意），5 层并行草稿的耗时基本恒定在 0.5。论文 Figure 3 的口径：5 层 DFlash 出 16 个 token 的延迟低于 EAGLE-3 出 8 个。}}

!!! hint "一块到底几个位置：注意代码与论文的措辞差"
    论文里写：DFlash 输入 anchor + γ 个 mask、只预测 mask 位置；DSpark 只做了一个「小改动」——把 anchor 本身当作第一个预测位，γ 个输入（anchor + γ−1 个 mask）产出 γ 个 logits。DeepSpec 的实现就是这个改后的形式：`deepspec/modeling/dspark/common.py` 的 `create_noise_embed` 把块第 0 个槽位填 anchor token，其余 `block_size−1` 个槽位填 mask；`config/dflash/dflash_qwen3_8b.py` 与 dspark 配置只差几个开关，`block_size=7` 对应 7 个位置。vLLM 的 DSpark speculator 注释也写了同一件事，并注明 Speculators 格式的 ckpt 仍用 `1 + N` 的填孔布局。

## 训练怎么对齐推理

{{fig:dflash-training-mask|训练时把随机 anchor 起的块拼进一条序列：块内双向、块间全屏蔽，用块对角稀疏掩码一次前反向训多个块。}}

DFlash 的训练与推理要对齐，靠三件事：

- **随机 anchor 切块。** 不按固定边界切，而是在回答里随机采样 anchor 当块的第一位（DeepSpec 配置 `num_anchors=512` 每样本），剩下的位置看着 mask。论文 §4.2 说这个改动直接匹配推理时的形态（anchor 永远是目标模型产出的干净 token），消融中显著提升接受长度与加速。
- **块对角掩码。** 多个块拼成一条序列，块内双向、块间互不可见（靠 FlexAttention 之类的稀疏掩码内核）；同时每个块都 attend 注入的目标上下文 $H_{\text{ctx}}$。
- **按位置衰减的损失。** 越靠前的位置对前缀存活越关键，权重越大：论文写 $w_k=\exp(-(k-1)/\gamma)$；DeepSpec 的配置把它落成 `loss_decay_gamma=4.0`（即 $e^{-k/4}$）。

DFlash 的默认配置把其他项全关了：`markov_rank=0`、`confidence_head_alpha=0`、`l1_loss_alpha=0`、`ce_loss_alpha=1.0`。所以它和 [DSpark]({{base}}/project/llm-inference/dspark/) 共用同一个 trainer，差别面就是这三行开关。

## 后缀衰减：一次前向换来的代价

并行草稿的每个位置单独边缘化地对未来取期望，不知道其他位置采了什么。当上下文允许两个同样合理的续写（《of course》/《no problem》）时，并行草稿会各位置各采一个，拼出《of problem》这种谁都不想要的组合——这就是非自回归模型（NAT）的老问题：多模态冲突。

{{fig:dflash-suffix|位置条件接受率（只统计前面全被接受的样本）。Eagle3 在 Chat 上从 0.53 升到 0.74；DFlash 从 0.72 降到 0.63（Chat）、从 0.87 降到 0.78（Code）。}}

上面这张图的数据来自 DSpark 论文第 4.3.1 节（Qwen3-4B，正文给出的锚点）：

- **位置 1**：DFlash 比 Eagle3 高（Math 0.88 vs 0.81；Chat 0.72 vs 0.53）——这是「容量」的胜利：并行草稿是 5 层网络，浅层自回归草稿只有 1 层。
- **后段**：DFlash 掉（Code 0.87→0.78，Chat 0.72→0.63），Eagle3 升或持平（Chat 0.53→0.74）。

这解释了一个反直觉的事实：尽管后段衰减，并行草稿的总体接受长度仍可能高于自回归草稿——因为**位置 1 的接受率乘的是整块**，它在整条前缀存活链条里权重最大。

衰减直接限制了并行草稿的块长上限。DSpark 论文第 4.3.2 节在同一块长下比较 DSpark 与 DFlash：$\gamma=7$ 时 DSpark 的接受长度比 DFlash 高 16%/15%/18%（math/code/chat），$\gamma=15$ 时这个差拉大到 30%/26%/22%——因为纯并行草稿的边际收益随块长衰减得更快。同一节还发现：2 层 DSpark 在三个领域都跑赢 5 层 DFlash，说明「补上块内依赖」比「堆并行层数」更划算。

## DFlash 论文报了什么数字（带口径）

以下都是 DFlash 论文的自报，评测条件写在旁边：

- **总体**：超过 6× 无损加速；最高比 EAGLE-3 快 2.5×；Qwen3-8B 上 6.1×（论文 Figure 1，Transformers 后端）。
- **表 1（Qwen3-4B，温度 0，最多生成 2048 token，thinking 关；括号是 EAGLE-3 的树大小 / DFlash 的块大小）**：DFlash（块长 16）在 GSM8K 上 5.15×、接受长度 τ=6.53，MATH-500 上 6.09×、τ=7.84，AIME25 上 5.68×、τ=7.27，HumanEval 上 5.21×、τ=6.64，MBPP 上 4.78×、τ=6.09；同表 EAGLE-3（树 16）的对应项是 1.99×/τ=3.30、1.83×/3.08、1.79×/3.05、1.84×/3.05、1.78×/2.95。（其余列未在本次摘录中核对。）
- **无目标特征时的对照**：论文训练了一个不带目标条件特征的 5 层块扩散草稿，加速只有 2–3×（论文 §4.1、表 10）——“目标特征注入”是主线，不是锦上添花。

!!! warning "两组数字不能混用"
    DFlash 论文的 6× 与 DSpark 论文表 1 里「DFlash 均值 4.07」不是同一套实验：前者温度 0、块长 16、自家 harness（Transformers/SGLang）；后者温度 1.0、块长 7、与 Eagle3/DSpark 同一 trainer 同一数据重训。比较接受长度时，只能在同一张表里比。

## 代价与局限

1. **一份 5 层草稿模型的显存 + 一份草稿 KV。** 草稿的上下文 KV 是从目标特征投影来的（vLLM 的 `DFlashSpeculatorConfig.projects_context_kv = True`），所以每个请求要多存 5 层的 KV；按 roofline 页的算法，4k 上下文里这部分不是小数。
2. **引擎要能取目标中间层特征。** 即 aux hidden states；导出格式/内核不支持时跑不起来。
3. **块内双向注意力需要非因果后端。** vLLM 的配置文档就写了这一点（DFlash 需要一个支持非因果注意力的后端，必要时用 `attention_backend` 单独指定）。
4. **后缀衰减随任务变化。** 开放式对话惩罚最重（0.72→0.63），结构化任务轻一些——所以「固定块长」在聊天负载上会挣不少验证位。这正是 DSpark 加置信度调度器的直接动机。
5. **预填充阶段的额外工作。** 目标模型要在若干层把隐状态拿出来并投影。

## 什么时候不该用 DFlash

- **注意力后端不支持非因果掩码**，或目标模型的架构/并行切法拿不到需要的层。
- **显存紧、上下文长。** 草稿 KV 与目标 KV 一起算，长上下文下这是真实的成本。
- **任务接受长度本身就低（聊天）且不做调度。** 块长固定时，尾部位置大面积被拒，堆验证位反而不划算（[工程落地页]({{base}}/project/llm-inference/spec-engineering/) 算过这笔账）。
- **单请求、短输出。** 预填充阶段的特征准备成本摊不开。

## 常见误区

1. **「并行草稿所以一定更准」。** 并行只在「位置 1」上比同尺寸的自回归草稿准（因为能堆层）；后段是单调衰减的。
2. **「块长越长越好」。** 块长 16 的均值优于 8，但前提是接受长度能撑住；拖到后段全是无效验证位。
3. **「DFlash 是免训练的」。** 它要训 5 层草稿模型，而且只对训练过的目标模型有效（换目标就要重训）。
4. **「后缀衰减是因为草稿太浅」。** 加深会抬高整条曲线，但不会消除衰减：根因是位置独立。
5. **「DFlash 与 DSpark 是两套东西」。** 从 DeepSpec 代码看，DFlash 就是 DSpark trainer 把 Markov 头与置信度头关掉：同一主干、同一损失。

## 复算：多模态冲突下的后缀衰减

用一个只有两个模式的玩具目标模型：每个位置只有两个可能 token（模式 A 用 1,2,3,4，模式 B 用 5,6,7,8），目标模型等概率选一个模式后逐位确定地输出。"完美自回归"草稿知道条件（采了 A 就一路 A）；"并行"草稿不知道，每个位置独立抛硬币选模式。验证按标准拒绝采样（这里 $p(x)/q(x)\in\{0,2\}$，接受$\iff$ 草稿 token 等于目标 token）。

```python
import numpy as np

rng = np.random.default_rng(11)
GAMMA = 4
A = np.array([1, 2, 3, 4])
B = np.array([5, 6, 7, 8])


def rollout(n, parallel):
    """返回 (平均接受长度 τ, 各位置条件接受率)。pick[i, k] 是第 i 次采样第 k 位选的模式。"""
    if parallel:
        pick = rng.integers(0, 2, size=(n, GAMMA))             # 每个位置独立抛硬币
    else:
        pick = np.repeat(rng.integers(0, 2, size=(n, 1)), GAMMA, axis=1)  # 条件一致

    # 位置 1：p1 = q1 = 0.5/0.5，min(1, p/q)=1 → 总是接受；
    # 被接受的那个 token 决定后续位置的目标条件分布（确定性）
    mode = pick[:, 0]
    ok = np.ones((n, GAMMA), dtype=bool)
    for k in range(1, GAMMA):
        # 一致时 p/q = 1/0.5 ≥ 1（接受概率 1）；不一致时 p=0（必拒）
        ok[:, k] = pick[:, k] == mode

    prefix = np.cumprod(ok, axis=1)                            # 前 k 位是否全被接受
    prev = np.ones(n, dtype=bool)
    cond = []
    for k in range(GAMMA):
        cond.append(float(ok[:, k][prev].mean()))
        prev = prev & ok[:, k]
    return 1.0 + float(prefix.sum(axis=1).mean()), cond


print(f"块长 γ={GAMMA}，每轮最多产出 {GAMMA + 1} 个 token")
res = {}
for name, parallel in (("并行草稿（各位置独立）", True), ("自回归草稿（条件一致）", False)):
    tau, cond = rollout(50_000, parallel)
    res[name] = tau
    print(f"{name}: τ={tau:.3f}，条件接受率={[round(c, 3) for c in cond]}")

print()
print("若草稿一步相对耗时 c=0.1，加速比 S=τ/(1+γc)：")
for name, tau in res.items():
    print(f"  {name[:4]}: {tau:.3f} / {1 + GAMMA * 0.1:.2f} = {tau / (1 + GAMMA * 0.1):.2f}×")
print("加一个 Markov 头把条件补回来（见 DSpark 页），τ 回到 5.0。")
```

```output
块长 γ=4，每轮最多产出 5 个 token
并行草稿（各位置独立）: τ=2.868，条件接受率=[1.0, 0.493, 0.506, 0.503]
自回归草稿（条件一致）: τ=5.000，条件接受率=[1.0, 1.0, 1.0, 1.0]

若草稿一步相对耗时 c=0.1，加速比 S=τ/(1+γc)：
  并行草稿: 2.868 / 1.40 = 2.05×
  自回归草: 5.000 / 1.40 = 3.57×
加一个 Markov 头把条件补回来（见 DSpark 页），τ 回到 5.0。
```

## 接下一页

DFlash 证明了「并行草稿 + 目标特征注入」能把接受长度抬到很高的水平；它留下的问题很具体：**各位置独立 → 后缀衰减，而且固定块长在高并发下会浪费验证位**。DSpark 就是对着这两件事来的：用一个轻量顺序头把块内依赖补回来（治衰减），用一个置信度头 + 调度器把验证长度按负载裁短（治浪费）。下一页 [DSpark：半自回归与置信度调度验证]({{base}}/project/llm-inference/dspark/)。
