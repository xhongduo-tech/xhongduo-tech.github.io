---
title: MTP：DeepSeek 的多 token 预测
summary: DeepSeek-V3 用 D 个串联 MTP 模块预测后续 k 个 token，Emb 与 OutHead 与主模型共享；它首先是训练目标，其次才是草稿器。D=1 时只能提 1 个草稿 token，靠 85%–90% 的接受率把 1.8× TPS 做出来，相当于草稿那一步只能占主模型一步的 3%–6%。
points:
  - MTP 头的结构：共享主干加轻量头
  - 训练时为什么要用多 token 目标
  - 推理时怎样变成草稿器
  - 与 DSpark 的关系：MTP-1 基线是怎么被替换的
src: "[DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) · [Better & Faster Large Language Models via Multi-token Prediction](https://arxiv.org/abs/2404.19737) · [DSpark 论文](https://arxiv.org/abs/2607.05147) · [vLLM 源码](https://github.com/vllm-project/vllm) · [llama.cpp 源码](https://github.com/ggml-org/llama.cpp)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/spec-basics, llm-inference/dspark, llm-inference/medusa-eagle, llm-inference/spec-engineering]
tags: [MTP, DeepSeek-V3, 多 token 预测, 草稿头, 投机解码]
---

## 主模型自己能不能多猜一个

投机解码的第一版做法是另找一个能较小模型当草稿。DeepSeek-V3 走的是另一条路：**在主模型训练时就让每个位置多猜一个未来 token**，训完之后这些额外模块可以当草稿器用，也可以整块丢掉。V3 技术报告（[2412.19437](https://arxiv.org/abs/2412.19437) 第 2 节）把它叫 Multi-Token Prediction（MTP），深度设为 $D=1$，即每个 token 除了预测自己，还额外预测下一个。

这一节要讲清三件事：模块长什么样、为什么训练时用它是对的、以及推理时它凭什么能加速。顺带把 V3 报告里那两个被引用得很凶的数字（接受率 85%–90%、1.8× TPS）放回它们的口径里。

## 一个 MTP 模块长什么样

{{fig:mtp-module|第 k 个 MTP 模块：把上一层表示与超前 k 步的 token 嵌入各过 RMSNorm、拼起来，经 M_k 降到 d 维，过一个 Transformer 块，再由共享的输出头给出分布。每个深度只新增 M_k 与 TRM_k。}}

V3 的写法（报告式 21–23）：第 $k$ 个模块由共享的 Emb、共享的 OutHead、一个 Transformer 块 $\mathrm{TRM}_k$ 与一个投影矩阵 $M_k\in\mathbb{R}^{d\times 2d}$ 组成，

$$h'^{k}_i = M_k\big[\mathrm{RMSNorm}(h^{k-1}_i);\; \mathrm{RMSNorm}(\mathrm{Emb}(t_{i+k}))\big],$$
$$h^{k}_{1:T-k} = \mathrm{TRM}_k(h'^{k}_{1:T-k}),\qquad P^{k}_{i+k+1} = \mathrm{OutHead}(h^{k}_i).$$

三个细节决定它能不能当草稿器：

1. **嵌入与输出头与主模型共享**（物理共享参数与梯度）。所以新增的只有 $M_k$ 与 $\mathrm{TRM}_k$，D=1 时就是「一个 block + 一个投影」的额外权重。
2. **$k=1$ 时 $h^{k-1}_i$ 就是主模型的表示**。所以起第一个草稿头只需要两样东西：主模型的隐状态、以及刚采出来的那个 token 的嵌入。
3. **第 $k$ 层吃的是第 $k-1$ 层的输出**（预测链是因果的）。论文明确说这个原则与 EAGLE 同源，但目的不同：EAGLE 为了投机，V3 为了训练。这份「因果链」是理解 MTP 与并行多头区别的关键。

## 从并行头到串联：改了什么，代价是什么

{{fig:mtp-lineage|左：Gloeckle 等的做法，D 个独立输出头共享同一个隐状态，互相不知道对方猜了什么；右：DeepSeek-V3 的串联模块，第 2 层以第 1 层的表示为输入，带着已预测的信息往下走。}}

Gloeckle 等（[2404.19737](https://arxiv.org/abs/2404.19737)）的做法是给主模型挂 $D$ 个独立的输出头，并行预测 $t_{i+1},\dots,t_{i+D}$。V3 改成串行模块，报告给的理由是「保持每个预测深度的完整因果链」：第 2 层能看到第 1 层的结论，因此第 2 层要学的是「在已经猜到第 1 个额外 token 的前提下再猜一个」，而并行头学的是「对下一个词的所有可能取平均」——这正是并行草稿在后缀上崩掉的原因（见 [DFlash 页]({{base}}/project/llm-inference/dflash/) 的后缀衰减）。

代价是直白的：**串联无法并行算出所有深度**，每多一层就多一次前向。所以 V3 只用 $D=1$。

## 训练目标：为什么值得多花机器

每个深度的交叉熵损失是 $\mathcal{L}^{k}_{\mathrm{MTP}} = -\frac{1}{T}\sum_i \log P^{k}_i[t_i]$，整体奖励是对所有深度取平均再乘一个权重：

$$\mathcal{L}_{\mathrm{MTP}} = \frac{\lambda}{D}\sum_{k=1}^{D}\mathcal{L}^{k}_{\mathrm{MTP}}.$$

V3 的设置：$D=1$；$\lambda=0.3$（前 10T token），之后退火到 0.1（后 4.8T token）。报告给出的动机有两条：一是**加密监督信号**，让每个位置不只学一个目标，数据效率更高；二是**预规划（pre-plan）表示**，让隐状态提前写入对未来 token 的预期。报告表 4 把 1 层 MTP 加在两种规模的基线上，多数评测基准都有提升——这是「挖训练收益」而不是「挖推理加速」，两者别混。

!!! hint "先搞清主次"
    V3 报告的原话是：MTP 主要为了提升主模型表现，因此推理时可以直接把模块丢掉；「把这些模块改作投机解码」是附带用途。把 MTP 当成「投机加速方案」来读，会漏掉它一半的设计动机。

## 推理时怎么变成草稿器

推理路径只有两步（图见上一节的模块图）：

1. 主模型照常解出前向，得到隐状态 $h_i$ 并采样出 $t_{i+1}$；
2. 模块 1 用 $(h_i, \mathrm{Emb}(t_{i+1}))$ 算下一个位置，复用共享输出头得到草稿分布 $q_1$，抽样得到 $d_1$。要再多一个草稿 token，就得把模块 1 的输出 $h^1$ 与 $\mathrm{Emb}(d_1)$ 送进模块 2——也就是 $D\ge 2$ 才有 $\gamma=2$。

验证走标准拒绝采样：目标模型把「已确认前缀 + $d_1$ + 1 个空位」一次前向，用 $\min(1, p/q)$ 判定 $d_1$。因为 $q_1$ 是共享输出头给出的完整分布，接受比算得出来；如果实现只传 argmax，那就是 greedy 匹配而非拒绝采样，温度非零时不再无损。

报告给的两个数字（V3，[2412.19437](https://arxiv.org/abs/2412.19437)）：

- 第二个 token 预测的**接受率 85%–90%**（跨不同生成主题）；
- 端到端 **1.8 倍 TPS**。

!!! warning "这两个数字的口径"
    它们出自 V3 技术报告，针对 V3 自己的模型与推理配置（$D=1$），是对「γ=1 的 MTP 头」的一次评测。换一个模型、换一个任务分布、换一个批量，接受率和 TPS 倍数都会变；不能把 1.8× 当成「带 MTP 就有 1.8×」。

## 算一算：1.8× 隐含的 c

基础页给过：$\gamma=1$ 时 $S = (1+p)/(1+c)$。把 V3 的 1.8× 与 85%–90% 的接受率代进去，就能反推出草稿那一步的耗时占比必须多低：

$$c = \frac{1+p}{S}-1.$$

{{fig:mtp-cost|把 S=(1+p)/(1+c) 画出来：水平虚线是 V3 报告的 1.8×；p=0.875 时交点落在 c≈0.042。p 每差 5 个点，对草稿开销的容忍度就差一倍。}}

- $p=0.85$：$c \le 0.028$；
- $p=0.875$：$c \le 0.042$；
- $p=0.90$：$c \le 0.056$。

这是个很强的工程约束：**MTP 那一步只能占主模型一步的 3%–6%**。它解释了为什么 MTP 头必须极轻（一个 Transformer 块，Emb/OutHead 与主模型共享），也解释了为什么「多 token 预测」的层数不能随便加。

## 代价：多出来的东西都在哪里

| 成本项 | 内容 | 量级判断 |
| --- | --- | --- |
| 显存 | 每个深度一个 TRM 块 + 一个 $M_k$ 投影 | D=1 时约一个 Transformer 层 |
| 训练算力 | 每个深度多一次块前向与反传，与主模型共享主干 | 相对 D 个主干层很小；V3 训了 14.8T token |
| 推理延迟 | 草稿每步一次前向，$D\ge 2$ 时 $T_{\text{draft}}\propto\gamma$ | 必须压进总步长的 3%–6% 才有 1.8× |
| 生态 | 必须拿到 MTP 权重（通常随原模型发布）；转换格式时不能丢 | llama.cpp 用 `--mtp` 下载头、`--spec-type mtp` 启用 |

## 引擎与仓库里有什么

- **vLLM（main @ 2bf3418）**：`--speculative-config '{"method":"mtp", ...}'`。实现在 `vllm/v1/worker/gpu/spec_decode/mtp/speculator.py`，另有多头版 `multi_module_mtp/speculator.py`（一千多行）；`vllm/config/speculative.py` 里 `MTPModelTypes` 列出 `gemma4_mtp`、`step3p5_mtp`、`glm5_next_mtp`、`mistral5_mtp` 等按模型族区分的写法。两个与 MTP 强相关的参数：`index_share_for_mtp_iteration`（MTP 迭代是否复用第一步的稀疏索引）与 `draft_lm_head_quantization`（文档明确写着 MTP 与 EAGLE 共享目标的 lm_head，量化它只影响接受长度，因为验证用的是目标自己的头）。
- **llama.cpp（main @ 962e7fd）**：`common/speculative.cpp` 里的 `common_speculative_impl_draft_mtp`，注释把三种形态写得很清楚：`gemma4` 与目标共享 KV、`step35` 用 `n_mtp_layers` 个头串联、`qwen35/qwen35moe` 只有一个 MTP 头。`--mtp` 是下载阶段顺带拉 MTP 头的开关。
- **DeepSpec（005e03b）**：README 的 Supported Algorithms 只有 Eagle3、DFlash、DSpark，训练脚本里也没有 MTP 目标——**MTP 训练在 DeepSpec 仓库未实现**，MTP 权重只能来自原模型发布。

## 与 DSpark 的关系：MTP-1 基线是怎么被替换的

DSpark 论文（[2607.05147](https://arxiv.org/abs/2607.05147) 第 5.4 节）给出了生产线上的前因后果，这段比任何二手总结都清楚：

- **MTP-1 是 DeepSeek-V4 preview 之前的生产基线**，在 V4 preview 发布两周后被 DSpark 取代。
- 长期只用单 token 的原因不是「不想多」，而是**静态多 token 配置（MTP-3/MTP-5）在高并发下会把验证开销放大、直接拖低聚合吞吐**。
- 换句话说，卡住的问题不是 MTP 头差，而是「固定的验证长度 × 高并发」。DSpark 的解法是 $\gamma=5$ + 置信度调度：低并发（V4-Flash < 200 并发、V4-Pro < 150 并发）时平均验证 4–6 个 token，并发上来后自动收紧。
- 线上结果：匹配吞吐下，每用户生成速度提升 60%–85%（V4-Flash）与 57%–78%（V4-Pro）。**这是对 MTP-1 的对比，口径是 live traffic + 匹配吞吐**，不是离线接受长度，也别和论文表 1 混。

所以演化关系是：MTP-1（单 token、固定 2 个验证位）→ 承认「多 token 的收益要被调度器管住」→ DSpark（并行主干 + 顺序头 + 置信度调度）。

## 什么时候不该用 MTP

1. **目标模型没有 MTP 头。** 选型时先看权重里有没有 `mtp.*`；没有就只能在 EAGLE、Medusa、DFlash、n-gram 里选。
2. **只能跑 $\gamma=1$、又不划算。** $S=(1+p)/(1+c)<1 \iff c>p$；若接受率只有 0.5 而草稿开销占比 0.2，$S=1.25$，收益谈不上。
3. **高并发。** 验证位一占批容量，多出来的 token 可能换不回吞吐（这正是生产长期用 MTP-1 的原因）。
4. **框架或格式丢掉了 MTP 权重。** 转 GGUF/量化时若没保留 MTP 头，推理时就没有可用的草稿器。
5. **需要长块加速。** $D=1$ 只能给 1 个草稿 token；要 $\gamma>1$ 就得 $D>1$（训练与推理都更贵）或换外挂草稿器。

## 常见误区

1. **「MTP 是免训练的投机方案」。** MTP 头要训，而且进了主模型的训练目标；免训练的只有 n-gram/prompt lookup。
2. **「MTP 就是为了加速推理」。** V3 报告的主目标是提升主模型，投机是附带用途。
3. **「深度 D 越大越好」。** 训练成本与推理延迟都随 D 线性涨，V3 只取 1。
4. **「85%–90% 是 MTP 的通用接受率」。** 那是 V3 对自己模型的评测口径。
5. **「MTP 头可以随便剪枝/丢弃」。** 训练时丢掉它会掉效果（它是训练目标的一部分）；推理时丢掉才安全。

## 多深度 MTP 怎么推：D>1 时的输入从哪来

上面只讲了 $D=1$。若真把 $D$ 加到 3，推理时三个模块是**串行**喂的，每一层的输入都由上一层提供：

- 深度 1：输入 $(h^{0}_i,\ \mathrm{Emb}(t_{i+1}))$，其中 $h^{0}_i$ 是主模型隐状态、$t_{i+1}$ 是主模型刚采出的 token；输出 $h^{1}_i$ 与草稿分布 $q_1$。
- 深度 2：输入 $(h^{1}_i,\ \mathrm{Emb}(d_1))$，其中 $d_1$ 是深度 1 采出的草稿；输出 $h^{2}_i$ 与 $q_2$。
- 依此类推。每一层都复用主模型的 Emb 与 OutHead，所以 $q_k$ 是完整词表上的分布，能直接参与 $\min(1,p/q)$ 的接受比计算。

这解释了两件事。第一，**$T_{\text{draft}}\propto\gamma$ 在 MTP 上是硬约束**：多一个草稿 token 就多一个模块的一次前向，压进 3%–6% 的预算里能塞几层，账是明摆着的。第二，串行链上任何一位采错，后面几层的输入分布就偏了（**误差滚雪球**），所以深度越大，末尾位置的接受率掉得越快——这正是论文坚持「$\alpha$ 位置越靠前越重要」这句话的由来，也是 DSpark 要加置信度头裁后缀的原因。

| 对比项 | MTP（DeepSeek-V3） | EAGLE（特征级草稿） |
| --- | --- | --- |
| 草稿从哪来 | 主模型自带 MTP 模块的隐状态 | 目标模型的中间层特征 + 单层草稿 |
| 与主模型关系 | 训练目标的一部分，权重随模型一起训 | 外挂草稿模型，目标模型冻结 |
| 输入 | $(h^{k-1}_i,\ \mathrm{Emb}(d_{k-1}))$ | $(f_i,\ \mathrm{Emb}(t_{i+1}))$，特征层自回归 |
| 共享内容 | Emb 与 OutHead 与主模型共享 | 通常也共享 Emb/OutHead，但属于草稿侧 |
| 预处理要求 | 推理时要能加载 MTP 权重 | 要能取目标多层特征（aux hidden states） |

这张表的实际用法是选型：**想动主模型的训练目标就用 MTP，想保持目标模型冻结就外挂草稿**。两者都用共享的输出头，省掉的都是词表决大头，这也是为什么方案都想蹭目标的 lm_head（vLLM 的 `draft_lm_head_quantization` 文档就写了 MTP 与 EAGLE 的这一共性）。


## 复算：1.8× 反推草稿开销，再看多步值不值

第一段把 $S=(1+p)/(1+c)$ 反解出 $c$；第二段做一个假设性推演：若每个深度接受率都还有 0.875、每步成本 0.042，$D=1..3$ 的加速比会是多少——然后再说明为什么现实中拿不到。

```python
p_list = (0.85, 0.875, 0.90)
S_report = 1.8
print("V3 报告 1.8× 隐含的草稿耗时占比上限：")
for p in p_list:
    c = (1 + p) / S_report - 1
    print(f"  p={p:.3f} → c ≤ {c:.4f}（草稿一步最多占主模型一步的 {c:.1%}）")

print()
print("p=0.875、c=0.042 时，不同深度 D 的假设性加速比：")
c = 0.042
acc = 0.875
for D in (1, 2, 3):
    tau = 1 + sum(acc ** k for k in range(1, D + 1))
    cost = 1 + D * c
    print(f"  D={D}: τ={tau:.3f}  每轮={cost:.3f}  S={tau / cost:.2f}×")

print()
print("对照：接受率降到 0.6 时：")
for D in (1, 2, 3):
    tau = 1 + sum(0.6 ** k for k in range(1, D + 1))
    print(f"  D={D}: τ={tau:.3f}  每轮={1 + D * c:.3f}  S={tau / (1 + D * c):.2f}×")
```

```output
V3 报告 1.8× 隐含的草稿耗时占比上限：
  p=0.850 → c ≤ 0.0278（草稿一步最多占主模型一步的 2.8%）
  p=0.875 → c ≤ 0.0417（草稿一步最多占主模型一步的 4.2%）
  p=0.900 → c ≤ 0.0556（草稿一步最多占主模型一步的 5.6%）

p=0.875、c=0.042 时，不同深度 D 的假设性加速比：
  D=1: τ=1.875  每轮=1.042  S=1.80×
  D=2: τ=2.641  每轮=1.084  S=2.44×
  D=3: τ=3.311  每轮=1.126  S=2.94×

对照：接受率降到 0.6 时：
  D=1: τ=1.600  每轮=1.042  S=1.54×
  D=2: τ=1.960  每轮=1.084  S=1.81×
  D=3: τ=2.176  每轮=1.126  S=1.93×
```

## 接下一页

MTP 把「草稿」放进了模型自己身上：一个共享 Embedding 与输出头的 Transformer 块。它没有解决的两个问题在接下来的页里会接着出现：块内依赖有了，但只能一次一个 token（$T_{\text{draft}}\propto\gamma$）；以及多 token 的验证在高并发下怎么不浪费。先看 [Medusa、EAGLE 与 EAGLE-3]({{base}}/project/llm-inference/medusa-eagle/) 怎么在不让目标多长模块的前提下做草稿，再看 [DFlash]({{base}}/project/llm-inference/dflash/) 与 [DSpark]({{base}}/project/llm-inference/dspark/) 如何把并行与调度合起来。
