---
title: Medusa、EAGLE 与 EAGLE-3
summary: Medusa 在冻结主干上挂多个解码头、用树状注意力一次验证多个候选；EAGLE 把草稿搬到倒数第二层特征上做自回归，EAGLE-2 用草稿置信度动态铺树，EAGLE-3 改成直接预测 token 加训练时多层验证。共同的结构性上限是自回归草稿 T_draft ∝ γ。
points:
  - Medusa：多个解码头与树状验证
  - EAGLE：复用目标模型特征做自回归草稿
  - EAGLE-2 与 EAGLE-3 的改进点
  - 自回归草稿的准确与慢
src: "[Medusa](https://arxiv.org/abs/2401.10774) · [EAGLE](https://arxiv.org/abs/2401.15077) · [EAGLE-2](https://arxiv.org/abs/2406.16858) · [EAGLE-3](https://arxiv.org/abs/2503.01840) · [DSpark 论文](https://arxiv.org/abs/2607.05147) · [DeepSpec 源码](https://github.com/deepseek-ai/DeepSpec)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/spec-basics, llm-inference/mtp, llm-inference/dflash, llm-inference/dspark]
tags: [Medusa, EAGLE, EAGLE-2, EAGLE-3, 树状验证, 草稿树, 特征级自回归]
---

## 不动主模型，从外面挂一个草稿

[MTP]({{base}}/project/llm-inference/mtp/) 把草稿做进了主模型训练目标里。代价是：想有草稿，就得在训练时多训。Medusa 与 EAGLE 代表两种「外挂」思路：**目标模型完全不动，在它周围加轻量组件**，草稿由这些组件产生，验证仍交给目标模型的标准拒绝采样。

这一组的三代演进（Medusa → EAGLE → EAGLE-2 → EAGLE-3）里，每个版本都在回答同一个问题的不同侧面：**怎么用最少的额外计算拿到最多的接受长度**。而它们又共同撞上了同一个天花板：自回归草稿的耗时随块长线性增长。

## Medusa：多个解码头 + 树状验证

Medusa（[2401.10774](https://arxiv.org/abs/2401.10774)）的做法是：在冻结主干的**最后一层隐状态**上挂 K 个解码头，第 i 个头预测「再往后 i 个位置」的 token。每个头本质上是「一层 + 残差」的小网络，初始化通常从主模型的 LM head 克隆（这样训起来快，也避免了从零学映射）。

{{fig:medusa-eagle-heads|左边：一个冻结主干接 K 个解码头，每个头各自输出一个偏移位置的候选；右边：把多个候选拼成一棵树，用树注意力一次前向拿到每个节点的目标分布。树里的节点数就是验证位预算。}}

### 树注意力：多个候选怎么一次验证

头是并行算的，所以每个头只给出「自己那个偏移位置」下的 top-k 候选。把这些候选按前缀关系拼起来就是一棵树：根是已确认前缀的最后一个位置，深度 1 是第 1 个偏移的候选，深度 2 是第 2 个偏移的候选……每个节点只需要看到自己的祖先（加上已确认前缀），于是用一张**树掩码 + 按深度算的位置偏移**就能把整棵树作为一批查询一次前向算完。验证时在树上走：沿每个分支用拒绝规则判定，取最长被接受的那条路径。

两个工程细节必须心里有数：

- **每个头都要过一遍输出投影。** 词表大（十万级）时，K 个头就是 K 次 vocab 投影；不共享深切片的话，这部分开销不小。
- **树里的节点数就是验证位预算。** 树宽 × 深度 × 批量，直接对应目标模型一次前向要多算多少查询。在高并发下这些位是 «挤» 出来的，不是白得的。

### 两级训练与 typical acceptance

论文把训练分成两级：

- **Medusa-1**：主干冻结，只训解码头。论文报告 >2.2× 加速且不损质量。因为主干不变、验证走拒绝规则，这是最接近无损的用法。
- **Medusa-2**：解码头与主干联合微调（需要专门配方保住主干能力），解码头预测更准，加速 2.3–3.6×。它改变了主干本身，严格说已不是「原模型 + 外挂」的分布。

论文还提了两个扩展：**自蒸馏**（没训练数据时用基础模型自己生成的数据来训头），以及 **typical acceptance**：用目标概率的相对阈值放宽接受判定，把本来会被拒绝的候选也放过去。后者提高接受率但不再保分布，要慎用。

## EAGLE：把草稿搬到特征层

EAGLE（[2401.15077](https://arxiv.org/abs/2401.15077)）的两个观察值得逐字读：

1. **在「倒数第二层特征」上做自回归，比在 token 上做更简单**。
2. **特征层自回归本身带着不确定性，这限制了效果。**

第一个观察解释了为什么草稿可以很轻（一层 Transformer），第二个观察引出了它的核心技巧：**把输入 token 序列超前一步**。

{{fig:medusa-eagle-feature|EAGLE 的草稿：输入是 (目标倒数第二层特征 f_i, 超前一步的 token 嵌入 Emb(t_{i+1}))，输出是 f̂_{i+1}，再经共享输出头采出 t_{i+2}。然后把 f̂ 当作下一个特征、把新采的 token 嵌入当输入，重复 γ 次。}}

为什么超前一步能解决不确定性：给定前文，下一个 token 是多峰的，但「已经采出的那个 token」把多峰拉平了——条件在它上面，下一个特征的可预测性高很多。所以 EAGLE 的草稿输入里永远有**一个「比特征超前一步的 token」**，而不是与特征同位置的 token。

论文的评测口径：LLaMA2-Chat 70B 上延迟加速 2.7–3.5×，吞吐翻倍，且保持输出分布不变。

## EAGLE-2：用置信度动态铺树

EAGLE-2（[2406.16858](https://arxiv.org/abs/2406.16858)）的出发点是 EAGLE-1 的一个隐含假设：静态草稿树默认「接受率只跟位置有关」。实际上**接受率还跟上下文强相关**——同一位置，前文确定时很好猜，前文多峰时很难猜。

它们同时发现草稿模型自己的置信度**校准得不错**（预测的接受率与实际接受率误差很小，这和后者 DSpark 论文图 6 的发现一致：置信度「区分度好、但普遍过自信」，需要后处理校准）。于是 EAGLE-2 在每一轮根据草稿模型给出的置信度**现场决定展开哪些节点**，构造上下文相关的动态树。

论文口径：3.05–4.26×，比 EAGLE-1 快 20–40%，输出分布不变。

代价也很对称：树形每轮不同，意味着无法预先编译成固定形状的计算图（静态树可以），要动态构造掩码与位置索引；另外「置信度好」是经验事实而不是保证，分布外的输入上可能变现差。

## EAGLE-3：training-time test

EAGLE-3（[2503.01840](https://arxiv.org/abs/2503.01840)）指出 EAGLE 的两个限制，并各给了一个修正：

1. **特征预测这个目标卡住了数据规模收益。** EAGLE 的草稿要拟合「目标的上层特征」，数据变多收益有限；EAGLE-3 **抛掉特征预测，改成直接预测 token**。
2. **只靠顶层特征不够。** EAGLE-3 改成**多层特征融合**（低、中、高层都有），因为浅层带着词法信息、深层带着语义信息。
3. **训练与推理的输入分布不一致。** EAGLE 训练时用目标的真实特征，推理时用草稿自己预测的特征，越往后越偏。EAGLE-3 的 **training-time test（TTT）** 在训练时就把草稿自己的多步输出串起来用（把「训练时也做一次小规模推理」带进训练），使心到的输入分布与推理对齐。

{{fig:medusa-eagle-versions|三版 EAGLE 改的是「候选怎么铺」与「草稿拿什么特征、拿什么目标训」。模拟点下拉：EAGLE 提特征级自回归，EAGLE-2 提动态草稿树，EAGLE-3 提直接预测 token + 多层特征 + TTT。}}

论文口径：最高 6.5×，约 1.4× 于 EAGLE-2；在 SGLang 中 batch 64 时吞吐提升 1.38×。

DeepSpec 仓库里的 Eagle3 配置（`config/eagle3/eagle3_qwen3_8b.py`）把这些选择落成了具体数字：`draft_num_hidden_layers=1`（单层草稿）、`target_layer_ids=[1, 9, 17, 25, 33]`（Qwen3-8B 的 36 层中取 5 层融合）、`ttt_length=7`、`step_loss_decay=0.8`。

## 树的期望收益：一个可以算的简化模型

既然树比链多花了验证位，它到底什么时候更值？把问题简化成一个可以精确算的模型：每个候选节点独立地以概率 p 被接受；验证沿着树走，最终接受长度 = 被接受的最深路径的深度。

{{fig:medusa-eagle-tree|同预算下链与树的分岔：p 低时树更高（多分支兜底），p 高时链更高（一条路走到底）。点是满二叉树与满三叉树、横轴是验证位预算。}}

一个直观但不够准确的算法是「把树上所有被接受的节点都算进去」（$\sum_{v}p^{\text{depth}(v)}$），这会严重高估树——因为同层的节点共用祖先，事件不独立，而且最终只能留下一条路径。正确的算法是做一次自底向上的分布递推：对每个节点 v，设 $H_v(k)$ 为「在 v 的祖辈都被接受的前提下，v 子树里最深全接受路径的额外深度 = k」的概率；如果 v 被拒，$k=0$；如果 v 被接受，$k = 1 + \max_{\text{子节点}}(k_c)$，其中「最大值」的分布用各子树 CDF 相乘得到。最后 $E[L] = \sum_k k\,H_{\text{root}}(k)$。

代码算下来（预算 14 位）：

- $p=0.7$：链 2.32，满二叉树 2.62；
- $p=0.8$：链 3.82，满二叉树 2.85；
- $p=0.9$：链 6.94，满二叉树 2.97。

分界点在 $p\approx0.73$ 附近。读法与工程意义：**当草稿质量一般（p 低）时，多分支兜底比单链更长；当草稿质量高（p 高）时，单链一条路走到底更胜**。EAGLE-2 的动态树之所以有效，正是因为它先估出当前的 p、再选形状。

## 自回归草稿的准确与慢

三代方案共享两个结构性事实：

1. **$T_{\text{draft}} \propto \gamma$。** 每多猜一个 token 就多一次草稿前向；所以草稿只能做浅（DeepSpec 的 eagle3 只 1 层）。
2. **误差滚雪球。** 后面位置的草稿条件在他们的预测上，前一位错就整段偏。

但自回归也有一个真实的优势：后段不衰减。DSpark 论文（[2607.05147](https://arxiv.org/abs/2607.05147) 第 4.3.1 节）给出了位置条件接受率（Qwen3-4B 口径）：Eagle3 在 Chat 上从 0.53 **上升**到 0.74（前一位确定后更好猜），而并行草稿 DFlash 从 0.72 **降到** 0.63。同时 Eagle3 在位置 1 上比 DFlash 低（Math 0.81 vs 0.88，Chat 0.53 vs 0.72），因为它是浅层自回归网络、容量小。

这就把下一代的题目写清楚了：想要并行草稿的「首位置高容量」、又想要自回归的「后段不衰减」——[DFlash]({{base}}/project/llm-inference/dflash/) 拿并行换速度，[DSpark]({{base}}/project/llm-inference/dspark/) 再用轻量顺序头把衰减补回来。

## 什么时候不该用这一组

1. **目标模型拿不到中间层特征。** EAGLE 的草稿要目标的中间层特征；引擎/导出格式不支持 aux hidden states 时，EAGLE 与 DFlash 都跑不了。
2. **高并发、验证位紧张。** 树的验证位比链多（节点数 > 深度），批量一大就是拿吞吐换单请求延迟；分布式场景下树验证的负载不均也更明显。
3. **严格无损要求。** 用了 typical acceptance 或阈值接受就不是无损；要无损必须锁死标准拒绝采样。
4. **换模型就得重训。** 解码头/草稿与目标隐藏维度、特征层号绑定，换目标模型或改结构就要重训。
5. **任务接受率本身就低。** 自由对话里 p 常低于 0.5，树的优势区间（低 p）同时意味着接受长度绝对值很低，匝不回验证位成本。

## 常见误区

1. **「Medusa 不需要训练」。** 头要训（可以自蒸馏数据），只是不用单独的小模型。
2. **「树越宽越好」。** 树宽乘深度就是验证位数；同预算下树只在 p 低时有优势，p 高时反而输给链（见上图）。
3. **「EAGLE 的草稿是单层的，所以它快」。** 单层只是没让 $T_{\text{draft}}$ 失控；快来自它只需要 $\gamma$ 次很便宜的前向。
4. **「EAGLE-3 的 6.5× 是普适加速」。** 那是论文自己的模型、任务、硬件、基线配置下的自报最高值；同文在 SGLang batch 64 上给的是 1.38× 吞吐。
5. **「草稿域的置信度可以当精确接受率用」。** 置信度需要校准才能当概率用（DSpark 论文测到原始 ECE 3%–8%、校准后 ~1%）。

## 复算：同预算下链与树的期望接受长度

第一段实现自底向上的递推（精确解），并用 20 万次蒙特卡洛校验同形树；第二段找链与树的临界 p，并扫一下预算的影响。

```python
import numpy as np


def build(shape):
    """shape = 每层的分支数，如 [2,2,2] 是三层满二叉树；返回每层节点与父节点映射。"""
    parent = {0: None}
    levels = [[0]]
    nid = 1
    for b in shape:
        lv = []
        for u in levels[-1]:
            for _ in range(b):
                parent[nid] = u
                lv.append(nid)
                nid += 1
        levels.append(lv)
    return levels, parent


def tree_expect(shape, p):
    """每个节点独立以 p 被接受；L = 最深的全接受路径深度。返回 E[L]。"""
    levels, parent = build(shape)
    children = {v: [] for v in parent}
    for v, u in parent.items():
        if u is not None:
            children[u].append(v)
    H = {}
    for d in range(len(levels) - 1, 0, -1):          # 根是已确认前缀，不参与随机接受
        for v in levels[d]:
            if not children[v]:
                H[v] = np.array([1.0 - p, p])
            else:
                width = max(len(H[c]) for c in children[v])
                cdf = np.ones(width + 1)
                for c in children[v]:
                    hc = H[c]
                    hc = np.concatenate([hc, np.zeros(width + 1 - len(hc))])
                    cdf *= np.cumsum(hc / hc.sum())
                pmf = np.diff(np.concatenate([[0.0], cdf]))
                dist = np.zeros(width + 2)
                dist[0] = 1.0 - p
                dist[1:] = p * pmf
                H[v] = dist
    # 根节点：取各子节点「最大额外深度」的最大值分布
    width = max(len(H[c]) for c in children[0])
    cdf = np.ones(width + 1)
    for c in children[0]:
        hc = H[c]
        hc = np.concatenate([hc, np.zeros(width + 1 - len(hc))])
        cdf *= np.cumsum(hc / hc.sum())
    pmf = np.diff(np.concatenate([[0.0], cdf]))
    return float((np.arange(len(pmf)) * pmf).sum())


def chain_expect(g, p):
    return sum(p ** k for k in range(1, g + 1))


def tree_mc(shape, p, n=200_000, seed=1):
    rng = np.random.default_rng(seed)
    levels, parent = build(shape)
    depth = np.array([0] * len(parent))
    for d, lv in enumerate(levels):
        for v in lv:
            depth[v] = d
    acc = rng.random((n, len(parent))) < p
    ok = np.zeros((n, len(parent)), dtype=bool)
    ok[:, 0] = True                                   # 根固定被接受
    for d in range(1, len(levels)):
        for v in levels[d]:
            ok[:, v] = acc[:, v] & ok[:, parent[v]]
    L = np.where(ok, depth[None, :], 0).max(axis=1)
    return float(L.mean())


shape = [2, 2, 2]   # 14 个非根节点
print(f"预算 14 位（满二叉树）：DP={tree_expect(shape, 0.8):.3f}，MC={tree_mc(shape, 0.8):.3f}")
print()
print("  p    链(14)   树(14)   胜者")
for p in (0.60, 0.70, 0.76, 0.80, 0.90):
    c, t = chain_expect(14, p), tree_expect(shape, p)
    print(f" {p:.2f}  {c:6.3f}  {t:6.3f}   {'链' if c > t else '树'}")

lo, hi = 0.3, 0.99
for _ in range(60):
    mid = (lo + hi) / 2
    if tree_expect(shape, mid) > chain_expect(14, mid):
        lo = mid
    else:
        hi = mid
print()
print(f"同样 14 位下，链与树的临界接受率 p* ≈ {lo:.3f}")

print()
print("预算扫一下（p=0.75）：链 vs 同预算的满二叉树（2 / 6 / 14 个验证位）")
for shape_b in ([2], [2, 2], [2, 2, 2]):
    nodes = sum(len(lv) for lv in build(shape_b)[0][1:])
    print(f"  预算 {nodes:2d}：链 {chain_expect(nodes, 0.75):.3f}，树 {tree_expect(shape_b, 0.75):.3f}")
```

```output
预算 14 位（满二叉树）：DP=2.847，MC=2.847

  p    链(14)   树(14)   胜者
 0.60   1.499   2.294   树
 0.70   2.318   2.624   树
 0.76   3.099   2.771   链
 0.80   3.824   2.847   链
 0.90   6.941   2.966   链

同样 14 位下，链与树的临界接受率 p* ≈ 0.733

预算扫一下（p=0.75）：链 vs 同预算的满二叉树（2 / 6 / 14 个验证位）
  预算  2：链 1.312，树 0.938
  预算  6：链 2.466，树 1.849
  预算 14：链 2.947，树 2.749
```

## 接下一页

把这一组放回主线：Medusa 用多个头把「猜」变成并行，EAGLE 用特征把草稿做轻、EAGLE-2 用置信度把树变成动态、EAGLE-3 把训练与推理对齐。它们都还是在「自回归或固定树」里打转：前者 $T_{\text{draft}}\propto\gamma$，后者验证位贵。下一个拐点是 [DFlash]({{base}}/project/llm-inference/dflash/)：用块扩散模型一次前向出整块草稿，代价是位置独立带来的后缀衰减。
