---
title: Medusa、EAGLE 与 EAGLE-3
summary: 先辨认 Medusa 各个头预测的位置，再把相同预算下的路径命中与独立节点实验分开。用两组可复算的树解释，增加候选究竟能省下几次目标前向。
points:
  - Medusa 各个头究竟预测哪一位
  - EAGLE 怎样复用目标模型的特征
  - EAGLE-2 和 EAGLE-3 的改动
  - 同样的预算给分支还是给深度
src: "[Medusa](https://arxiv.org/abs/2401.10774) · [EAGLE](https://arxiv.org/abs/2401.15077) · [EAGLE-2](https://arxiv.org/abs/2406.16858) · [EAGLE-3](https://arxiv.org/abs/2503.01840) · [DSpark 论文](https://arxiv.org/abs/2607.05147) · [DeepSpec 源码](https://github.com/deepseek-ai/DeepSpec)"
verified: 2026-12-28
updated: 2026-12-28
math: true
ran: Python 3.12.16
see_also: [llm-inference/spec-basics, llm-inference/mtp, llm-inference/dflash, llm-inference/dspark]
tags: [Medusa, EAGLE, EAGLE-2, EAGLE-3, 树状验证, 草稿树, 特征级自回归]
---

## 不动主模型，从外面挂一个草稿

[MTP]({{base}}/project/llm-inference/mtp/) 把多步预测纳入训练目标。已有一个主模型时，还可以在它附近训练额外的解码头或利用它的特征生成草稿。Medusa-1 冻结主干，Medusa-2 允许联合微调。EAGLE 系列则进一步研究特征预测、动态候选树和训练时多步展开。

考察这些方法要沿两条线。候选生成花了几次顺序计算，目标验证又为这些候选预留了多少查询位置？两者同时影响端到端成本。还要把预测、验证、交付区分开，避免把多个头并行给出的候选直接计为已经生成的词元。

## Medusa：多个解码头 + 树状验证

按 [Medusa 第 2.1.1 节](https://arxiv.org/html/2401.10774v2#S2.SS1.SSS1)，给定位置 t 的末层隐状态，原始模型头预测 $t+1$。从 1 编号的第 k 个附加头预测 $t+k+1$。因此三个附加头分别对应 $t+2,t+3,t+4$。测试时若把第一个附加头和普通下一词元标签对齐，就会把后续所有位置一起错开。

{{fig:medusa-eagle-heads|左边：一个冻结主干接 K 个解码头，每个头各自输出一个偏移位置的候选；右边：把多个候选拼成一棵树，用树注意力一次前向拿到每个节点的目标分布。树里的节点数就是验证位预算。}}

### 树注意力：多个候选怎么一次验证

把由原始模型头产生的下一枚词元作为根，再从附加头的候选展开分支。同一深度可以有多个候选，各自代表不同的前缀。验证时，每个节点可以看见公共历史、自己的祖先和自身，不能读到兄弟分支。位置编号按路径深度分配。将树展平成数组后直接套普通下三角掩码，会让排在后面的兄弟读到排在前面的候选。

树注意力负责同时算出可用的目标条件分布。最终选择哪条路径取决于具体的验证算法。若按目标分布独立产生下一枚，只能沿与这枚词元匹配的子节点继续。把每个分支单独试一遍再择最长，可能改变原来的选择概率，需要另外证明校正机制。

成本也要按节点逐层累加。每层分叉两次、总深度三的完整二叉树有 2+4+8=14 个非根节点。根若尚需写入缓存，还要再加一行。额外各头的词表投影、批间填充、掩码、缓存写入和未选路径回收都应单独记录。

### 两级训练与 typical acceptance

论文把训练分成两级：

- **Medusa-1**：主干冻结，只训解码头。论文报告 >2.2× 加速且不损质量。主干不变仍要核对验证方式，质量评测接近与分布严格一致是不同的结论。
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

### 先算沿目标样本走过的路径

这里固定候选树，沿一条按目标分布抽出的序列前进。若下一枚词元和某个子节点相同，就沿该节点继续，否则结束复用。设 A 和 B 是根下两个互斥候选，目标概率分别为 3/5 与 2/5。发生 A 后，C 与 D 的条件概率是 1/4 与 3/4。考虑同样两个候选位，应该放 A 与 B，还是 A 与 A 之后的 D？

节点被命中的概率是它所代表的整条前缀的概率。把不同深度上这些节点的命中指示量相加，恰好是复用的词元数。利用期望的可加性即可计算，既不要求独立，也不允许在同一深度同时命中两个互斥词元。下面用 Python 3.12.16 的分数精确枚举。

```python
from fractions import Fraction as F

p = {():{"A":F(3,5),"B":F(2,5)},
     ("A",):{"C":F(1,4),"D":F(3,4)},
     ("B",):{"E":F(1,2),"F":F(1,2)}}

def hits(paths):
    prefixes = {()}
    total = 0
    mass = {():F(1)}
    for path in paths:
        key = tuple(path)
        parent = key[:-1]
        assert key not in prefixes and parent in prefixes
        prefixes.add(key)
        mass[key] = mass[parent]*p[parent][key[-1]]
        total += mass[key]
    return total

for tree in [["A","AC"], ["A","AD"], ["A","B"], ["A","B","AD"]]:
    print(tree, hits(tree), "含补位", 1+hits(tree))
```

```output
['A', 'AC'] 3/4 含补位 7/4
['A', 'AD'] 21/20 含补位 41/20
['A', 'B'] 1 含补位 2
['A', 'B', 'AD'] 29/20 含补位 49/20
```

A 与 B 覆盖第一步全部质量，期望复用 1 枚。A 与 AD 只覆盖第一步的 3/5，却额外覆盖 $3/5\times3/4=9/20$ 的第二步质量，合计 21/20。换成 A 与 AC，又会降到 3/4。两条深度相同的链也能给出不同答案。这里的「含补位」假设每轮还能交付一枚未被复用的目标词元。

### 再做一个独立节点的对照

另设每个候选节点独立地以概率 p 通过，取所有连续通过路径里最深的那一条。这个模型允许左右子节点同时通过，**不能用它预测目标词元只能选一个时的命中概率**。它的用途是研究「从多条独立机会中取最大深度」的几何效应。

{{fig:medusa-eagle-tree|独立节点实验。曲线表示链，圆点表示完整二叉或三叉树。比较相同的非根节点预算，纵轴只计最深通过路径的长度，不含补位。}}

对节点 v，给定此前路径已经通过。若 v 失败，从这里起的额外深度为零。若它通过，则额外深度为 1 加上所有孩子额外深度的最大值。由于本实验特意让各子树独立，最大值的累积分布函数是各子树累积分布函数的乘积。由叶子向上递推，根不再额外计一次通过。把所有可达节点都加起来，会把可以同时通过但最终只能取其一的分支重复计入。

代码算下来（预算 14 位）：

- $p=0.7$：链 2.32，满二叉树 2.62；
- $p=0.8$：链 3.82，满二叉树 2.85；
- $p=0.9$：链 6.94，满二叉树 2.97。

对该独立节点模型，预算 14 时的交点约为 0.733。改变预算、各节点概率或兄弟节点之间的互斥关系，交点都会变。不要把 0.733 作为生产服务选择树或链的门槛。

## 自回归草稿的准确与慢

EAGLE 式草稿在连续深度之间有依赖，后一步有机会利用前面已经选择的词元和特征，但也因此增加顺序计算。Medusa 的多个解码头可以并行计算。树越宽，需要花在目标验证上的位置就越多，不能只比较生成器调一次用了多久。

[DSpark 论文第 4.3.1 节](https://arxiv.org/html/2607.05147v1)记录了一组 Qwen3-4B 的 Chat 对照，Eagle3 的条件接受率从 0.53 上升到 0.74，DFlash 从 0.72 降到 0.63。这些是特定配置下已经到达相应位置的样本，不能据此断言自回归草稿总能避免后段衰减。更深位置上的样本本来就经过前缀筛选。

验收自己的实现时，用同一条前缀分别单独执行每条分支，与树状批处理内对应的 logits 对齐。在兄弟分支上替换一个词元，不应改变另一支的结果。若替换后发生明显变化，先查树掩码和位置编号，再看分支回收与缓存复用。切换底层内核时，按实际精度设置容差。

## 什么时候不该用这一组

1. **目标模型拿不到中间层特征。** EAGLE 的草稿要目标的中间层特征；引擎/导出格式不支持 aux hidden states 时，EAGLE 与 DFlash 都跑不了。
2. **高并发、验证位紧张。** 树的验证位比链多（节点数 > 深度），批量一大就是拿吞吐换单请求延迟；分布式场景下树验证的负载不均也更明显。
3. **严格无损要求。** 用了 typical acceptance 或阈值接受就不是无损；需要对所用验证器的分布保持条件单独核查。
4. **换模型就得重训。** 解码头/草稿与目标隐藏维度、特征层号绑定，换目标模型或改结构就要重训。
5. **实际复用量过低。** 将每轮真正复用的草稿数除以整批新增查询数，再和单请求时延、总吞吐一起看。空有大量候选却很少复用时应缩树或关闭。

## 常见误区

1. **「Medusa 不需要训练」。** 头要训（可以自蒸馏数据），只是不用单独的小模型。
2. **「树越宽越好」。** 验证成本按各层实际节点总数增长。增加分支能否补回成本取决于它覆盖的目标前缀概率。
3. **「草稿只有一层就一定快」。** 仍需计入串行步数、词表投影、特征读取、验证和调度。
4. **「EAGLE-3 的 6.5× 是普适加速」。** 那是论文自己的模型、任务、硬件、基线配置下的自报最高值；同文在 SGLang batch 64 上给的是 1.38× 吞吐。
5. **「草稿域的置信度可以当精确接受率用」。** 置信度需要校准才能当概率用（DSpark 论文测到原始 ECE 3%–8%、校准后 ~1%）。

## 复算：同预算下链与树的期望接受长度

以下用 NumPy 2.3.5 复算独立节点实验。第一段实现自底向上的递推（精确解），并用 20 万次蒙特卡洛校验同形树；第二段找链与树的临界 p，并扫一下预算的影响。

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
