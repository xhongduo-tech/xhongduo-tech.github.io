---
title: DSpark：半自回归与置信度调度验证
summary: 从 Markov 头的条件分布推到置信度调度。用两个小例子检查同分候选会不会打断前缀，硬件成本出现台阶时提前停止又会错过什么。最后按模型分别复核论文的接受长度和线上指标。
points:
  - 并行主干与顺序 Markov 头
  - 前缀存活概率与置信度校准
  - 并列分数下如何保住完整前缀
  - 阶梯成本为什么会让提前停止失效
  - 按模型与负载复核论文结果
src: "[DSpark: Confidence-Scheduled Speculative Decoding](https://arxiv.org/abs/2607.05147) · [DeepSpec 源码](https://github.com/deepseek-ai/DeepSpec) · [vLLM 源码](https://github.com/vllm-project/vllm) · [llama.cpp 源码](https://github.com/ggml-org/llama.cpp) · [SGLang 投机解码文档](https://docs.sglang.io/)"
verified: 2026-12-28
updated: 2026-12-28
math: true
ran: Python 3.12.16
see_also: [llm-inference/dflash, llm-inference/mtp, llm-inference/spec-basics, llm-inference/spec-engineering, llm-inference/medusa-eagle, llm-inference/llama-spec, llm-inference/ngram-lookahead]
tags: [DSpark, 置信度调度, 半自回归, Markov 头, 投机解码]
---

## 并行草稿之后，还差两件事

[上一页]({{base}}/project/llm-inference/dflash/) 留下的两句话是这一页的起点：并行主干一次前向就出整块，$T_{\text{draft}}$ 几乎不随块长涨；但块内各位置独立预测，越靠后越不准（后缀衰减）。

还有一个独立的问题。即使能一次生成整块草稿，是否每个位置都值得交给目标模型验证？在空闲批次里，多验一位可能不影响步时。在繁忙批次里，多验一个很可能被拒的位置，可能挤掉另一个请求的高价值位置。

DSpark（[2607.05147](https://arxiv.org/abs/2607.05147)，DeepSeek，2026-07）就是给这两件事各配一副药：

1. **草稿侧**：并行主干后面挂一个轻量的顺序头（Markov head），把被并行丢掉的块内依赖补回来——论文叫「半自回归」；
2. **系统侧**：置信度头 + 硬件感知前缀调度器，按当前负载算出「这个请求这一轮只验多长」。

{{fig:dspark-arch|DSpark 的一轮：目标模型给出 anchor，并行主干一次前向出整块 base logits 与隐状态，Markov 头从左到右补偏置；置信度头把每个位置的存活概率交给调度器，调度器按 SPS(B) 截出前缀 ℓ*，目标模型只验证这 ℓ* 位。}}

## 技术点一：半自回归——并行主干加一个顺序头

**解决什么问题**。并行草稿各位置「各自看着同一个上下文，互相不知道对方要写什么」，所以一旦前面某个位置定了语义路径，后面位置的边缘分布就会被多个合理续写摊平（论文引的 multi-modal collision）。自回归草稿有明确条件前缀，后段反而不怎么掉；并行草稿第 1 位很准（主干可以堆深），后段掉得快。DSpark 想要后者对全块的条件。

**怎么实现**。主干（DeepSpec 的 DSpark 配置：`block_size=7`、`num_draft_layers=5`、`target_layer_ids=[1, 9, 17, 25, 33]`）一次前向给出每个槽位的 base logits $U_k$ 和隐状态 $h_k$；顺序头把「已经采出来的前一个 token 的嵌入」与 $h_k$ 拼起来做一次低秩投影，给出偏置 $B_k$，于是

$$ p_k \propto \exp(U_k + B_k), \qquad P(X \mid x_0) = \prod_{k=1}^{\gamma} p_k(x_k \mid x_0, x_{<k}) $$

论文式 (4) 专门强调这不是全局归一化的能量模型：每一步都是普通 softmax，所以拒绝采样要的逐 token 精确概率还在（论文 §6 拿 CRF-NAT 的配分函数与 CTC-drafter 的边缘化当反例，说那两类顺序模块要么拿不到精确概率、要么只能贪心验证）。DeepSpec 的 `markov_head.py` 里给了三种顺序头：`VanillaMarkov`（逐位加偏置）、`GatedMarkovHead`（带门控）、`RNNHead`（GRU 式状态）；论文默认用 Markov，RNN 头只在长块上略好、实现与部署性质都更差。

**代价**。顺序头是循环的，这一段的耗时随 γ 线性涨——但它不是 Transformer 层，只是查表加低秩投影。论文实测（batch 128、上下文长度 512/1024/2048/4096 取算术平均）：块长从 4 拉到 16，整轮延迟相对 DFlash 只多 **0.2%–1.3%**，而接受长度最多涨三成。参数侧 `markov_rank=256`。

**何时不该用**。块长很短（γ≤2）时块内只有一两个待补位置，顺序头的增益很小，不必付这段串行循环；训练上它也比纯并行麻烦——置信度头要用「已采出来的 token」当特征，训练必须按 rollout 喂采样 token 而不是真值，否则训练/推理不一致。

## 技术点二：置信度头——每个草稿位「活到这儿」的概率

**解决什么问题**。「该验多长」取决于这一轮草稿有多大概率被接受，而且是**逐位**的：第 3 位被接受的前提是前 2 位都接受。要一个只吃历史信息、能给出单调不增前缀存活概率的估计器。

**怎么实现**。监督目标不是拍脑袋的启发式，而是解析解：草稿分布 $p_k^d$、目标分布 $p_k^t$ 下，标准拒绝采样在该位的接受概率就是

$$ c_k^* = 1 - \tfrac{1}{2}\, \lVert p_k^d - p_k^t \rVert_1 $$

DeepSpec 里这个量由 `loss.py` 的 `_compute_accept_rate_3d` 算出来，置信度头（输入是主干的 $h_k$ 与采出来的 token 嵌入，输出一个 sigmoid 标量）去回归它。前缀存活就是 $a_{r,j} = \prod_{i \le j} c_{r,i}$。训练损失三项：CE 权重 0.1、TV(L1) 权重 0.9、置信度权重 1.0，位置权重 $w_k = e^{-(k-1)/\gamma}$（DeepSpec 的 `loss_decay_gamma=4.0`）。

**关键工程点是校准**。论文图 6：置信度头的原始输出判别力足够（ROC-AUC 0.81–0.90），但过度自信（ECE 3%–8%）；做 STS 后验校准后平均 ECE 降到约 1%。调度器拿 $a$ 去比较「多验一位的收益」和「这一格 batch 的成本」，是把概率当数值用的，所以校准误差会直接变成剪错。

**代价**。多一个很小的头加一份校准集（论文的整轮延迟数字已经把它和顺序头一起算进去了）。

**何时不该用**。低并发下若测得多验一个位置的边际成本接近零，可与固定全验作对照；任务分布与校准集差得很远时（线上漂移），$a$ 的系统性偏差会让调度器系统性剪错；只有固定块长的离线评测里（论文表 1 就是关掉调度的），置信度头不产生任何端到端收益。

## 技术点三：硬件感知前缀调度器

**解决什么问题**。多验一位有收益（该位存活概率 $a_{r,j}$ 越高收益越大），也有成本（本步 batch 的 token 数 $B$ 加一，步时变长，收益是全 batch 的）。**同一份置信度，在轻载和重载下的取舍完全不同**：轻载时验一个低置信位置几乎不亏；重载时每一格 batch 都是别人抢来的。论文点名说，此前按置信度做静态阈值的方法（如 EAGLE-2 的阈值思路）只在单请求情形近似最优，忽略负载就会次优。

**怎么实现（Algorithm 1）**。

1. 对每个请求算 $a_{r,j} = \prod_{i\le j} c_{r,i}$，把所有 $(r,j)$ 放进候选集按 $a$ 降序排（同一请求内 $a$ 单调不增，遇到相同数值时优先较早的位置）；
2. 初值：$B \leftarrow R$（每请求至少要验目标自己的那个位置、至少收 1 个 token），$\tau^* \leftarrow R$，$\Theta_{\text{best}} \leftarrow R \cdot \mathrm{SPS}(R)$；
3. 按顺序逐个纳入 $(r,j)$：$B \leftarrow B+1$、$\tau^* \leftarrow \tau^* + a_{r,j}$，算 $\Theta = \tau^* \cdot \mathrm{SPS}(B)$；只要 $\Theta$ 还在涨就记下当前长度，一旦不涨就 **break**（早停）；
4. $\mathrm{SPS}(B)$ 是引擎初始化时 profile 一次存下的「步/秒」表。

**为什么要早停，而不是从头搜到尾**。无损投机要求 non-anticipating：准入决定不能依赖未来候选 token 的取值。置信度头要拿上一位采出来的 token 才能算下一位，回溯式全局搜索会把 $x_{r,k}$ 泄漏进第 $k$ 步的准入，引入选择偏差（论文附录 A 给了反例）。逐步早停把截断决定隔离在已经处理完的前缀上。论文也坦白：若 $\Theta(B)$ 在最大值之前严格上升、随后不再上升，逐步扫描遇到首次未改善就足以找到全局最大值。真实容量曲线若有台阶，需要另做反例测试。

{{fig:dspark-scheduler|左边：4 个请求各提 5 个位置，按前缀存活概率 a(r,j)=∏c(r,i) 降序排成 20 个候选位，在吞吐最大的位置截断；右边：Θ=τ·SPS(B) 随验证批大小 B 先升后降，峰值处就是本步的验证长度。}}

**论文的部署调整（论文 §5.2，vLLM main 的实现也照这个思路走）**：

- 真实 $\mathrm{SPS}(B)$ 是锯齿台阶（CUDA graph 捕获粒度等原因），不是光滑曲线，早停可能被卡在较低的局部峰值；
- 连续 CUDA graph replay 与零开销调度（ZOS）要求「下一步的 batch 大小在本步结束前已知」，同步调度会卡住 GPU 流水线；
- 所以生产版异步化：用**两拍前**的置信度预测决定本步容量上限 $K$，候选 token 仍按**当前最新**的 $a$ 排序——准入变成动态 top-$K$ 选取。$K$ 有轻微滞后，但选取保序，最高置信的 token 总是优先被验；同时**去掉早停**做全局搜索（锯齿台阶不怕了），而搜索只吃两拍前的历史预测，因果屏障仍然成立，这项保证依赖于容量选择和候选排序使用的信息边界。
- 变长验证还要内核配合：标准 decode kernel 假定 query 长度固定，直接把变长前缀塞进去会因为 padding 与负载不均严重浪费 GPU。论文的做法是把不同请求的 token 摊平成独立元素、用稀疏注意力里的标记张量恢复序列内依赖，在 V4 上只改了 index-attention 与 compress 两个核。

**vLLM main 里的对应物**（`vllm/v1/worker/gpu/spec_decode/adaptive_verification.py` 与两处配置开关）：

| 论文里的机制 | 代码里的对应物 |
|---|---|
| SPS(B) 成本表 | `fit_verify_cost_model` 拟合 `forward_ms ≈ dense_ms[num_target_tokens] + kv_ms·num_kv_tokens`，比论文多一条 KV 项 |
| 按 a 降序贪心 | `_assign_draft_token_budget_kernel` 二分找阈值，恰好放行 `draft_budget` 个槽位 |
| 两拍前的预测定 K | 一圈 D2H 环形槽（`num_slots = max(2, max_concurrent_batches)`）保存过期置信度，调度读最老的那份 |
| 开关 | `enable_adaptive_verification` 默认 False，注释写明目前只支持 method=dspark；无置信度头时退回在线接受率估计（`use_confidence_head=False`） |

顺带一提：`draft_early_exit` 把同一套成本模型拿去让 EAGLE / MTP 这类自回归草稿「提前停」，代价是要 FULL CUDA graphs 且依赖 adaptive verification。

**代价**。要 profile 成本表；要一条两拍延迟的置信度队列；要能处理变长 query 的内核（或摊平方案）。教学算法使用 CPU 上的 $O(R\gamma \log R\gamma)$ 排序，每步几百个请求的量级。

**何时不该用**。后端只支持定长 query 又不愿改 kernel：只能退化成静态阈值或固定块长；并发恒定或 SPS 曲线抖得厉害（成本表拟合不准）：调度器会追着噪声剪；在线 batch 一直很小（还没吃满）：剪了也没收益。论文 Limitations 还自己说了一条：对天生接受率就很低的请求，草稿侧那一整块并行前向的开销仍然白花，调度器只省验证侧、省不了草稿侧。

下面用 Python 3.12.16 检查一份构造成本表。三组置信度是演示输入，没有从论文图中提取曲线。表中约定每步耗时的单位是秒，仅用于看参数变化的影响。各请求按三个组分配，前两组各取请求数除以三的整数部分，余下进入第三组。

```python
import math

# 三条构造的条件接受率曲线，长度均为 7
C = {
    "math": [0.93, 0.88, 0.86, 0.85, 0.84, 0.83, 0.82],
    "code": [0.88, 0.85, 0.84, 0.83, 0.82, 0.81, 0.80],
    "chat": [0.70, 0.70, 0.71, 0.72, 0.72, 0.73, 0.74],
}

def sps(B):                      # 每步耗时 = 延迟底 1.0 + 每 token 0.005
    return 1.0 / (1.0 + 0.005 * B)

def tau(c, L):                   # 含目标模型补的那个 token
    return 1.0 + sum(math.prod(c[:j]) for j in range(1, L + 1))

def sched(seqs):                 # Algorithm 1：按 a_{r,j} 降序贪心 + 吞吐下降即早停
    R = len(seqs)
    cand = sorted(((math.prod(c[:j]), r, j)
                   for r, c in enumerate(seqs)
                   for j in range(1, len(c) + 1)), key=lambda x:(-x[0],x[1],x[2]))
    B, tot, best, L, bestL = R, float(R), R * sps(R), [0] * R, [0] * R
    for a, r, j in cand:
        assert j == L[r] + 1
        B, tot, L[r] = B + 1, tot + a, j
        if tot * sps(B) > best:
            best, bestL = tot * sps(B), list(L)
        else:
            break
    return best, bestL

def batch(R):
    k = R // 3
    return [C["math"]] * k + [C["code"]] * k + [C["chat"]] * (R - 2 * k)

def by_thr(seqs, thr):
    return [max([j for j in range(1, 8) if math.prod(c[:j]) > thr] or [0]) for c in seqs]

print("R   固定γ=7  静态阈0.5  Algorithm1  调度器选的长度(math/code/chat)")
for R in (8, 32, 128):
    seqs = batch(R)
    full = R * sum(tau(c, 7) for c in seqs) / R * sps(8 * R)
    Ls = by_thr(seqs, 0.5)
    stat = R * sum(tau(c, L) for c, L in zip(seqs, Ls)) / R * sps(R + sum(Ls))
    opt, Lo = sched(seqs)
    k = R // 3
    seg = (Lo[:k], Lo[k:2 * k], Lo[2 * k:])
    print(f"{R:<4d}{full:9.1f}{stat:11.1f}{opt:11.1f}   "
          + "/".join(f"{sum(s) / len(s):.1f}" for s in seg))

print("静态阈值在各负载下的吞吐 (tok/s)")
print("thr      R=8      R=32     R=128")
for thr in (0.20, 0.35, 0.50, 0.65):
    row = []
    for R in (8, 32, 128):
        seqs = batch(R)
        Ls = by_thr(seqs, thr)
        row.append(R * sum(tau(c, L) for c, L in zip(seqs, Ls)) / R * sps(R + sum(Ls)))
    print(f"{thr:<8.2f}" + "".join(f"{v:9.1f}" for v in row))
```

```output
R   固定γ=7  静态阈0.5  Algorithm1  调度器选的长度(math/code/chat)
8        25.1       20.4       25.1   7.0/7.0/6.0
32       61.3       62.1       64.9   7.0/6.0/3.0
128      92.6      113.3      114.6   4.0/3.0/1.0
静态阈值在各负载下的吞吐 (tok/s)
thr      R=8      R=32     R=128
0.20         24.9     64.2    100.5
0.35         22.8     64.5    109.7
0.50         20.4     62.1    113.3
0.65         17.1     55.2    113.5
```

R=8 时，固定全验和调度器的结果都四舍五入为 25.1，静态 0.5 阈值只有 20.4。R=128 时，固定全验把验证批撑到 1024 个位置，得到 92.6。调度器给三组的平均长度为 4、3、1，按组大小 42、42、44 加权，平均每请求验证 338/128≈2.64 枚草稿，结果 114.6，较全验高约 24%。这些只是在演示成本模型中的数值。

### 两个会破坏前缀调度的边界

某请求第一位条件率 0.8，第二位为 1。前两位的累计存活率恰好都是 0.8。若直接对「分数、位置」做整对降序，位置二会排在位置一之前。只有一个额外预算时，这会让可验证长度超出预算。上面的代码只把分数按降序排，同一个请求分数并列时按位置升序，并逐次断言前缀完整。

第二个边界是成本表具有平台与跳跃。给一个请求零至三个额外验证位，假定整轮耗时分别是 1、2、2.1、5 个单位。看看第一次没有改善时就停止，会漏掉什么。

```python
from math import prod

def rank(c):
    return sorted((-prod(c[:j]),j) for j in range(1,len(c)+1))

data = [0.8,1.0,0.5]
wrong = sorted([(prod(data[:j]),j) for j in range(1,4)],reverse=True)
print("第一名位置",wrong[0][1], rank(data)[0][1])

cost = [1.0, 2.0, 2.1, 5.0]
values = [1.0]
for score, j in rank(data):
    values.append(values[-1]-score)
rate = [v/t for v,t in zip(values,cost)]
print("每档收益", [round(x,3) for x in rate])
print("首次未改善",next(i-1 for i in range(1,len(rate)) if rate[i]<=rate[i-1]))
print("全局最优",max(range(len(rate)),key=rate.__getitem__))
```

```output
第一名位置 2 1
每档收益 [1.0, 0.9, 1.238, 0.6]
首次未改善 0
全局最优 2
```

第一行显示直接整对降序先挑了位置二，修正后先挑位置一。随后只加一位导致收益从 1 降为 0.9。再加第二位，耗时只增加 0.1，收益却回升到约 1.238。遇到首个下降就停止会选零位，完整搜索会选两位。

这是静态构造表上的反例，所有输入在选择前都可见。在线服务若用到由本轮未来候选反推的置信度，不能据此直接改成全局回看。先确认容量决策可使用哪些历史信息，再分别验证前缀完整、额外位置总量不超预算以及最终抽样分布。

## 离线结果：表 1 与位置条件接受率

**口径先摆清**：四个目标模型（Qwen3-4B/8B/14B、Gemma4-12B），temperature=1.0、non-thinking、chain 草稿、**关闭置信度调度**（固定块长）、离线评测；$\tau$ 含目标模型补的 bonus token。这不是线上数字。

{{fig:dspark-table|Qwen3-8B 上三种草稿器在 9 项任务上的接受长度 τ：Eagle3 自回归、DFlash 并行块、DSpark 半自回归，同一训练框架重训、同一口径评测。}}

论文摘要给的三个比例只针对 Qwen3 三档，下面这段把表 1 的 9 项复算成宏平均来核对：

```python
# 论文表 1 的 9 项 τ（Math×3 / Code×3 / Chat×3）复算成宏平均
T = {
    "Qwen3-4B": {
        "Eagle3": [5.14, 4.62, 3.92, 3.69, 4.16, 3.77, 2.39, 2.26, 2.55],
        "DFlash": [5.40, 4.85, 4.15, 4.40, 4.74, 4.18, 3.07, 2.96, 2.83],
        "DSpark": [6.11, 5.70, 4.89, 5.13, 5.38, 4.86, 3.64, 3.54, 3.29],
    },
    "Qwen3-8B": {
        "Eagle3": [5.30, 4.77, 3.91, 3.96, 4.33, 4.17, 2.66, 2.54, 2.54],
        "DFlash": [5.33, 4.91, 4.07, 4.36, 4.64, 4.39, 3.11, 2.98, 2.81],
        "DSpark": [6.17, 5.78, 5.01, 5.16, 5.52, 5.17, 3.72, 3.58, 3.21],
    },
    "Qwen3-14B": {
        "Eagle3": [5.24, 4.60, 3.71, 3.81, 4.14, 4.01, 2.62, 2.47, 2.48],
        "DFlash": [5.41, 4.84, 3.98, 4.44, 4.59, 4.33, 3.10, 2.94, 2.72],
        "DSpark": [6.21, 5.74, 4.94, 5.26, 5.43, 5.02, 3.70, 3.58, 3.13],
    },
    "Gemma4-12B": {
        "Eagle3": [5.87, 5.46, 4.83, 4.72, 5.37, 4.16, 3.19, 3.06, 2.72],
        "DFlash": [5.45, 5.04, 4.22, 4.39, 4.95, 3.70, 2.98, 2.84, 2.59],
        "DSpark": [6.05, 5.78, 5.12, 5.11, 5.64, 4.51, 3.49, 3.35, 2.92],
    },
}
for m, r in T.items():
    e, d, s = (sum(sum(v[i:i+3]) / 3 for i in (0, 3, 6)) / 3 for v in r.values())
    print(f"{m:11s} E3 {e:.3f} DF {d:.3f} DS {s:.3f}"
          f"  vsE3 {s/e-1:+.1%}  vsDF {s/d-1:+.1%}")
```

```output
Qwen3-4B    E3 3.611 DF 4.064 DS 4.727  vsE3 +30.9%  vsDF +16.3%
Qwen3-8B    E3 3.798 DF 4.067 DS 4.813  vsE3 +26.7%  vsDF +18.4%
Qwen3-14B   E3 3.676 DF 4.039 DS 4.779  vsE3 +30.0%  vsDF +18.3%
Gemma4-12B  E3 4.376 DF 4.018 DS 4.663  vsE3 +6.6%  vsDF +16.1%
```

复算与摘要完全对上：Qwen3-4B/8B/14B 上 DSpark 对 Eagle3 是 +30.9% / +26.7% / +30.0%，对 DFlash 是 +16.3% / +18.4% / +18.3%。**但第四档 Gemma4-12B 对 Eagle3 只有 +6.6%**（Eagle3 的 Chat 宏平均 2.99、DFlash 2.80、DSpark 3.25，Eagle3 整体 4.376 明显强于 DFlash 4.018）——摘要没提这一档，引用「比 Eagle3 高三成」时别顺手套到所有目标模型上。

**位置条件接受率**（论文图 2，Qwen3-4B；口径是**只在前面各位都被接受的样本里**统计第 k 位，所以不被前段错误拖累）：

- 第 1 位：Eagle3 在 Math 0.81 / Chat 0.53，DFlash 在 Math 0.88 / Chat 0.72，DSpark 起始在 Math **0.93**。第 1 位的杠杆最大——它被拒就是整块全废——所以主干能堆深的并行系在这里先赢一寸。
- 尾部（第 2–7 位）：Eagle3 在 Chat 从 0.53 升到 0.74（自回归条件在真实采样的前缀上越走越确定）；DFlash 在 Code 从 0.87 掉到 0.78、Chat 从 0.72 掉到 0.63。DSpark 曲线两头都要：起始接并行主干的高度，尾部借顺序头维持「又高又稳」。

**深度与块长**（同样 Qwen3-4B、同样口径）：固定块长 7 时 DSpark 层数 1→5 单调涨、最陡在 1→2 层，**2 层 DSpark 就在 Math/Code/Chat 三个域上全面赢过 5 层 DFlash**；固定 5 层、把块长拉到 {4, 8, 12, 16}（γ 加一个 anchor）时，DSpark 在每个块长都赢 DFlash，且差距随块长扩大——γ=7 时接受长度提升 16% / 15% / 18%（Math/Code/Chat），γ=15 时扩大到 30% / 26% / 22%。RNN 头比 Markov 头只在长块上略好，所以默认用 Markov。

## 线上：DeepSeek-V4 preview 的实测口径

**基线先认准**：DSpark 是与 DeepSeek-V4-Flash preview / V4-Pro preview 共部署的，对照基线是 **MTP-1**（V3 报告口径的 $D=1$ 单 token 草稿），不是 EAGLE 也不是 DFlash。论文交代了为什么基线是一 token 方案：静态多 token 草稿（MTP-3/5）在高并发下会严格掉总吞吐（验证开销过多），所以生产长期只用一 token；V4-preview 发布两周后它被 DSpark 取代。线上版配置是最大草稿长度 γ=5、主干 3 层 MoE（带 mHC）+ 滑动窗口注意力 128——与开源 DeepSpec 配置的 5 层、`block_size=7` 不是同一套。

| 指标（均相对 MTP-1，真实流量遥测） | V4-Flash preview | V4-Pro preview |
|---|---|---|
| 同等总吞吐下每用户生成速度 | +60%–85% | +57%–78% |
| 中等 SLA 锚点下的总吞吐 | +51%（80 tok/s/user） | +52%（35 tok/s/user） |
| 严格 SLA 锚点下的总吞吐（名义值） | 661%（120 tok/s/user） | 406%（50 tok/s/user） |
| 低并发时每请求验证预算 | 2 → 约 4–6 token（<200 并发） | 2 → 约 4–6 token（<150 并发） |

两点口径提醒。第一，那个 661% / 406% 论文自己就拆了台：在严格 SLA 点上 MTP-1 已经逼近可用边界、只能撑很小的并发批次，所以相对倍数在数值上很大，论文明确说**应当读成「把可交互前沿往外推了」，而不是「对充分运转基线的加速比」**。要引用就用 matched throughput 那两组（+60%–85% / +57%–78%）。第二，机制侧的证据只是图 8：低并发下调度器把每请求验证预算从 MTP-1 的固定 2 token 扩到约 4–6 token，并发继续涨则平滑收缩——这正好是本页调度器那张图的线上版。

**仓库侧的事实与缺口**：

- [DeepSpec](https://github.com/deepseek-ai/DeepSpec) 仓库的发布表只列了 Qwen3-4B / 8B / 14B 与 Gemma4-12B 的 DSpark 权重（查到的最新提交 `005e03b`，2026-07-09），**没有 V4-Flash / V4-Pro 的 DSpark 权重**——论文说的「开源权重」与仓库实际提供的不一致（未核实项）；
- vLLM main 有 DSpark speculator（`spec_decode/dspark/`）与 adaptive verification，配置里还出现 `mistral_large_4_dspark`、`minimax_m3_dspark` 的分支，说明这套权重格式已被其他家模型采用；
- llama.cpp main 有 `COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK`（`--spec-type dspark`），源码注释说 dspark 优先级高于 dflash，因为它的 sidecar 带着额外的 Markov 头；
- SGLang 的 DSpark 参数（如 `dspark_block_size`）只能从公开文档查得（核对日期 2026-12-23），本地仓库未落地，引用时标「文档口径」。

## 在演进线上的位置与「何时不该用」

{{fig:dspark-evolution|五列分别对应 MTP、Medusa、EAGLE→EAGLE-3、DFlash、DSpark 在「草稿来源 / 草稿方式 / 验证 / 主要代价」四件事上的做法。竖着读一列就是一家家的完整取舍。}}

把 DSpark 放回这条演进线：它不是一个新范式，而是把 DFlash 的并行主干与 EAGLE 式的顺序修正、再把系统侧的「验多长」做成一个优化问题。**要拿到它的收益，通常至少需要三个条件之一成立**：草稿块足够长（γ≥4，才值得做块内依赖与剪枝）、线上并发有明显变化（调度器才有事可做）、有可信校准与成本 profile（否则剪枝在剪噪声）。

反过来，这些场合不该上 DSpark：单请求或并发恒定很低的推理——固定块长就够，调度器是纯开销；后端不能做变长 query 验证又不愿改 kernel——只能退化成静态阈值或固定块长；请求本身接受率就很低（困难任务、采样温度很高）——草稿侧那整块固定开销省不掉，调度器只能省验证侧；训练资源有限——三套头（并行主干 + Markov 头 + 置信度头）与三项目标都比单纯训练一个并行草稿模型复杂（DeepSpec 里把 DFlash 配置看成 DSpark 配置关掉 Markov 与置信度两项，用的是同一个训练器）。

[下一站]({{base}}/project/llm-inference/ngram-lookahead/) 走另一个极端：**一个参数都不训练**，草稿直接从上下文里抄——代价是收益只在「输出里有现成片段可抄」的任务上出现。
