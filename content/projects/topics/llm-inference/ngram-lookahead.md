---
title: 零训练方案：n-gram、lookahead 与 prompt lookup
summary: 不训练任何草稿模型，直接从上下文里找最长后缀匹配、把命中点之后的 token 抄过来当草稿——验证仍走标准拒绝采样，所以无损；收益完全取决于请求里有多少可抄的片段。本页把 prompt lookup、vLLM/llama.cpp 的实现与默认值、SuffixDecoding 的跨请求后缀树，以及 Lookahead decoding 的窗口 Jacobi 迭代放在一起对照。
points:
  - 从提示词和历史里直接抄答案
  - 适用场景与失效场景
  - 实现简单到什么程度
src: "[Lookahead Decoding](https://arxiv.org/abs/2402.02057) · [SuffixDecoding](https://arxiv.org/abs/2411.04975) · [vLLM 源码](https://github.com/vllm-project/vllm) · [llama.cpp 源码](https://github.com/ggml-org/llama.cpp) · [SGLang 投机解码文档](https://docs.sglang.io/)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/spec-basics, llm-inference/dspark, llm-inference/spec-engineering]
tags: [prompt lookup, n-gram, Lookahead decoding, SuffixDecoding, 投机解码]
---

## 一个参数都不训练的草稿

前几页的草稿器都要「造」：MTP 头、Medusa 的多个解码头、EAGLE 的草稿模型、DFlash 与 DSpark 的并行主干，都要有训练数据、要对齐目标模型、要分发权重。

但有一大类请求，答案**已经在上下文里**：改 bug 时把一段代码复制过去、只改个变量名；RAG 摘要逐字引用原文；Agent 反复调用同一套工具模板；模型上一轮已经吐过的 JSON 结构现在要再吐一遍。这类文本的**可预测部分是可以「抄」的**——于是有了零训练这一支：不加载任何模型，就在当前请求的 token 历史里做后缀匹配，把命中点之后的几个 token 当草稿，交给目标模型按**同一套拒绝采样**验证。

这条路线最吸引人的地方是它什么都不需要：没有草稿模型、没有训练、没有额外的 KV、没有额外的对齐工作。最要命的地方也同样清楚：**它是无损的，所以永远不会把输出质量搞坏；但它也是靠天吃饭的，所以不命中的时候就是纯亏**——白付一次匹配开销，白占一格验证预算。

{{fig:ngram-lookup|上下文里出现了 A B C D E F A B C，当前后缀是 A B C；在历史里找最长的相同后缀，把命中点之后的 token（这里 D E F）抄过来当草稿，再由目标模型一次验证。}}

## 技术点一：后缀匹配（prompt lookup / n-gram）

**解决什么问题**。给「上下文里本来就有重复片段」的请求提供零成本的草稿源。

**怎么实现**。对当前上下文取末尾 $n$ 个 token 当模式，在 $[n_{\min}, n_{\max}]$ 里从大到小试（优先长匹配，越长的匹配越可信），在**已经出现过的位置**里找最后一次出现，把该位置之后的 $m$ 个 token 抄过来。几条容易搞错的细节：

- **匹配长度与草稿长度是两个参数**：vLLM 的 `prompt_lookup_min` / `prompt_lookup_max` 只管模式长度（两个都不填时默认都取 5），草稿能出多少位由 `num_speculative_tokens` 管；
- **只能往回看**：必须在当前位置之前找，往当前位置之后找就是偷看答案（违反因果）；
- **匹配失败就不出草稿**（$\gamma=0$），这一轮退回普通解码，不能硬凑；
- **验证不变**：还是逐位拒绝采样，所以开关这个功能不会改变输出分布——零训练方案只影响「有没有收益」，不影响「输出对不对」。

下面用一段自写模拟把「可抄比例」和收益的关系量出来（合成负载，**不是论文数字**）：

```python
import random

random.seed(7)

V = 60                      # 词表大小
CHUNKS = [[random.randrange(V) for _ in range(12)] for _ in range(30)]

def make_stream(n_tok, copy_p):
    """合成请求：copy_p 的块从「可抄片段」里取，其余是随机 token（抄不到）。"""
    out = []
    while len(out) < n_tok:
        if random.random() < copy_p:
            out += CHUNKS[random.randrange(len(CHUNKS))]
        else:
            out += [random.randrange(V) for _ in range(12)]
    return out[:n_tok]

def prompt_lookup(ctx, n_min=3, n_max=8, m=8):
    """在 ctx 里找最长后缀匹配（n_max 到 n_min 由长到短），抄命中点之后的 m 个 token。"""
    for n in range(n_max, n_min - 1, -1):
        if len(ctx) <= n:
            continue
        pat = ctx[-n:]
        for i in range(len(ctx) - n - 1, -1, -1):   # 只能往回看
            if ctx[i:i + n] == pat:
                return ctx[i + n:i + n + m]
    return []

def run(copy_p, c=0.02, n_tok=2400, m=8):
    s = make_stream(n_tok, copy_p)
    hits, drafts, acc = 0, [], []
    for i in range(200, n_tok - 1):                 # 跳过预热，逐位模拟
        d = prompt_lookup(s[:i], m=m)
        if d:
            hits += 1
            truth = s[i:i + len(d)]
            k = 0
            while k < len(d) and k < len(truth) and d[k] == truth[k]:
                k += 1
            drafts.append(len(d)); acc.append(k)
        else:
            drafts.append(0); acc.append(0)
    tau = 1 + sum(acc) / len(acc)                   # 含目标模型补的那个 token
    gamma = sum(drafts) / len(drafts)
    return hits / len(acc), gamma, tau, tau / (1 + c * gamma)

print("copy_p  命中率  平均草稿长  平均接受长度τ  加速比(c=0.02)")
for p in (0.0, 0.3, 0.6, 0.9):
    h, g, t, s = run(p)
    print(f"{p:5.1f}  {h:6.1%}  {g:9.2f}  {t:12.2f}  {s:12.2f}×")
```

```output
copy_p  命中率  平均草稿长  平均接受长度τ  加速比(c=0.02)
  0.0    0.8%       0.06          1.00          1.00×
  0.3   15.4%       1.23          1.66          1.62×
  0.6   38.5%       3.08          2.70          2.54×
  0.9   71.9%       5.76          4.28          3.84×
```

读这张表要抓三个数。可抄比例为 0 时命中率只有 0.8%（随机 3-gram 偶尔撞上）、加速比 1.00×——匹配开销白付；可抄 0.3 时 1.62×；可抄 0.9 时命中 71.9%、平均接受长度 4.28、加速比 3.84×。这里的 $c=0.02$ 是假设的草稿相对耗时（零训练草稿很便宜，但匹配本身要 CPU/GPU 扫描，不是零），接受长度按「草稿与真值的最长公共前缀」算——等价于贪心验证。

**代价**：

- 每步都要做一次匹配（CPU 上的扫描，或 vLLM 把匹配放到 GPU 的 `ngram_gpu` 路径）；
- 长上下文下「扫全历史」的成本与上下文长度相关，长提示词的匹配开销要单独测；
- 不命中时白付这份开销——训练式草稿器至少还会「猜」，n-gram 不会。

**何时不该用**：

- 输出不是从上下文里抄的（开放问答、创作、长推理链）——命中率接近 0，纯亏；
- 上下文里重复片段本来就少（一次性长文生成、自由对话）；
- 匹配窗口设得太小导致命中率低、设得太大导致误命中变多（后者只是浪费验证位，不影响正确性，但会吃吞吐）。

## 技术点二：两个引擎里的实现与默认参数

{{fig:ngram-engines|vLLM 与 llama.cpp 对同一思想的实现：vLLM 用 ngram / ngram_gpu / suffix 三种 speculator 方法，llama.cpp 把 ngram-simple / ngram-mod / ngram-map-k / map-k4v / ngram-cache 分成五个独立的 --spec-type。}}

| 引擎（main 分支） | 开关 | 默认参数 | 备选方法 |
|---|---|---|---|
| vLLM（2bf3418） | `method="ngram"` | `prompt_lookup_min/max` 默认都为 5；草稿上限由 `num_speculative_tokens` 定 | `ngram_gpu`（匹配放 GPU）、`suffix` |
| llama.cpp（962e7fd） | `--spec-type ngram-simple` | `size_n=12`、`size_m=48`、`min_hits=1` | `ngram-mod`（`n_match=24`、`n_max=64`、`n_min=48`）、`ngram-map-k` / `map-k4v`、`ngram-cache` |
| SGLang | NGRAM | — | 公开文档（2026-12 抓取）注明：不支持 DP attention、会关闭混合分块预填充 |

三点读表心得。一，**默认值就是态度**：vLLM 默认用 5-gram 匹配，是保守设定（长匹配误命中少、命中率低）；llama.cpp 的 ngram-simple 用 12 长模式配 48 长草稿，是「宁可长匹配、宁可贵一点」。二，llama.cpp 把「一个 key 对多个 m-gram」（map-k）与「mod 求模」分成不同实现，是在**匹配召回率与内存**之间做不同取舍；`min_hits` 参数就是「同一个 n-gram 至少命中几次才拿来当草稿」，本质是置信度门槛。三，这些参数没有普适最优——先用你自己的请求分布量一遍再调（见下一节）。

## 技术点三：SuffixDecoding——后缀树加跨请求语料

**解决什么问题**。prompt lookup 只在**单个请求**的历史里找，长度还固定。可 Agent 负载里重复的不只是本请求：多智能体各自在跑相似子任务、自反思循环反复改同一段输出、同一套工具的返回格式一遍遍出现。把搜索范围从「这个请求」扩到「最近所有请求的 prompt 与输出」，命中率会完全不同。

**怎么实现**（[2411.04975](https://arxiv.org/abs/2411.04975)，v3 修订于 2025-10）：

- 用**后缀树**缓存 prompt 与之前输出里的长 token 序列，查询成本与序列长度线性相关；
- 投机长度**自适应**：接受可能性高就多猜几个、低就少猜几个（按后缀树里后缀的匹配统计来定），而不是固定 $\gamma$；
- 论文自报在 SWE-Bench、Text-to-SQL 这类 agent 基准上最高 **5.3×**（作者口径，基线是 EAGLE-2 / EAGLE-3 这类训练式草稿器）；
- vLLM main 的 speculator 注册表里有独立的 `suffix` 方法（`spec_decode/suffix/`），它也有自己的一套草稿置信度数组。

**代价**。要维护跨请求的缓存与树结构（内存占用、淘汰策略、并发读写）；多租户场景下「谁的输出进了同一份缓存」需要按安全策略隔离（这条是工程注意，不是论文结论）；对重复少的负载退化成白算。

**何时不该用**。请求之间没有相似性；内存紧张（缓存要占内存）；对租户隔离有硬要求的场景。

## 技术点四：Lookahead decoding——不猜下一段，改「一窗同推」

**解决什么问题**。既不训练草稿模型、也不依赖历史重复，能不能用**多算一点**换**少走几步**？自回归解码是带宽受限的，每步只算一个位置，算力大量闲置——那就把这部分闲置算力花掉。

**怎么实现**（[2402.02057](https://arxiv.org/abs/2402.02057)，2024-02）：

- 维护一个 lookahead **窗口**（长度 $W$）与每步**猜测长度** $G$；窗口里「还没确定」的位置用窗口尾部已经确定的 token 去并行猜——这就是 **Jacobi 迭代**：不管对错，先把窗口铺开；
- 猜出来的「$n$ 元组到 $m$ 元组」的对应关系记进一个 **n-gram 池**；
- 验证时从池子里取候选，一次前向并行验证，接受最长的一致前缀。
- 论文强调它 **exact**（无损）、不需要辅助模型也不需要数据存储、与 FlashAttention 这类并发注意力兼容；代价的官方表述是「用每步的 $\log(\text{FLOPs})$ 换总步数」。
- 数字（作者自报）：MT-bench 最高 **1.8×**；代码补全任务上多 GPU 强扩展 **4×**。

**代价**。每步的算力变大（窗口内多位置并行算），所以在 batch 已经把 GPU 填满、或 decode 阶段已偏 compute-bound 的部署里，这一步换不回来；窗口 $W$、猜测长度 $G$ 是敏感超参；实现要改注意力（多位置并行验证），不是开个开关就行。

**仓库现状**。vLLM main 的 `SpeculativeMethod` 里**没有 lookahead**（有 ngram / suffix / dflash / dspark / eagle 等）；llama.cpp 只有 `examples/lookahead` 示例程序，不在 `--spec-type` 的取值表里。也就是说：论文可复现，生产很少见。

{{fig:ngram-lookahead|Lookahead decoding 的两个循环：Jacobi 迭代把窗口铺开产生候选，验证分支从 n-gram 池里取候选一次验证；同一步里既产生候选又验证候选。}}

## 两个容易忽略的细节

**其一，采样温度会直接打到命中率上**。n-gram 草稿是「点质量」分布（只有抄来的那一个 token 概率为 1）；在标准拒绝采样下，这样的草稿位被接受的概率就是目标模型自己在该位置给出这个 token 的概率质量。温度调高，目标分布变平、这个质量被摊薄，同一份草稿的接受率就往下掉。所以**零训练草稿在低温、贪心、结构化输出（JSON、SQL、补丁）时最灵，在高温度自由创作时最不灵**——这条和「有没有重复片段」是两个独立的影响因素，评估时别混在一起。

**其二，零训练不代表零准备**。llama.cpp 有一对参数 `--lookup-cache-static` / `--lookup-cache-dynamic`，以及配套的 `examples/lookup` 程序：可以离线把常用语料（固定的系统提示、工具说明、反复出现的文档片段）建成一份静态 n-gram 缓存，运行时再叠一份随对话增长的动态缓存。这相当于给零训练草稿**加了一点先验**——不需要训练任何参数，只需要准备语料。vLLM 侧的机制更简单：`method=ngram` 只看请求自己的历史（`suffix` 才跨请求），所以同一个请求里的重复要靠「上下文里已经有」这件事，跨请求的重复要靠 SuffixDecoding。

## 什么时候值得开

{{fig:ngram-when|五类场景与「文本里可抄的部分」的对照：代码补全与跨文件改写收益最高，RAG 摘抄式摘要中高，多轮模板中低，开放问答与长推理链基本白算。}}

判断办法只有一条，而且必须自己量：**拿你的真实请求分布，统计「最长后缀匹配长度 ≥ n」的比例**。论文没有这个数，但它几乎是唯一能预测收益的量（上面的模拟里，可抄比例从 0 到 0.9，加速比从 1.00× 到 3.84×）。低于三成时，n-gram 草稿基本白算；高于六成，就值得开，并先把 $\gamma$ 压小（4–8）看引擎指标里的接受长度。另一个别忘了的约束是兼容性：零训练草稿在引擎里常和并行策略有冲突（SGLang 的 NGRAM 文档注明不支持 DP attention、会关闭混合分块预填充，属公开文档口径，2026-12 抓取）。

最后把这条路线最容易被误用的地方再强调一次：**它是「免费，但看运气」，不是「免费，所以该开」**。在开放问答或长链推理上开 n-gram 草稿，效果是每步多花时间、输出一个 token 都不多。真正让它有价值的是路由：**按请求类型决定用不用**——工具返回、代码编辑、文档摘抄这些路由走零训练草稿，其余走训练式草稿或干脆不用。

下一站是这一组的收尾：[工程落地]({{base}}/project/llm-inference/spec-engineering/)，把三个引擎里的开关、树注意力与变长验证的内核，以及和批处理、量化的相互影响对齐起来。
