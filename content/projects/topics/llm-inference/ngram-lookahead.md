---
title: 零训练方案：n-gram、lookahead 与 prompt lookup
summary: 把同一条合成记录分别逐位置检查与逐轮推进，量出重复命中如何高估可兑现的收益。再对照后缀树、跨请求缓存与 Lookahead 解码的适用条件。
points:
  - 从历史后缀检索已有片段
  - 按位置与按实际轮次回放的区别
  - 后缀树与 Lookahead 的验证预算
src: "[Lookahead Decoding](https://arxiv.org/abs/2402.02057) · [SuffixDecoding](https://arxiv.org/abs/2411.04975) · [vLLM 源码](https://github.com/vllm-project/vllm) · [llama.cpp 源码](https://github.com/ggml-org/llama.cpp) · [SGLang 投机解码文档](https://docs.sglang.io/)"
verified: 2026-12-28
updated: 2026-12-28
math: true
ran: Python 3.12.16
see_also: [llm-inference/spec-basics, llm-inference/dspark, llm-inference/spec-engineering]
tags: [prompt lookup, n-gram, Lookahead decoding, SuffixDecoding, 投机解码]
---

## 一个参数都不训练的草稿

前几页的草稿器都要「造」：MTP 头、Medusa 的多个解码头、EAGLE 的草稿模型、DFlash 与 DSpark 的并行主干，都要有训练数据、要对齐目标模型、要分发权重。

代码编辑、文档摘抄和工具调用经常需要复用上下文里已经出现过的内容。如果当前结尾能匹配历史里的某个片段，就可以取它后面的几个词元作为草稿。这样的提议器不需要额外训练，仍有查找、存储和验证成本。

要分开看三个事件。找到相同的前缀只是一次候选命中。目标真正接受了几个词元，要在每个位置验证。最后能省下多少轮前向，还取决于验证之后跳到了哪个新位置。下文用同一条记录分别算这三件事。

{{fig:ngram-lookup|上下文里出现了 A B C D E F A B C，当前后缀是 A B C；在历史里找最长的相同后缀，把命中点之后的 token（这里 D E F）抄过来当草稿，再由目标模型一次验证。}}

## 技术点一：后缀匹配（prompt lookup / n-gram）

以下采用一个明确的教学规则。把末尾长度从 3 到 8 的片段都作为键，每种键只保留它最近一次出现的结束位置。若同时命中多个长度，优先取最长的，再复制它后面最多八个已有词元。匹配长度与草稿长度是两个独立设置。如果没有匹配，这一轮正常解出一个词元。

### 一次离线扫描，两个不同分母

用 Python 3.12.16 构造 200 块、每块 12 个词元的记录。每块以给定概率复用固定小库中的片段，否则产生随机内容。移动复用概率时保留同一组随机选择和噪声。这个概率控制输入构成，不保证每次复用都能找到匹配。把前 200 个词元当作已知历史，余下 2200 个作为确定性参考回答。

程序提前建立每个位置的候选表。表中 pos 表示已经有 pos 个词元可见。每次先用已有索引取历史候选，并把复制的右边界限制在 pos，之后才把本位置记入索引。因而即使在离线构造中，也不会读到该位置后面的真实答案。正式服务只需保留正在使用的历史索引。

一组对每个位置都做一次检查，另一组在成功接受 k 枚草稿后向前跳 k+1 个位置。为避免末尾超出回答预算，给最后一枚目标输出留一个位置。假设普通解码成本为 1，每轮查表额外花 0.05，每个候选的附加验证花 0.02。以下倍率是按这个假设推算的，没有测量机器速度。

```python
import random

def stream(copy_p):
    rng = random.Random(7)
    def block():
        return [rng.randrange(60) for _ in range(12)]
    library = [block() for _ in range(30)]
    out = []
    for _ in range(200):
        u, pattern, noise = rng.random(), rng.choice(library), block()
        out.extend(pattern if u < copy_p else noise)
    return out

def index(seq, n_min=3, n_max=8, m=8):
    recent, table = {}, {}
    for pos in range(1,len(seq)):
        guess = []
        for n in range(n_min,min(pos,n_max)+1):
            pat = tuple(seq[pos-n:pos])
            if pat in recent:
                end = recent[pat]
                guess = seq[end:min(end+m,pos)]
            recent[pat] = pos
        table[pos] = guess
    return table

def replay(seq, table, actual):
    pos = 200
    rounds = hits = checked = written = 0
    while pos < len(seq):
        candidates = table[pos]
        remain = len(seq)-pos
        d = candidates[:max(0,remain-1)]
        k = 0
        while k < len(d) and d[k] == seq[pos+k]:
            k += 1
        rounds += 1
        hits += bool(d)
        checked += len(d)
        written += k+1
        pos += k+1 if actual else 1
    if actual:
        assert written == len(seq)-200
    spent = 1.05*rounds + 0.02*checked
    return rounds, hits/rounds, written/rounds, written/spent

for p in (0.0,0.3,0.6,0.9):
    seq = stream(p)
    table = index(seq)
    all_pos = replay(seq,table,False)
    rounds, hit, mean, speed = replay(seq,table,True)
    print(p, "轮数", rounds, f"命中 {hit:.1%}",
          f"逐点 {all_pos[2]:.2f} 逐轮 {mean:.2f} 模型倍率 {speed:.2f}")
```

```output
0.0 轮数 2200 命中 0.6% 逐点 1.00 逐轮 1.00 模型倍率 0.95
0.3 轮数 1902 命中 4.2% 逐点 1.74 逐轮 1.16 模型倍率 1.09
0.6 轮数 1492 命中 12.1% 逐点 2.77 逐轮 1.47 模型倍率 1.38
0.9 轮数 978 命中 31.0% 逐点 4.12 逐轮 2.25 模型倍率 2.05
```

最后一行最容易误读。逐位置看似每次可交付 4.12 枚。实际从每个已提交位置出发，只有 978 次真实决策，交付量恰好是 $2200/978\approx2.25$ 枚每轮。若第一轮已经跨过一整段可复用文本，就不能在段内的每个位置重新领取一次同样的收益。把那些从未到达的位置都放入平均，会高估长重复片段的价值。

第一组几乎没有可复用内容，但每轮依然要付查找成本，所以倍率降到 0.95。若只给成功找到的候选计费，部署前就会漏算这类未命中开销。真实测量还应记录查找时间随上下文的变化、额外缓存和每轮目标查询数。

### 两条可以自己查的边界

在只有 A、B、C、A、B、C 的前缀上查 ABC，早先那一次之后已有 ABC 可以复制。哪怕离线记录里紧接着是 D，D 在此时也尚不可见。改变所有后续答案后重新建表，位置六的候选必须保持不变。

再将最小匹配长度从三改为四，仍使用同一份历史。原先只有三位匹配的候选会消失。提高长度门槛一般会减少匹配机会，缩短门槛则更容易碰到相同开头、不同后续的片段。用每个请求最终提交的草稿数、实际验证位和整段计时判断是否值得保留。

## 技术点二：三个引擎里的匹配与验证预算

{{fig:ngram-engines|vLLM 与 llama.cpp 对同一思想的实现：vLLM 用 ngram / ngram_gpu / suffix 三种 speculator 方法，llama.cpp 把 ngram-simple / ngram-mod / ngram-map-k / ngram-map-k4v / ngram-cache 分成五个独立的 --spec-type。}}

| 引擎（main 分支） | 开关 | 默认参数 | 备选方法 |
|---|---|---|---|
| vLLM（2bf3418） | `method="ngram"` | `prompt_lookup_min/max` 默认都为 5；草稿上限由 `num_speculative_tokens` 定 | `ngram_gpu`（匹配放 GPU）、`suffix` |
| llama.cpp（962e7fd） | `--spec-type ngram-simple` | `size_n=12`、`size_m=48`、`min_hits=1` | `ngram-mod`（`n_match=24`、`n_max=64`、`n_min=48`）、`ngram-map-k` / `ngram-map-k4v`、`ngram-cache` |
| [SGLang](https://docs.sglang.io/docs/advanced_features/speculative_decoding#ngram-speculative-decoding) | `--speculative-algorithm NGRAM` | 默认每步验证 12 个节点，含根节点 | 可配置外部语料，非根预算需分给外部索引与在线树 |

**匹配长度、提议长度和验证节点数分开读。** 假设用 12 个历史词元作查找键，找到一段长达 48 个词元的后文，仍需看草稿长度上限和剩余输出空间。在另一套引擎里，若验证预算为含根的 12 个节点，最多只有 11 个非根位置。若这 11 个位置分到不同分支，一次可沿单条路径接收的草稿还会更短。

[llama.cpp 这版说明](https://github.com/ggml-org/llama.cpp/blob/962e7fd/docs/speculative.md)里，`ngram-map-k` 在当前上下文中建表，`ngram-map-k4v` 为一个键保存至多四个后续片段。保存四个备选并不等于引擎会把它们同时送入验证。`ngram-mod` 共享池的值是下一个词元，不是整段后文。对共享池做压测时，应分别测冷启动、同请求复用和不同请求间复用。

## 技术点三：SuffixDecoding——后缀树加跨请求语料

**解决什么问题**。上面的历史匹配只查**单个请求**，匹配长度在预先给定的范围内选择。可 Agent 负载里重复的不只是本请求：多智能体各自在跑相似子任务、自反思循环反复改同一段输出、同一套工具的返回格式一遍遍出现。把搜索范围扩到允许共享的历史输入与输出，就有机会利用跨请求的重复。

**怎么实现**（[论文第三版](https://arxiv.org/html/2411.04975v3)）：

- 用**后缀树**缓存 prompt 与之前输出里的长 token 序列，查询成本与序列长度线性相关；
- 投机长度**自适应**：接受可能性高就多猜几个、低就少猜几个（按后缀树里后缀的匹配统计来定），而不是固定 $\gamma$；
- [论文图 4](https://arxiv.org/html/2411.04975v3)中，AgenticSQL 上相对普通解码为 **5.3 倍**，相对 EAGLE-2/3 为 **2.8 倍**。SWE-Bench 上相对普通解码为 2.5 倍，EAGLE-2/3 受到最大序列长度限制，不能沿用前一组对照。重复较少的 Spec-Bench 上，单用后缀树反而落后于 EAGLE-2/3；
- vLLM main 的 speculator 注册表里有独立的 `suffix` 方法（`spec_decode/suffix/`），它也有自己的一套草稿置信度数组。

**代价**。要维护跨请求的缓存与树结构（内存占用、淘汰策略、并发读写）；多租户场景下「谁的输出进了同一份缓存」需要按安全策略隔离（这条是工程注意，不是论文结论）；对重复少的负载退化成白算。

**何时不该用**。请求之间没有相似性；内存紧张（缓存要占内存）；对租户隔离有硬要求的场景。

## 技术点四：Lookahead 解码的生成窗口与验证分支

若一个请求没有可抄的长段，还能从哪里得到候选？Lookahead 在解码时自己产生候选。生成分支维护一个宽度为 $W$ 的窗口，使用上一轮的猜测并行更新各位置，把迭代过程中得到的连续 $N$ 元组放进池里。验证分支用当前已知词元匹配这些元组的首项，取至多 $G$ 条候选，每条最多还要核对 $N-1$ 个词元。两条分支可以同轮计算，因此当轮新产生的片段供后续检索。

[论文图 1 和第 3.2 节](https://arxiv.org/html/2402.02057v1)给出的例子是 $W=5,N=3,G=2$。若池中有 ABC、ADE、AFG，当前词元为 A，最多同时取两条。假设取 BC、DE，总共有四个待核对的候选位置，但最终最多沿一条路径接收两个草稿词元。调大 $G$ 扩大并行验证的候选条数，保持 $N=3$ 时单条仍然只有两个待核对词元。

论文第 5 节在 MT-Bench 上对比开启 FlashAttention 的自回归基线，7B 模型报告约 **1.8 倍**。代码补全最高 **4 倍**来自 8 张 GPU 上的强扩展，工作量固定但占用的设备数增加。要比较设备成本，还需同时报告 GPU 秒、单卡吞吐与并发。对于已经算力饱和的批次，增加窗口和验证分支即便省下几个解码步骤，也可能使总耗时更长。

**怎么识别实现。** 检查是否存在并行更新窗口、收集候选和从池中检索验证这两条分支。只有从历史输入直接抄后文的 prompt lookup，缺少前一条分支。不能把某个库的同名参数直接当成论文的实现。

{{fig:ngram-lookahead|Lookahead decoding 的两个循环：Jacobi 迭代把窗口铺开产生候选，验证分支从 n-gram 池里取候选一次验证；同一步里既产生候选又验证候选。}}

## 两个容易忽略的细节

**其一，温度对候选命中概率的影响取决于抄到的是哪一项。** 若提议固定为词元 d，则 q 在 d 上的概率是 1。标准拒绝采样接受它的概率就是 $P(d)$。在[目标先抽样再比较]({{base}}/project/llm-inference/llama-spec/)的路径中，命中概率也一样。

假设两项分数为 $\ln 9$ 和零，关闭其他处理。只改变温度，打印目标对这两项的概率。

```python
from math import log, exp
for temp in (0.5,1.0,2.0):
    w = [exp(z/temp) for z in [log(9),0]]
    print(temp, [round(x/sum(w),4) for x in w])
```

```output
0.5 [0.9878, 0.0122]
1.0 [0.9, 0.1]
2.0 [0.75, 0.25]
```

如果历史恰好复制第一项，命中概率随着升温从约 0.988 降到 0.75。若历史复制的是第二项，情况刚好相反。判断线上效果时，既要记录是否存在可复制片段，也要记录这些候选在实际目标策略下获得的概率。不能仅凭任务名字或采样温度下结论。

**其二，外部语料和在线命中要分开测。** [llama.cpp 参数定义](https://github.com/ggml-org/llama.cpp/blob/962e7fd/common/arg.cpp)把 `--lookup-cache-static` 与 `--lookup-cache-dynamic` 区分开。前者不随生成更新，后者随生成更新。用同一组请求回放两次，若没有恢复动态缓存的初始状态，第二次就可能读到第一次积累的统计量。

再看 [SGLang 的外部语料配置](https://docs.sglang.io/docs/advanced_features/speculative_decoding#ngram-speculative-decoding)。设整树验证预算是 12，外部索引预算是 4。扣去根节点，剩下 11 个非根位置。若只有一个外部索引，它分到 4 个，在线树只剩 7 个。要回答外部语料是否值得引入，应对照外部预算为 0 和为 4 的两次实验，保持相同的总预算与请求顺序。外部命中增加的同时，在线命中可能减少。最终判断仍要看每秒实际交付词元和尾延迟。

## 什么时候值得开

{{fig:ngram-when|不同任务中可能出现重复片段的位置。图中以任务类型给出筛查线索，部署时需要用自己的请求重放。}}

用每类请求各自的真实起点重放，再把总提交量与总耗时相除。即使都是代码任务，大段复用与从空文件生成也可能有完全不同的查找收益。若使用跨请求共享缓存，要按业务边界隔离数据，并把首次填充和稳态分别统计。没有额外草稿模型，仍需要验证器按目标分布正确裁决。

下一站是这一组的收尾：[工程落地]({{base}}/project/llm-inference/spec-engineering/)，把三个引擎里的开关、树注意力与变长验证的内核，以及和批处理、量化的相互影响对齐起来。
