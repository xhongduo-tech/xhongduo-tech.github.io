---
title: 工程落地：三个引擎里的开关与实现
summary: 对照 vLLM、SGLang 和 llama.cpp 的草稿与验证规则，用两组逐位置接受数完全相同的记录找出缺失的分母。再把草稿耗时加回批处理模型，检查最优长度会不会改变。
points:
  - vLLM、SGLang 和 llama.cpp 的验证规则
  - 同样的接受数背后有几个候选
  - 树注意力与变长验证
  - 把草稿耗时加回批处理模型
src: "[vLLM 源码](https://github.com/vllm-project/vllm) · [llama.cpp 源码](https://github.com/ggml-org/llama.cpp) · [SGLang 投机解码文档](https://docs.sglang.io/) · [DSpark 论文](https://arxiv.org/abs/2607.05147) · [DFlash 论文](https://arxiv.org/abs/2602.06036)"
verified: 2026-12-28
updated: 2026-12-28
math: true
ran: Python 3.12.16
see_also: [llm-inference/dspark, llm-inference/ngram-lookahead, llm-inference/spec-basics, llm-inference/mtp, llm-inference/dflash]
tags: [投机解码, vLLM, SGLang, llama.cpp, CUDA Graph, 量化]
---

## 算法之外，落地要过的五道关

前面几页讲的是「草稿怎么来、怎么验」。真装进引擎，问题会变成一串工程问题：本步验证几位由谁决定、草稿器怎么注册、树或变长前缀怎么进注意力内核、采样有没有偏离目标分布、显存与 CUDA graph 还够不够。

{{fig:spec-eng-pipeline|vLLM（main @ 2bf3418）里一轮投机解码经过的七个部件：调度器定预算、speculator 按 method 出草稿、目标前向（1+γ 个查询）、拒绝采样取最长接受前缀、回滚未接受的 KV、写回 token 并判停、最后落进 SpecDecodingStats 的逐位置统计。}}

## 三个引擎的开关与默认值

下表对照 [vLLM 2bf3418](https://github.com/vllm-project/vllm/tree/2bf3418)、[llama.cpp 962e7fd](https://github.com/ggml-org/llama.cpp/blob/962e7fd/docs/speculative.md) 和 [SGLang 2026 年 12 月的文档](https://docs.sglang.io/docs/advanced_features/speculative_decoding)。核查运行中的服务时，还要保留启动日志与自动补全后的参数。

| 引擎 | 打开方式 | 关键参数（默认值） | 约束与坑 |
|---|---|---|---|
| vLLM | `--speculative-config` 传 JSON，`method` 决定草稿器 | `num_speculative_tokens`；`prompt_lookup_min/max`（5/5）；`draft_sample_method`（greedy）；`rejection_sample_method`（standard）；`num_speculative_tokens_per_batch_size`（无） | `enable_adaptive_verification` 默认关、且只支持 `dspark`；`draft_early_exit` 要 FULL CUDA graphs |
| SGLang | `--speculative-algorithm` 选算法 | `--speculative-num-steps` / `--speculative-eagle-topk` / `--speculative-num-draft-tokens`（三个都不填走自动调参，否则要一起填） | 逐词元验证、块验证与草稿分布支持情况随方法和设备而异，见下文 |
| llama.cpp | `--spec-type` 选算法 | `--spec-draft-n-max`（3）、`--spec-draft-n-min`（0）、`--spec-draft-p-min`（0.0）、`--spec-draft-sampling`（greedy） | 草稿可以取最大项。匹配路径先由目标采样，随机目标也可用 |

几处值得单独说清的差异：

**其一，vLLM 的「method」是一张注册表，不是一个选项。** `SpeculativeMethod` 里列着 `ngram`、`suffix`、`eagle`、`eagle3`、`mtp`、`dflash`、`dspark`、`draft_model`、`single_forward` 等；每个方法在 `spec_decode/<方法>/config.py` 里声明自己的行为（用不用目标隐状态、是不是并行草稿、草稿 KV 是否依赖 lookahead……）。这带来两个好处：换草稿器不用改验证路径（`rejection_sampler.py` 是共用的，支持 standard / synthetic / block / fly 四种方式）；坏处是「某个方法有什么能力」要去读它的 config 类，文档追不上代码。

**其二，vLLM 有一个「按批大小查表定草稿长度」的土办法。** `num_speculative_tokens_per_batch_size` 是一张 `(batch 下界, batch 上界, 草稿长度)` 的表：批小时多验、批大时少验。这正是 [DSpark 那一页]({{base}}/project/llm-inference/dspark/) 讲的「验证长度应随负载变」的静态近似——不用置信度头、不用成本表，按并发档位选择长度。论文里说静态阈值忽略负载所以次优，其实**静态按批大小分档**才是更公平的对手：它对「批大小」是自适应的，只是对「这一批里每条的置信度」视而不见。

**其三，分开确认草稿、验证与交付三步的策略。** 若草稿直接取最大项，实际提议是该编号上的点质量。若草稿随机采样，要看它是否提供了经过同样温度与截断处理的提议概率。验证可以先采目标再检查命中，也可以使用接受比和残差校正。最后始终要追踪被拒绝时究竟交付了哪个词元。

- [llama.cpp 的匹配实现](https://github.com/ggml-org/llama.cpp/blob/962e7fd/common/sampling.cpp)先调用目标采样器，把所得编号记入结果，再比较是否匹配草稿。匹配失败时仍交付这枚目标样本。即使目标需要随机抽样，草稿也可以是贪心的。两种验证对接受率的区别见[独立枚举]({{base}}/project/llm-inference/llama-spec/)。
- [SGLang 的块验证说明](https://docs.sglang.io/advanced_features/speculative_decoding.html#block-verification)区分不同方法。在支持的 EAGLE、EAGLE3 或 NEXTN 随机路径中，逐词元拒绝采样可用 `--speculative-use-rejection-sampling`，块验证另用 `--speculative-use-block-verification` 并核对 top-k 与硬件约束。能发布提议分布的部分 DFlash 系草稿已经提供相应信息，无需把前一个开关当作所有方法的必要条件。
- [vLLM 的验证器](https://github.com/vllm-project/vllm/blob/2bf3418/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py)将草稿分数与目标处理逻辑接起来。核对方法时务必排除 synthetic 等压测专用路径，它们不适合验证输出质量。

**其四，DFlash 系有一段牵着锚点位的 off-by-one。** SGLang 文档专门提醒：vLLM 的 `num_speculative_tokens` 与 SGLang 的 `speculative_num_draft_tokens` 定义不同——**SGLang 那个数包含 anchor 行**，所以官方发布的 block-16 检查点要填 **16，不是 15**。同一件事在 [DFlash 那一页]({{base}}/project/llm-inference/dflash/) 已经讲过（DeepSpec 配置 `block_size=7` 是 1 个 anchor + 6 个 mask，一次前向产出 7 个位置），换引擎时这个数要对齐，否则会白验一位或让草稿错位。

**其五，逐位置接受数需要分母。** 一条草稿没有走到第三位，可以是调度器只分配了两位，也可以是前两位出现拒绝。单看 vLLM 的 `num_accepted_tokens_per_pos`，这两种情况都不会为第三位增加计数。

下面用 Python 3.12.16 和两组构造记录检查。每对数字是该轮实际提出的长度 g 和连续接受的长度 k。仅讨论一条链上逐位验证、遇到首次拒绝就停止的情况。

```python
def summarize(rows):
    print("长度和接受数",len(rows),sum(k for g,k in rows))
    for j in (1,2,3):
        offered = sum(g>=j for g,k in rows)
        tested = sum(g>=j and k>=j-1 for g,k in rows)
        hit = sum(k>=j for g,k in rows)
        print("位置",j, "提出",offered,"到达",tested,
              "接受",hit,"条件率",round(hit/tested,2) if tested else None)

summarize([(3,3),(3,2),(3,1),(3,0)])
summarize([(3,3),(2,2),(1,1),(1,0)])
```

```output
长度和接受数 4 6
位置 1 提出 4 到达 4 接受 3 条件率 0.75
位置 2 提出 4 到达 3 接受 2 条件率 0.67
位置 3 提出 4 到达 2 接受 1 条件率 0.5
长度和接受数 4 6
位置 1 提出 4 到达 4 接受 3 条件率 0.75
位置 2 提出 2 到达 2 接受 2 条件率 1.0
位置 3 提出 1 到达 1 接受 1 条件率 1.0
```

两组各有四轮，逐位置接受数都是 3、2、1，接受总数都是 6。第一组提了 12 个候选，第二组只提 7 个。第三位真正走到判定的分别有 2 和 1 次，所以条件接受率分别是 1/2 与 1。第二组到达后段的样本经过长度选择，不能用这个 1 直接声称草稿模型更准。

在完整链式验证且没有提前结束时，两组平均交付量都是 1+6/4=2.5。若用了块验证、树验证、停止串或不同的剩余预算，需要保留真实的交付计数和验证路径。先按提议长度、请求类型和批大小分组，再看[后缀衰减]({{base}}/project/llm-inference/dflash/)。

## 默认值为什么普遍偏保守

三个引擎的开箱默认都可以概括成「不伤人优先」：llama.cpp 的 `--spec-draft-n-max` 默认只有 3，vLLM 与 SGLang 的投机解码默认不开，SGLang 的相关树参数需结合方法检查自动选择规则。原因不难理解——引擎不知道你的负载，而一个错配的 $\gamma$ 会把加速变成减速（后面的串行成本模型里，批 256 下硬设大 $\gamma$ 的代价就是最直接的例子）。

调参时有两个抓手：

- **批大小分档**（vLLM 的 `num_speculative_tokens_per_batch_size`）：按档写死几组「批范围 → 草稿长度」，跑起来只看吞吐，不需要额外模型或训练；缺点是只认批大小，不认同一批里每条请求的难度差异。
- **概率下限。** [llama.cpp 这版说明](https://github.com/ggml-org/llama.cpp/blob/962e7fd/docs/speculative.md)按草稿方法解释 `--spec-draft-p-min`。普通贪心提议的概率门槛和 DSpark 置信度头预测的接受率不是同一个量。针对 DSpark，正门槛需要可用的置信度头。实验时应保存方法名称、实际使用的分数与裁掉的长度。

还有一条方法上的提醒：本页 SGLang 的参数与默认值来自官方文档（2026-12 抓取），本地没有仓库可以逐行核；vLLM 与 llama.cpp 的条目是读 main 分支源码核的。引用这三个引擎的参数时，最好都标上**核对日期与来源**——这块代码每周都在动。

## 两个内核问题：树注意力与变长验证

**树注意力。** 例如 Medusa 的验证树中，若 A 和 B 是平级候选，C 是 A 的后继，那么 C 的查询应能看到既有上下文、A 和自身，但不能看到 B。将 A、B、C 按顺序铺平再套普通因果掩码，会让 C 多看到 B。位置编码也要按深度给，A、B 占用相同的位置编号。应先将每条路径单独送进目标模型，逐位置对照树验证的分数，再测性能。

树有 m 个节点，完整验证就需要 m 个查询位置，但墙钟时间未必按同一比例增长。计算是否填满设备、掩码是否导致后端切换、分配时是否补齐到更大的规格，都会影响增加一层的成本。查找表中存了几个备选片段，无法说明送入目标模型的是链还是树。

**变长验证**。并行草稿（DFlash）与置信度调度（DSpark）会让**不同请求在同一批里验不同的长度**。麻烦在于标准 decode 内核假定每条的 query 长度一致：直接塞变长前缀，就会因为 padding 与负载不均把 GPU 浪费掉。两种做法：

- 论文侧（DSpark §5.3）：把不同请求的 token 摊平成独立元素、用稀疏注意力里的标记张量恢复序列内依赖，在 V4 上只改 index-attention 与 compress 两个核；
- 引擎侧（vLLM `adaptive_verification.py`）：把「每个请求该验几位」变成一次全局预算分配——二分阈值恰好放行 `draft_budget` 个槽位；成本表由采样拟合（`forward_ms ≈ dense_ms[num_target_tokens] + kv_ms·num_kv_tokens`）；预算信息经一圈 D2H 环形槽停顿两拍传给下一步（因为连续 CUDA graph replay 要求「下一步的 batch 大小」提前知道）。

顺带说清两处引擎约束：SGLang 文档写明，NGRAM 在 `--speculative-ngram-max-bfs-breadth > 1`（即 `speculative_eagle_topk > 1`，要按广度展开多个候选分支）且 `page_size > 1` 时，CUDA 上要换 `flashinfer` 后端、NPU 上要换 `ascend`、XPU 上换 `intel_xpu`——候选分支要构造自定义掩码，不是每个注意力后端都接得住；vLLM 的 chunked 拒绝采样路径按「未裁剪的偏移」索引，所以自适应预算必须塞进一个 chunk（代码里有注释与 `_max_total_logits` 的限制）。**这类约束不会写在论文里，但会决定你能不能开。**

## 与批处理、量化的相互影响

先算一个仅包含目标验证时间的近似。假定 8B 参数、半精度、上下文 1024，内存和计算峰值取下文的示意数。设同一请求的多个验证位置能复用对原始 KV 的读取，内存与计算时间完全串行相加。标准 Roofline 的理想重叠界通常取两者较大值，这里刻意用串行时间模型作敏感性分析。

额外草稿网络、调度、注意力计算、KV 写入、回滚和设备实际利用率暂不计入。每一行在固定批大小内部比较，不代表某张卡上实测可达到的吞吐。

```python
P, WB, BW, FLOPS = 8e9, 2, 3.35e12, 989e12   # 8B 参数、2 字节/参数、H100 SXM 带宽/算力
KV = 2 * 32 * 8 * 128 * 2                     # 每 token 的 KV 字节（2 × 32 层 × 8 头 × 128 维 × 2 字节）
SEQ, p = 1024, 0.8                            # 上下文长度、逐位接受率

def step_s(B, g):
    mem = (P * WB + B * SEQ * KV) / BW        # 权重 + KV 读取
    comp = 2 * P * B * (1 + g) / FLOPS        # 1+γ 个查询的矩阵乘
    return mem + comp

def tau(g):
    return (1 - p ** (g + 1)) / (1 - p)       # 含 bonus token

print("B    最优γ*  τ(γ*)  吞吐(tok/s)  相对不投机")
for B in (1, 2, 4, 8, 16, 32, 64, 128, 256):
    g = max(range(0, 17), key=lambda g: B * tau(g) / step_s(B, g))
    tp = B * tau(g) / step_s(B, g)
    base = B * tau(0) / step_s(B, 0)
    print(f"{B:<5d}{g:<7d}{tau(g):6.2f}{tp:12.1f}{tp/base:12.2f}×")
```

```output
B    最优γ*  τ(γ*)  吞吐(tok/s)  相对不投机
1    16       4.89       960.0        4.64×
2    15       4.86      1808.5        4.42×
4    13       4.78      3272.7        4.09×
8    10       4.57      5607.7        3.66×
16   8        4.33      8940.8        3.17×
32   6        3.95     13059.8        2.68×
64   5        3.69     17422.0        2.28×
128  4        3.36     21239.9        1.99×
256  4        3.36     24078.2        1.80×
```

在这个模型里，批大小 1 的最大值出现在搜索上界 16，说明还没证明更长草稿一定更差。批大小 256 的最优值落在 4。两者对应的估算增益分别是 4.64 倍和 1.80 倍。这些数字首先要接受一个反例检查，看看省略的草稿时间是否会改变结论。

{{fig:spec-eng-batch|左边对所有批与长度的吞吐取统一峰值归一化，四条线分别固定长度 1、4、8、16。右边在每个批大小上重新选择长度，候选含零。}}

### 补上每步成本，重新决定是否开启

假定每增加一枚候选，整个批次的关键路径增加 extra 毫秒。这里用同一数值跨批测试，方便分辨对成本的敏感程度。真实实现应测一张按批和长度索引的整轮时间表，尤其是并行块草稿。

```python
def trial(b,extra):
    def cycle(g):
        read = (16e9+b*1024*131072)/3.35e12
        compute = 16e9*b*(1+g)/989e12
        return (read+compute)*1000+g*extra
    def speed(g):
        return sum(0.8**k for k in range(g+1))*cycle(0)/cycle(g)
    best = max(range(17),key=speed)
    print(b,extra,best,round(speed(best),2))
for b in [1,64,256]:
    for extra in [0,0.25,1,4]:
        trial(b,extra)
```

```output
1 0 16 4.64
1 0.25 8 3.0
1 1 4 1.83
1 4 0 1.0
64 0 5 2.28
64 0.25 5 2.09
64 1 3 1.71
64 4 1 1.12
256 0 4 1.8
256 0.25 4 1.75
256 1 3 1.64
256 4 2 1.32
```

四列依次为批大小、每个额外位置的成本、最优长度和倍率。批 1 时，仅增加 0.25 毫秒，长度就从 16 变为 8，增益变为三倍。增加到 4 毫秒时，批 1 选择关闭，批 64 和 256 却分别选 1 和 2。仅凭一次忽略草稿成本的推演，无法证明最优长度一定随批大小降低。

### 量化后为什么要重新验收

1. **草稿量化。** 若验证使用实际提议分布并保持目标路径不变，草稿精度变化可以只影响提议、成本和接受机会。若记录的 q 来自量化前的另一条路径，就要重新验证校正依据。
2. **目标量化。** 标准拒绝采样的单步接受率是两份概率逐项取较小者再求和。固定草稿为 [0.7, 0.3]，目标由 [0.6, 0.4] 移向 [0.65, 0.35] 时接受率从 0.9 升到 0.95，移向 [0.5, 0.5] 时则降为 0.8。量化误差向哪个方向改变分数需实测。接受率提高也不保证对原目标的拟合更好。
3. **KV 量化。** 若元素从两字节降为一字节，原始数据区减半，实际流量还受元数据、访问布局与解量化内核影响。按新配置逐档复测验证成本，不能只按数据区比例缩放整段延迟。

## 一份上线检查清单

1. **先对齐采样模式。** 分别写明草稿策略、目标策略与拒绝后提交规则。贪心对比固定前缀下的编号，随机策略对比条件分布，确认合成压测已关闭。
2. **对齐草稿位数的口径**：`num_speculative_tokens`（vLLM）与 `speculative_num_draft_tokens`（SGLang，**含 anchor 行**）不是同一个数；block-16 检查点在 SGLang 填 16。
3. **核对各位置的分母。** 分开记录实际提议、到达判定和最终提交的数量。首位异常先检查词表、锚点、掩码与目标处理，后位异常再排除长度选择和提前结束的影响。
4. **按负载定 γ**：先试 vLLM 的 `num_speculative_tokens_per_batch_size` 静态分档；有置信度头再上 `enable_adaptive_verification`（目前只支持 dspark，且要处理两拍滞后与成本表）。
5. **核 CUDA graph 与变长验证的兼容性**：变长 query 与 graph replay 的冲突是真实存在的（DSpark 为此把调度改成异步；vLLM 的 `draft_early_exit` 需要 FULL CUDA graphs 才能开）。
6. **核量化配置**：草稿与目标的精度分别是什么；目标量化后重新测接受率；KV 量化后重算最优 γ。
7. **核并行策略兼容性**：DP attention / CP / PP 下哪些算法被禁（NGRAM、STANDALONE 禁 DP attention；DFLASH 要 `attn_cp_size == 1` 且 `pp_size == 1`）。
8. **预留显存并知道怎么降**：`--mem-fraction-static` → `--cuda-graph-max-bs-decode` → 缩树；llama.cpp 还有草稿卸载到 CPU 的选项。

投机解码的工程难度不在「算出应该验多长」，而在**让这个数在真实引擎里每步都改得动**：改得动就要变长 query、要 CUDA graph 妥协、要拒绝采样按不同长度索引、要指标记到逐位置。这也是为什么同一个算法在论文里写三行、在引擎里要改一整套调度。

回到本组开头：[基础]({{base}}/project/llm-inference/spec-basics/) 讲 τ 与 $\gamma$ 的基本账，中间五页把每条草稿路线的取舍摆出来，这一页是它们在真实引擎里的开关清单。
