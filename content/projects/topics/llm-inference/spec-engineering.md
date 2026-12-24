---
title: 工程落地：三个引擎里的开关与实现
summary: 把投机解码落到 vLLM、SGLang、llama.cpp 时要过的五道关：method 注册表与开关、树注意力与变长验证的内核、拒绝采样模式（贪心匹配还是随机拒绝）、批大小与验证长度的耦合、以及量化与显存的连带影响。本页把三个引擎的实际参数与默认值、两个内核问题和一份上线检查清单放在一起。
points:
  - vLLM、SGLang、llama.cpp 的参数对照
  - 树注意力与变长验证的内核
  - 与批处理、量化的相互影响
src: "[vLLM 源码](https://github.com/vllm-project/vllm) · [llama.cpp 源码](https://github.com/ggml-org/llama.cpp) · [SGLang 投机解码文档](https://docs.sglang.io/) · [DSpark 论文](https://arxiv.org/abs/2607.05147) · [DFlash 论文](https://arxiv.org/abs/2602.06036)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14
see_also: [llm-inference/dspark, llm-inference/ngram-lookahead, llm-inference/spec-basics, llm-inference/mtp, llm-inference/dflash]
tags: [投机解码, vLLM, SGLang, llama.cpp, CUDA Graph, 量化]
---

## 算法之外，落地要过的五道关

前面几页讲的是「草稿怎么来、怎么验」。真装进引擎，问题会变成一串工程问题：本步验证几位由谁决定、草稿器怎么注册、树或变长前缀怎么进注意力内核、采样有没有偏离目标分布、显存与 CUDA graph 还够不够。

{{fig:spec-eng-pipeline|vLLM（main @ 2bf3418）里一轮投机解码经过的七个部件：调度器定预算、speculator 按 method 出草稿、目标前向（1+γ 个查询）、拒绝采样取最长接受前缀、回滚未接受的 KV、写回 token 并判停、最后落进 SpecDecodingStats 的逐位置统计。}}

## 三个引擎的开关与默认值

下面这张表只写「以 main 分支代码 / 官方文档为准」能核到的东西（vLLM 2bf3418、llama.cpp 962e7fd、SGLang 文档 2026-12 抓取）：

| 引擎 | 打开方式 | 关键参数（默认值） | 约束与坑 |
|---|---|---|---|
| vLLM | `--speculative-config` 传 JSON，`method` 决定草稿器 | `num_speculative_tokens`；`prompt_lookup_min/max`（5/5）；`draft_sample_method`（greedy）；`rejection_sample_method`（standard）；`num_speculative_tokens_per_batch_size`（无） | `enable_adaptive_verification` 默认关、且只支持 `dspark`；`draft_early_exit` 要 FULL CUDA graphs |
| SGLang | `--speculative-algorithm` 选算法 | `--speculative-num-steps` / `--speculative-eagle-topk` / `--speculative-num-draft-tokens`（三个都不填走自动调参，否则要一起填） | 拒绝采样要显式开 `--speculative-use-rejection-sampling`；树模式下两个接受阈值必须保持 1.0 |
| llama.cpp | `--spec-type` 选算法 | `--spec-draft-n-max`（3）、`--spec-draft-n-min`（0）、`--spec-draft-p-min`（0.0）、`--spec-draft-sampling`（greedy） | `greedy` 是 argmax 匹配、不是拒绝采样，只在目标也贪心时等价无损 |

几处值得单独说清的差异：

**其一，vLLM 的「method」是一张注册表，不是一个选项。** `SpeculativeMethod` 里列着 `ngram`、`suffix`、`eagle`、`eagle3`、`mtp`、`dflash`、`dspark`、`draft_model`、`single_forward` 等；每个方法在 `spec_decode/<方法>/config.py` 里声明自己的行为（用不用目标隐状态、是不是并行草稿、草稿 KV 是否依赖 lookahead……）。这带来两个好处：换草稿器不用改验证路径（`rejection_sampler.py` 是共用的，支持 standard / synthetic / block / fly 四种方式）；坏处是「某个方法有什么能力」要去读它的 config 类，文档追不上代码。

**其二，vLLM 有一个「按批大小查表定草稿长度」的土办法。** `num_speculative_tokens_per_batch_size` 是一张 `(batch 下界, batch 上界, 草稿长度)` 的表：批小时多验、批大时少验。这正是 [DSpark 那一页]({{base}}/project/llm-inference/dspark/) 讲的「验证长度应随负载变」的静态近似——不用置信度头、不用成本表，按并发档位糊上去。论文里说静态阈值忽略负载所以次优，其实**静态按批大小分档**才是更公平的对手：它对「批大小」是自适应的，只是对「这一批里每条的置信度」视而不见。

**其三，拒绝采样要显式开，贪心匹配和随机拒绝不是一回事。** SGLang 文档写得很直白：要无损验证得开 `--speculative-use-rejection-sampling`，而且它要求链式草稿；用 token 级验证还是「块验证」（检查每个草稿前缀、取最长接受前缀）是不同路径。llama.cpp 的 `--spec-draft-sampling` 默认是 `greedy`：草稿只取 argmax，目标验证时只比是否相等——**这套做法只有在目标侧也是贪心采样时才等价于无损**；要做随机采样就不能用贪心草稿，要切到 `probabilistic`（走拒绝采样）。同理 vLLM 的 `draft_sample_method` 默认也是 `greedy`。这一条是最容易在「我以为开了无损」的地方踩的坑。

**其四，DFlash 系有一段牵着锚点位的 off-by-one。** SGLang 文档专门提醒：vLLM 的 `num_speculative_tokens` 与 SGLang 的 `speculative_num_draft_tokens` 定义不同——**SGLang 那个数包含 anchor 行**，所以官方发布的 block-16 检查点要填 **16，不是 15**。同一件事在 [DFlash 那一页]({{base}}/project/llm-inference/dflash/) 已经讲过（DeepSpec 配置 `block_size=7` 是 1 个 anchor + 6 个 mask，一次前向产出 7 个位置），换引擎时这个数要对齐，否则会白验一位或让草稿错位。

**其五，排障看逐位置统计。** vLLM 的 `v1/metrics/spec_decode.py` 里，`SpecDecodingStats` 记 `num_drafts`、`num_accepted_tokens` 与 **逐位置**的 `num_accepted_tokens_per_pos`；日志里的两个口径是「草稿接受率 = 接受数/草稿数」与「平均接受长度 = 1 + 接受数/草稿轮数（含 bonus token）」。逐位置曲线不对时，问题多半在草稿器而不是验证器：第 1 位低 → 草稿主干不行；后几位掉太快 → 后缀衰减（[DFlash 那一页]({{base}}/project/llm-inference/medusa-eagle/) 讲过）。

## 默认值为什么普遍偏保守

三个引擎的开箱默认都可以概括成「不伤人优先」：llama.cpp 的 `--spec-draft-n-max` 默认只有 3，vLLM 与 SGLang 的投机解码默认不开，SGLang 的三个树参数干脆留空走自动调参。原因不难理解——引擎不知道你的负载，而一个错配的 $\gamma$ 会把加速变成减速（后面 roofline 模型里，批 256 下硬设大 $\gamma$ 的代价就是最直接的例子）。

调参时有两个抓手：

- **批大小分档**（vLLM 的 `num_speculative_tokens_per_batch_size`）：按档写死几组「批范围 → 草稿长度」，跑起来只看吞吐，不需要额外模型或训练；缺点是只认批大小，不认同一批里每条请求的难度差异。
- **概率下限**（llama.cpp 的 `--spec-draft-p-min`，默认 0.0 即不剪）：草稿 token 的 top-1 概率低于这个下限就不送验证。注意它剪的是**草稿自己的概率**，不是 DSpark 那种「预测的接受概率」，所以它不能替代置信度调度——但零成本、随时能开，是很好的一刀。

还有一条方法上的提醒：本页 SGLang 的参数与默认值来自官方文档（2026-12 抓取），本地没有仓库可以逐行核；vLLM 与 llama.cpp 的条目是读 main 分支源码核的。引用这三个引擎的参数时，最好都标上**核对日期与来源**——这块代码每周都在动。

## 两个内核问题：树注意力与变长验证

**树注意力**。凡是「一次验证多个候选分支」的方案（Medusa 的树、EAGLE-2 的动态草稿树、llama.cpp 的 map-k 一个 key 对多个 m-gram），都要求目标模型在一次前向里算出一棵树的 m 个节点。做法是给这 m 个查询位写一张**祖先可见的注意力掩码**，位置编码取树深度而不是序号。代价直接：树有 m 个节点，就吃 m 个查询位——**验证成本按节点数线性涨**，树越宽浪费越多。这也是为什么 EAGLE-2 后来把静态树换成「按草稿置信度动态造树」，而不是一味加宽。

**变长验证**。并行草稿（DFlash）与置信度调度（DSpark）会让**不同请求在同一批里验不同的长度**。麻烦在于标准 decode 内核假定每条的 query 长度一致：直接塞变长前缀，就会因为 padding 与负载不均把 GPU 浪费掉。两种做法：

- 论文侧（DSpark §5.3）：把不同请求的 token 摊平成独立元素、用稀疏注意力里的标记张量恢复序列内依赖，在 V4 上只改 index-attention 与 compress 两个核；
- 引擎侧（vLLM `adaptive_verification.py`）：把「每个请求该验几位」变成一次全局预算分配——二分阈值恰好放行 `draft_budget` 个槽位；成本表由采样拟合（`forward_ms ≈ dense_ms[num_target_tokens] + kv_ms·num_kv_tokens`）；预算信息经一圈 D2H 环形槽停顿两拍传给下一步（因为连续 CUDA graph replay 要求「下一步的 batch 大小」提前知道）。

顺带说清两处引擎约束：SGLang 文档写明，NGRAM 在 `--speculative-ngram-max-bfs-breadth > 1`（即 `speculative_eagle_topk > 1`，要按广度展开多个候选分支）且 `page_size > 1` 时，CUDA 上要换 `flashinfer` 后端、NPU 上要换 `ascend`、XPU 上换 `intel_xpu`——候选分支要构造自定义掩码，不是每个注意力后端都接得住；vLLM 的 chunked 拒绝采样路径按「未裁剪的偏移」索引，所以自适应预算必须塞进一个 chunk（代码里有注释与 `_max_total_logits` 的限制）。**这类约束不会写在论文里，但会决定你能不能开。**

## 与批处理、量化的相互影响

**批大小和验证长度是绑在一起的。** 用一个最简的 roofline 模型（8B 模型、fp16、H100 SXM 级别的带宽与算力、序列 1024、逐位接受率 p=0.8）算一遍：步时 ≈ 读权重与 KV 的时间 + 算 1+γ 个查询的时间。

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

输出就是这张页头图的数字：**最优 γ 随批大小单调下降**（B=1 想验 16 位，B=256 只想验 4 位），而投机相对不投机的增益也从 4.64× 一路收到 1.80×。注意这是「理想化」的口径：p 固定、成本项只有两项、没有 CUDA graph 与真实 kernel 的台阶；真实引擎的 SPS 曲线会有台阶（DSpark §5.2 就是为这个改的调度器）。但定性结论很稳：**「γ 设多大」不是一个能在配置里一次定死的数，它随批大小、上下文长度、量化、以及模型大小一起变。**

{{fig:spec-eng-batch|同一个 roofline 模型：左边四条线是固定 γ=1/4/8/16 的吞吐随批大小的曲线，右边是每个批大小上重新算出的最优 γ*。低并发拉长 γ、高并发缩短 γ，交点就在批 32–64 之间。}}

**量化**。三条互相独立的线：

1. **草稿精度可以低于目标**：SGLang 有 `--speculative-draft-model-quantization`（默认跟目标一致，填 `unquant` 可强制不量化），llama.cpp 有 `--spec-draft-type-k` / `--spec-draft-type-v` 给草稿的 KV 单独定精度。草稿量化只影响接受率——会不会影响输出分布？**不会**（拒绝采样会把分布拉回目标），文档也用「输出分布与目标一致」来描述这一点。
2. **目标量化会改变接受率**：接受概率 $c_k^* = 1 - \frac12 \lVert p^d_k - p^t_k \rVert_1$ 里的 $p^t$ 就是目标分布。把目标量化成 fp8/int4，分布变平、草稿分布要重新对齐，接受率会掉。**前面几页的加速比都是 bf16/fp16 口径**，别直接搬到量化模型上。
3. **量化会挪动最优 γ**：KV 量化（fp8 KV cache）把每 token 的 KV 字节数减半，roofline 里的 mem 项变小 → 在相同批大小下 compute 项占比上升 → **最优 γ 往小走**。这也是为什么「别人在小 batch 下测出的最优 γ」换到量化 KV 的部署上可能不最优。

**显存与 OOM**。投机解码要多备三类显存：草稿模型权重、树的或验证用的 buffer、以及 CUDA graph 的静态缓冲。SGLang 文档给的降级顺序值得抄下来：先降 `--mem-fraction-static`（最有效），再降 `--cuda-graph-max-bs-decode`，最后缩草稿树规模。llama.cpp 那边还能把草稿 MoE 卸到 CPU（`--spec-draft-cpu-moe` / `--spec-draft-ncmoe`）或限制草稿物理批大小（`--spec-draft-n-ubatch`）。

**并行策略的兼容性**。这是最容易被忽略的硬约束：SGLang 文档明确写了 NGRAM **不支持 DP attention**（`--attn-dp-size > 1`）、会关闭混合分块预填充；STANDALONE 同样不支持 DP attention；DFLASH 在 CUDA DP attention 下要求 `attn_cp_size == 1` 且 `pp_size == 1`；UNO 目前要求 `TP=PP=1`。也就是说，你的部署只要开了 DP attention，就有一半的草稿器选不了——**选型的第一步是看兼容性，不是看加速比。**

## 一份上线检查清单

1. **先对齐采样模式**：目标贪心还是随机？贪心 → 贪心匹配（llama.cpp 默认、vLLM `draft_sample_method=greedy`）；随机 → 必须走拒绝采样（SGLang 要显式开 `--speculative-use-rejection-sampling`），否则不无损。
2. **对齐草稿位数的口径**：`num_speculative_tokens`（vLLM）与 `speculative_num_draft_tokens`（SGLang，**含 anchor 行**）不是同一个数；block-16 检查点在 SGLang 填 16。
3. **看逐位置接受率**，不要只看总接受率：第 1 位低是草稿主干的问题，后段掉太快是后缀衰减，先用指标（vLLM `num_accepted_tokens_per_pos`）定位，再决定换草稿器还是改调度。
4. **按负载定 γ**：先试 vLLM 的 `num_speculative_tokens_per_batch_size` 静态分档；有置信度头再上 `enable_adaptive_verification`（目前只支持 dspark，且要处理两拍滞后与成本表）。
5. **核 CUDA graph 与变长验证的兼容性**：变长 query 与 graph replay 的冲突是真实存在的（DSpark 为此把调度改成异步；vLLM 的 `draft_early_exit` 需要 FULL CUDA graphs 才能开）。
6. **核量化配置**：草稿与目标的精度分别是什么；目标量化后重新测接受率；KV 量化后重算最优 γ。
7. **核并行策略兼容性**：DP attention / CP / PP 下哪些算法被禁（NGRAM、STANDALONE 禁 DP attention；DFLASH 要 `attn_cp_size == 1` 且 `pp_size == 1`）。
8. **预留显存并知道怎么降**：`--mem-fraction-static` → `--cuda-graph-max-bs-decode` → 缩树；llama.cpp 还有草稿卸载到 CPU 的选项。

投机解码的工程难度不在「算出应该验多长」，而在**让这个数在真实引擎里每步都改得动**：改得动就要变长 query、要 CUDA graph 妥协、要拒绝采样按不同长度索引、要指标记到逐位置。这也是为什么同一个算法在论文里写三行、在引擎里要改一整套调度。

回到本组开头：[基础]({{base}}/project/llm-inference/spec-basics/) 讲 τ 与 $\gamma$ 的基本账，中间五页把每条草稿路线的取舍摆出来，这一页是它们在真实引擎里的开关清单。
