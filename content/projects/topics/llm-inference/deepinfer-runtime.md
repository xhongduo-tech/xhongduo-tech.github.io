---
title: 内核、运行时与确定性模式
summary: DeepInfer 的运行时是三块拼起来的：C++ 调度器（ALL/ANY 投票、LCFS、抢占即停止）、TileLang 自研内核（采样/融合/状态）加 5 个外部算子库，以及一套靠三个开关加固定种子达成的确定性模式。采样用整数质量（floor(p·2^31)）保证跨平台逐位一致。
points:
  - 优化内核覆盖了哪些算子
  - 运行时与采样器
  - 确定性模式解决什么问题
src: "[scheduler.hpp](https://github.com/deepseek-ai/DeepInfer/blob/main/csrc/engine/scheduler.hpp) · [block_manager.hpp](https://github.com/deepseek-ai/DeepInfer/blob/main/csrc/engine/block_manager.hpp) · [llm_engine.py](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/engine/llm_engine.py) · [environ.py](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/environ.py) · [random_sampling.py](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/model_executor/layers/tilelang_ops/random_sampling.py) · [runtime_config.py](https://github.com/deepseek-ai/DeepInfer/blob/main/deepinfer/worker/runtime_config.py) · [部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)"
verified: 2026-12-23
updated: 2026-12-23
ran: Python 3.14
see_also: [llm-inference/deepinfer-hardware, llm-inference/deepinfer-model, llm-inference/deepinfer-overview, llm-inference/sampling, llm-inference/scheduler, llm-inference/deepinfer-vs-vllm, llm-inference/deepinfer-recipe]
tags: [DeepInfer, 调度器, ZOS, 采样, 确定性, 结构化输出, CUDA Graph]
---

## 一步里发生什么

Q&A 把引擎的一步写成五个阶段：`schedule(N) → forward(N) → sample(N) → post-process(N)`。前两个是 GPU 的事（调度本身是纯 CPU 逻辑），后两个要等 `sample` 的结果回传——这一次 GPU-CPU 同步正是后面 ZOS 要消灭的目标。

这一页把五个阶段里真正有信息量的部分拆开：**调度器在 C++ 里怎么决策、内核清单长什么样、采样器为什么用整数、确定性靠什么保证**。参数默认值、块与 state slot 这类「账」也放在这一页，因为它们是调度器的直接输入。

## 调度器：C++ 里做的几个决定

`csrc/engine/scheduler.hpp` 是整份代码里最值得读的文件之一。它有三个引擎型（`engine_type.py`）：`PROMPT` 只做 prefill、`COMPLETION` 只做 decode、`NORMAL` 两者都做。前两种是 PD 分离的零件，第三种是离线推理的默认形态。

### NORMAL 引擎的 ALL / ANY 投票

DP 组内所有 rank 必须**同步型**（同一这一步全做 prompt 或全做 decode），否则会卡在集体通信上。投票逻辑就在 `_schedule()` 里：

- **ALL 点**：每 `prefill_attempt_interval` 个 decode step 一次（`DEEPINFER_PREFILL_ATTEMPT_INTERVAL`，默认 **70**）。全员都有 prefill 活才干，避免一个 rank 干活、其余陪跑空 prompt step。
- **ANY 点**：每 `prefill_any_attempt_interval` 个 decode step 一次（默认 **100**）。任一 rank 有活就一起干，给孤立 rank 兜底——它的 prefill 最多等这么多个 decode step。两类点重合按 ANY 算。
- 想干的条件是 `want = (get_gpu_cache_usage() <= 0.9f) && waiting 里有可调度请求`（水位常量 `GPU_CACHE_PREFILL_WATERMARK = 0.9f`，`scheduler.hpp:82`）。投票用 `_dp_allreduce` 的 MIN：ANY 点传 `want ? 0 : 1`，ALL 点传 `want ? 1 : 0`。
- **第二轮投票**：`want` 只看 waiting 非空，`_schedule_prefill` 仍可能空手（slot 满、KV 块不够）。全组都空手时必须转 decode——否则空 prompt step 会把 `decode_step` 清零，下一步又落回 ALL 点、又空手，**running 满 + waiting 非空就死循环了**。这段注释是仓库里少见的、把踩过的坑写在代码里的地方。
- prompt step 结束时 `decode_step` 清零，所以刚做完 prefill 的下一步就是 ALL 点。

### decode 调度是 LCFS，抢占直接丢请求

`_schedule_decode`（`scheduler.hpp:603` 起）按 `get_output_len()` 降序排 running，然后从尾部（**输出最短的**）开始分配 KV 块。块不够时抢占头部——也就是**输出最长**的那个。抢占的位置也讲究：共享前缀分支要先克隆 state 和「可能写了一半」的尾块。

`_preempt`（`:812` 起）只有两条路，没有第三条：

1. 结构化输出请求（`so_status != 0`）或 `stop_preempted_request` 为真 → 状态置 `FINISHED_PREEMPTED`，直接丢弃。原因是 SO 的 matcher 无法靠重算恢复。
2. 其余 → `reset_for_recompute()` 复位滚动状态（`cache.num_tokens`、inflight 计数、MTP 状态），插回 waiting **队头**重算。

`config.py` 的 `SchedulerConfig._verify_args` 里有一句 `assert stop_preempted_request`，所以第 2 条路线上其实被关着——**在 DeepInfer 里被抢占就是被放弃**，不会重算。这和 vLLM v1 的 `PREEMPT` 后重算语义完全不同，写对比时要特别注意。

### 没有块哈希：复用靠显式 fork

`block_manager.hpp` 里只有 `ref_counts_`、空闲链表与 `allocator_`（`block_allocator.cpp` 提供 `FreelistBlockAllocator` 与 `BuddyBlockAllocator`，由 `DEEPINFER_KV_BLOCK_ALLOCATOR` 选，默认 `freelist`），**没有任何按内容哈希的块索引**。也就是说：vLLM 那种自动前缀缓存（automatic prefix caching）在 DeepInfer 里不存在。

跨请求的 KV 复用只有一条显式路径：`Scheduler::fork_seq`（`:1155`）配合 `Sequence` 的 `branch_id`。`_schedule_prefill` 里当 `branch_id` 以 `_` 开头时（`:444`）就把它当成「父请求已经算好前缀」的分支，克隆 state、给尾巴块做 copy-on-write，然后把 `branch_id` 去掉前导下划线。**读 vLLM 代码的人容易被 `prefix_caching_hit` 这个变量名骗到**：它在这份代码里不是命中率统计，而是「这个词表已有块」的书签，唯一用途是跳过 `effective_cached_tokens >= lookahead_tokens` 那条断言（`:497-503`）。

### 块与 state slot

`cache_engine.py` 里有两个常量决定显存账：

| 项 | 值 | 含义 |
| --- | --- | --- |
| 块大小 | `tokens_per_block` 必须等于 `resolved_tokens_per_block`（128） | 一个 KV 块装 128 个 token 的压缩 KV |
| `KVSTORE_GRAIN` | `128` | 压缩窗口/落盘粒度；只有 SWA state 会被持久化（`cache_engine.py:224`） |
| state slot 数 | `int(max_num_seqs * DEEPINFER_NUM_STATE_SLOTS_RATIO) + 1`，ratio 默认 `1.2` | 滑窗 KV（528 B/token）放在 state 里，每模态槽够多跑一点并发 |
| `max_model_len` | 缺省 `None → 4096` | `EngineArgs` 默认值 |
| `chunked_prefill` | `EngineArgs` 默认 `False`，`examples` 的 `create_llm` 传 `True` | 两处默认不一样，容易踩 |

`_get_max_num_batched_tokens` 取 `max(max_model_len, 4096, max_num_seqs * (1 + nextn))`：三个下限一起兜底。`gpu_memory_utilization` 默认 `0.90`，`max_num_seqs` 默认 `256`。

## ZOS：把 CPU 那段藏到 forward 下面

{{fig:deepinfer-runtime-step|同步调度与 ZOS 的时间线对比：同步版 GPU 在 post-process 与下一次 schedule 期间空转，ZOS 把这段 CPU 活藏到 forward 下面；横向宽度只是示意，不代表实测毫秒数。}}

`engine_type.py` 里 `default_zero_overhead_scheduling` 对 `NORMAL` 与 `COMPLETION` 为真；`arg_utils.py` 的 `__post_init__` 用它设 `DEEPINFER_ZERO_OVERHEAD_SCHEDULING` 的默认值。所以离线推理默认就是开着的。

Q&A 把目标说得很直白：同步版每步在 `post-process(N)` 与 `schedule(N+1)` 期间 GPU 空转；ZOS 让 CPU 在 GPU 跑 `forward(N) → sample(N)` 的同时去跑 `post-process(N−1) → launch_sample(N) → schedule(N+1) → launch_forward(N+1)`。

两个细节值得记住，因为它们会改变你看到的数字含义：

- **prefill overlap**：在飞的 prefill chunk 计入 cached 长度，也计入 KV 预留。所以「cache 里有多少 token」在 ZOS 下不等于「已经算完的 token」。
- **prefill 的最后一块直接进第一步 decode**：sampled token 与占位的 draft token 通过 device 输入直接递过去，不经过 CPU。这也是为什么 `config.py` 的 `_get_runtime_max_model_len` 是 `max_model_len + nextn + (nextn + 1 if ZOS) + nextn`——为了 ZOS 多留了一段位置。

配套的钩子全在 `llm_engine.py` 上，而且**全是空虚函数**：`init_pd_split`、`finalize_seq`、`post_schedule`、`copy_decode_states`（返回 `False`）、`do_save_kvcache`、`pe_prepare_save_kvcache`、`pe_do_save_kvcache`（`:830-851`）。名字里的 `pe` 指 prefill engine。这七个空函数就是「DeepSeek 线上那一层不在这里」的物证：PD 分离的数据结构、按需把 KV 存下来的动作、decode 状态拷贝，都是线上版覆写这些方法实现的。

## 内核清单：五个外部库 + 一堆自研 TileLang

{{fig:deepinfer-runtime-kernels|内核清单：稀疏 MLA 注意力、MoE GEMM、EP all-to-all、top-k 索引块、融合 norm+rope+写 KV、融合采样、varlen 调度、状态读写、视觉、EPLB 洗牌各自归谁实现。}}

README 点名的 5 个外部库是 FlashMLA（稀疏 MLA 注意力）、DeepGEMM（MoE/量化 GEMM）、DeepEP（EP all-to-all）、DeepSelect（top-k 索引块选择）与 DeepGEMM-Ascend / DeepEP-Ascend（昇腾版）。自研部分在 `deepinfer/model_executor/layers/tilelang_ops/`：公共 42 个文件，`cuda` 35 个，`asc` 34 个，同名同签名。

从模型代码能看到内核落地的具体形状：

- 注意力只走三个调用：`flash_mla_sparse_fwd`、`flash_mla_with_kvcache`、`fused_norm_rope_attn_rope_cast`；头数不够时 `_pad_attention_heads` 补零到 64/128（`attention_backend.py`）。
- 索引注意力就是 MQA 的 `relu(q @ k) * weights`，再交给 DeepSelect 选 topk 块（`v4_modules/index_attn.py`）；压缩侧是 `Compressor` / `KProject`（`compress.py`）。
- mHC 的 `hc_mult` 路残差与 Sinkhorn 走 `tile_kernels.mhc.*`（`mhc_ops.py`）；Engram 用 `deep_ep.EngramBuffer`（`engram.py`）。
- MoE 门控是 `TopKGate`（sqrtsoftplus、noaux_tc、norm_topk_prob 三种开关），专家计算是 `FusedExperts` 与 `ReplicatedSharedExpert`（`moe.py`）。
- 采样把 temperature、top-k、top-p、log-softmax、抽样、拒绝**融进一个 kernel**（`fused_sample.py`），草稿流用 `_MTP_SEED_OFFSET = 1000000007` 与主分布隔开。
- 输出头有三种：`MarkovGPTHead`、`AcceptRatePredictor`（置信度头）、`MainPredictHeadHC`（`heads.py`）。

Q&A 里几句关于内核的话很实用：域内（scale-up）MoE 的通用解是 Mega MoE，「无论 EP 大小与批大小都快于非融合」；开源 FlashMLA 比内部版「少一条手调 SASS 优化」，解码内核慢 **5–10%**，端到端差距「最多 5%」；decode 时 EP 超过 32 后 Mega MoE 的性能不再涨（算术强度够了，继续加 EP 只增加通信与同步开销），而且同一 supernode 内不同作业共用 NVLink 会互相拖慢，所以「一个 supernode 跑一个 EP 组」更好。

## 采样器：整数质量、按位置定种子

`random_sampling.py` 的文档字符串把规则写得很清楚：

- token `i` 的权重是 `w[i] = min(floor(probs[row, i] * 2**31), 2**31 - 1)`；
- 一行必须满足 `0 < sum(w) <= 2**32 - 1`（不溢出 `uint32`）；
- 抽样由 `(seq_seeds, sample_positions)` 决定，`seq_seeds` 是 `uint64`，`sample_positions` 是 `int32`；
- 还有一个 `mode="rng"` 专供测试：直接喂一个落在 `[0, sum(w))` 里的抽签值，免掉随机数生成。

**拒绝抽样**（MTP 验证用）的规则同样写死在 `random_sampling.py` 里：候选 token `d` 的接受判据用随机流 `3 * sample_position + 2`，与草稿流独立；两行的整数质量都必须 `<= 3_000_000_000`（`REJECTION_MAX_MASS`，注释给的理据是「两个总质量的乘积 ≤ 9e18，正好装进 int64」）；词表之外的草稿质量用「虚拟 token、目标权重 0」表示；草稿 token 的采样位置是 `sample_position + local_step * DRAFT_POS_HASH_MUL`（`DRAFT_POS_HASH_MUL = 10000019`，见 `prepare_verification_input.py:76`）。

把这两条规则用最朴素的 Python 复现一遍，可以直接看到它为什么天然确定：

```python
import random

BITS = 31
MASS_CAP = 1 << BITS            # 单个概率的上限权重 2**31 - 1 截断
ROW_CAP = 1 << 32               # 一行整数质量总和的上限

def quantize(probs):
    return [min(int(p * MASS_CAP), MASS_CAP - 1) for p in probs]

def draw(weights, seed):
    # 与内核同构：64 位 seed 摊成 [0, sum(w)) 的一个抽签值，再按前缀和定位
    r = random.Random(seed).randrange(sum(weights))
    acc = 0
    for i, w in enumerate(weights):
        acc += w
        if r < acc:
            return i

target = [0.50, 0.30, 0.20]
draft = [0.45, 0.25, 0.30]
wt, wd = quantize(target), quantize(draft)
print('target 质量', wt, '行和', sum(wt), '合法', 0 < sum(wt) <= ROW_CAP)
print('draft  质量', wd)
print('seed 1..8 ->', [draw(wt, s) for s in range(1, 9)])
print('seed=3 重放两次 ->', draw(wt, 3), draw(wt, 3))

resid = [max(0.0, p - q) for p, q in zip(target, draft)]
z = sum(resid)
resid = [x / z for x in resid]
print('residual', [round(x, 3) for x in resid], '未归一化质量', round(z, 3))

rng = random.Random(20261223)
N = 200000
counts = [0, 0, 0]
accept = 0
for _ in range(N):
    d = draw(wd, rng.randrange(1 << 31))
    if rng.random() < min(1.0, target[d] / draft[d]):
        counts[d] += 1
        accept += 1
    else:
        counts[draw(quantize(resid), rng.randrange(1 << 31))] += 1
print('接受率', round(accept / N, 3))
print('经验分布', [round(c / N, 3) for c in counts], '目标', target)
```

```output
target 质量 [1073741824, 644245094, 429496729] 行和 2147483647 合法 True
draft  质量 [966367641, 536870912, 644245094]
seed 1..8 -> [0, 2, 0, 0, 1, 1, 0, 0]
seed=3 重放两次 -> 0 0
residual [0.5, 0.5, 0.0] 未归一化质量 0.1
接受率 0.9
经验分布 [0.5, 0.301, 0.199] 目标 [0.5, 0.3, 0.2]
```

三行输出各自对应一个设计点。第一行：整数质量之和必须落在 `uint32` 里，这是硬件友好而非数学漂亮。第三行：同一个 `(seed, 位置)` 永远给同一个 token，换 seed 才变——这就是「固定 `seq_seed` 就有确定性」的全部原因；也解释了为什么 `SamplingParams` 里 `seq_seed` 默认是 64 位随机数（不传就是不确定）。最后两行：拒绝抽样在 20 万次试验后把分布还原到目标值（0.500 / 0.301 / 0.199），接受率 0.9 正好等于 `sum(min(p, q)) = 0.45 + 0.25 + 0.20`。

`SamplingParams` 还有几个和 vLLM 不一样的字段：`first_n_token_no_eos`（前 n 个 token 不许结束）、`eos_id`、`so_args`、`golden_token_ids`（测试用，强制输出）、以及「`logprobs` 会被忽略」「`max_tokens` 为 0 时按 1 处理」。离线推理里没有 OpenAI 那套 logprobs 契约。

## MTP 变长验证：少验 30% 的草稿

{{fig:deepinfer-runtime-varlen|置信度调度验证（EP64/DP64，Open-PerfectBlend）：每步验证长度从固定 5 降到 3.2–4.4，接受长度几乎不变，吞吐增益从 −1.5% 到 +11.0%。}}

这是 DeepInfer（DSpark）最有信息量的一个设计。固定长度验证的问题：每个请求、每个位置的草稿 token 接受概率差很多，验证低概率的草稿纯属浪费算力。做法是让草稿模型的 `ConfidenceHead`（`mtp/dflash.py`、`heads.py` 的 `AcceptRatePredictor`）预测每个草稿 token 的接受率，调度时按「边际收益」分配验证预算：先按预期接受率排序，再选使有效吞吐最大的前缀子集。

Q&A 给的实测非常具体：草稿模型一次出 5 个 token；动态长度把**每步验证的草稿数从 5.00 降到 3.2–4.4（约 −30%）**，而平均接受长度几乎不变（3.29 → 3.20），折成 EP64/DP64 下生产点（约 60 并发/rank）**+4–7% 吞吐**。原表八列，这里压成五列（前四列依次为：验证长度、接受长度、吞吐）：

| 并发/rank | 验证长度 固定→动态 | 接受长度 固定→动态 | 吞吐 tok/s/rank 固定→动态 | 动态增益 |
| ---: | --- | --- | --- | ---: |
| 16 | 5.00 → 4.44 | 3.32 → 3.24 | 4891 → 4816 | −1.5% |
| 32 | 5.00 → 3.65 | 3.25 → 3.17 | 8964 → 9111 | +1.6% |
| 48 | 5.00 → 3.94 | 3.30 → 3.26 | 12032 → 12467 | +3.6% |
| 60 | 5.00 → 3.58 | 3.30 → 3.21 | 13730 → 14466 | +5.4% |
| 72 | 5.00 → 3.24 | 3.29 → 3.12 | 14962 → 15961 | +6.7% |
| 96 | 5.00 → 3.24 | 3.30 → 3.15 | 16817 → 18660 | +11.0% |

两点读法：**低并发时它是负的**（−1.5%）——批没填满，少验草稿省不出时间，反而多了一层排序开销；**并发越高赚得越多**，因为验证预算成了稀缺资源。60 并发那一行最能说明机制：接受长度只降 2.7%（3.30 → 3.21），验证长度降 28.4%（5.00 → 3.58），每步耗时下降约 28%，于是 `SPS` 涨 8.4%，折成吞吐 13730 → 14466（+5.4%）。

它和异步调度的配合也写在 Q&A 里：`schedule(N+1)` 跑的时候第 `N` 步的置信度还没回来，所以 **CPU 侧只定总预算，每个请求的具体长度在 GPU 上用 TileLang 内核重算**（累乘、top-k 全局排序、融合重映射 scatter），结果写回 pinned buffer。这也是为什么「验证长度」这一列在离线复现里能做出来、在 CPU 上却算不出来。

## 确定性模式：三个开关 + 一个种子

{{fig:deepinfer-runtime-determinism|确定性是三个开关加一个种子：DEEPINFER_BATCH_INVARIANT=1、MTP varlen 关、固定 seq_seed；图里列了批不变关掉了什么，以及什么会破坏确定性。}}

README 的配方是 `DEEPINFER_BATCH_INVARIANT=1` + `DEEPINFER_ENABLE_MTP_VARLEN=0` + 固定 `seq_seed`。逐条看代码里的落点：

- **批不变**：`runtime_config.py` 里 `if envs.DEEPINFER_BATCH_INVARIANT: deep_gemm.use_deterministic_algorithms(True); tile_kernels.use_deterministic_algorithms(True)`。连带关掉的还有：`attention_backend.py` 的 flash_mla `enable_batch_invariant`、`userbuffer.py:80` 的 `allow_multiple_reduction = not (BATCH_INVARIANT and EXPERT_REARRANGEMENT_STEP_INTERVAL > 0)`、以及 `v41f_projections.py:40/62` 两条融合投影路径。
- **关 MTP 变长**：`DEEPINFER_ENABLE_MTP_VARLEN` 默认关；开着时每步验证长度随置信度变，批组合随之变，批不变就被破坏了。
- **固定种子**：`seq_seed` 不定就是 64 位随机；再叠上 `DEEPINFER_MAX_TOP_LOGPROBS`（默认 1024，向上取整到 8 的倍数）这类影响归约规模的参数。

代价写在 `eval/run_eval.py:74` 的帮助文本里——`--batch-invariant` 后面直接注着 `(slower)`。仓库把测试也放进去了：`tests/models/test_batch_invariant.py` 在 EP8 / nextn5 / 64 seqs 下用同一 prompt 对比 batched 与 single 的 token 与 logprobs。

会破坏确定性的因素列一张清单更省事：不固定 `seq_seed`；开 MTP 变长；批不变没开时改批组合（这解释了两个平台的对齐为什么必须把三个开关都钉死）；换 checkpoint、换算子版本、换并行度。

## 结构化输出与 CUDA Graph

**结构化输出**走 `xgrammar==0.2.9`（`requirements.txt:22`），代码在 `deepinfer/structure_output/`：

- `compiler.py` 的 `XGrammarCompiler` 管缓存，上限 `DEEPINFER_XGRAMMAR_CACHE_LIMIT_BYTES` 默认 **10 GiB**；注释里引了 CVE-2025-32381，支持 JSON（strict 模式）、regex、EBNF 三种语法。
- `matcher.py` 的 `XGrammarMatcher` 用 KMP 失败函数做增量匹配，带 `trigger_token_ids` / `bound_token_id` 两种触发，对应两个内部标志 `_trigger_pending` / `_bound_fired`。
- `so_matcher_builder.py` 用线程池 + `Future` 异步建 matcher；`mask.py` 的 `SoMaskBuffer` 装每步的 logits 掩码。
- 与调度的交互只有一条硬约束：`_preempt` 里 SO 请求不许重算，直接结束（见前文）。

**CUDA Graph** 按批大小分档捕捉：`DEEPINFER_CUDAGRAPH_BATCH_SIZE_INTERVAL` 默认 **8**（每档隔 8 个批大小捉一张图），另有 `DEEPINFER_ENABLE_CUDAGRAPH_TIMER` 与 DFlash 专用的 `DEEPINFER_DFLASH_CUDAGRAPH_BATCH_SIZE_INTERVAL`（同样默认 8）。批大小不是 8 的倍数时会落到上取整那一档的图上再裁——这也是为什么小批时图的开销要摊销、批越大越稳。

另外几个和运行时体验直接相关的环境变量：`DEEPINFER_USE_NEXTN_DECODE` 默认 5、`DEEPINFER_MAX_BACKTRACKING_TOKENS` 缺省时 `get_runtime_backtracking_tokens` 取 `max(cfg, 3 * nextn + 1)`（nextn=5 时 16）、`DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE` 有 `off/mask/compact` 三档（配合 `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS`，默认 0 且启用时必须显式给）、`DEEPINFER_EXPERT_COUNT_WINDOW_SIZE` 默认 100（EPLB 的统计窗口）。

## 本页未核实的部分

- **`scheduler.hpp` 之外的 Python 侧默认值**：`EngineArgs` 的 `nextn`、`cp_size` 等未逐一核到默认数字，只引了本页明确列出的项。
- **ZOS 的实际收益**：Q&A 只说消除了空闲段，没有给定量的加速比；本页的时间线是文字描述的重画，不含实测毫秒数。
- **DSpark 与 `ConfidenceHead` 的训练细节**：仓库只有推理侧代码，置信度头的训练与校准方法未核实。
- **`tests/models/test_batch_invariant.py` 的判定阈值**：本页只说明它对比 batched 与 single 的 token 与 logprobs，未核实是否要求逐位相等。
