---
title: 选型决策树
summary: 选引擎不是选「最先进」，而是按硬件、并发、模型形态与运维能力四个问题往下走；走错一步，后面所有调参都是在补坑。
points:
  - 按硬件、并发、模型形态、延迟目标分支
  - 五个引擎的对照表
  - 常见误判
src: "[vLLM 源码](https://github.com/vllm-project/vllm) · [vLLM-Ascend 源码](https://github.com/vllm-project/vllm-ascend) · [llama.cpp 源码](https://github.com/ggml-org/llama.cpp) · [DeepInfer](https://openlm.ai/deepinfer/) · [SGLang](https://github.com/sgl-project/sglang)"
verified: 2026-12-23
updated: 2026-12-24
math: false
ran: Python 3.14
see_also: [inference-deployment/deploy-planning, llm-inference/deepinfer-vs-vllm, llm-inference/llama-vs-vllm, llm-inference/vllm-perf, inference-deployment/case-studies, inference-deployment/edge-hybrid]
tags: [选型, 决策树, vLLM, llama.cpp, DeepInfer]
---

## 先说结论

选型只有一个判断标准：**在你的约束下，能最快验证、并且出了问题你能查清楚的那个方案**。不是功能最多的，也不是论文里最快的。

四个问题按顺序回答，每回答一个就砍掉一批选项：

1. **硬件是什么？** NVIDIA GPU、昇腾 NPU、只有 CPU，还是端侧设备。这一条基本决定了引擎家族。
2. **并发与延迟目标是什么？** 单用户低并发、中等并发的在线服务，还是离线批处理。
3. **模型形态是什么？** Dense 还是 MoE、有没有 MLA、要不要多模态与 LoRA。
4. **运维能力有多少？** 能不能管 K8s、监控、滚动升级与回滚。

{{fig:decision-tree-branches|选型决策树：先看硬件，再看场景，最后落到引擎；同一硬件下不同场景可以指向同一个引擎，但参数与运维方式完全不同。}}

## 五个引擎的对照

### 主流三选一

| 维度 | vLLM | vLLM-Ascend | llama.cpp |
| --- | --- | --- | --- |
| 定位 | 通用 GPU 推理服务引擎 | 昇腾上的 vLLM | 端侧与 CPU 推理 |
| 硬件 | NVIDIA / AMD 等 | 昇腾 NPU | CPU、CUDA、Metal、Vulkan、SYCL |
| 并发 | 连续批处理、分块预填充 | 复用 vLLM 调度 | slot 并行 + 连续批处理 |
| KV 管理 | PagedAttention、前缀缓存默认开 | 复用 vLLM 的 KV 管理 | 统一 KV 池、提示词缓存 |
| 运维成本 | 中高 | 高（多一套软硬件栈） | 低 |

三行里最容易被误会的是并发那一行：llama.cpp **也有连续批处理**。它的 `llama-server` 用 slot 并行（`-np/--parallel`，server 场景默认 `-1` 即自动，启动时解析为 4 个 slot 并打开 unified KV，`tools/server/server.cpp` 第 156–159 行），连续批处理默认开启、可以用 `--no-cont-batching` 关掉；`--kv-unified-per-slot` 还能给每个 slot 定上下文上限。真正的差别在于它没有 vLLM 那套按 token 预算的分块预填充调度：统一 KV 池满时，默认会暂停最新请求、之后重算（`--kv-unified-preempt` 默认开，`common/common.h` 第 684 行；`common/arg.cpp` 第 1821–1825 行的说明是 pause the newest request and recompute it later instead of failing）——那是单请求级的退让，不是按预算排队的调度。

### 另外两条路线

| 维度 | DeepInfer | SGLang |
| --- | --- | --- |
| 定位 | DeepSeek 的离线推理引擎 | 同类 GPU 服务引擎 |
| 硬件 | NVIDIA SM100、昇腾 950 | NVIDIA / AMD 等 |
| 边界 | 不含 KV 缓存服务、PD 分离与负载均衡 | 本专题未展开，能力以官方文档为准 |
| 适合谁 | 要复现官方内核与精度 | 需要 RadixAttention 前缀缓存时 |

DeepInfer 这条边界值得再强调一次：它是**引擎**，不是完整服务。KV 缓存服务、PD 分离、负载均衡都要你自己在外面补。

## 位置图：并发规模 × 运维复杂度

{{fig:decision-tree-map|五个引擎在「并发规模 × 运维复杂度」上的位置：越往右越能扛并发，越往上越需要人管。}}

这张图要读的是**你愿意付出多少运维成本**。llama.cpp 在左下角：装起来快、跑起来省事，但扛不住高并发。vLLM 在右中：功能全、扛得住，但需要监控、压测与调参。vLLM-Ascend 与 DeepInfer 在右上：能力更强，但要么多一套软硬件栈，要么只服务特定模型。

## 五个引擎的量化对照

前面的表只讲定位。下面四个维度可以量化，但**等级与数字都是量级判断**：依据是源码默认值与官方 README，不是同一台机器上的压测；真要对比，按 [怎么测才可信]({{base}}/project/llm-inference/benchmarking/) 的口径在你自己的卡上跑。

| 维度 | vLLM | vLLM-Ascend | llama.cpp |
| --- | --- | --- | --- |
| 并发能力 | 默认在线 256 或 1024 个序列、token 预算 2048–8192；实际并发先撞 KV 块数 | 复用 vLLM 的调度器与 KV 管理，上限看昇腾卡显存与平台插件 | `-np` 默认 auto → 4 个 slot；KV 池满时暂停最新请求重算 |
| 显存占用 | 权重 fp16 或量化；KV 按块分页 + 前缀缓存，池大小由 `gpu_memory_utilization` 决定 | 同 vLLM（含分页 KV 与 KV 量化），量化格式与算子由平台插件提供 | 权重量化档多（Q4_0 4.5 bpw 起，size 见量化家族页）；统一 KV 池按 `n_ctx` 一次划出 |
| 延迟特性 | TTFT 靠分块预填充控制；ITL 平稳，抢占会出尖峰 | 同 vLLM，另加算子、图模式侧的开销 | 单用户延迟低（量化 + 内存映射）；多 slot 时每步解码批变小，并发抬高延迟 |
| 功能覆盖 | 分块预填充、前缀缓存、抢占、投机解码、LoRA、多模态、量化、结构化输出 | 逐项对照见昇腾组页面（ascend-stack、ascend-attention） | 连续批处理、提示词缓存、投机解码、量化；无分块预填充与 token 预算调度 |

| 维度 | DeepInfer | SGLang |
| --- | --- | --- |
| 并发规模 | 官方基准按「4 卡预填充 + 64 卡解码」（SM100）或 8 NPU + 64 NPU（昇腾 950）配置，靠大 EP / DP 扛 | 同类 GPU 服务引擎；本专题未展开，能力以官方文档为准 |
| 显存占用 | 只支持 DeepSeek-V4.1-Flash，权重与 KV 形态随模型固定 | 以 RadixAttention 做前缀复用，KV 池大小由配置决定 |
| 延迟特性 | 有置信度调度验证与异步调度（默认开启），延迟目标看官方 benchmarks | 缓存感知路由与树状调度，面向多轮复用 |
| 功能覆盖 | 优化内核、EP/EPLB、结构化输出、确定性模式；**不含** KV 缓存服务、PD 分离、跨 DP 负载均衡 | 前缀缓存、PD 分离与多种前端，细节以官方文档为准 |

{{fig:decision-tree-engine-quant|五个引擎在四个维度上的量化对照（1–5 级是量级判断）：vLLM 功能最全，llama.cpp 并发上限最低但显存最省，DeepInfer 是「大集群引擎」而不是通用服务。}}

同样一张表最容易误读的是「显存占用」这一行，因为它混了两件事：**权重量化档**与**KV 管理**。用同一台机器的口径把两件事分开算：

```python
# 同一个 8B 模型（32 层、8 个 KV 头、头维 128）：fp16 KV 每 token 128 KiB
KV = 2 * 32 * 8 * 128 * 2

def fit(card_gib, weights_gib, act_gib, share, ctx=4096):
    """留给 KV 的显存 ÷ 每请求 KV 字节 = 能同时放几个 ctx 长度的请求"""
    pool = card_gib * share - weights_gib - act_gib
    return max(pool, 0.0), int(pool * 1024**3 // (KV * ctx))

pool, n = fit(80, 14.9, 6, 0.92)
print(f"vLLM fp16、80 GiB × 0.92：KV 池 {pool:.1f} GiB → {n} 个 4096-token 并发")
w_q4 = 8e9 * 4.5 / 8 / 1024**3      # llama.cpp Q4_K_M：按 4.5 bpw 估（量级估计，实际平均略高）
pool2, n2 = fit(24, w_q4, 1.5, 1.0)
print(f"llama.cpp Q4_K_M、24 GiB：权重 {w_q4:.1f} GiB、KV 池 {pool2:.1f} GiB → {n2} 个 4096-token slot")
print(f"权重差 {14.9 / w_q4:.1f}×：跨档比较要看「装不装得下 + 单用户延迟」，不是只看并发数")
```

```output
vLLM fp16、80 GiB × 0.92：KV 池 52.7 GiB → 105 个 4096-token 并发
llama.cpp Q4_K_M、24 GiB：权重 4.2 GiB、KV 池 18.3 GiB → 36 个 4096-token slot
权重差 3.6×：跨档比较要看「装不装得下 + 单用户延迟」，不是只看并发数
```

## 常见误判

1. **「llama.cpp 只能单并发」。** 错。它有 slot 并行与连续批处理，缺的是分块预填充与 token 预算调度（`--kv-unified-preempt` 只是池满时暂停重算的兜底）。
2. **「vLLM 一定比 llama.cpp 快」。** 在单用户、纯 CPU 或端侧场景，llama.cpp 的量化档位与内存映射往往更省事、更快。
3. **「昇腾上直接装 vLLM 就行」。** 必须走 vLLM-Ascend 插件：它替换了注意力、算子、图模式与显存管理。
4. **「DeepInfer 是 DeepSeek 的完整服务栈」。** 它是离线引擎，没有 KV 缓存服务、PD 分离与负载均衡。
5. **「选功能最多的」。** 功能越多，故障面越大；用不上的能力会变成你要排查的变量。

## 三个误判案例：代价有多大

上面五条是清单，这里挑三条给出处与代价。误判的代价不在当下，而在结论写进方案之后：后面每一步调参都在给错误的前提打补丁。

{{fig:decision-tree-misjudge|三个典型误判与事实：llama.cpp 的并发、A100 上的 token 预算、DeepInfer 的服务边界。}}

**案例一：「llama.cpp 只能单并发」。** `llama-server` 的 `-np/--parallel` 在 `common/arg.cpp` 第 1442 行默认设成 `-1`（auto），`tools/server/server.cpp` 第 156–159 行启动时打印「n_parallel is set to auto, using n_parallel = 4 and kv_unified = true」并把 4 个 slot 配上。它做不了的是按 token 预算的分块预填充，以及按队列优先级、watermark 的准入调度——并发能力被调度手段卡住，不是被「单并发」卡住。

**案例二：「A100 上 token 预算越大越好」。** `EngineArgs.get_batch_defaults()` 分档时专门把 A100 从「≥70 GiB 且非 A100」那一档里踢出去，源码注释写的是「给 A100 设大的 `max_num_batched_tokens` 会掉吞吐（PR #17885）」。结果是 A100 的在线档只给 2048、离线档 8192，而 H100 / H200 的在线档是 8192、离线档 16384。照搬 H100 的配置到 A100，等于把一个被上游特意规避的回归重新打开；掉多少取决于模型与负载，源码只给出「会掉」这个结论，具体幅度要在你的卡上实测。

**案例三：「DeepInfer 是 DeepSeek 的完整服务栈」。** DeepInfer 的 README 把「Required for a complete inference service」单列出来：KV 缓存系统、VE / Prefill / Decode 分离（引擎侧大部分功能已实现）、跨 DP 副本的负载均衡都不在本仓库。按完整服务选型，上线前要先补这三个部件，或者外接已有的 KV 连接器与[服务化]({{base}}/project/llm-inference/serving/)那套中间层——它们正好落在 [PD 分离]({{base}}/project/llm-inference/pd-why/) 与 [服务化]({{base}}/project/llm-inference/serving/) 两组里。

## 把决策树跑一遍

把四个问题写成代码，换成你的输入就能得到推荐：

```python
def recommend(hardware, concurrency, model, ops):
    """把决策树写成代码：四个输入，一个推荐。"""
    if hardware == "ascend":
        return "vLLM-Ascend（昇腾必须走平台插件）"
    if hardware in ("cpu", "edge"):
        return "llama.cpp（slot 并行 + 连续批处理，量化档位按内存选）"
    if hardware == "nvidia" and model == "deepseek-v4.1-flash" and ops == "repro":
        return "DeepInfer（离线引擎；注意它没有 KV 缓存服务与 PD 分离）"
    if hardware == "nvidia":
        if concurrency == "offline":
            return "vLLM（离线：LLM_CLASS 档的大 token 预算，吞吐优先）"
        if concurrency == "online":
            return "vLLM（前缀缓存 + 分块预填充，按 SLO 调批）"
        return "vLLM 或 llama.cpp（低并发：先看运维成本）"
    return "先确认硬件"


cases = [
    ("nvidia", "online", "llama-3-8b", "prod"),
    ("nvidia", "offline", "qwen-7b", "prod"),
    ("cpu", "single", "qwen-7b", "none"),
    ("ascend", "online", "qwen-7b", "prod"),
    ("nvidia", "online", "deepseek-v4.1-flash", "repro"),
]
for hw, conc, model, ops in cases:
    print(f"{hw:7s} / {conc:7s} / {model:22s} → {recommend(hw, conc, model, ops)}")
```

```output
nvidia  / online  / llama-3-8b             → vLLM（前缀缓存 + 分块预填充，按 SLO 调批）
nvidia  / offline / qwen-7b                → vLLM（离线：LLM_CLASS 档的大 token 预算，吞吐优先）
cpu     / single  / qwen-7b                → llama.cpp（slot 并行 + 连续批处理，量化档位按内存选）
ascend  / online  / qwen-7b                → vLLM-Ascend（昇腾必须走平台插件）
nvidia  / online  / deepseek-v4.1-flash    → DeepInfer（离线引擎；注意它没有 KV 缓存服务与 PD 分离）
```

## 三个真实场景

- **8 卡 H100 的在线对话服务**：硬件 → NVIDIA，并发 → 在线，模型 → 常规 Dense。选 vLLM，开前缀缓存与分块预填充，按 SLO 调批参数（见 [部署清单]({{base}}/project/llm-inference/deploy-checklist/)）。
- **离线批量摘要**：只关心吞吐与成本。仍然选 vLLM，但用离线档的大 token 预算，并发拉满，用 goodput 而不是峰值吞吐算成本。
- **笔记本上跑 7B**：硬件 → CPU/端侧。选 llama.cpp，按内存选量化档位，`-np` 给几个 slot。

下一步：[部署清单与调参速查]({{base}}/project/llm-inference/deploy-checklist/) 把选定的引擎落到具体参数。
