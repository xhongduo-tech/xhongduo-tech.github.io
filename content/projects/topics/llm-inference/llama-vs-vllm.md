---
title: 选型：什么时候用 llama.cpp
summary: 单用户、端侧、异构硬件与 GGUF 量化生态是 llama.cpp 的主场；多用户高并发、多卡吞吐与分页前缀复用是 vLLM 的主场。分界不在「能不能跑」，而在吞吐优化路线；混合部署要统一分词器、模板与验收口径。
points:
  - 单用户低并发与多用户高并发的分界
  - 显存、延迟、吞吐三者的实际对比
  - 混合部署：端侧加服务侧
src: "[llama.cpp 源码](https://github.com/ggml-org/llama.cpp) · [vLLM 源码](https://github.com/vllm-project/vllm) · [llama-server 文档](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) · [llama-bench 说明](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md)"
verified: 2026-12-23
updated: 2026-12-23
math: true
ran: Python 3.14.6
see_also: [llm-inference/llama-server, llm-inference/paged-attention, llm-inference/roofline, llm-inference/scheduler, llm-inference/vllm-arch, llm-inference/decision-tree, llm-inference/gpu-backends, inference-deployment/edge-llamacpp]
tags: [选型, llama.cpp, vLLM, 并发, 吞吐, 混合部署]
---

## 一张 24 GB 卡加一台 Mac，该选哪个

团队只有一张 24 GB 的卡和几台 Mac，要跑一个 8B 模型：本地聊天、内网给几个人用、偶尔批量总结文档。问题不是「哪个框架更强」，而是「这个负载落在哪套设计意图里」。

vLLM 的设计中心是**多请求并发下的 GPU 吞吐**：分页 KV（PagedAttention）、连续批处理、前缀缓存、张量/流水线并行（见 [vLLM 架构]({{base}}/project/llm-inference/vllm-arch/) 与 [调度器]({{base}}/project/llm-inference/scheduler/)）。llama.cpp 的设计中心是**在任何设备上以最小依赖跑起来**：ggml 多后端、GGUF 自包含、量化一等公民、单进程服务（见 [ggml]({{base}}/project/llm-inference/ggml/) 与 [llama-server]({{base}}/project/llm-inference/llama-server/)）。

这一页把两条路线放在同一张图上：并发分界在哪、显存/延迟/吞吐各自怎么算、什么时候混合部署。

## 两条路线的结构差别

| 维度 | llama.cpp | vLLM | 影响 |
| --- | --- | --- | --- |
| KV 管理 | 统一 KV 池（槽位共享）+ 上下文检查点 | 分页 KV 块（固定块大小）+ 块哈希链前缀缓存 | 高并发与共享前缀场景 vLLM 更强 |
| 并发调度 | 槽位（默认 auto=4）+ 连续批处理 | 迭代级调度、token/显存预算、抢占 | vLLM 为大并发设计 |
| 量化格式 | GGUF：Q4_0 / Q4_K / Q6_K / IQ / TQ 等 | AWQ / GPTQ / FP8 等权重与激活量化 | 端侧低 bit 选 GGUF；GPU 高吞吐选 vLLM 支持格式 |
| 并行 | 多 GPU：layer（默认）/ tensor（实验）；CPU/GPU 混合 | TP / PP / DP / EP | 大规模多卡 vLLM 更成熟 |
| 运行环境 | CPU、Apple GPU、NVIDIA/AMD/Intel/NPU，单二进制 | 以 NVIDIA/AMD/昇腾 GPU 服务器为主 | 端侧与异构 llama.cpp 独有 |

{{fig:llama-vs-vllm-axis|选型平面：并发少、硬件异构时 llama.cpp 更合适；并发多、多卡 GPU 时 vLLM 更合适；中间区域看量化格式与运维条件。}}

## 并发分界在哪

「llama.cpp 不能并发」是误解：`llama-server` 默认 auto 槽位就是 **4 个槽位 + 统一 KV + 连续批处理**（`tools/server/server.cpp:156-159`；`common/common.h:606`），`-np` 可以调大。真正的差别是两条路线为不同并发水位做的优化：

- **llama.cpp 的每个槽位**是一个独立序列，KV 在统一池里按 token 连续存放，配 `n_ctx_slot()` 的上下文上限（`server-context.cpp:5482-5492`）；前缀复用靠「槽位/RAM 缓存里的最长公共前缀」（`get_common_prefix`，4440-4442）。它能服务几个人同时用，但当并发到几十、上百，或者大量请求共享一段系统提示词时，缺少 vLLM 那种按块哈希索引的全局前缀缓存与精细的抢占调度。
- **vLLM 的调度器**按块管理 KV、每步在 token 与显存预算内重组批，支持分块预填充与抢占（重算/换出），就是为高并发尾延迟与总吞吐设计的。

**经验分界**：并发 1～4、以单用户延迟或端侧离线为主 → llama.cpp；并发 16+、以 GPU 满载吞吐与成本为主 → vLLM；中间地带两者都能做，用同一负载实测再定（分界值是经验判断，不是硬线）。

## 显存、延迟、吞吐：用账本算清楚

### 吞吐：批大小是解码的第一杠杆

解码是带宽受限的（[Roofline]({{base}}/project/llm-inference/roofline/)）：批 1 时每步把整份权重读一遍只算一个 token；批 B 时同一趟读取服务 B 个 token，算术强度随 B 上升。下面的代码按 H100 3.35 TB/s 与 8B Q4_K_M（权重约 4.5 bpw）估算每步时间与吞吐上限：

```python
P, BW, FLOPS = 8e9, 3.35e12, 989e12
W = P * 4.5 / 8                 # Q4_K_M 权重字节（不含块头开销，量级）
KV_TOKEN = 2 * 32 * 8 * 128 * 2  # 32 层、8 个 KV 头、头维 128、fp16
SEQ = 4096


def step_ms(b):
    t_mem = (W + b * SEQ * KV_TOKEN) / BW * 1000
    t_cmp = 2 * P * b / FLOPS * 1000
    return t_mem + t_cmp


for b in (1, 2, 4, 8, 16, 32, 64):
    t = step_ms(b)
    print(f"batch {b:2d}: step {t:5.2f} ms | throughput {b / t * 1000:7.0f} tok/s | per-user {t:5.2f} ms/tok")
```

```output
batch  1: step  1.52 ms | throughput     658 tok/s | per-user  1.52 ms/tok
batch  2: step  1.70 ms | throughput    1179 tok/s | per-user  1.70 ms/tok
batch  4: step  2.05 ms | throughput    1952 tok/s | per-user  2.05 ms/tok
batch  8: step  2.75 ms | throughput    2904 tok/s | per-user  2.75 ms/tok
batch 16: step  4.17 ms | throughput    3840 tok/s | per-user  4.17 ms/tok
batch 32: step  6.99 ms | throughput    4578 tok/s | per-user  6.99 ms/tok
batch 64: step 12.64 ms | throughput    5065 tok/s | per-user 12.64 ms/tok
```

{{fig:llama-vs-vllm-batch|批大小从 1 到 64 的吞吐上限估算：吞吐在上升但趋于平台，单步延迟随之变差；这就是「单流便宜」与「大 batch 吞吐」的分工。}}

这张账说明三件事：

1. **单用户延迟两条路线差不多。** 批 1 时谁都要读一遍权重，vLLM 的单请求速度优势主要来自内核与后端优化，而不是框架结构。
2. **吞吐差距来自并发。** 把 32 个请求同时塞给 GPU，llama-server 也能靠连续批处理提升总吞吐，但槽位上限、上下文切分与前缀复用能力限制了它在几十并发下的效率；vLLM 的分页 KV 与调度器就是为这个区间设计的。
3. **KV 读写在长上下文下反客为主。** 批 32、上下文 4096 时每步要读 16 GiB 的 KV，比权重还大（见 [Roofline]({{base}}/project/llm-inference/roofline/)）——所以 KV 量化、GQA/MLA 与批大小要一起调。

### 显存：并发上限由 KV 决定

单个请求的 KV 字节数是 \(2 \times L \times H_{kv} \times d \times b \times S\)（见 [显存账本]({{base}}/project/llm-inference/memory-ledger/)）。用前面 8B GQA 的形状（32 层、8 KV 头、头维 128、fp16、4096 token）= 0.5 GiB/请求；80 GiB 卡扣掉权重与预留后能开的并发是上百量级。**vLLM 的 PagedAttention 消除外部碎片并用块共享前缀；llama-server 的统一 KV 池共享容量、提示词缓存复用最长公共前缀**。两条路线都让「并发上限不只由显存决定」，但策略不同：前者是块级分页 + 哈希链，后者是槽位池 + 前缀缓存。

## 选型表

| 场景 | 并发 | 硬件 | 建议 | 理由 |
| --- | --- | --- | --- | --- |
| 笔记本/手机/树莓派本地助手 | 1 | CPU / Apple GPU / 集显 | llama.cpp | GGUF + mmap + 多后端，无需 Python 栈 |
| 内网小团队（几个人） | 1–4 | 单卡或统一内存 | llama-server | 默认 4 槽位 + 前缀缓存够用，部署简单 |
| 多租户 API / 批量任务 | 16+ | 单卡或多卡 GPU | vLLM | 分页 KV、迭代级调度、前缀缓存、TP/PP |
| 长上下文文档问答 | 中高 | GPU | vLLM（配 KV 量化/MLA） | 分页与调度对长 KV 更友好 |
| 昇腾 / 国产 NPU | 按平台 | 昇腾 | vLLM-Ascend（另见昇腾组） | 生态适配层更完整 |
| 交互式投机加速 | 1–4 | GPU 或统一内存 | llama-server + `--spec-type` | 已接入 draft-simple/eagle3/mtp/dflash/dspark/ngram |
| 严格量化档位选择 | 任意 | 端侧 | llama.cpp（llama-quantize） | Q4_0/Q4_K/IQ/TQ 与 imatrix 可直接调 |

## 混合部署：端侧加服务侧

{{fig:llama-vs-vllm-hybrid|混合部署：路由层按隐私、长度与离线状态分流；端侧 llama.cpp 兜底，服务侧 vLLM 承担大模型与并发，两端共享分词器、模板与评测集。}}

常见架构是「端侧 llama.cpp + 服务侧 vLLM」：端侧用 Q4 小模型做离线兜底、隐私数据与低延迟简单问题；服务侧用大模型与连续批处理承接复杂与批量请求。落地时容易踩的坑：

- **分词器与模板必须对齐。** 两端都用同一份 chat template（GGUF 里是 `tokenizer.chat_template`，见 [GGUF]({{base}}/project/llm-inference/gguf/)），停止词、特殊 token、system 角色位置一致；否则同一提示词在两端的输出分布会不同。
- **量化档位不同，输出不会逐位一致。** 端侧 Q4_K_M 与服务侧 fp16/AWQ 的数值差异会导致评估分不同；验收时给两端同一评测集（见 [decision-tree]({{base}}/project/llm-inference/decision-tree/)）。
- **路由与回退要有超时与配额。** 服务侧超时或 5xx 时回端侧，但端侧上下文与能力边界要明确，避免「静默降级」后输出质量不达标。
- **提示词缓存与计费口径分开。** 两端各自缓存（llama-server 的 `--cache-ram` 与 vLLM 的前缀缓存），命中率影响成本估算，要分别度量。

## 怎么比才算公平

做选型对比时至少做到：

1. **同一模型、同一量化口径，或明确注明不同量化。** 跨量化比 tok/s 没有意义；要比「同等质量下的速度与成本」。
2. **同一负载与长度分布。** 用相同的 prompt/输出 token 分布与并发曲线，先预热再测；llama.cpp 用 `llama-bench`（`tools/llama-bench/README.md`，支持 `-t`、`-ngl`、`-p`、`-n` 等扫描），vLLM 用其 benchmark 脚本。
3. **报指标要带口径。** TTFT、TPOT/ITL、吞吐（tokens/s）与 goodput（满足 SLO 的吞吐）分开报；批大小不同时吞吐不可直接比（见 [指标与 SLA]({{base}}/project/llm-inference/metrics/)）。
4. **把 KV 缓存与上下文长度写清。** 上下文从 2048 加到 8192，KV 涨 4 倍，并发上限会掉；对比结果必须带上上下文与并发配置。

## 常见误区

1. **llama.cpp 不能并发。** 它有槽位与连续批处理，默认 auto 4 槽位；只是高并发效率不是设计中心。
2. **vLLM 在端侧也能替代 llama.cpp。** vLLM 面向 GPU 服务器栈；CPU/Mac/移动端以 llama.cpp 为主。
3. **量化只影响质量不影响速度。** 解码被带宽限制，低 bpw 直接提速（[Roofline]({{base}}/project/llm-inference/roofline/)）。
4. **混合部署不用对齐模板与评测。** 模板不一致会让端云输出像两个模型。
5. **只看峰值吞吐不看尾延迟。** 高并发下排队与抢占拉高 P99，选型要同时看 P99 TTFT/TPOT。

本组到此结束。下一组进入 [DeepInfer：DeepSeek 的生产推理栈]({{base}}/project/llm-inference/deepinfer-overview/)。
