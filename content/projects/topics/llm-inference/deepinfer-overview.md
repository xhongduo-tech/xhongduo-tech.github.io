---
title: DeepInfer 是什么：定位、边界与它不做什么
summary: DeepInfer 是 DeepSeek 线上服务用的推理引擎，开源的是「引擎」而不是「服务」：KV 缓存系统、VE/P/D 分离的搬运层、跨 DP 副本的负载均衡都不在这个仓库里。它的骨架来自 vLLM，但调度器、KV 布局、模型与内核换成了 DeepSeek 自己的实现。
points:
  - 发布背景与许可
  - 离线引擎的边界：没有 KV 缓存服务、没有 PD 分离、没有负载均衡
  - 与 vLLM 的关系：基于什么、替换了什么
  - 适合谁用、不适合谁用
src: "[DeepInfer 仓库](https://github.com/deepseek-ai/DeepInfer) · [部署 Q&A](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md) · [DeepSeek-V4.1-Flash-1017 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) · [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) · [vLLM 源码](https://github.com/vllm-project/vllm)"
verified: 2026-12-23
updated: 2026-12-23
ran: Python 3.14
see_also: [llm-inference/deepinfer-hardware, llm-inference/deepinfer-vs-vllm, llm-inference/pd-why, llm-inference/serving, llm-inference/deepinfer-runtime, llm-inference/deepinfer-recipe]
tags: [DeepInfer, DeepSeek, 推理引擎, 开源, vLLM]
---

## 先回答一个具体问题：能不能拿它直接开服务

不能。这不是推测，是 README 自己写的：本次开源提供的是**离线推理**，以及支撑规模化服务所需的**核心能力**；要组成一个完整的推理服务，还缺三样东西——KV cache 系统、VE / Prefill / Decode 分离、跨数据并行副本的负载均衡。README 里这三行列在标题「Required for a complete inference service (not included in this release)」下面。

所以看这个仓库时要先摆正预期：它是一台发动机，不是一个整车。**给一串 token id，它用 V4.1-Flash 算出 token 流**；至于 token id 从哪来（谁把 OpenAI 协议转成 prompt、谁做前缀命中、谁把请求路由到哪个副本、KV 存在哪、怎么在预填充和解码之间搬）——这些在仓库之外。后文会逐条给出代码证据，再把官方 Q&A 里描述的线上架构画出来，看看「缺的那几块」在 DeepSeek 自己的系统里长什么样。

先说官方口径的规模，因为它决定了这套设计的取舍：按 [doc/inference_deployment_qa.md](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)，**单集群目前每天服务 155 万亿 token；按低谷价，每加速器小时的收入是 950DT-PC16 UBL128 的 US$17.6、SM100 的 US$47.5**。这两个数字是官方口径、指的是线上服务，不是本仓库离线基准的吞吐承诺。本页后面用它们做一次纯算术的换算。

!!! hint "本页的时间与版本"
    本页核对的是 `deepseek-ai/DeepInfer` 的 main 提交 `cdd32f0`（2026-12-16）。README 的 News 里最新一条是 2026.11.28（昇腾 950DT 优化 + SM100 解码提升）。topic.yml 写的开源时间是 2026 年 10 月，仓库里没有能直接核到具体日期的文本，**具体开源日期未核实**；API 与行为以 cdd32f0 为准。

## 仓库里有什么

把目录打开，能分成五块。它们各自对应后面的一页：

| 块 | 位置 | 做什么 |
| --- | --- | --- |
| 引擎与调度 | `deepinfer/engine/`、`csrc/engine/` | C++ 调度器、块管理、零开销调度（zos）、token 级状态机 |
| 模型与执行 | `deepinfer/model_executor/` | V4.1 的 MLA / 稀疏索引 / MoE / mHC / Engram、DFlash 草稿 |
| 内核 | `deepinfer/model_executor/layers/tilelang_ops/`、`vendor/` | 自研 TileLang 算子 + 5 个官方算子库子模块 |
| 平台与集群 | `deepinfer/platform.py`、`deep_cluster/` | NVIDIA / 昇腾的平台分叉、设备发现、NUMA 绑定 |
| 配套 | `examples/`、`eval/`、`doc/` | 离线推理、基准与扫点脚本、AIME/HLE/GPQA 评测、架构问答 |

代码量分布能说明工程重心：`deepinfer/` 下 Python 共 51,707 行，其中 `layers/tilelang_ops/` 26,593 行（超过一半）、`models/` 7,717 行；`csrc/`（C++ 扩展）7,438 行；`worker/` 2,986 行；`engine/` 1,996 行。**这是一个「算子 + 模型」为主的仓库，调度器只有两千行左右**——因为它把复杂度压到了算子和内核里。

{{fig:deepinfer-overview-scope|左：README 的 Supported features（内核、并行、投机、截断、异步调度、批不变、确定性、结构化输出）。右：README 明列的三项缺口，以及从本仓库能读到的三条代码证据。}}

## 边界一：没有 KV cache 系统

vLLM 里「前缀缓存」是引擎内建能力：块管理器按 token 序列哈希建链、命中就复用物理块（见 [前缀缓存]({{base}}/project/llm-inference/prefix-caching/)）。DeepInfer 的块管理器**只有引用计数与空闲块分配**，没有任何块内容哈希：

- `csrc/engine/block_manager.hpp:29` 开始是 `BlockManager`：`ref_counts_`、`num_free_blocks_`、`allocate_nolock`、`free_blocks_nolock`，加一个可选的空闲块分配器（`csrc/engine/block_allocator.cpp`：FIFO 链表 `FifoBlockAllocator` 与伙伴系统 `BuddyBlockAllocator`，由 `DEEPINFER_KV_BLOCK_ALLOCATOR` 选，默认 `freelist`）。
- 在 `csrc/engine/scheduler.hpp` 里搜 `prefix_caching_hit`，命中有两种来源，都不是「算哈希」：一种是 `seq->cache.block_table.empty()` 为假（调用方已经把块表塞进来了），另一种是 `branch_id` 以 `_` 开头（对已缓存的父请求做 fork，需要克隆 state 和最后一个可能写了一半的块）。换句话说，**命中长度是外面算好传进来的**。

那前缀命中到底在哪？Q&A 讲得很直白：块 KV（主 KV + 索引 K）放在独立的 3FS 存储集群上，前缀匹配由 Entrypoint 在 CHECK 角色里对 kvcache-store 的元数据做哈希链匹配；命中后异步把 KV 从 3FS 拉进主机共享内存，再由引擎进程里的线程换入 HBM（用 GDR 的 RDMA 网卡，因为 CUDA 拷贝引擎处理细粒度块拷贝太差）。**这一整套（匹配、拉取、换入、TTL、GC）都不在这个仓库里。** 仓库里能看到的只有接口：`deepinfer/worker/cache_engine.py` 里有 `KVSTORE_GRAIN = 128`（落盘粒度）和 `get_kvstore_swa_block_size` 之类的常量，说明引擎知道「KV 会被存/取」，但搬运不是它做的。

## 边界二：没有 VE / Prefill / Decode 分离

这里要分两层说，因为容易混：

**引擎内部有「分工的骨架」。** `deepinfer/engine/engine_type.py` 定义了三种引擎型：`NORMAL`（既做 prompt 又做 completion）、`PROMPT`（只做预填充）、`COMPLETION`（只做解码）；`csrc/engine/scheduler.hpp:38` 有对应的 C++ 枚举，`_schedule()` 按引擎型走不同分支。Q&A 也承认「大部分所需的引擎功能已经实现」。

**缺的是搬运。** `deepinfer/engine/llm_engine.py:830-855` 有六个空实现的「虚函数」：`init_pd_split`、`finalize_seq`、`post_schedule`、`copy_decode_states`、`do_save_kvcache`、`pe_prepare_save_kvcache`、`pe_do_save_kvcache`。注释直接写着「虚函数，初始化 PD 分离需要的数据结构」「虚函数，保存 kvcache」。开源版里它们什么也不做。所以如果你想自己拼一个 PD 分离部署，得自己实现这一层（还要自己写 KV 的收发、状态 slot 的复制、以及对端重放）。

!!! warning "别把 engine_type 当 PD 分离"
    `EngineType.PROMPT / COMPLETION` 解决的是「这个进程只算 prompt」或「只算 decode」，属于单引擎内的步型限制；PD 分离还需要 KV 跨节点搬运、请求交接、状态复制，这些在开源版里是空钩子。

## 边界三：没有跨 DP 副本的负载均衡

调度器里的并行协调只发生在 **一个 DP 组内部**，而且是为了「步型一致」：

- NORMAL 引擎的 `_schedule()`（`csrc/engine/scheduler.hpp:320-390`）用两次 `_dp_allreduce` 做投票：ALL 点（每 `prefill_attempt_interval`=70 个 decode step）要求全组都有 prefill 活才做；ANY 点（每 100 个 decode step）任一 rank 有活就一起做，防饿死；投票前还看 KV 水位（`GPU_CACHE_PREFILL_WATERMARK = 0.9`，`scheduler.hpp:82`）。
- 组内步型必须一致，所以别的 rank 即使没活也要陪跑一个空 prompt step（`_make_outputs({}, true, 0, ...)`）。

**跨副本的路由是外面的活。** Q&A 说得很清楚：注意力的并行方式是数据并行（#DP = #EP），DP 副本之间必须均衡，为此他们做了四个负载均衡器：Prefill LB、Decode LB、Vision Encoder LB、Expert-Parallel LB；还提到「负载均衡后能达到完美均衡离线基准的约 80%」。这些代码不在仓库里（Q&A：KV cache 管理与负载均衡组件与内部基础设施紧耦合，尚未完全开源；整体设计见官方知乎文章）。

## 缺的那几块，在官方系统里长什么样

下图是按 Q&A 的文字重画的线上架构（不是官方原图）。它最大的信息量在于：**引擎之外的每一块都对应一个可量化的设计目标**。

{{fig:deepinfer-overview-production|按 Q&A 描述重画的线上架构：Entrypoint 做前缀匹配与路由；Prefill 与 Decode 拆成两个池，各自带负载均衡器；块 KV 在独立的 3FS 集群，滑窗 KV 留在本机内存；EPLB 在组内做专家洗牌。}}

把要点摊开：

- **E/P/D 分离 + 专用存储节点。** VE（视觉编码器）一般一个实例一张较便宜的 GPU 就够；预填充与解码彻底分开，两阶段的 TTFT 与 TBT 才能各自独立优化。
- **并行度取反的两套配置。** 预填充用 EP2–8 / DP2–8（「用 HBM 允许的最小 EP/DP」——预填充每专家批够大，小并行组更利于 DP/EP 均衡且 NVLink 流量小）；解码用 EP64–128 / DP64–128（Wide-EP，把 MoE 每步访存压下来）。TP 与 CP 目前都不用：官方实测 CP 端到端最多比 DP 慢 5%，且 CP 会恶化 EP 均衡。
- **四个负载均衡器。** 预填充 LB 按上下文长度把请求分 4 档（<16K / 16–64K / 64–256K / ≥256K），引擎按剩余计算配额去「拉」活，单卡 chunk 大小由带二次代价模型的求解器给出（有 `compute_quota_limit` 纳秒预算、32,768 token 上限）；解码 LB 是「派发式」，同时均衡请求条数（决定每步批大小）与总 KV 长度（决定注意力代价）；VE LB 按机器粒度随机选机、机内选当前图像 patch 数最少的 GPU；EPLB 在组内搬专家。
- **KV 存储按「能复用多久」分层。** 块 KV 进 3FS（10+2 纠删码，每 EC 组能容两个节点同时故障；每个存储节点 20 × 30.73 TB SSD、至少 40 GB/s 读 / 5 GB/s 写；线上约 14.4 TB/GPU 逻辑容量、集群约 100 PiB）；滑窗 KV 不进持久化缓存，留在产生它的那台机器的内存里，命中时靠 400G VLAN 拉回；每序列只落 20 层 × 134 token × 528 B = 1,415,040 B。
- **保留目标 72 小时以上。** Q&A 说 3FS 上 agent 流量 TTL 3 天、chatbot 7 天；72 小时 TTL 会跨过一个周末，让下周一的请求还能复用上周五的缓存；实测 3 天 TTL 大约让 chatbot 命中率损失 0.5%–1%。
- **一个不在仓库里的并行维度：ENP。** Engram 有自己的并行组，按词表维切分；预填充用 ENP8，解码用与 DP/EP 相同大小；GPU 上词表存在本机主机内存、每 rank 只持 1/ENP 分片，前向开始时由内核发起单向 RDMA 读把数据后台搬进显存（昇腾侧暂不支持 Engram 的 CPU offload）。

!!! llm "为什么存储要单独做集群，而不是用本机内存"
    Q&A 给的理由有两条，都值得记住：一是让**任何**预填充机都能命中任意前缀，避免「前缀亲和路由」与「负载均衡路由」打架；二是把存储与计算的扩缩容解耦，并让 KV 不受计算节点故障影响——「计算节点的故障率比存储节点高一个数量级以上」。代价是多一次网络往返与容量管理，所以 TTL、纠删码、GC 都要自己搭。

## 与 vLLM 的关系：沿用的是骨架，不是行为

README 的致谢写得很清楚：DeepInfer **最初主要基于 vLLM 构建**，另外受了 SGLang 与 TensorRT-LLM 的启发。这个说法在源码里能逐文件对上：有 21 个 Python 文件头写着 `# Derived from vLLM; modified by DeepSeek.`，合计 5,922 行，包括 `config.py`、`engine/arg_utils.py`、`engine/llm_engine.py`、`entrypoints/llm.py`、`sequence.py`、`sampling_params.py`、`worker/{cache_engine,model_runner,worker,base}.py`、`model_executor/layers/{layernorm,rotary_embedding,sampler,vocab_parallel_embedding}.py`、`distributed/shm_broadcast.py` 等。

但「基于」指的是**骨架与命名**：

- 四个配置类（`ModelConfig` / `CacheConfig` / `ParallelConfig` / `SchedulerConfig`）、`EngineArgs`、`LLM.generate()` 的形状、`SamplingParams` 的字段名（温度/top-p/top-k/max_tokens…）都还是 vLLM 的样子。
- 真正决定行为的部件换了：调度器从 Python 的 `vllm/v1/core/sched/scheduler.py`（4,537 行）变成 C++ 的 `csrc/engine/scheduler.hpp`（1,431 行）；块管理、模型结构（`models/v4_modules/`）、注意力后端（只剩 FlashMLA 的两个稀疏接口）、采样（TileLang `fused_sample`）、投机解码（DSpark）全是新的。
- vLLM V1 的 `EngineCore` 进程 + ZMQ + `EngineCoreClient` 那一套没有搬过来：DeepInfer 的 `LLMEngine` 是单进程，只有 CP 组里 `cp_size − 1` 个 worker 是子进程（`llm_engine.py:388` 的 `_init_workers`）。

{{fig:deepinfer-overview-lineage|三栏：沿用的 vLLM 骨架、同位置被重写的实现、vLLM 没有的新增能力。每一条都能在文件头或文件名上对上。}}

细节（逐模块对照、能力表、参数默认值差异、迁移注意点）在 [DeepInfer 与 vLLM]({{base}}/project/llm-inference/deepinfer-vs-vllm/) 一页展开。

## 能跑多大规模：把官方数字算一遍

把 Q&A 的两个口径放一起，可以做一次纯算术的换算：**单价 ÷ 每加速器每小时的 token 数 = 每百万 token 的成本**。反过来说，给一个成本目标，就能算出每张卡每小时至少要产多少 token。

```python
TOKENS_PER_DAY = 155e12
PRICE_950, PRICE_SM100 = 17.6, 47.5          # US$ / 加速器小时（官方 Q&A，低谷价）

print(f"155 万亿 token/天 = {TOKENS_PER_DAY / 86400:.3e} token/s（单集群，官方口径）")
for price, name in ((PRICE_950, "950DT-PC16 UBL128"), (PRICE_SM100, "SM100")):
    for cost in (0.5, 1.0):
        tok_h = price / cost * 1e6           # 每小时要产出的 token 数
        print(f"{name} @ US$ {price}/加速器小时：做到 US$ {cost}/M token 需 {tok_h / 1e6:.1f}M token/小时 = {tok_h / 3600:,.0f} token/s")

derived, derived_lines, py_lines = 21, 5922, 51707
print(f"Derived from vLLM 的文件 {derived} 个 / {derived_lines} 行，占 deepinfer/ Python 的 {derived_lines / py_lines:.1%}")
```

```output
155 万亿 token/天 = 1.794e+09 token/s（单集群，官方口径）
950DT-PC16 UBL128 @ US$ 17.6/加速器小时：做到 US$ 0.5/M token 需 35.2M token/小时 = 9,778 token/s
950DT-PC16 UBL128 @ US$ 17.6/加速器小时：做到 US$ 1.0/M token 需 17.6M token/小时 = 4,889 token/s
SM100 @ US$ 47.5/加速器小时：做到 US$ 0.5/M token 需 95.0M token/小时 = 26,389 token/s
SM100 @ US$ 47.5/加速器小时：做到 US$ 1.0/M token 需 47.5M token/小时 = 13,194 token/s
Derived from vLLM 的文件 21 个 / 5922 行，占 deepinfer/ Python 的 11.5%
```

结论有两层。第一，单价与成本目标之间存在硬约束：在 SM100 上想把每百万 token 做到 0.5 美元，每张卡每小时要产出 95M token（约 26.4k token/s）——这是**收入口径**的除数，不等于实测吞吐，因为 Q&A 没有给出集群的加速器总数，我们不知道 155 万亿/天是摊在多少张卡上。第二，vLLM 的源码占比只有 11% 左右，说明这已经不是一个「vLLM 的分支」，而是一个借了骨架的新引擎。

{{fig:deepinfer-overview-scale|官方口径的两个数字：155 万亿 token/天 与低谷单价（950DT-PC16 UBL128 US$ 17.6、SM100 US$ 47.5 每加速器小时），以及由单价反推的每卡吞吐要求。}}

## 适合谁用，不适合谁用

**适合：**

- 想**在官方同款硬件上复现 V4.1-Flash 的输出与精度**：仓库自带 PPL 回归基线（`tests/models/offline_decode_ppl.json`，按平台 → 工作量 → DP rank 分键，逐值精确比较）、AIME / HLE / GPQA 的离线批量评测（`eval/`）。
- 需要**大规模批量离线推理**：合成数据、蒸馏、评测扫点（`examples/benchmark.py` + `examples/sweep/`）。
- 想研究 **DeepSeek 自己的实现**：稀疏索引（`index_attn.py`）、压缩 KV（`compress.py`）、mHC 残差（`hc.py`、`mhc_ops.py`）、Engram 的 n-gram 表（`engram.py`）、DSpark 的置信度头（`mtp/dflash.py`）、EPLB 的洗牌（`model_executor/eplb/`）。
- 需要 **批不变 / 确定性采样**：这是 vLLM 里不容易拿到的保证（`DEEPINFER_BATCH_INVARIANT=1` + 固定 `seq_seed`）。

**不适合：**

- 想**开一个 OpenAI 兼容服务**：仓库里没有 API server。`deepinfer/entrypoints/` 只有一个 `llm.py`；全仓唯一带 FastAPI 的是 `engine/profile_server.py`（profiling 用的 HTTP 服务）。
- 想**换模型**：`hugging_face/config.py` 强制 `model_type == "deepseek_v41"`、`dtype == "bfloat16"`、`num_key_value_heads == 1`、`hidden_act == "silu"`，并校验 `quantization_config` 必须是 `fp8 + expert_dtype fp4 + weight_block_size [32, 32] + ue8m0`；`ModelRegistry` 里只注册了 `DeepseekV41ForCausalLM`。
- 想**在没有前缀缓存的情况下靠长提示词复用**：引擎不自己做前缀命中，这部分要么外接 KV 存储，要么每次重算。
- 硬件不是 **SM100** 或 **昇腾 950（aarch64 主机）**：`deep_cluster/hardware/device.py::get_bf16_tflops_limit` 对第三种卡直接抛 `RuntimeError("unknown GPU type")`，而引擎建表时就要用到这个值（`llm_engine.py:305`）。

## 常见误区

1. **「DeepSeek 开源了 DeepSeek 的 vLLM 替代品，可以像 vLLM 那样 `vllm serve` 起服务了。」** 没有 server，也没有 KV 缓存系统；开箱能做的是离线推理。
2. **「三块缺口是还没写完。」** README 说的是 not included，Q&A 说的是与内部基础设施耦合、尚未完全开源；引擎里留的是空钩子（`llm_engine.py:830`），不是半成品。
3. **「有 `EngineType.PROMPT` 就是支持 PD 分离。」** 那只是步型限制；跨节点 KV 搬运、状态复制、请求交接都要自己写。
4. **「它是 vLLM 的一个分支，改改就能兼容 vLLM 的插件与后端。」** 注意力后端、量化方案、调度接口都已经改成 DeepSeek 自己的形态，vLLM 的插件机制与后端注册表都没搬过来。
5. **「官方说 155 万亿 token/天，所以单卡多快多快。」** 那个数字没有配套的加速器数量；单价是收入口径，不是吞吐承诺。要用它做成本估算，必须把「每卡每小时多少 token」单独当成未知数。

## 下一步

- 想知道这台发动机烧的是什么模型：[V4.1-Flash 的模型结构与推理要点]({{base}}/project/llm-inference/deepinfer-model/)。
- 想知道同一份代码怎么落到两种芯片上：[两条硬件路径：SM100 与昇腾 950]({{base}}/project/llm-inference/deepinfer-hardware/)。
- 想逐模块看它和 vLLM 的差别、迁移要看哪些参数：[DeepInfer 与 vLLM]({{base}}/project/llm-inference/deepinfer-vs-vllm/)。
- 想补上它缺的那块（PD 分离的账与实现）：[为什么做 PD 分离]({{base}}/project/llm-inference/pd-why/)、[生产级路由与 SLO]({{base}}/project/llm-inference/serving/)。
