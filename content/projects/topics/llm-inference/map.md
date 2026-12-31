---
title: 从一次请求到上线验收
summary: 用同一批请求比较两种部署方案，区分生成速度与实际交付质量。沿着显存预算、推理引擎、部署和验收读完整本书。
src: "[vLLM 0.35.0 缓存配置](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/cache.py) · [vLLM-Ascend 源码](https://github.com/vllm-project/vllm-ascend) · [llama.cpp 源码](https://github.com/ggml-org/llama.cpp) · [Mooncake](https://github.com/kvcache-ai/Mooncake) · [DeepInfer](https://openlm.ai/deepinfer/)"
verified: 2026-12-23
updated: 2026-12-28
math: false
ran: Python 3.9
see_also: [ai-servers/accelerator-card, inference-deployment/deploy-planning]
tags: [地图, 读法, 版本基线]
---

## 一条请求会经过什么

先看普通的文本自回归请求。文本经过分词得到编号，预填充阶段计算提示词的缓存，解码阶段逐步预测新的词元，采样后流式返回。遇到持续到达的音频和画面，还要核对输入的时间范围与准备进度。

{{fig:map-hero|一条请求的旅程，以及本专题的三个层次：引擎怎么实现、关键技术、跑在什么机器上。}}

这条路可以拆成三个层次的问题：

1. **引擎怎么实现**——vLLM、vLLM-Ascend、llama.cpp、DeepInfer 各自怎么组织进程、显存、调度和内核。
2. **关键技术**——PagedAttention、连续批处理、分块预填充、前缀缓存、量化、投机解码（MTP、DFlash、DSpark）、PD 分离。
3. **跑在什么机器上**——GPU/NPU、显存、互联、供电散热。这部分在[算力服务器]({{base}}/project/ai-servers/)专题展开，本专题只在需要时链接过去。

## 为什么吞吐更高，交付却更少

两套配置各跑 10 秒，回放相同的 100 条请求，每条都要求生成 100 个词元。为方便手算，假设请求都按要求生成了完整长度，或在生成前就失败了。先规定验收条件，只有结果正确、首个词元在 500 毫秒内返回且全程相邻词元间隔不超过 80 毫秒的请求才算达标。

下表是一组教学数据。各列互斥，一条请求若同时出现多个问题，只计入从左到右遇到的第一项。

| 配置 | 生成前失败 | 输出错误 | 首词元超时 | 中途停顿超限 |
| --- | ---: | ---: | ---: | ---: |
| A | 4 | 1 | 3 | 2 |
| B | 0 | 2 | 8 | 5 |

```python
for name, failed, wrong, late, stalled in [
    ("A", 4, 1, 3, 2),
    ("B", 0, 2, 8, 5),
]:
    completed = 100 - failed
    passed = completed - wrong - late - stalled
    print(name, completed * 100 / 10, "token/s", passed / 10, "达标请求/s")
```

```output
A 960.0 token/s 9.0 达标请求/s
B 1000.0 token/s 8.5 达标请求/s
```

如果只看生成吞吐，B 胜出。用提交的 100 条请求作分母，A 有 90 条达标，B 只有 85 条。接下来应该先查 B 多出来的 5 条首词元超时和 3 条长停顿。表格没有记录每条请求的排队时间、批次和缓存状态，还不能断定是哪项配置造成了差异。

在自己的服务上复现时，先保留每条请求的编号、提交时间、首个词元时间、后续到达时间和最终状态。用同一组编号对齐两次回放，再看哪些请求从达标变成了失败。真实输出通常不等长，计算吞吐时要累加实际生成的词元数，失败或超时的请求也要保留在验收分母里。

## 全书怎么读

全书分为 29 组，共 144 篇。前 15 组的 94 篇解释推理算法与引擎实现，后 14 组的 50 篇讨论部署、故障恢复和上线验收。第一次把模型部署到服务器上，可以先读[部署规划]({{base}}/book/llm-inference/deploy-planning/)，把手上的请求整理成一份可回放的样本，再按遇到的问题回查前半本书。

### 推理算法与引擎实现

{{fig:map-groups-deps|推理部分的依赖关系。第 1 组是公共账本，第 2–5 组是四个引擎实现，第 6–8 组是关键技术，第 9 组用于选型与排障，第 10 组验证生成结果，第 11 组是实时推理入口，第 12、13 组追踪画面和声音，第 14、15 组独立验证推理结果。}}

- **第 1 组 先把账算清楚（6 页）**：所有页面的前提。后面每一条优化都要回答「它省的是显存还是时间、省在哪一段」，答案只能回到这一组。
- **第 2–5 组 四个引擎（33 页）**：vLLM、vLLM-Ascend、llama.cpp、DeepInfer。彼此是并列的参照关系，不是先后顺序：读完 vLLM 再看 llama.cpp 的取舍，最容易看出「哪些设计是模型决定的、哪些是硬件决定的」。
- **第 6–8 组 关键技术（28 页）**：投机解码、PD 分离、横切技术（KV 进阶、注意力内核、MLA、量化、MoE、通信、服务化、评测）。第 8 组末尾有四个可复算的案例，分别检验[分块归约]({{base}}/project/llm-inference/online-softmax/)、[副本路由]({{base}}/project/llm-inference/cache-routing/)、[语法掩码]({{base}}/project/llm-inference/grammar-decoding/)与[适配器写回]({{base}}/project/llm-inference/adapter-batching/)。
- **第 9 组 实战与选型（4 页）**：决策树、部署清单、排障、最小实验。这一组将前面的结论整理为实际操作步骤。
- **第 10 组 生成与缓存正确性（5 页）** 通过五个反例检查[批量输入]({{base}}/project/llm-inference/padding-mask/)、[滑动窗口]({{base}}/project/llm-inference/rope-window/)、[束搜索]({{base}}/project/llm-inference/beam-parents/)、[序列评分]({{base}}/project/llm-inference/sequence-scoring/)与[混合缓存]({{base}}/project/llm-inference/hybrid-kv/)。
- **第 11 组 多模态流式推理（2 页）** 从[字幕积压]({{base}}/project/llm-inference/streaming-chunks/)追踪到[音视频同步]({{base}}/project/llm-inference/modality-clock/)，再用[语音事件回放]({{base}}/project/voice-replay/)验证实际交付边界。
- **第 12 组 视频帧与视觉输入（4 页）** 从[视频选帧]({{base}}/project/llm-inference/video-pts/)进入[视觉位置预算]({{base}}/project/llm-inference/vision-budget/)，选定模型实际看过的画面，再排查[旧画面复用]({{base}}/project/llm-inference/media-cache/)与[跨切片叠框]({{base}}/project/llm-inference/spatial-backmap/)。
- **第 13 组 流式语音识别（4 页）** 依次核对[重采样]({{base}}/project/llm-inference/resample-state/)、[短时频谱]({{base}}/project/llm-inference/stft-causality/)、[CTC 接缝]({{base}}/project/llm-inference/ctc-live/)与[字幕稳定性]({{base}}/project/llm-inference/stream-edit/)。每层都能用固定输入独立复测。
- **第 14 组 注意力与缓存对照实验（4 页）** 从[因果矩阵对齐]({{base}}/project/llm-inference/causal-corner/)进入[样本隔离]({{base}}/project/llm-inference/packed-boundaries/)、[键值分组]({{base}}/project/llm-inference/gqa-map/)与[缓存分支]({{base}}/project/llm-inference/cache-fork/)。每次只改变一个输入约定。
- **第 15 组 输出、检索与路由验收（4 页）** 逐份检查[终止串]({{base}}/project/llm-inference/stop-window/)、[分片排序]({{base}}/project/llm-inference/vocab-shard/)、[向量池化]({{base}}/project/llm-inference/embedding-pool/)与[专家容量]({{base}}/project/llm-inference/expert-capacity/)。

### 部署、故障恢复与上线验收

| 组别 | 要解决的问题 | 建议先读 |
| --- | --- | --- |
| 16–18 | 同一份权重换一台服务器，怎样确认环境和启动参数？ | [部署规划]({{base}}/book/llm-inference/deploy-planning/)、[NVIDIA 单机部署]({{base}}/book/llm-inference/nvidia-single/)、[昇腾环境准备]({{base}}/book/llm-inference/ascend-setup/) |
| 19–20 | 模型留在端侧还是交给云端，怎样比较每次有效请求的成本？ | [端云协同]({{base}}/book/llm-inference/edge-hybrid/)、[云上成本]({{base}}/book/llm-inference/cloud-cost/) |
| 21–23 | 请求变慢时，怎样把失败样本、延迟分布和发布批次对齐？ | [验收测试]({{base}}/book/llm-inference/acceptance/)、[超时样本]({{base}}/book/llm-inference/latency-censoring/)、[合并直方图]({{base}}/book/llm-inference/histogram-slo/) |
| 24–26 | 语音被打断或工具调用中断，怎样确认用户最终收到的结果？ | [语音打断]({{base}}/book/llm-inference/voice-barge/)、[工具执行与恢复]({{base}}/book/llm-inference/tool-outbox/) |
| 27–29 | 长任务跑完、客户端断开或模型更新后，怎样验证系统状态？ | [长程评测]({{base}}/book/llm-inference/task-horizon/)、[连接回收]({{base}}/book/llm-inference/disconnect-abort/)、[权重匹配]({{base}}/book/llm-inference/weight-match/) |

回到开头的 A、B 两套配置。先在第 21 组写出验收条件，再用第 22、23 组的方法保留超时记录、合并不同副本的数据。如果 B 的慢请求都在长提示词到达时出现，再回看[调度器如何组批]({{base}}/book/llm-inference/scheduler/)。让两套配置只改变一项调度参数，重新回放同一批请求，检查长停顿是否减少，同时记录吞吐变化。

## 术语与符号约定

同一个东西在不同引擎里叫法不同（KV 块、cell、slot），先把本专题的用词统一：

| 术语 | 一句话含义 | 在哪一页展开 |
| --- | --- | --- |
| 预填充 prefill | 处理提示词并建立缓存，可以分块执行，耗时计入 TTFT | lifecycle、metrics |
| 解码 decode | 根据已有上下文继续生成，投机解码一次可接受多个词元 | lifecycle、roofline |
| KV cache | 每个 token 在每层的 K 与 V；字节数与层数、KV 头数、头维、精度、序列长度成正比 | memory-ledger |
| 块 block | KV 的分配单位。vLLM v0.35.0 的 `CacheConfig.DEFAULT_BLOCK_SIZE` 为 64，实际块长按后端与配置确认 | paged-attention |
| 块表 block table | 逻辑块到物理块的映射；注意力内核按它寻址 | paged-attention |
| 连续批处理 | 每一步重新组批：结束的退出，等待的补进来（Orca 的迭代级调度） | scheduler |
| 分块预填充 | 长提示词切成 chunk，与解码 token 混在同一批、同一次前向 | scheduler |
| 前缀缓存 | 相同前缀的块只算一次、只存一份 | prefix-caching |
| TTFT / TPOT / ITL | 首字延迟 / 首字之后每 token 平均间隔 / 相邻 token 间隔的分布 | metrics |
| TP / PP / DP / EP | 切矩阵 / 切层 / 复制整模型 / 切专家 | parallelism |
| PD 分离 | 预填充与解码拆到不同资源池，KV 经网络传输 | pd-why |
| MTP / DFlash / DSpark | 「一次多出几个 token」的三条草稿路线 | spec-basics |
| MFU / MBU | 实际达到的算力 ÷ 峰值算力；实际用到的显存带宽 ÷ 峰值带宽 | roofline |
| 算术强度 | 每读一个字节做多少次浮点运算；拐点 = 峰值算力 ÷ 峰值带宽 | roofline |

**符号约定**（手算与代码用同一套）：`L` 层数，`H_kv` KV 头数（不是查询头数），`d` 头维，`b` 每个元素的字节数（fp16 为 2），`T` 序列长度，`B` 批内序列数，`P` 参数量。显存账用 `L`、`H_kv`、`d`、`b`、`T`；时间账用 `P`、`B`、`T` 加硬件的算力与带宽两个峰值。

三个最容易乱用的换算：

- **token 数与块数**：先读实际生效的块长。对等长分块、无共享的独立序列，逐条向上取整后再相加。混合层与多组缓存按[各组容量]({{base}}/project/llm-inference/hybrid-kv/)核验。
- **KV 头数与查询头数**：GQA 模型里两者不同（例：32 个查询头、8 个 KV 头），KV 账只认 KV 头。
- **GB 与 GiB**：本专题的显存按 GiB（1024³ 字节）；带宽写清厂商口径（H100 SXM 3.35 TB/s、A100 80G SXM 2.04 TB/s）。

## 两本账贯穿全专题

所有优化最终都要落到两本账上：

- **显存账** = 权重 + KV cache + 激活与临时缓冲 + 预留与碎片。权重固定，KV cache 随并发和序列长度增长。
- **时间账** = 排队 + 预填充 + 解码步数 × 每步时间。要用实测时间区分计算、访存和通信开销。

[显存账本]({{base}}/project/llm-inference/memory-ledger/)和 [Roofline]({{base}}/project/llm-inference/roofline/) 两页把这两本账算清楚，之后每一页的优化都能挂回账上：它省的是显存还是时间，省在哪一段。

## 版本与硬件基线

这个专题以 2026 年 12 月的公开代码为准。涉及具体实现时，页面会给出仓库与提交，方便你回到源码核对：

| 项目 | 基线 | 日期 |
| --- | --- | --- |
| vLLM | main @ 2bf3418 | 2026-12-23 |
| vLLM-Ascend | main @ 853b568 | 2026-12-23 |
| llama.cpp | main @ 962e7fd | 2026-12-24 |
| Mooncake | 0.3.12.post1 @ f12044d | 2026-12-23 |
| DeepSpec（DSpark 训练栈） | main @ 005e03b | 2026-07-09 |
| DeepInfer | main @ cdd32f0 | 2026-12-16 |

硬件以 NVIDIA A100/H100 与昇腾 910B/950 两类为例，具体参数在各页标注。凡是没有核实到一手来源的数字，页面会写明是量级估计，不写成结论。

## 十五个问题 → 对应页面

先找到自己的问题，再决定读哪几页。

| # | 问题 | 入口 → 展开 |
| --- | --- | --- |
| 1 | 一次请求从文本进来到 token 流出去，中间到底发生哪几步？每一步卡在哪里？ | [lifecycle]({{base}}/project/llm-inference/lifecycle/) → metrics、sampling |
| 2 | 显存里装了什么？为什么 KV cache 常常比权重还大？ | [memory-ledger]({{base}}/project/llm-inference/memory-ledger/) → roofline、paged-attention |
| 3 | vLLM 凭什么比朴素实现快几倍？PagedAttention、连续批处理、分块预填充各自解决什么问题？ | [paged-attention]({{base}}/project/llm-inference/paged-attention/) → scheduler、prefix-caching、history |
| 4 | 昇腾上的 vLLM 和 GPU 上的有什么不同？哪些优化是硬件决定的？ | [vllm-ascend-arch]({{base}}/project/llm-inference/vllm-ascend-arch/) → ascend-stack、ascend-attention |
| 5 | llama.cpp 为什么能在笔记本上跑大模型？它的量化和计算图是怎么设计的？ | [ggml]({{base}}/project/llm-inference/ggml/) → quantization-families、cpu-path |
| 6 | MTP、DSpark、DFlash 都是「一次多出几个 token」，它们的差别到底在哪？ | [spec-basics]({{base}}/project/llm-inference/spec-basics/) → mtp、dflash、dspark |
| 7 | PD 分离为什么会出现？Splitwise、DistServe、Mooncake 各自的做法有什么不同？ | [pd-why]({{base}}/project/llm-inference/pd-why/) → splitwise、distserve、mooncake |
| 8 | DeepInfer 作为 DeepSeek 的生产栈，和 vLLM 是什么关系？ | [deepinfer-overview]({{base}}/project/llm-inference/deepinfer-overview/) → deepinfer-vs-vllm |
| 9 | 给我一堆卡和一个模型，我该怎么选引擎、怎么调参、怎么验收？ | [decision-tree]({{base}}/project/llm-inference/decision-tree/) → deploy-checklist、troubleshooting、lab |
| 10 | 开启批量、滑窗或前缀缓存后，为什么输出变了？ | [padding-mask]({{base}}/project/llm-inference/padding-mask/) → rope-window、hybrid-kv、beam-parents、sequence-scoring |
| 11 | 实时字幕为什么越来越晚，模型看到的是哪一帧？ | [streaming-chunks]({{base}}/project/llm-inference/streaming-chunks/) → [modality-clock]({{base}}/project/llm-inference/modality-clock/) |
| 12 | 画面变了，为什么视觉位置、缓存命中和叠框对不上？ | [video-pts]({{base}}/project/llm-inference/video-pts/) → [vision-budget]({{base}}/project/llm-inference/vision-budget/) |
| 13 | 按包处理音频时，字幕为什么多字、少字或反复改动？ | [resample-state]({{base}}/project/llm-inference/resample-state/) → [stft-causality]({{base}}/project/llm-inference/stft-causality/) |
| 14 | 更换注意力后端或缓存策略，怎样验证每一行读到正确的历史？ | [causal-corner]({{base}}/project/llm-inference/causal-corner/) → [packed-boundaries]({{base}}/project/llm-inference/packed-boundaries/) |
| 15 | 流式终止、词表分片、向量池化与专家路由怎样独立验收？ | [stop-window]({{base}}/project/llm-inference/stop-window/) → [vocab-shard]({{base}}/project/llm-inference/vocab-shard/) |

{{fig:map-question-index|十五个问题到入口页的索引：先按问题选择入口，沿相关研究继续复核。}}

同一个问题往往横跨两本账：问题 2（显存）的另一半答案在问题 1（时间）里——算完显存，下一步就落到 [Roofline]({{base}}/project/llm-inference/roofline/)。这也是第 1 组被放在最前面的原因。

## 四条阅读路线

按你的目的挑一条，不必从头读到尾：

1. **快速上手（8 页）**：[一次请求的生命周期]({{base}}/project/llm-inference/lifecycle/) → [指标与 SLA]({{base}}/project/llm-inference/metrics/) → [显存账本]({{base}}/project/llm-inference/memory-ledger/) → [Roofline]({{base}}/project/llm-inference/roofline/) → [演进史]({{base}}/project/llm-inference/history/) → [PagedAttention]({{base}}/project/llm-inference/paged-attention/) → [调度器]({{base}}/project/llm-inference/scheduler/) → [选型决策树]({{base}}/project/llm-inference/decision-tree/)。读完能回答「慢在哪、该选谁」。
2. **深入引擎**：第 2 组 vLLM 全部页面，加 [vLLM-Ascend 架构]({{base}}/project/llm-inference/vllm-ascend-arch/) 与 [llama.cpp 的量化家族]({{base}}/project/llm-inference/quantization-families/)。适合要改代码、定位内核问题的人。
3. **关键技术**：第 6 组投机解码、第 7 组 PD 分离、第 8 组横切技术。适合已经跑通服务、想再压成本与延迟的人。
4. **输出回归**。先固定提示与逐词参照，再到第 10 组查找第一个偏离的位置。第一步先查预测列，跨窗口再查逻辑坐标，切换分支时追踪父行，复用前缀前核对各层状态。

## 30 分钟速读路线

如果只有 30 分钟，不要从头读。下面五节合计 30 分钟，读完能建立判断框架：

{{fig:map-reading-route|30 分钟速读路线：五个台阶，每个台阶只读一篇里的一节，合计 5 + 8 + 5 + 7 + 5 = 30 分钟。}}

- **第 1 步（5 分钟）本页的「术语与符号约定」**：记住 `H_kv`、块、TTFT/TPOT/ITL 的用法，后面读哪一页都不会被叫法卡住。
- **第 2 步（8 分钟）[显存账本]({{base}}/project/llm-inference/memory-ledger/) 的「从账本反推并发上限」与「预留与碎片」**：先扣除权重和运行时开销，再算剩余容量能分给多少条请求。
- **第 3 步（5 分钟）[Roofline]({{base}}/project/llm-inference/roofline/) 的拐点**：同一组权重可以在批内复用。改变批量后，重新估算每读一字节能完成的运算量，再判断瓶颈。
- **第 4 步（7 分钟）[选型决策树]({{base}}/project/llm-inference/decision-tree/) 的「五个引擎的量化对照」**：先看硬件，再看场景，最后才看功能。
- **第 5 步（5 分钟）[部署清单]({{base}}/project/llm-inference/deploy-checklist/) 的「参数速查」**：知道 `max_num_batched_tokens`、`max_num_seqs` 的默认值按卡分档给，不是写死的。

按 300–400 字/分钟这个量级估计，30 分钟大约能读 9000–12000 字；上面五节的正文与表格正好在这个范围。

速读路线的边界：它只够建立判断框架，不够改代码。要动内核或调参数，还是得读对应完整页面。

## 怎样和《算力服务器》一起读

如果模型在启动期间就失败，先看[每卡的权重、缓存与工作区]({{base}}/book/ai-servers/server-anatomy/)，再回到[显存预算]({{base}}/book/llm-inference/memory-ledger/)调整并发。若单卡正常，多卡后吞吐几乎没变，先画出[卡间互联]({{base}}/book/ai-servers/nvlink-nvswitch/)，再比较[并行方案]({{base}}/book/llm-inference/parallelism/)需要传输的数据量。

## 怎么把结论用到你的机器上

每页的结论都依赖三个量：你的模型形状（层数、KV 头数、头维）、你的硬件（显存、带宽、算力、互联）和你的负载（提示词长度、输出长度、并发）。看到任何数字，先用[显存账本]({{base}}/project/llm-inference/memory-ledger/)里的交互组件换成自己的参数，再判断结论是否还成立。
