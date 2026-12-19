---
part: 9
title: 推理优化与模型部署
subtitle: KV Cache、量化、PagedAttention、投机解码、Serving 系统 —— 让模型又快又便宜地跑起来
---
## 9.1 自回归推理原理 {pace=12}
> goal: 从一张逐片段的时间表算出首个片段延迟、间隔与达标率，用计算峰值和带宽判断什么限制了生成速度。
> verified: 2026-12-19
> src: [Transformers 的缓存原理](https://huggingface.co/docs/transformers/en/cache_explanation) · [A100 80GB SXM](https://www.nvidia.com/en-us/data-center/a100/) · [H100 SXM](https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306?xs=443990) · [DistServe](https://arxiv.org/abs/2401.09670) · [vLLM 的 bench serve](https://docs.vllm.ai/en/stable/cli/bench/serve/) · [GenAI-Perf 维护说明](https://github.com/triton-inference-server/perf_analyzer/blob/main/genai-perf/README.md) · [AIPerf 指标说明](https://docs.nvidia.com/aiperf/reference/ai-perf-metrics-reference) · [GuideLLM 的测试配置](https://github.com/vllm-project/guidellm/blob/main/docs/en/getting-started/benchmark.md) · [Crossflow 的研究](https://arxiv.org/abs/2609.27085) · [vLLM 的引擎参数](https://docs.vllm.ai/en/stable/configuration/engine_args/) · [Orca 论文](https://www.usenix.org/conference/osdi22/presentation/yu)
> lab: 用 Roofline 估算 7B 模型在 A100 与 H100 上的单条解码上界，模拟长短请求调度。有 GPU 时再用 Transformers 和 vLLM 实测对照。
### 一次回答的两阶段与速度上界
- 预填充 prefill 并行处理输入与首次选词 ~15
- 解码 decode 逐 token 生成，读写缓存 ~15
- 首 token 延迟 TTFT 与 token 间延迟 TPOT / ITL ~12
- 吞吐、延迟与并发的关系
- 稠密模型的小批量解码为何容易受权重带宽限制 ~15
- 批次大小与算术强度，权重怎样被复用 ~15
- 解码速度上限 ≈ 显存带宽 / 模型字节数 ~15
- 估算每个 token 的线性层 FLOP 与计算上界
- 长上下文对 decode 的影响：KV 读取
- 端到端延迟拆解：排队、prefill、decode、网络
### 读懂压测指标，算清按时交付的回答
- TTFT、TPOT、E2E 延迟、吞吐（tokens/s）~12
- Goodput 与 SLO 满足率
- P50 / P95 / P99 延迟
- 成本指标：每百万 token 价格
- 请求到达模型：泊松到达与突发
- 基准工具：vLLM、GenAI-Perf 与 AIPerf、GuideLLM
- 负载特征：输入输出长度分布
### 从重算、补齐到排队，谁在等谁
- 每步重新计算全部上下文的浪费
- 静态 batch 与 padding 浪费
- 长短请求混合的队首阻塞
- 显存碎片与预留浪费
- 同步等待最长序列

## 9.2 KV Cache 与显存管理 {pace=13}
> goal: 从配置算出每个位置的缓存成本，用块表解释共享与分支，再用带宽和质量对照判断能否压缩或卸载。
> verified: 2026-12-19
> src: [Transformers 缓存原理](https://huggingface.co/docs/transformers/en/cache_explanation) · [Llama 3 70B 配置副本](https://huggingface.co/NousResearch/Meta-Llama-3-70B-Instruct/blob/main/config.json) · [Llama 3.1 70B 配置副本](https://huggingface.co/NousResearch/Meta-Llama-3.1-70B-Instruct/blob/main/config.json) · [GQA](https://arxiv.org/abs/2305.13245) · [DeepSeek-V2，第 2.1 节](https://arxiv.org/html/2405.04434v5) · [混合模型缓存](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [vLLM 前缀缓存](https://docs.vllm.ai/en/latest/design/prefix_caching/) · [SGLang 与 RadixAttention](https://arxiv.org/abs/2312.07104) · [KIVI](https://arxiv.org/abs/2402.02750) · [vLLM 缓存量化](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/) · [H₂O](https://arxiv.org/abs/2306.14048) · [SnapKV](https://arxiv.org/abs/2404.14469) · [StreamingLLM](https://arxiv.org/abs/2309.17453) · [Quest](https://arxiv.org/abs/2406.10774) · [LMCache](https://docs.lmcache.ai/) · [Mooncake](https://arxiv.org/abs/2407.00079) · [Transformers 缓存卸载](https://huggingface.co/docs/transformers/en/kv_cache) · [跨层注意力 CLA](https://arxiv.org/abs/2405.12981)
> lab: 在第二节的分页分配器中分别用 6 行和 8 行输入分叉，记录两条块表、尾块引用与释放后的空闲块。改变块大小，预测并核验尾部浪费。
### 留下哪些数字，缓存要占多大空间
- 缓存 K、V 避免重复计算 ~15
- KV cache 大小公式：2·L·n_kv·d_h·T·B·bytes ~15
- 对照 Llama 3 与 3.1 的 70B 配置估算缓存容量 ~12
- MQA / GQA / MLA 对 KV cache 的压缩 ~12
- KV cache 的内存布局与访问模式
- prefill 阶段 KV 的写入与 decode 阶段的追加
- 区分长上下文的缓存容量、带宽与算力瓶颈
- 非等长请求按实际驻留 token 求和，区分逻辑占用与预分配
- 反推缓存预算下可容纳的最大并发，计入生成长度余量 ~15
- 滑窗层与全局层分别计费：窗口饱和后的增长斜率
### PagedAttention 与前缀复用，三位读者如何共享一份书单
- 连续分配的碎片与浪费 ~12
- PagedAttention：块表与非连续存储 ~25
- 块大小的选择与内部碎片
- Copy-on-write 与并行采样 / beam 的共享
- 前缀缓存（Prefix Caching）：Hash 块匹配 ~15
- RadixAttention：基数树管理前缀（SGLang）~20
- 系统提示词与多轮对话的缓存收益
- 缓存淘汰策略：LRU 与引用计数
- 跨请求 KV 共享与隐私风险
- 手算共享整块、私有尾块与内部碎片的物理占用 ~15
- 前缀缓存命中率与实际节省的 prefill token 比例
### KV 压缩与卸载，怎样检验节省的代价
- KV 量化的尺度与额外开销，比较 INT8、FP8、INT4 和 NVFP4 ~15
- KV 淘汰：H2O、SnapKV、StreamingLLM ~15
- Token 稀疏选择与检索式注意力（Quest）
- KV 卸载到 CPU / SSD / 远端（LMCache、Mooncake）~15
- 分层 KV 存储与预取
- 跨层 KV 共享
- 压缩对长上下文质量的影响与评测

## 9.3 量化 {pace=13}
> goal: 从一次排名变化看懂量化误差，算出权重和尺度的总字节数，用两批问题比较低精度方案。
> verified: 2026-12-19
> src: [整数仿射量化](https://arxiv.org/abs/1712.05877) · [LLM.int8()](https://arxiv.org/abs/2208.07339) · [GPTQ](https://arxiv.org/abs/2210.17323) · [AWQ](https://arxiv.org/abs/2306.00978) · [SmoothQuant](https://arxiv.org/abs/2211.10438) · [QuIP](https://arxiv.org/abs/2307.13304) · [QuIP#](https://arxiv.org/abs/2402.04396) · [AQLM](https://arxiv.org/abs/2401.06118) · [SpQR](https://arxiv.org/abs/2306.03078) · [OWQ](https://arxiv.org/abs/2306.02272) · [QuaRot](https://arxiv.org/abs/2404.00456) · [SpinQuant](https://arxiv.org/abs/2405.16406) · [HQQ](https://github.com/dropbox/hqq) · [llama.cpp 量化工具说明](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) · [Transformer Engine 说明中的 FP8 格式](https://docs.nvidia.com/deeplearning/transformer-engine-releases/release-2.16/user-guide/features/low_precision_training/fp8_current_scaling/fp8_current_scaling.html) · [MXFP4 的分组尺度](https://docs.vllm.ai/projects/llm-compressor/en/latest/guides/compression_schemes/) · [NVFP4 的基本布局](https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/nvfp4/nvfp4.html) · [直通估计器 STE](https://arxiv.org/abs/1308.3432) · [torchao 的 QAT 流程](https://docs.pytorch.org/ao/stable/workflows/qat.html) · [BitNet b1.58](https://arxiv.org/abs/2402.17764) · [QLoRA](https://arxiv.org/abs/2305.14314) · [Marlin 原始实现](https://github.com/IST-DASLab/marlin) · [vLLM 0.13.0 的 Machete 实现](https://docs.vllm.ai/en/v0.13.0/api/vllm/model_executor/layers/quantization/kernels/mixed_precision/machete/) · [2026 年的一项分阶段量化预印本](https://arxiv.org/abs/2609.26333) · [MMLU 多学科选择题](https://arxiv.org/abs/2009.03300)
> lab: 实现分组 INT4 的最近舍入模拟，改动大数所在组，检查点积与排名。具备硬件条件时，在同一 7B 模型上比较 RTN、AWQ 和 GPTQ 的困惑度与 MMLU。
### 量化基础，两本书为什么打平了
- 为什么量化：显存、带宽、算力 ~12
- 线性量化：scale 与 zero-point ~15
- 对称 vs 非对称量化
- 量化粒度：per-tensor / per-channel / per-group / per-token ~15
- 动态量化与静态量化
- 量化误差与离群值问题 ~15
- 量化的评估：困惑度、下游任务、生成质量
- 量化与反量化的计算开销
- 权重量化 vs 权重–激活量化（W4A16 / W8A8 / W4A8）~12
### 训练后量化，哪些权重值得多留几位
- LLM.int8()：离群维度混合精度分解 ~15
- GPTQ：基于二阶信息的逐层逼近 ~25
- AWQ：保护显著权重通道 ~20
- SmoothQuant：把激活难度迁移到权重 ~20
- QuIP / QuIP#、AQLM：向量量化与更低比特 ~15
- SpQR、OWQ 等离群感知方法
- 旋转类方法：QuaRot、SpinQuant ~20
- HQQ 等免校准量化
- GGUF / llama.cpp 的 K-quants（Q4_K_M 等）~15
- 校准集的选择与影响
### 低精度浮点、量化训练与部署选择
- FP8 推理：E4M3 权重与激活 ~12
- FP4 / NVFP4 / MXFP4 推理 ~15
- QAT：量化感知训练与 STE ~15
- BitNet b1.58 与三值权重
- 量化后的 LoRA 微调与合并（QLoRA）
- Marlin、Machete 等内核的兼容条件与分阶段量化~15
- 量化对长上下文、推理能力与安全的影响
- 量化选型决策表

## 9.4 推理引擎 {pace=12}
> goal: 亲手给长短请求排班，从一条请求经过的程序区分调度、执行与路由，再根据时间线定位等待。
> verified: 2026-12-19
> src: [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) · [vLLM V1 调优说明](https://docs.vllm.ai/en/stable/configuration/optimization/) · [Sarathi-Serve](https://arxiv.org/abs/2403.02310) · [vLLM 的 CUDA Graph 设计](https://docs.vllm.ai/en/stable/design/cuda_graphs/) · [vLLM 的批量 logits 处理设计](https://docs.vllm.ai/en/v0.19.0/design/logits_processors/) · [vLLM 参数参考](https://docs.vllm.ai/en/stable/configuration/engine_args/) · [vLLM V1 架构说明](https://docs.vllm.ai/en/stable/design/arch_overview/) · [前缀缓存设计文档](https://docs.vllm.ai/en/stable/design/prefix_caching/) · [SGLang 原论文](https://arxiv.org/abs/2312.07104) · [普通对话接口](https://docs.sglang.io/docs/basic_usage/openai_api_completions) · [TensorRT-LLM 后端迁移指南](https://nvidia.github.io/TensorRT-LLM/latest/legacy/tensorrt-backend-removal.html) · [快速入门](https://nvidia.github.io/TensorRT-LLM/quick-start-guide.html) · [早期文档中的 in-flight batching](https://nvidia.github.io/TensorRT-LLM/1.2.0rc4/features/paged-attention-ifb-scheduler.html) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [Ollama 的导入说明](https://docs.ollama.com/import) · [LMDeploy](https://github.com/InternLM/lmdeploy) · [MLC LLM](https://llm.mlc.ai/docs/) · [ONNX Runtime GenAI](https://onnxruntime.ai/docs/genai/) · [TGI 主仓库](https://github.com/huggingface/text-generation-inference) · [DeepSpeed-MII](https://github.com/deepspeedai/DeepSpeed-MII) · [DeepSpeed-FastGen 论文](https://arxiv.org/abs/2401.08671) · [Dynamo](https://github.com/ai-dynamo/dynamo) · [llm-d](https://github.com/llm-d/llm-d) · [AIBrix](https://github.com/vllm-project/aibrix) · [SGLang 的参数说明](https://docs.sglang.io/docs/advanced_features/server_arguments) · [服务指标](https://docs.vllm.ai/en/stable/usage/metrics/) · [vLLM 的性能剖析指南](https://docs.vllm.ai/en/stable/contributing/profiling/) · [vLLM 的 LoRA 文档](https://docs.vllm.ai/en/stable/features/lora/) · [vLLM 接口说明](https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/) · [压测客户端](https://docs.vllm.ai/en/stable/cli/bench/serve/)
> lab: 重排两份书单，分别改变人数和每轮 token 预算。具备 GPU 时再用 vLLM 与 SGLang 重放同一负载，对比 TTFT、后续间隔的 P99 和达标吞吐。
### 八格纸条，怎样分给三个请求
- Continuous Batching（迭代级调度）~20
- 比较静态批次与逐轮补位的吞吐，找出不再提速的条件
- 调度器：等待队列、运行队列、抢占与换出 ~15
- 分块预填充（Chunked Prefill）~15
- 混合 prefill 与 decode 的批
- CUDA Graph 在 decode 中的使用 ~12
- 采样模块与 logits 处理的批量化
- 实例显存比例与手动 KV 字节预算
- 输出流式返回
### 从一条请求看主流推理引擎的分工
- vLLM 架构：V1 的 Engine Core、Scheduler、KV 缓存管理与 Worker ~15
- SGLang：RadixAttention 与结构化生成的前端语言 ~15
- TensorRT-LLM：从旧编译引擎到 PyTorch 后端，区分 in-flight batching 与模型构建 ~15
- llama.cpp / GGUF / Ollama：CPU 与端侧 ~12
- LMDeploy（TurboMind）、MLC-LLM、ONNX Runtime GenAI
- TGI 归档与旧部署迁移验收
- DeepSpeed-MII / FastGen
- Dynamo、llm-d、AIBrix：分布式推理编排
- 引擎对比：特性、性能、生态、上手难度
### 排查显存、等待与尾延迟，设计一次公平压测
- 关键参数：max_num_seqs、max_num_batched_tokens、tensor_parallel_size
- 显存不足的诊断与处理
- 长上下文请求的资源规划
- 前缀缓存命中率的优化
- 性能剖析：Nsight、vLLM profiler
- 常见线上问题：OOM、尾延迟抖动、队列堆积
- 多 LoRA 与多模型服务
- 兼容 OpenAI API 的接口与扩展

## 9.5 加速解码 {pace=13}
> goal: 推导标准投机采样怎样恢复目标分布，估计草稿多长才合算，再判断其他捷径各自需要重验什么。
> verified: 2026-12-19
> src: [标准投机采样算法](https://arxiv.org/abs/2211.17192) · [Medusa](https://arxiv.org/abs/2401.10774) · [EAGLE](https://arxiv.org/abs/2401.15077) · [EAGLE-2](https://arxiv.org/abs/2406.16858) · [EAGLE-3](https://arxiv.org/abs/2503.01840) · [vLLM 的 n-gram 示例](https://docs.vllm.ai/en/stable/features/speculative_decoding/n_gram/) · [Lookahead Decoding](https://arxiv.org/abs/2402.02057) · [Draft & Verify](https://arxiv.org/abs/2309.08168) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [2026 年的一项实验](https://arxiv.org/abs/2610.00888) · [CurveK 的 2026 年预印本](https://arxiv.org/abs/2612.05252) · [vLLM 的投机解码说明](https://docs.vllm.ai/en/stable/features/speculative_decoding/) · [非自回归翻译](https://arxiv.org/abs/1711.02281) · [Mask-Predict](https://arxiv.org/abs/1904.09324) · [LLaDA](https://arxiv.org/abs/2502.09992) · [PV-Decoding 的 2026 年预印本](https://arxiv.org/abs/2610.24722) · [SGLang 论文](https://arxiv.org/abs/2312.07104) · [CALM](https://arxiv.org/abs/2207.07061) · [Deja Vu](https://proceedings.mlr.press/v202/liu23am.html) · [PowerInfer](https://arxiv.org/abs/2312.12456) · [MiniLLM](https://arxiv.org/abs/2306.08543) · [LLMLingua](https://arxiv.org/abs/2310.05736) · [LLMLingua-2](https://arxiv.org/abs/2403.12968) · [RedisVL 的缓存接口](https://redis.io/docs/latest/develop/ai/redisvl/api/cache/)
> lab: 实现起草、验证和拒绝后的补抽，比较九种两步序列的理论概率与抽样频率，复算两种接受率、交付数量和假设时延下的速度比。
### 投机解码，怎样保住草稿里没有的选项
- 核心思想：小模型起草、大模型并行验证 ~20
- 标准接受与拒绝补抽的分布保证及边界 ~25
- 加速比与接受率、草稿长度 γ 的关系 ~15
- 草稿模型的选择，核对词表与采样规则
- Medusa：多头并行预测 ~15
- EAGLE 系列，特征预测、动态候选树与多层特征融合 ~20
- 树形投机与树注意力掩码 ~15
- Prompt Lookup / n-gram 投机（无需草稿模型）~12
- Lookahead Decoding 与 Jacobi 迭代
- 自投机：层跳过（Self-Speculative）
- MTP 头用于投机解码（DeepSeek-V3）
- 大批次的预算竞争与动态草稿长度 ~12
### 并行生成、提前结束与复用，哪些结果还要核对
- 非自回归解码与并行生成
- 扩散式 LLM 并行解码（预览）
- 约束解码的加速与 jump-forward ~12
- 动态早退（early exit）与层跳过
- 动态稀疏激活：Deja Vu、PowerInfer
- 蒸馏出更快的架构
- 提示压缩：LLMLingua ~12
- 上下文缓存与结果缓存、语义缓存

## 9.6 分离式与分布式推理 {pace=13}
> goal: 理解 prefill / decode 分离、专家并行推理与大规模服务的系统设计。
> lab: 使用两张卡分别承担 prefill 与 decode，实现 KV 传输并比较与合并部署在 TTFT / TPOT 上的差异。
### 并行推理
- 推理中的张量并行：延迟优化 ~15
- 流水线并行用于推理的吞吐与 bubble
- 数据并行副本与负载均衡
- 专家并行推理：MoE 的 All-to-All ~20
- 大规模 EP 部署（DeepSeek 推理系统）~25
- 长上下文并行：Context Parallel / Ring Attention 推理 ~15
- 多节点推理的网络需求
### PD 分离
- prefill 与 decode 资源需求的差异 ~12
- 分离式架构：Splitwise、DistServe、Mooncake ~25
- KV 在节点间传输：RDMA、NVLink、传输调度 ~15
- 比例调节：P / D 实例数配比
- 调度与 SLO 保证
- 混合与分离的取舍
### 服务架构
- 请求路由：前缀感知路由、负载感知 ~15
- 自动扩缩容与冷启动：权重加载加速 ~15
- 多租户隔离与配额
- 优先级与抢占
- 模型版本、灰度发布与回滚
- 异构硬件调度
- 全局 KV 池化与缓存感知调度

## 9.7 模型压缩与结构化加速 {pace=12}
> goal: 理解剪枝、蒸馏、低秩与结构变换等压缩方法的收益与风险。
> lab: 用结构化剪枝（层 / 头 / 通道）压缩一个 7B 模型 30%，再用少量数据恢复训练，评估性能保留比例。
### 剪枝
- 非结构化剪枝与稀疏度
- 结构化剪枝：层、头、通道、专家 ~12
- SparseGPT 与 Wanda：一次性剪枝 ~20
- 2:4 结构化稀疏与 Tensor Core 支持 ~15
- 层剪枝与 ShortGPT：相邻层冗余
- LLM-Pruner、Sheared-LLaMA 的剪枝 + 恢复训练
- 剪枝后的恢复：蒸馏 + 继续训练 ~15
### 低秩与其他
- 权重低秩分解：SVD-LLM、ASVD
- 嵌入层 / 输出层压缩
- 词表裁剪
- 权重共享与参数复用
- 模型合并与上采样
- 稀疏 MoE 的专家合并与剪枝 ~12
- 压缩方法的组合：剪枝 + 量化 + 蒸馏
- 评估压缩模型：能力保留、校准、鲁棒性

## 9.8 服务化、成本与可靠性 {pace=11}
> goal: 能把一个模型做成稳定、可观测、成本可控的在线服务。
> lab: 为一个自部署的 7B 服务设计容量规划表：QPS、并发、GPU 数量、成本，并做压测验证。
### API 与协议
- OpenAI 兼容 API 的字段与语义
- 流式响应：SSE 的格式与断线重连
- 并发连接、超时与取消请求
- 结构化输出与函数调用的服务端支持
- 批量推理接口与离线批处理
- 异步任务队列
### 容量与成本
- 容量规划：从目标 QPS 与 SLO 反推 GPU 数 ~15
- GPU 利用率与成本曲线
- 自建 vs 调用 API 的盈亏平衡点 ~15
- 按需 / 预留 / 竞价实例的混合
- Token 价格结构：输入 / 输出 / 缓存折扣
- 批处理折扣与错峰
- 模型路由：大小模型级联 ~12
- 缓存带来的成本下降
### 可靠性与观测
- 指标：QPS、延迟分位、队列长度、GPU 利用率、KV 使用率
- 日志与链路追踪
- 健康检查与重启策略
- 限流、熔断与降级 ~12
- 容灾与多地域
- 安全：认证、鉴权、输入过滤、速率限制
- 数据隐私：日志脱敏、不落盘
- 模型与服务的灰度和回归测试

## 9.9 端侧与边缘部署 {pace=11}
> goal: 理解手机 / PC / 嵌入式设备上运行 LLM 的约束与方案。
> lab: 用 llama.cpp 在笔记本上运行 4-bit 量化的 7B / 3B 模型，测量不同量化与线程数下的 tokens/s 与内存。
### 约束与方案
- 端侧的约束：内存容量、带宽、功耗、散热 ~12
- 适合端侧的模型：0.5B–8B、Phi、Gemma、Qwen-Mini
- llama.cpp：GGUF、Metal / CUDA / Vulkan 后端 ~15
- MLX：Apple Silicon 的统一内存 ~12
- MLC-LLM、ExecuTorch、ONNX Runtime
- 手机 NPU：高通、联发科、苹果 ANE 的支持现状
- 浏览器内推理：WebGPU、WebLLM
- 投机解码与小模型协作（云端协同）
### 优化
- 端侧量化选择：Q4_K_M / Q5 / IQ 系列 ~12
- 内存映射加载与启动速度
- KV cache 在端侧的压缩
- 功耗与电量管理
- 小模型任务路由与云端回退
- 端侧隐私与离线能力
- 端侧微调（LoRA on-device）的可能性
