---
part: 9
title: 推理优化与部署
subtitle: 从 KV cache 到连续批处理，从量化到推测解码 —— 让模型又快又省地跑起来
---
## 9.10 2026 推理系统前沿 {pace=13}
> goal: 在十轮查店任务中区分容量、传输、计算和排队造成的延迟。按读者的首项与续写要求选择部署方式，核对模型、引擎和硬件的兼容条件。
> verified: 2026-12-26
> src: [Crossflow 的 2026 年研究](https://arxiv.org/abs/2609.27085) · [一次实际的缓存实验](https://www.lmsys.org/blog/2026-09-16-nvfp4-kv-cache) · [vLLM 的量化缓存文档](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/) · [目前的 SGLang 说明](https://docs.sglang.io/docs/advanced_features/quantized_kv_cache) · [KIVI](https://arxiv.org/abs/2402.02750) · [DeepSeek-V4 的报告](https://arxiv.org/pdf/2606.19348) · [vLLM 的一份 V4 实现](https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v4/attention.py) · [DeepSeek-V4-Flash 的配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) · [参考程序](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py) · [V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json) · [vLLM 的混合缓存管理设计](https://docs.vllm.ai/en/stable/design/hybrid_kv_cache_manager/) · [SGLang 的参数说明](https://docs.sglang.io/docs/advanced_features/server_arguments) · [SGLang 的 HiCache 说明](https://docs.sglang.io/docs/advanced_features/hicache_design) · [SGLang 的 RadixAttention](https://arxiv.org/abs/2312.07104) · [vLLM 的前缀缓存](https://docs.vllm.ai/en/stable/design/prefix_caching/) · [连接器兼容表](https://docs.vllm.ai/en/stable/features/nixl_connector_compatibility/) · [分离式部署说明](https://docs.sglang.io/docs/advanced_features/pd_disaggregation) · [vLLM 的上下文并行说明](https://docs.vllm.ai/en/stable/serving/context_parallel_deployment/) · [StreamIndex](https://arxiv.org/abs/2605.02568) · [公开的 V3/R1 服务说明](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md) · [DeepSeek 的 EPLB](https://github.com/deepseek-ai/EPLB) · [DeepEP](https://github.com/deepseek-ai/DeepEP) · [vLLM 的专家并行后端表](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/) · [vLLM 的双批重叠设计](https://docs.vllm.ai/en/stable/design/dbo/) · [NVIDIA GB200 NVL72](https://www.nvidia.com/en-us/data-center/gb200-nvl72/) · [AMD Helios](https://www.amd.com/en/products/rackscale-solutions/helios.html) · [原算法](https://arxiv.org/abs/2211.17192) · [DeepSeek-V3 报告](https://arxiv.org/abs/2412.19437) · [EAGLE-3](https://arxiv.org/abs/2503.01840) · [引擎支持表](https://docs.vllm.ai/en/stable/features/speculative_decoding/) · [一项针对 V4-Flash 的树形验证研究](https://arxiv.org/abs/2609.24698) · [LLaDA](https://arxiv.org/abs/2502.09992) · [两种格式的比较](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) · [标准一维 NVFP4](https://developer.nvidia.com/nvfp4) · [块缩放说明](https://docs.nvidia.com/cudnn/operations/BlockScaling/) · [模型导出工具](https://github.com/NVIDIA/Model-Optimizer) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [FlashMLA 的版本说明](https://github.com/deepseek-ai/FlashMLA) · [旧提交](https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7) · [引擎实际选择的注意力后端](https://docs.vllm.ai/en/stable/design/attention_backends/) · [Gated DeltaNet 论文式 8](https://arxiv.org/html/2412.06464v1) · [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention) · [DeepGEMM 文档](https://github.com/deepseek-ai/DeepGEMM) · [vLLM 的图执行设计](https://docs.vllm.ai/en/stable/design/cuda_graphs/) · [CUTLASS 的分组调度](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/grouped_scheduler.html) · [vLLM V1](https://docs.vllm.ai/en/stable/design/arch_overview/) · [TensorRT-LLM](https://nvidia.github.io/TensorRT-LLM/latest/legacy/tensorrt-backend-removal.html) · [NVIDIA Dynamo 的路由说明](https://docs.nvidia.com/dynamo/latest/knowledge-base/concepts/system-architecture/kv-aware-routing) · [llm-d](https://github.com/llm-d/llm-d) · [Kubernetes 的水平扩缩容机制](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/) · [当前 vLLM 指标表](https://docs.vllm.ai/en/stable/usage/metrics/) · [vLLM 的权重更新机制](https://docs.vllm.ai/en/stable/training/weight_updates/) · [vLLM 的混合缓存设计](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/)
> lab: 先用 CPU 模拟同一混合专家模型在 64K、256K 的 BF16、FP8 与 NVFP4 历史容量、首项和续写速度，画并发曲线，检验一次舍入对选择的影响。再按真机复测方案比对端到端任务。
### 查十家店，为什么工作量会翻八倍
- Agent 负载特征：超长且不断追加的上下文、高前缀复用、多轮工具调用、输出短
- 因此瓶颈从"decode 带宽"扩展到"KV 容量 + 前缀缓存命中率 + 预填充"
- 以"每美元有效 token"和"每并发的 SLA"替代单一吞吐指标
- 并发—吞吐曲线：不同并发下最优配置不同，需要分档调参
- 推理基准的演进：按交互性（tokens/s/用户）与吞吐的 Pareto 前沿比较
### 为一份长目录逐层算缓存
- FP8 KV 缓存回顾：数据占用减半，误差另测
- NVFP4 KV 缓存：十六个数加一把尺占九字节，在 SGLang 中给出实现与精度评估
- KV 量化的粒度：按块缩放、对 K 与 V 采用不同策略
- 对精度敏感的维度：RoPE 维度常保留高精度（如 DeepSeek-V4 的做法）
- DeepSeek-V4-Pro 相对 V3.2 在一百万位置的缓存用量：压缩注意力带来的缓存形态变化
- 稀疏注意力的 indexer 缓存：另一份需要存储与管理的"键"
- 滑窗层的缓存上界：只需常数大小，调度器要按层类型分别计量
- 混合（线性 / SSM）模型的状态缓存：按快照存储，前缀缓存的粒度与淘汰策略
- 缓存分层：HBM → 主机内存 → NVMe / 远端，按访问热度迁移
- 跨请求 KV 复用：RadixAttention / 前缀树 / 内容哈希的差别
### 把读目录和续写分给两台机器
- PD 分离（disaggregation）：预填充与解码使用不同的实例与并行度
- KV 传输：NVLink / RDMA 上的块级传输与重叠
- 长上下文预填充的并行：序列并行、分块预填充、上下文并行
- 稀疏注意力的预填充：indexer 的 O(L²) 项在百万上下文下不可忽视
- 调度：把长预填充切块，避免阻塞 decode 的尾延迟
### 十六个读者怎样用八位专家
- 为什么 批量解码能分摊 MoE 专家读取成本：专家权重读取摊销
- Wide-EP：专家分布在几十张卡，All-to-All 成为主要通信
- 专家负载均衡：热门专家复制（EPLB）与动态重分配
- DeepEP / 低延迟 dispatch-combine 内核
- 双批重叠（dual-batch overlap）：以交错执行隐藏通信
- 与 NVL72 / Helios 这类机架的拓扑对应
### 每轮先写三项草稿，能交几项
- 推测解码：接受草稿与拒绝后补抽，何时保留目标分布
- 模型自带 MTP 头作为草稿：无需额外草稿模型
- EAGLE-3 等基于特征的草稿头
- 结构化输出、代码与写作的接受率口径和验证成本
- 树形推测与批量场景下的收益递减
- 扩散式并行解码作为另一类思路（见 14.9）
### 从四位格式到实际执行的内核
- NVFP4 / MXFP4 权重与激活的推理内核（Blackwell 原生）
- 训练即量化（QAT）发布的权重：与推理引擎的格式约定
- 注意力内核：FlashAttention 系列、MLA 专用内核、稀疏注意力内核
- 线性注意力 / Gated DeltaNet 的 chunkwise 内核
- Grouped GEMM 与 MoE 融合内核
- CUDA Graph、持久化内核与小 batch 延迟优化
### 给十六位读者排到第十轮
- vLLM、SGLang、TensorRT-LLM 的当前定位与取舍
- 数据中心级编排：Dynamo、llm-d 等面向分离式部署的路由与调度层
- 路由策略：前缀感知、负载感知、SLA 感知
- 弹性与成本：自动扩缩容、抢占式实例、冷启动
- 可观测性：TTFT、TPOT、缓存命中率、专家负载直方图
- 模型热更新与灰度：RL 训练出的新权重如何安全上线

## 9.11 DeepInfer 进阶，从一条请求读到推理引擎源码 {pace=16}
> goal: 结合固定版本的代码与生产问答，解释一条多模态请求的路由、缓存恢复、专家放置和草稿核验，复核吞吐图里哪些数字经过了估算。
> lab: 用 Python 复跑上游绘图函数，改变草稿接受率，判断一个部署建议是否仍成立。再为 SM100 与昇腾分别写出可复测的最小对照。
> verified: 2026-12-20
> src: [DeepInfer 固定提交与支持清单](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md) · [生产部署问答](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md) · [离线实验与压测参数](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/README.md) · [官方绘图源码](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/examples/sweep/plot_pareto.py) · [DeepSeek Recipe](https://github.com/deepseek-ai/deepseek-recipe) · [本书的复算记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/9-11)
### 引擎跑通了，离线上服务还有几步
- DeepInfer 的版本、模型、离线入口与生产系统边界
- 从 API 消息经 DeepSeek Recipe 到词元与视觉输入
- E/P/D 三段分离与首项时延关键路径
- 三类队列分别按什么负载分配
### 一份命中记录，两种缓存
- 块缓存、滑动窗口状态与在途数据各在哪里
- 128 位置对齐和预填充末尾的保留位
- 有界重放的截断误差与代价
- 版本、权限与缓存失效的交叉测试
### 为什么预填充用小组，解码用大组
- Attention DP 与 MoE EP 怎样共用一组设备
- 路由热点、冗余专家、移动成本和 EPLB 统计窗口
- Engram 的词表分片、主存卸载与平台差异
- 异步调度的一步延迟与同步边界
### 读懂 DSpark 和一张吞吐曲线
- 连续接受概率、边际收益与变长核验
- 从压测步速到固定草稿的估计吞吐
- 复跑上游绘图函数并检查重复折算
- 从并发变化找出结论翻转的条件
### 从可复现到可上线
- 固定权重、分词器、后端与设备范围
- 批次不变、采样种子和结构化输出测试
- 比较冷启动、热前缀和恢复时的逐请求轨迹
- 对照模型正确性、时限与完整集群成本
