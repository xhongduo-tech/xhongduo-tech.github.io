---
part: 9
title: 推理优化与部署
subtitle: 从 KV cache 到连续批处理，从量化到推测解码 —— 让模型又快又省地跑起来
---
## 9.10 2026 推理系统前沿 {pace=13}
> goal: 能解释 2026 年长上下文 / agent 负载下的推理系统新特征（FP4 KV、混合模型缓存、宽专家并行、PD 分离、推测解码），并能为给定负载设计部署方案。
> lab: 在 SGLang 或 vLLM 上部署一个 MoE 模型，对比 BF16 / FP8 / NVFP4 的 KV 缓存在 64K 与 256K 上下文下的吞吐、首 token 延迟与精度，并画出并发—吞吐曲线。
> verified: 2026-12-07
> src: Accelerating Long-Context and Agentic Inference with NVFP4 KV Cache（LMSYS Org） · DeepSeek-V4 技术报告 · Benchmarking MoE Training on Ironwood（Google） · vLLM / SGLang 发布说明
### 负载在变：长上下文与 agent
- Agent 负载特征：超长且不断追加的上下文、高前缀复用、多轮工具调用、输出短
- 因此瓶颈从"decode 带宽"扩展到"KV 容量 + 前缀缓存命中率 + 预填充"
- 以"每美元有效 token"和"每并发的 SLA"替代单一吞吐指标
- 并发—吞吐曲线：不同并发下最优配置不同，需要分档调参
- 推理基准的演进：按交互性（tokens/s/用户）与吞吐的 Pareto 前沿比较
### KV 缓存的低精度与压缩
- FP8 KV 缓存回顾：精度基本无损、容量减半
- NVFP4 KV 缓存：容量再减半，在 SGLang 中给出实现与精度评估
- KV 量化的粒度：按块缩放、对 K 与 V 采用不同策略
- 对精度敏感的维度：RoPE 维度常保留高精度（如 DeepSeek-V4 的做法）
- DeepSeek-V4 把 KV 压缩到稠密基线的极小比例：压缩注意力带来的缓存形态变化
- 稀疏注意力的 indexer 缓存：另一份需要存储与管理的"键"
- 滑窗层的缓存上界：只需常数大小，调度器要按层类型分别计量
- 混合（线性 / SSM）模型的状态缓存：按快照存储，前缀缓存的粒度与淘汰策略
- 缓存分层：HBM → 主机内存 → NVMe / 远端，按访问热度迁移
- 跨请求 KV 复用：RadixAttention / 前缀树 / 内容哈希的差别
### 预填充与解码的拆分
- PD 分离（disaggregation）：预填充与解码使用不同的实例与并行度
- KV 传输：NVLink / RDMA 上的块级传输与重叠
- 长上下文预填充的并行：序列并行、分块预填充、上下文并行
- 稀疏注意力的预填充：indexer 的 O(L²) 项在百万上下文下不可忽视
- 调度：把长预填充切块，避免阻塞 decode 的尾延迟
### MoE 推理：宽专家并行
- 为什么 MoE decode 需要大 batch 才能高效：专家权重读取摊销
- Wide-EP：专家分布在几十张卡，All-to-All 成为主要通信
- 专家负载均衡：热门专家复制（EPLB）与动态重分配
- DeepEP / 低延迟 dispatch-combine 内核
- 双批重叠（dual-batch overlap）：以交错执行隐藏通信
- 与 NVL72 / Helios 这类机架的拓扑对应
### 推测解码与 MTP
- 推测解码回顾：草稿 + 验证，保持输出分布不变
- 模型自带 MTP 头作为草稿：无需额外草稿模型
- EAGLE-3 等基于特征的草稿头
- 接受率随任务而变：代码 / 结构化输出高，开放写作低
- 树形推测与批量场景下的收益递减
- 扩散式并行解码作为另一类思路（见 14.9）
### 量化与内核
- NVFP4 / MXFP4 权重与激活的推理内核（Blackwell 原生）
- 训练即量化（QAT）发布的权重：与推理引擎的格式约定
- 注意力内核：FlashAttention 系列、MLA 专用内核、稀疏注意力内核
- 线性注意力 / Gated DeltaNet 的 chunkwise 内核
- Grouped GEMM 与 MoE 融合内核
- CUDA Graph、持久化内核与小 batch 延迟优化
### 服务栈与编排
- vLLM、SGLang、TensorRT-LLM 的当前定位与取舍
- 数据中心级编排：Dynamo、llm-d 等面向分离式部署的路由与调度层
- 路由策略：前缀感知、负载感知、SLA 感知
- 弹性与成本：自动扩缩容、抢占式实例、冷启动
- 可观测性：TTFT、TPOT、缓存命中率、专家负载直方图
- 模型热更新与灰度：RL 训练出的新权重如何安全上线
