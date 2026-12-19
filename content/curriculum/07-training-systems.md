---
part: 7
title: 大规模训练系统
subtitle: 显存、并行、通信、内核、框架 —— 把一个模型真正塞进几千张卡里跑起来
---
## 7.1 显存与算力账本 {pace=12}
> goal: 拿到模型、序列和设备配置，能分别估算每卡显存、有效吞吐、工期与费用。
> lab: 为书店的 7B 订单设计估算器，从一次计时反推 MFU，核算八张卡能否在五十天内交卷。
> verified: 2026-12-19
> src: [ZeRO 论文](https://arxiv.org/abs/1910.02054) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [PyTorch 的显存说明](https://docs.pytorch.org/docs/stable/notes/cuda.html) · [A100 80GB 数据表](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/a100-80gb-datasheet-update-a4-nvidia-1485612-r12-web.pdf) · [PaLM 报告](https://arxiv.org/abs/2204.02311) · [Llama 3 报告表 4](https://arxiv.org/pdf/2407.21783v3) · [Roofline 模型](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/) · [PyTorch 的检查点文档](https://docs.pytorch.org/docs/stable/checkpoint.html) · [选择性重计算](https://arxiv.org/abs/2205.05198) · [ZeRO-Offload](https://arxiv.org/abs/2101.06840) · [ZeRO-Infinity](https://arxiv.org/abs/2104.07857) · [八位优化器](https://arxiv.org/abs/2110.02861) · [ActNN](https://arxiv.org/abs/2104.14129) · [2026 年的 BitSparse](https://arxiv.org/abs/2610.22256)
### 七十亿个参数要占几张卡
- 模型参数（bf16：2 字节 / 参数）
- 低精度梯度与实际存储类型
- 优化器状态：Adam 的 m、v 与 fp32 主权重（12 字节 / 参数）~12
- 混合精度下每参数 16 字节的经典账本 ~15
- 随批量、长度、宽度和层数增长的同宽激活 ~15
- 注意力激活的平方项与 FlashAttention 的分块处理
- 临时 buffer、通信 buffer 与碎片
- CUDA context 与框架开销
- 以 7B / 70B / 405B 为例的显存估算 ~15
- 推理显存：权重 + KV cache（预览）
### 八张卡，五十天够不够
- 理论峰值 FLOPs：dense / sparse、各精度
- MFU（Model FLOPs Utilization）的定义与计算 ~15
- HFU 与重计算的关系
- 训练吞吐 tokens/s/GPU
- 比较不同口径的 MFU 和工期门槛
- 训练时间估算：6ND / (GPU 数 × 峰值 × MFU) ~15
- 成本估算：GPU 小时 × 单价
- 算术强度与 memory-bound / compute-bound 判定
- Roofline 分析大模型各算子
### 怎样把第一步装进显存
- 激活重计算（gradient checkpointing）~15
- 选择性重计算（selective recomputation）
- CPU / NVMe 卸载（offload）
- 梯度累积减小微批
- 混合精度与低精度优化器状态（8-bit Adam）
- 显存碎片整理与 expandable segments
- 激活压缩与量化

## 7.2 混合精度与低精度训练 {pace=12}
> goal: 追踪一个小更新从反传到写入主权重的过程，找出舍入、缩放和累加各自可能造成的误差。
> lab: 实跑 FP32、FP16 加缩放和 BF16 的同题训练，比较计时、进程内存与留出损失。模拟 FP8 与 FP4 编码，另列 GPU 复核步骤。
> verified: 2026-12-19
> src: [混合精度训练论文](https://arxiv.org/abs/1710.03740) · [PyTorch AMP](https://docs.pytorch.org/docs/stable/amp.html) · [AMP 多步累积示例](https://docs.pytorch.org/docs/main/notes/amp_examples.html) · [FSDP 的混合精度设置](https://docs.pytorch.org/docs/stable/fsdp.html) · [FP8 格式提案](https://arxiv.org/abs/2209.05433) · [Transformer Engine 入门](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html) · [现行接口](https://docs.nvidia.com/deeplearning/transformer-engine/api/pytorch.html) · [DeepSeek-V3 技术报告第 3.3 节](https://arxiv.org/abs/2412.19437) · [FP8-LM](https://arxiv.org/abs/2310.18313) · [GeoFP8 的梯度通信研究](https://arxiv.org/abs/2607.07494) · [NVFP4 定义](https://developer.nvidia.com/nvfp4) · [Jetfire](https://arxiv.org/abs/2403.12422) · [BitNet b1.58](https://arxiv.org/abs/2402.17764) · [2B4T 报告](https://arxiv.org/abs/2504.12285) · [gpt-oss 模型卡](https://arxiv.org/abs/2508.10925) · [精度与规模的研究](https://arxiv.org/abs/2411.04330) · [2026 年的 NVFP4 配方比较](https://arxiv.org/abs/2610.24343)
### 主账记到厘，价签只印到分
- FP32 主权重 + 低精度计算 ~12
- FP16 的动态范围问题与 loss scaling ~15
- BF16：与 FP32 相同的指数范围 ~12
- autocast 按设备与算子选择精度
- softmax、归一化、损失与累加的精度检查
- 梯度累积与通信的精度选择：fp32 reduce
- 随机舍入（stochastic rounding）
- Kahan 补偿累加
### 只给八位，怎样留住小数
- E4M3 与 E5M2 的取舍 ~12
- 张量级 / 块级 / 行列级缩放 ~15
- 延迟缩放 vs 即时缩放
- Transformer Engine 的使用
- DeepSeek-V3 的细粒度 FP8 方案（1×128 tile / 128×128 block）~20
- FP8 训练中的累加精度问题
- FP8 优化器状态与激活存储
- FP8 通信
### 每个数真的只占四位吗
- MXFP8 / MXFP4 / NVFP4 微缩放格式 ~15
- INT8 训练的尝试
- 1-bit / 1.58-bit 训练（BitNet）~15
- 量化感知训练在预训练中的位置
- 低精度训练的 scaling law
- 数值监控，区分新归零、饱和越界和非有限值

## 7.3 数据并行与 ZeRO / FSDP {pace=13}
> goal: 理解数据并行如何扩展，以及 ZeRO / FSDP 如何按阶段切分状态来省显存。
> lab: 用 torch.distributed 手写一个 DDP（All-Reduce 梯度），再用 FSDP 训练一个超出单卡显存的模型并对比。
### 数据并行
- 数据并行（DP）的基本思想：模型复制、数据切分
- DDP：反向传播中的梯度 All-Reduce ~15
- 梯度分桶（bucket）与通信重叠 ~12
- 同步 BN 与 DDP 的细节
- 全局 batch 与学习率缩放
- 梯度累积与 no_sync
- DDP 的显存冗余问题
### ZeRO
- ZeRO-1：切分优化器状态 ~15
- ZeRO-2：再切分梯度（Reduce-Scatter）~15
- ZeRO-3：再切分参数（按需 All-Gather）~20
- 各阶段显存与通信量公式 ~20
- ZeRO-Offload 与 ZeRO-Infinity
- ZeRO++：量化通信与分层分区
- DeepSpeed 配置文件解读
### FSDP
- FSDP 的分片—收集—释放流程 ~15
- FSDP1 vs FSDP2（per-parameter sharding）~12
- 自动包装策略（auto wrap policy）
- 预取（prefetch）与通信计算重叠
- 混合分片 HSDP：节点内分片、节点间复制 ~15
- FSDP 与激活检查点、混合精度的配合
- FSDP 的 checkpoint 保存与加载（full / sharded）
- FSDP 与 torch.compile
- 与 TP / PP 组合：何时只用 FSDP 就够

## 7.4 张量并行 {pace=13}
> goal: 理解 Megatron 式 TP 如何在层内切分矩阵乘法并最小化通信。
> lab: 手写列并行 + 行并行 Linear，使 MLP 块只需一次 All-Reduce，并与单卡结果对齐。
### 切分原理
- 矩阵乘法的两种切分：按列、按行 ~15
- MLP 块：列并行 + 行并行，前向 1 次 All-Reduce ~20
- 注意力块：按头切分 ~15
- 嵌入层与输出层的词表并行（vocab parallel）~15
- 并行交叉熵
- f / g 算子：前向与反向的通信对偶 ~15
- TP 的通信量分析：每层 2 次前向 + 2 次反向 All-Reduce
- TP 度数通常限于单节点（NVLink）的原因
### 进阶
- 序列并行（Sequence Parallel）：切分 LayerNorm / Dropout 的激活 ~20
- All-Reduce 拆为 Reduce-Scatter + All-Gather
- 异步张量并行与通信重叠（TP overlap）~15
- 2D / 3D 张量并行（Colossal-AI）
- GQA 与 TP 的约束：KV 头数需可整除
- TP 在推理中的使用
- PyTorch DTensor 与 Tensor Parallel API ~12

## 7.5 流水线并行 {pace=13}
> goal: 理解 PP 的调度、气泡与显存权衡，并掌握 1F1B / Interleaved / ZeroBubble。
> lab: 实现一个 2 stage 的 GPipe 与 1F1B 调度模拟器，输出时间线并计算气泡率。
### 基本调度
- 按层切分模型成多个 stage ~12
- 朴素流水线与设备空闲
- GPipe：微批次与气泡 ~15
- 气泡率公式 (p−1)/m ~15
- 1F1B 调度：降低激活显存 ~20
- Interleaved 1F1B（虚拟 stage）~20
- 微批次数、stage 数的选择
- Stage 的负载均衡：嵌入层与输出头的额外负载
### 进阶
- Zero Bubble Pipeline：拆分 B 与 W ~20
- DualPipe：双向流水线与计算通信重叠 ~25
- PipeDream：权重版本与异步
- 流水线并行与激活重计算
- 跨节点的点对点通信（send / recv）
- PP 的容错与调试难点
- 异构 stage：MoE / 稠密混合的划分
- 非均匀层切分与 profile 引导

## 7.6 序列、上下文与专家并行 {pace=13}
> goal: 理解长序列训练所需的上下文并行，以及 MoE 的专家并行如何与其他并行组合。
> lab: 实现 Ring Attention 的单机多进程模拟：分块 KV 在环上传递并用在线 softmax 合并。
### 上下文并行
- 长序列训练的显存瓶颈
- 序列并行 vs 上下文并行 的区别
- Ring Attention：KV 环形传递 ~25
- Striped / Zig-zag 负载均衡（因果掩码下）~15
- DeepSpeed-Ulysses：All-to-All 切换头与序列维 ~20
- USP：统一序列并行
- Context Parallel 与 FlashAttention 的结合
- 通信量分析与适用范围
### 专家并行
- EP 的 All-to-All 分发与聚合 ~15
- 专家并行与数据并行的组合
- 通信优化：节点限制路由（DeepSeek）~15
- 分层 All-to-All
- 专家负载不均的影响
- 多维并行组合：DP × TP × PP × CP × EP
### 并行策略选择
- 并行维度的映射：节点内 TP，节点间 PP / DP ~15
- 3D / 4D / 5D 并行的设计原则
- 以 LLaMA-3 405B 并行配置为例分析 ~20
- 如何通过性能模型选择并行配置
- 自动并行：Alpa、nnScaler、Galvatron 概览
- 弹性与异构集群并行

## 7.7 通信与网络 {pace=12}
> goal: 理解 NCCL 集合通信与集群网络拓扑，并能判断通信是否成为瓶颈。
> lab: 用 nccl-tests 测量单机与多机的 all_reduce 带宽，并与理论值对比、解释差距。
### 集合通信
- Broadcast、Reduce、All-Reduce、All-Gather、Reduce-Scatter、All-to-All ~12
- Ring All-Reduce：2(N−1)/N 的通信量 ~15
- Tree / 双二叉树算法
- 通信时间模型：α–β 模型 ~15
- 带宽最优与延迟最优
- NCCL 的算法选择与环境变量
- 点对点通信
- 集合通信的重叠与流管理
### 硬件网络
- NVLink / NVSwitch 的带宽与拓扑 ~12
- PCIe 拓扑与 GPU 直连
- InfiniBand 与 RoCE
- GPUDirect RDMA
- 胖树（Fat-tree）与轨道优化（rail-optimized）拓扑 ~12
- 网络拥塞与 ECN
- 超节点（SuperPod、NVL72）的设计
- 国产互联：昇腾 HCCS 等概览
### 诊断
- nccl-tests 与带宽基准
- 通信占比分析与 profiler 时间线 ~12
- 超时与 hang 的排查
- 慢卡 / 慢链路定位
- NCCL 调试日志阅读
- 通信压缩：梯度量化、PowerSGD
- 低通信训练：DiLoCo 等分布式低通信算法 ~15

## 7.8 内核与算子优化 {pace=13}
> goal: 理解 LLM 训练中最关键的几个融合内核，并能用 Triton 写出实用算子。
> lab: 用 Triton 实现融合的 RMSNorm + 残差，并用 profiler 证明比 eager 版本快且省显存。
### FlashAttention 家族
- 标准注意力的 IO 复杂度分析 ~15
- FlashAttention-1：tiling 与重计算 ~25
- FlashAttention-2：并行度与工作划分改进 ~20
- FlashAttention-3：Hopper 的异步与 FP8 ~20
- FlashDecoding 与推理场景
- FlexAttention：可编程注意力模板 ~15
- Block-sparse Flash 与自定义掩码
### 融合算子
- 逐元素算子融合：bias + gelu、residual + norm
- 融合 RMSNorm、融合 RoPE
- 融合交叉熵（避免物化 logits）~15
- 融合优化器（fused Adam）
- 融合 SwiGLU
- 分组 GEMM 与 MoE 内核 ~15
- 量化 GEMM 内核：FP8 / INT4
- Liger Kernel 等开源融合库
### 编译器
- torch.compile：Dynamo + Inductor 流程 ~15
- 图断裂（graph break）与排查
- Triton 代码生成
- XLA 与 JAX 的编译路径
- TVM / MLIR 简介
- 编译缓存与冷启动成本
- 自动调优（autotune）

## 7.9 训练框架与实践 {pace=12}
> goal: 熟悉主流训练框架，能根据场景选型并跑通一次多机多卡训练。
> lab: 用 torchtitan 或 Megatron-LM 在 8 卡上训练一个 1B 模型，并记录吞吐、MFU 与显存。
### 框架
- Megatron-LM：TP / PP / SP / EP 的参考实现 ~15
- Megatron-Core 的模块化
- DeepSpeed：ZeRO 与 3D 并行
- PyTorch 原生：FSDP2、DTensor、torchtitan ~15
- Colossal-AI、Nanotron、GPT-NeoX
- JAX 生态：MaxText、Levanter、Pax
- Hugging Face Trainer / Accelerate 的适用边界
- LLaMA-Factory、Axolotl、Unsloth 等微调框架
- 框架选型决策树
### 数据加载
- 大规模数据的存储格式：Megatron indexed dataset、WebDataset、MosaicML streaming
- 确定性数据顺序与可恢复
- 动态 batching 与 packing 的实现 ~12
- 多进程预取与 I/O 瓶颈
- 数据混合的在线采样
- tokenize 预处理离线化
### 检查点与恢复
- 分布式 checkpoint：分片保存与重分片 ~15
- 异步 checkpoint
- 格式转换：Megatron ↔ HuggingFace ~12
- 模型权重校验与 hash
- 断点续训的完整状态：RNG、数据位置、优化器
- Checkpoint 存储成本与保留策略
### 实战
- 单机 8 卡的完整训练配置
- 多机训练的启动：torchrun、Slurm、K8s
- 环境一致性与镜像
- 性能调优的系统性流程：profile → 瓶颈 → 修复 → 回归 ~15
- 常见慢因：数据加载、同步点、小算子、通信未重叠
- 基准：与公开 MFU 报告对比
- 训练成本控制
