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
> goal: 核对分店梯度怎样合并，推算分片前后的常驻状态、每步通信与展开一层时的限制。
> lab: 本地启动两个进程，手写梯度同步，再用 DDP 与 FSDP2 对照三次更新、核对分片和存档恢复。按 7B 订单另算超出单卡容量时的通信。
> verified: 2026-12-19
> src: [PyTorch 的 DDP](https://docs.pytorch.org/docs/2.16/generated/torch.nn.parallel.DistributedDataParallel.html) · [DDP 设计说明](https://docs.pytorch.org/docs/2.16/notes/ddp.html) · [SyncBatchNorm 的说明](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/nn/modules/batchnorm.py#L650) · [线性缩放规则的来由](https://arxiv.org/abs/1706.02677) · [ZeRO 论文](https://arxiv.org/abs/1910.02054) · [ZeRO-Offload](https://arxiv.org/abs/2101.06840) · [ZeRO-Infinity](https://arxiv.org/abs/2104.07857) · [ZeRO++](https://arxiv.org/abs/2306.10209) · [DeepSpeed 配置说明](https://www.deepspeed.ai/docs/config-json/) · [ZeRO 配置字段](https://deepspeed.readthedocs.io/en/latest/zero3.html) · [FSDP2 的 fully_shard](https://docs.pytorch.org/docs/2.16/distributed.fsdp.fully_shard.html) · [早期 FSDP 封装](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/distributed/fsdp/fully_sharded_data_parallel.py) · [官方教程](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) · [实现中的预取入口](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/distributed/fsdp/_fully_shard/_fully_shard.py) · [分布式检查点文档](https://docs.pytorch.org/docs/2.16/distributed/checkpoint.html) · [状态字典接口](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/distributed/checkpoint/state_dict.py) · [PyTorch 编译指南](https://docs.pytorch.org/docs/main/user_guide/torch_compiler/compile/programming_model.where_to_apply_compile.html)
### 两家店，哪份梯度写进主账
- 数据并行（DP）的基本思想：模型复制、数据切分
- 反传中的 All-Reduce 与非等长批次的权重 ~15
- 梯度分桶（bucket）与通信重叠 ~12
- 同步 BN 与 DDP 的细节
- 全局 batch 与学习率缩放
- 梯度累积与 no_sync
- DDP 的显存冗余问题
### 从平分历史到按层拼回权重
- ZeRO-1：切分优化器状态 ~15
- ZeRO-2：再切分梯度（Reduce-Scatter）~15
- ZeRO-3：再切分参数（按需 All-Gather）~20
- 各阶段模型状态和环形通信的传输量公式 ~20
- ZeRO-Offload 与 ZeRO-Infinity
- ZeRO++：量化通信与分层分区
- DeepSpeed 配置文件解读
### 打开本地分片，再从第二步恢复
- FSDP 的分片—收集—释放流程 ~15
- FSDP1 vs FSDP2（per-parameter sharding）~12
- 自动包装策略（auto wrap policy）
- 预取（prefetch）与通信计算重叠
- 混合分片 HSDP：节点内分片、节点间复制 ~15
- FSDP 与激活检查点、混合精度的配合
- 完整与分片存档，重放第三步核对更新
- FSDP 与 torch.compile
- 与 TP / PP 组合：何时只用 FSDP 就够

## 7.4 张量并行 {pace=13}
> goal: 根据切口判断应该拼接还是相加，让切开的权重在层与层之间衔接，核对完整前向和反向。
> lab: 把同一组两层权重交给两个进程，手写列并行加行并行，再用 PyTorch TP 接口复核四种数值误差。
> verified: 2026-12-19
> src: [PyTorch 词表并行损失](https://docs.pytorch.org/docs/2.16/distributed/tensor.parallel.html) · [Megatron-LM](https://arxiv.org/abs/1909.08053) · [Megatron Core 并行策略指南](https://docs.nvidia.com/megatron/parallelism-guide) · [序列并行](https://arxiv.org/abs/2205.05198) · [异步张量并行的实现讨论](https://discuss.pytorch.org/t/distributed-w-torchtitan-introducing-async-tensor-parallelism-in-pytorch/209487) · [二维说明](https://colossalai.org/docs/features/2D_tensor_parallel/) · [三维说明](https://colossalai.org/docs/features/3D_tensor_parallel/) · [vLLM 的配置实现](https://docs.vllm.ai/en/v0.16.0/api/vllm/config/) · [PyTorch 张量并行接口](https://docs.pytorch.org/tutorials/intermediate/TP_tutorial.html)
### 在表的中间剪一刀
- 矩阵乘法的两种切分：按列、按行 ~15
- MLP 块：列并行 + 行并行，前向 1 次 All-Reduce ~20
- 注意力块：按头切分 ~15
- 嵌入层与输出层的词表并行（vocab parallel）~15
- 并行交叉熵
- f / g 算子：前向与反向的通信对偶 ~15
- 经典布局下每块两次前向、两次反向的 All-Reduce
- 为什么优先把频繁通信的组放在机内
### 沿位置分工，核对两份梯度
- 序列并行（Sequence Parallel）：切分 LayerNorm / Dropout 的激活 ~20
- All-Reduce 拆为 Reduce-Scatter + All-Gather
- 异步张量并行与通信重叠（TP overlap）~15
- 二维和三维切分的算法与实现支持范围
- GQA 中查询头整分与键值头复制的条件
- TP 在推理中的使用
- PyTorch DTensor 与 Tensor Parallel API ~12

## 7.5 流水线并行 {pace=13}
> goal: 把前向与反向排进时间线，区分实际空闲比例和相对理想工时的开销，用信息依赖评估不同排班。
> lab: 实现 GPipe 与同步 1F1B 模拟器，逐拍核对两段四叠的空档和激活保留量，再用两类订单寻找切分点。
> verified: 2026-12-19
> src: [GPipe](https://arxiv.org/abs/1811.06965) · [交错式 1F1B](https://arxiv.org/abs/2104.04473) · [PyTorch 2.16 调度实现](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/distributed/pipelining/schedules.py) · [Zero Bubble Pipeline](https://arxiv.org/abs/2401.10241) · [PyTorch 的流水线接口](https://docs.pytorch.org/docs/2.16/distributed/pipelining.html) · [DeepSeek-V3 报告](https://arxiv.org/abs/2412.19437) · [公开的 DualPipe 调度示例](https://github.com/deepseek-ai/DualPipe) · [PipeDream](https://arxiv.org/abs/1806.03377) · [后续的 PipeDream-2BW 研究](https://arxiv.org/abs/2006.09503) · [可控激活内存的排班研究](https://arxiv.org/abs/2405.15362) · [PyTorch 点对点通信说明](https://docs.pytorch.org/docs/2.16/distributed.html) · [官方流水线入门](https://docs.pytorch.org/tutorials/intermediate/pipelining_tutorial.html) · [2026 年的 DFLOP 研究](https://arxiv.org/abs/2603.25120)
### 怎样让两段工序一起开工
- 按层切分模型成多个 stage ~12
- 朴素流水线与设备空闲
- GPipe：微批次与气泡 ~15
- 区分相对理想工时的开销 (p−1)/m 和实际空闲比例 (p−1)/(m+p−1) ~15
- 同步 1F1B 与未完成反向的微批数 ~20
- Interleaved 1F1B（虚拟 stage）~20
- 微批次数、stage 数的选择
- Stage 的负载均衡：嵌入层与输出头的额外负载
### 一份反馈能否分两次交
- Zero Bubble Pipeline 分开安排输入和权重的梯度 ~20
- DualPipe：双向流水线与计算通信重叠 ~25
- PipeDream：权重版本与异步
- 流水线并行与激活重计算
- 跨节点的点对点通信（send / recv）
- PP 的容错与调试难点
- 异构 stage：MoE / 稠密混合的划分
- 非均匀层切分与 profile 引导

## 7.6 序列、上下文与专家并行 {pace=13}
> goal: 将长文和专家分别交给不同设备，核对因果注意力结果和派发次序，再读真实训练表选择设备分组。
> lab: 三个本地进程轮流传递键和值，在线合并每块结果。比较两种排布的误差、负载和发送量，复算 Llama 3 405B 训练配置。
> verified: 2026-12-19
> src: [Megatron Core 的上下文并行说明](https://docs.nvidia.com/megatron/parallelism-guide/context-parallel) · [Ring Attention](https://arxiv.org/abs/2310.01889) · [条带式分配](https://arxiv.org/abs/2311.09431) · [DeepSpeed-Ulysses](https://arxiv.org/abs/2309.14509) · [USP 统一序列并行](https://arxiv.org/abs/2405.07719) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [2026-12-17 提交的上下文并行研究](https://arxiv.org/abs/2612.28227) · [DeepSeek-V3 报告](https://arxiv.org/abs/2412.19437) · [DeepEP 的派发与合并实现](https://github.com/deepseek-ai/DeepEP) · [Megatron Core 的 MoE 并行配置](https://docs.nvidia.com/megatron/moe) · [Llama 3 报告表 4 与图 5](https://arxiv.org/pdf/2407.21783v3) · [Alpa](https://arxiv.org/abs/2201.12023) · [Galvatron](https://arxiv.org/abs/2211.13878) · [nnScaler](https://github.com/microsoft/nnscaler) · [torchrun 的弹性启动文档](https://docs.pytorch.org/docs/2.16/distributed/elastic/run.html) · [2026 年 Arachne 的研究](https://arxiv.org/abs/2609.34244)
### 让目录转一圈，算对第四格
- 长序列训练的显存瓶颈
- 序列并行和上下文并行分别拆了什么
- Ring Attention：KV 环形传递 ~25
- 条带与折返排布的因果掩码工作量
- DeepSpeed-Ulysses：All-to-All 切换头与序列维 ~20
- USP 将头交换与环形传递组合起来
- Context Parallel 与 FlashAttention 的结合
- 通信量分析与适用范围
### 送出十六份任务，收回八张卡
- EP 的 All-to-All 分发与聚合 ~15
- 专家并行与数据并行的组合
- 通信优化：节点限制路由（DeepSeek）~15
- 分层 All-to-All
- 专家负载不均的影响
- DP、TP、PP、CP 和 EP 能否直接相乘
### 一万六千张卡怎样分工
- 把高频交换和跨段传递映射到不同链路 ~15
- 3D / 4D / 5D 并行的设计原则
- 复算 Llama 3 405B 的三组公开配置 ~20
- 如何通过性能模型选择并行配置
- Alpa、nnScaler 与 Galvatron 的编译和搜索思路
- 弹性与异构集群并行

## 7.7 通信与网络 {pace=12}
> goal: 从四家分店的收发记录算出环形求和代价，辨别链路容量、启动等待和数据迟到。
> lab: 在 CPU 上用两进程与四进程复测整表、分块两种求和。具备 CUDA 资源时，固定总进程数，用 nccl-tests 比较单机与跨机时间、算法带宽和最忙出口。
> verified: 2026-12-26
> src: [NCCL 集合通信图解](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) · [NCCL 双二叉树设计](https://developer.nvidia.com/blog/massively-scale-deep-learning-training-nccl-2-4/) · [NCCL 环境变量](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html) · [2026 年 12 月的 NCCL 2.32.7 说明](https://docs.nvidia.com/deeplearning/nccl/release-notes/rel_2-32-7.html) · [PyTorch 分布式接口](https://docs.pytorch.org/docs/2.16/distributed.html) · [NCCL 流语义](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/streams.html) · [GB200 NVL72 规格表](https://www.nvidia.com/en-eu/data-center/gb200-nvl72/) · [这一代的架构资料](https://resources.nvidia.com/en-us-blackwell-architecture) · [nvidia-smi 拓扑命令](https://docs.nvidia.com/deploy/nvidia-smi/) · [GPUDirect RDMA 开发指南](https://docs.nvidia.com/cuda/gpudirect-rdma/) · [RoCE 拥塞通知流程](https://docs.nvidia.com/networking-ethernet-software/cumulus-linux-41/Network-Solutions/RDMA-over-Converged-Ethernet-RoCE/) · [DGX GB200 的 SuperPOD 参考架构](https://docs.nvidia.com/dgx-superpod/reference-architecture-scalable-infrastructure-gb200/latest/dgx-superpod-components.html) · [昇腾 HCCL 说明](https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC2/developmentguide/hccl/hcclug/hcclug_000001.html) · [nccl-tests 指标约定](https://github.com/NVIDIA/nccl-tests/blob/master/doc/PERFORMANCE.md) · [nccl-tests 说明](https://github.com/NVIDIA/nccl-tests) · [Nsight Systems 时间线](https://docs.nvidia.com/nsight-systems/UserGuide/) · [NCCL 故障排查指南](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting.html) · [QSGD](https://arxiv.org/abs/1610.02132) · [PowerSGD](https://arxiv.org/abs/1905.13727) · [DiLoCo](https://arxiv.org/abs/2311.08105) · [华为 Atlas 900 A3 的灵衢与机柜规格](https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod)
### 每家究竟要把多少发给谁
- Broadcast、Reduce、All-Reduce、All-Gather、Reduce-Scatter、All-to-All ~12
- Ring All-Reduce：2(N−1)/N 的通信量 ~15
- Tree / 双二叉树算法
- 通信时间模型：α–β 模型 ~15
- 带宽最优与延迟最优
- NCCL 的算法选择与环境变量
- 点对点通信
- 集合通信的重叠与流管理
### 沿一列梯度走到另一台机器
- NVLink / NVSwitch 的带宽与拓扑 ~12
- PCIe 拓扑与 GPU 直连
- InfiniBand 与 RoCE
- GPUDirect RDMA
- 胖树（Fat-tree）与轨道优化（rail-optimized）拓扑 ~12
- 网络拥塞与 ECN
- 区分 NVL72 的高速互连域与 SuperPOD 集群网络
- 昇腾 HCCL 与 HCCS 各自承担什么
### 更新在等谁
- 本机 Gloo 对照与 nccl-tests 的两种带宽口径
- 通信占比分析与 profiler 时间线 ~12
- 超时与 hang 的排查
- 慢卡 / 慢链路定位
- NCCL 调试日志阅读
- 通信压缩：梯度量化、PowerSGD
- 低通信训练：DiLoCo 等分布式低通信算法 ~15

## 7.8 内核与算子优化 {pace=13}
> goal: 判断分块、融合与编译能省掉什么中间量，分开验证输出、速度和内存。
> lab: 在 CPU 上核对分块注意力、分块交叉熵、专家矩阵与残差归一化，再实测整图捕获。具备 CUDA 资源时，复测 Triton 内核与即时执行的数值、稳态时间和活跃分配峰值。
> verified: 2026-12-19
> src: [FlashAttention 初版](https://arxiv.org/abs/2205.14135) · [FlashAttention-2](https://arxiv.org/abs/2307.08691) · [FlashAttention-3](https://arxiv.org/abs/2407.08608) · [2026 年的 FlashAttention-4](https://arxiv.org/abs/2603.05451) · [Flash-Decoding](https://pytorch.org/blog/flash-decoding/) · [PyTorch 2.16 的 FlexAttention](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html) · [Cut Cross-Entropy](https://arxiv.org/abs/2411.09009) · [PyTorch Adam 接口](https://docs.pytorch.org/docs/2.16/generated/torch.optim.Adam.html) · [CUTLASS 分组调度说明](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/grouped_scheduler.html) · [Liger Kernel](https://arxiv.org/abs/2410.10989) · [PyTorch 2.16 的 torch.compile](https://docs.pytorch.org/docs/2.16/generated/torch.compile.html) · [图断裂排查文档](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/compile/programming_model.graph_breaks_index.html) · [Triton 的归一化教程](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html) · [平方根倒数 rsqrt](https://triton-lang.org/main/python-api/generated/triton.language.rsqrt.html) · [JAX 的分阶段编译说明](https://docs.jax.dev/en/latest/aot.html) · [Apache TVM 的 Relax](https://tvm.apache.org/docs/deep_dive/relax/index.html) · [MLIR 的语言说明](https://mlir.llvm.org/docs/LangRef/) · [重新编译排查指南](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/compile/programming_model.recompilation.html) · [Triton 自动调优接口](https://triton-lang.org/main/python-api/generated/triton.autotune.html)
### 同一个答案，能少写几张表
- 标准注意力的 IO 复杂度分析 ~15
- FlashAttention-1：tiling 与重计算 ~25
- FlashAttention-2：并行度与工作划分改进 ~20
- 从 FlashAttention-3 的 Hopper 异步与 FP8 到 FlashAttention-4 的 Blackwell 流水 ~20
- FlashDecoding 与推理场景
- FlexAttention：可编程注意力模板 ~15
- Block-sparse Flash 与自定义掩码
### 两个操作合在一起，哪些数还得留
- 逐元素算子融合：bias + gelu、residual + norm
- 融合 RMSNorm、融合 RoPE
- 把输出线性层和交叉熵放在一起，避免物化完整 logits
- 融合优化器（fused Adam）
- 融合 SwiGLU
- 分组 GEMM 与 MoE 内核 ~15
- 量化 GEMM 内核：FP8 / INT4
- Liger Kernel 等开源融合库
### 从一段函数到设备上的程序
- torch.compile：Dynamo + Inductor 流程 ~15
- 图断裂（graph break）与排查
- 从 Triton 代码生成到逐行写出双输出内核
- XLA 与 JAX 的编译路径
- TVM / MLIR 简介
- 编译缓存与冷启动成本
- 自动调优与数值、延迟、峰值分开验收

## 7.9 训练框架与实践 {pace=12}
> goal: 按任务选择框架，核对数据位置、分布式存档和有效吞吐，解释改进是否真的缩短训练时间。
> lab: 实跑两进程 FSDP2 借还订单实验，从第四步重启并逐项核对四条分支。具备八张匹配 GPU 时，用固定源码与书店 1B 配方复测四十步，区分单卡吞吐、MFU、峰值显存与全程成本。
> verified: 2026-12-26
> src: [NVIDIA 的 Megatron-LM](https://github.com/NVIDIA/Megatron-LM) · [并行策略指南](https://docs.nvidia.com/megatron/parallelism-guide) · [Megatron Core](https://docs.nvidia.com/megatron-core/developer-guide/latest/) · [流水线教程](https://www.deepspeed.ai/tutorials/pipeline/) · [TorchTitan](https://github.com/pytorch/torchtitan) · [Colossal-AI](https://github.com/hpcaitech/ColossalAI) · [Nanotron](https://github.com/huggingface/nanotron) · [GPT-NeoX](https://github.com/EleutherAI/gpt-neox) · [MaxText](https://github.com/AI-Hypercomputer/maxtext) · [Levanter](https://github.com/marin-community/levanter) · [Pax](https://github.com/google/paxml) · [Transformers Trainer](https://huggingface.co/docs/transformers/main_classes/trainer) · [Accelerate](https://huggingface.co/docs/accelerate/en/index) · [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory) · [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) · [Unsloth](https://github.com/unslothai/unsloth) · [Megatron 的 IndexedDataset](https://docs.nvidia.com/megatron/nightly/api-guide/core/datasets) · [WebDataset](https://github.com/webdataset/webdataset) · [MosaicML Streaming 的 MDS](https://docs.mosaicml.com/projects/streaming/en/latest/getting_started/main_concepts.html) · [分片洗牌](https://docs.mosaicml.com/projects/streaming/en/latest/dataset_configuration/shuffling.html) · [PyTorch DataLoader](https://docs.pytorch.org/docs/2.16/utils/data.html) · [PyTorch Distributed Checkpoint](https://docs.pytorch.org/docs/2.16/distributed/checkpoint.html) · [Megatron Bridge 的参数映射](https://docs.nvidia.com/nemo/megatron-bridge/latest/apidocs/bridge/bridge.models.conversion.param_mapping.html) · [TorchTitan 源码版本](https://github.com/pytorch/torchtitan/tree/429b33b9fac14323c097771dfaa0ab11d246e1b7) · [Llama 3 结构定义](https://github.com/pytorch/torchtitan/blob/429b33b9fac14323c097771dfaa0ab11d246e1b7/torchtitan/models/llama3/flavors.py) · [训练配方文件](https://github.com/pytorch/torchtitan/blob/429b33b9fac14323c097771dfaa0ab11d246e1b7/torchtitan_recipes/models/llama3.py) · [该版本安装说明](https://github.com/pytorch/torchtitan/blob/429b33b9fac14323c097771dfaa0ab11d246e1b7/README.md) · [官方命令行说明](https://huggingface.co/docs/huggingface_hub/guides/cli) · [torchrun](https://docs.pytorch.org/docs/2.16/distributed/elastic/run.html) · [srun](https://slurm.schedmd.com/srun.html) · [Kubeflow Trainer](https://github.com/kubeflow/trainer) · [TorchTitan 团队的 H100 报告表 1](https://github.com/pytorch/torchtitan/blob/429b33b9fac14323c097771dfaa0ab11d246e1b7/docs/benchmarks/llama3_h100_202412_torchtitan.md) · [本次固定版本的指标实现](https://github.com/pytorch/torchtitan/blob/429b33b9fac14323c097771dfaa0ab11d246e1b7/torchtitan/observability/metrics.py) · [训练循环](https://github.com/pytorch/torchtitan/blob/429b33b9fac14323c097771dfaa0ab11d246e1b7/torchtitan/trainer.py) · [PyTorch 2.16 的保存实现](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/distributed/checkpoint/state_dict_saver.py#L191-L220) · [torchrun 的重启约定](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/distributed/run.py#L328-L339)
### 书店该把哪些工作交给框架
- 从 Megatron-LM 的 TP、PP、SP、EP 和 DP 算独立输入数 ~15
- Megatron-Core 的模块化
- DeepSpeed：ZeRO 与 3D 并行
- PyTorch 原生：FSDP2、DTensor、torchtitan ~15
- Colossal-AI、Nanotron、GPT-NeoX
- JAX 生态：MaxText、Levanter、Pax
- Hugging Face Trainer / Accelerate 的适用边界
- LLaMA-Factory、Axolotl、Unsloth 等微调框架
- 框架选型决策树
### 两家各读两张单，为何目标数不同
- 大规模数据的存储格式：Megatron indexed dataset、WebDataset、MosaicML streaming
- 复现数据顺序，恢复到下一张未训练的单
- 动态配批、拼接边界与全局有效目标分母 ~12
- 多进程预取与 I/O 瓶颈
- 数据混合的在线采样
- tokenize 预处理离线化
### 怎样证明接班人真的接着训练
- 分布式 checkpoint：分片保存与重分片 ~15
- 异步 checkpoint
- 格式转换：Megatron ↔ HuggingFace ~12
- 按文件清单与摘要检查权重和本地状态
- 断点续训的完整状态：RNG、数据位置、优化器
- Checkpoint 存储成本与保留策略
### 把八卡四十步写成可复测的试验
- 单机八卡 TorchTitan 1B 结构、预算与短训配方
- 多机训练的启动：torchrun、Slurm、K8s
- 环境一致性与镜像
- 用时间线定位等待，单独修改一个条件再复测质量与速度 ~15
- 常见慢因：数据加载、同步点、小算子、通信未重叠
- 复算官方 8B 八卡基准与 MFU 的分母，区分试验规模
- 训练成本控制
