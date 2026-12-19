---
part: 7
title: 分布式训练与系统
subtitle: 显存、通信、并行、容错 —— 把一个模型真正放到几千张卡上训练
---
## 7.10 2026 硬件与低精度训练系统 {pace=12}
> goal: 辨别每芯片、设备与整柜的规格口径，从路由负载、读写和通信算单步时间，再核对 Ironwood 两条训练路线。
> lab: 使用在线计算器修改激活参数、行宽、分组、带宽、计算效率与重叠条件，复算书店的三笔时间，并说明为何简化 MFU 无法代替两份实测报告的 EMFU。
> verified: 2026-12-19
> src: [GB200 NVL72 的规格](https://www.nvidia.com/en-eu/data-center/gb200-nvl72/) · [GB300 NVL72 参考设计](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components) · [DGX Vera Rubin NVL72 规格](https://www.nvidia.com/en-us/data-center/dgx-vera-rubin-nvl72/) · [硬件参考架构](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware) · [AMD Helios 机架页](https://www.amd.com/en/products/rackscale-solutions/helios.html) · [MI455X 的专属规格](https://www.amd.com/en/products/accelerators/instinct/mi400/mi455x.html) · [Google Cloud 的 TPU7x 规格](https://docs.cloud.google.com/tpu/docs/tpu7x) · [Google 的训练实验](https://developers.googleblog.com/benchmarking-moe-training-on-ironwood-part-1-scaling-to-8k-chips/) · [AWS 的 Trainium3 发布说明](https://aws.amazon.com/about-aws/whats-new/2025/12/amazon-ec2-trn3-ultraservers/) · [Trn3 UltraServer 规格](https://aws.amazon.com/ec2/instance-types/trn3/) · [Micron 的 36 GB 12 层 HBM4 量产说明](https://www.micron.com/products/memory/hbm) · [液冷机房设计示例](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/data-center-design) · [UALink 规范](https://ualinkconsortium.org/specification/) · [OCP 发布的 ESUN 1.0](https://www.opencompute.org/news/the-ocp-esun-10-specification-has-been-released/) · [Pallas](https://docs.jax.dev/en/latest/pallas/) · [原版 DeepSeek-V3 报告](https://arxiv.org/abs/2412.19437) · [公开配置](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) · [12 月 2 日的第二篇](https://developers.googleblog.com/benchmarking-moe-training-on-ironwood-part-2-pursuing-peak-performance/) · [Transformer Engine 的硬件支持表](https://docs.nvidia.com/deeplearning/transformer-engine/support_matrix.html) · [低精度教程](https://docs.nvidia.com/deeplearning/transformer-engine/examples/fp8_primer.html) · [2026 年 10 月的 NVFP4 对照研究](https://arxiv.org/abs/2610.24343) · [PyTorch 2.16 的 Muon 实现](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/_muon.py) · [2026 年 11 月的 DMuon 研究](https://arxiv.org/abs/2611.07084) · [vLLM 的 NCCL 权重传输实现](https://docs.vllm.ai/en/latest/training/weight_updates/engines/nccl/) · [SGLang 的确定性推理说明](https://docs.sglang.io/docs/advanced_features/deterministic_inference)
### 一整柜，究竟能用上多少
- 从八张卡到整柜，怎样数清 scale-up 的互连范围
- GB200 和 GB300 NVL72 的容量与聚合带宽
- Vera Rubin NVL72 的 HBM4 和 NVFP4 稠密训练与稀疏推理规格
- MI455X 单颗 HBM4 与 Helios 的机架配置
- Ironwood 的 192 GiB、两个 JAX 设备与 9,216 芯片 Pod
- Trainium3 单颗 144 GB 与最多 144 颗的 UltraServer
- 如何对照云厂商自研芯片与迁移成本
- HBM 供货、良率和价格需要哪些证据
- 从标称功率到机房液冷、供电和持续用电
- 互连：NVLink、UALink、以太网 scale-up（ESUN 等）与 scale-out 的分工
- 路线图日期与实际可用时间，峰值与持续速度
### 让同一位专家多接几张单
- 为什么 NVL72 对 MoE 重要：专家并行的 All-to-All 能留在高带宽域内
- 宽专家并行如何改变每位专家的行数与算术强度
- 专家并行 vs 张量并行 vs 流水并行：在 72 卡域内重新权衡
- 细粒度专家（几百个专家）下的路由负载不均与通信抖动
- 通信与计算重叠：把 batch 拆成两半交错执行，隐藏 EP 的 All-to-All
- 分组矩阵乘（Grouped GEMM）与 Pallas / CUTLASS / Triton 内核
- 路由 top-k、容量因子与丢 token：训练与推理两种不同的取舍
### 8,192 颗 Ironwood 的两张成绩单
- 基准设定：在 Ironwood 上训练 DeepSeek-V3 级别（671B）MoE，扩展到 8192 芯片
- FSDP 与 EP 分工，先收集再归约分片
- 关键优化：批拆分调度隐藏 EP 通信、高效的 Grouped GEMM 内核
- 低精度：FP8 训练配方在 TPU 上的落地
- 分开核算两条路线的 EMFU、吞吐和简化 MFU
- 如何读这类厂商基准：模型、序列长度、批大小、精度、是否含通信的设定
### 四位训练能省哪几趟搬运
- MXFP8 与 NVFP4 的硬件原生支持（Blackwell 起）
- 微缩放（microscaling）：块级缩放因子的存储与计算开销
- NVFP4 训练的数值保护：选择性高精度层、随机舍入、Hadamard 旋转
- 低精度下的优化器状态与主权重精度
- 低精度通信：以 FP8 / FP4 做 All-to-All 与梯度归约
- FP4 训练的收益与代价：吞吐提升 vs 调参与稳定性成本
### Muon 能让各家独自更新吗
- Muon 如何取得跨分片的矩阵信息，再交还更新结果
- 少一份二阶矩与额外工作区的内存差额
- Newton–Schulz 迭代的内核优化与低精度实现
- ZeRO / FSDP 与 Muon 的兼容性问题
### 生成这条回答时用的是哪一版
- 训练与推理混部 vs 分离：权重同步、显存切换
- rollout 引擎（vLLM / SGLang）与训练框架（Megatron / FSDP）的接口
- 同一模型在训练侧与推理侧的数值不一致问题
