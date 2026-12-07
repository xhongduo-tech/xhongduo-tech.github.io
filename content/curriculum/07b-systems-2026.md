---
part: 7
title: 分布式训练与系统
subtitle: 显存、通信、并行、容错 —— 把一个模型真正放到几千张卡上训练
---
## 7.10 2026 硬件与低精度训练系统 {pace=12}
> goal: 能比较 2026 年主流加速器与机架的关键指标（HBM、低精度算力、scale-up 域大小），并据此推断 MoE 训练与推理的瓶颈位置。
> lab: 写一个"算力—带宽—通信"小计算器：输入模型总参 / 激活参数 / 专家数 / 并行配置与芯片规格，输出每步计算时间、All-to-All 时间与预计 MFU，并与 Ironwood 公开基准对照。
> verified: 2026-12-07
> src: Benchmarking MoE Training on Ironwood, Part 1: Scaling to 8K Chips（Google Developers Blog，2026-11-30） · The Compute Market v3.1（2026-09） · Hardware outlook, December 2026（K. Pham） · NVIDIA / AMD / AWS 官方规格
### 加速器与机架的新格局
- 趋势：产品从"单芯片"变成"机架级系统"，scale-up 域从 8 卡扩到 72 卡甚至上千卡
- NVIDIA Blackwell：GB200 / GB300 NVL72，72 GPU 共享 NVLink 域，已成为 2026 年主力部署
- NVIDIA Vera Rubin NVL72：HBM4（单卡约 288GB）、NVFP4 峰值算力大幅提升，2026 下半年起出货
- AMD Instinct MI455X 与 Helios 机架：HBM4（约 432GB / 卡）、面向 FP4/FP8 的 72 卡机架
- Google TPU Ironwood：单芯片 192GB HBM、约 7.4TB/s 带宽、FP8 峰值约 4.6 PFLOPS，9216 芯片超节点
- AWS Trainium3：144GB HBM3e、约 2.5 PFLOPS FP8，144 芯片 UltraServer
- 定制与自研芯片的扩张：云厂商自研加速器占比上升
- 内存成为瓶颈：HBM 产能、HBM4 良率与价格影响整个行业
- 液冷与供电：机架功耗进入 130–250 kW 区间，数据中心设计成为约束
- 互连：NVLink、UALink、以太网 scale-up（ESUN 等）与 scale-out 的分工
- 硬件路线图的节奏：约每年一代，注意"规格书峰值"与"可持续算力"的差距
### scale-up 域与 MoE 并行
- 为什么 NVL72 对 MoE 重要：专家并行的 All-to-All 能留在高带宽域内
- 宽专家并行（Wide-EP）：专家分散到几十张卡，提高每卡 batch 以提升算术强度
- 专家并行 vs 张量并行 vs 流水并行：在 72 卡域内重新权衡
- 细粒度专家（几百个专家）下的路由负载不均与通信抖动
- 通信与计算重叠：把 batch 拆成两半交错执行，隐藏 EP 的 All-to-All
- 分组矩阵乘（Grouped GEMM）与 Pallas / CUTLASS / Triton 内核
- 路由 top-k、容量因子与丢 token：训练与推理两种不同的取舍
### Ironwood 上的 MoE 训练案例
- 基准设定：在 Ironwood 上训练 DeepSeek-V3 级别（671B）MoE，扩展到 8192 芯片
- 并行策略：FSDP + EP（专家并行）+ 数据并行的组合
- 关键优化：批拆分调度隐藏 EP 通信、高效的 Grouped GEMM 内核
- 低精度：FP8 训练配方在 TPU 上的落地
- 报告的指标：MFU / 有效算力利用率随芯片数扩展的曲线
- 如何读这类厂商基准：模型、序列长度、批大小、精度、是否含通信的设定
### 4 位训练系统
- MXFP8 与 NVFP4 的硬件原生支持（Blackwell 起）
- 微缩放（microscaling）：块级缩放因子的存储与计算开销
- NVFP4 训练的数值保护：选择性高精度层、随机舍入、Hadamard 旋转
- 低精度下的优化器状态与主权重精度
- 低精度通信：以 FP8 / FP4 做 All-to-All 与梯度归约
- FP4 训练的收益与代价：吞吐提升 vs 调参与稳定性成本
### 优化器的系统实现
- Muon 的通信模式：需要对分片矩阵做聚合—正交化—散射
- 优化器状态内存：Muon 相比 Adam 少一份二阶矩，省显存
- Newton–Schulz 迭代的内核优化与低精度实现
- ZeRO / FSDP 与 Muon 的兼容性问题
### 异步 RL 的系统需求（预告 8.11）
- 训练与推理混部 vs 分离：权重同步、显存切换
- rollout 引擎（vLLM / SGLang）与训练框架（Megatron / FSDP）的接口
- 同一模型在训练侧与推理侧的数值不一致问题
