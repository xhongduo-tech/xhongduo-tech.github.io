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

## 7.11 拆开 AI 服务器，读懂华为昇腾与英伟达的系统架构 {pace=14}
> goal: 给一份专家派单画出数据路径，区分单机、托盘、机柜、超节点和集群，按最忙的设备与最窄的通路判断摆法。
> lab: 让 64 个进程各发 1 GB，先按八台八卡机算跨机字节，再换成一个高速域。提交两种最小验证实验和一个会改变选择的故障。
> verified: 2026-12-26
> src: [DGX B200 系统手册](https://docs.nvidia.com/dgx/dgxb200-user-guide/introduction-to-dgxb200.html) · [GB300 NVL72 参考架构](https://docs.nvidia.com/reference-architectures/nvl72-ai-factory/components) · [Vera Rubin 系统硬件](https://docs.nvidia.com/reference-architectures/vera-rubin-nvl72-ai-factory/system-hardware) · [华为 Atlas 800T A3](https://e.huawei.com/cn/products/computing/ascend/atlas-800t-a3) · [Atlas 900 A3 SuperPoD](https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod) · [Atlas 950 展示配置](https://www.huawei.com/cn/news/2026/7/atlas-950-superpod) · [昇腾 950PR 与 950DT 的设计取向](https://www.huawei.com/cn/news/2025/9/hc-xu-keynote-speech) · [Peerium 与灵衢](https://www.huawei.com/cn/news/2026/9/new-computing-architecture-peerium) · [NCCL 拓扑排查](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/troubleshooting/gpu_troubleshooting.html) · [HCCL 通信库](https://www.hiascend.com/doc_center/source/zh/canncommercial/80RC2/developmentguide/hccl/hcclug/hcclug_000001.html) · [DeepInfer 平台支持](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/README.md) · [DeepInfer 部署问答](https://github.com/deepseek-ai/DeepInfer/blob/cdd32f0ce5827ccdb817745d961d27c5353ec61e/doc/inference_deployment_qa.md) · [torchft](https://github.com/meta-pytorch/torchft)
### 打开机箱，一行数据要走哪条路
- 主机 CPU、系统内存、本地 NVMe 与加速器各管什么
- HBM、PCIe、卡间直连和远端网络怎样分辨
- 网卡、DPU、带外管理与存储流量
- 从位速率到一次单向搬运的时间下界
### 英伟达从 DGX B200 到 NVL72
- DGX B200 的八颗 GPU、两颗 CPU 和两颗 NVLink 交换芯片
- GB300 计算托盘、交换托盘与整柜 NVLink 域
- Vera Rubin 的主板、超级芯片与 NVLink-C2C
- 分清机柜内外的网络和可用设备数
### 华为从 Atlas 800T A3 到超节点
- 鲲鹏与昇腾分工，分辨总线口和 RoCE 网络口
- Atlas 900 A3 的计算柜、总线设备柜与逻辑超节点
- Atlas 950 与灵衢的统一编址、局部性和同步
- 昇腾 950PR 与 950DT 的设计取向和软件支持
### 让六十四位专家换座位
- 根据路由矩阵统计离机字节和最忙的出口
- 均匀派单、热点、过订阅与跨域流量
- 在同一条时间线上区别串行、重叠和回传
- 改变专家的放置与副本后重新算账
### 给训练与推理集群做一次验收
- 从训练框架到通信库再到硬件拓扑的核对顺序
- 单机与多机对照、NUMA 亲和性和存储争用
- 故障域、冗余、功率和有效处理量
- 带着同一份验收表迁移到另一套硬件
