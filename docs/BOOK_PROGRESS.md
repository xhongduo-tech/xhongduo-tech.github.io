# LLM 全书写作进度

由 `python tools/book_progress.py` 从大纲和可发布正文生成。知识点数只统计已有对应正文锚点的条目。代码、资料和教学质量另行复核。

| 卷 | 章节 | 正文小节 | 对应知识点 | 下一个未写小节 |
|---|---:|---:|---:|---|
| Vol. I 数学与编程 | 14/14 | 57/57 | 540/540 | 已成文 |
| Vol. II 语言与模型 | 28/28 | 88/88 | 728/728 | 已成文 |
| Vol. III 训练与对齐 | 29/33 | 97/112 | 761/861 | 8.9.1 对话与风格 |
| Vol. IV 推理与应用 | 28/34 | 86/102 | 671/781 | 11.5.1 视频生成 |
| Vol. V 评测与实践 | 16/29 | 46/84 | 366/617 | 14.3.1 方法 |

共 138 章，374/443 节已有正文，剩余 69 节。

## Vol. I 数学与编程

- 1.1 线性代数（6/6）　[1.1.1](../content/book/1-1/1.md) · [1.1.2](../content/book/1-1/2.md) · [1.1.3](../content/book/1-1/3.md) · [1.1.4](../content/book/1-1/4.md) · [1.1.5](../content/book/1-1/5.md) · [1.1.6](../content/book/1-1/6.md)
- 1.2 微积分与矩阵微分（5/5）　[1.2.1](../content/book/1-2/1.md) · [1.2.2](../content/book/1-2/2.md) · [1.2.3](../content/book/1-2/3.md) · [1.2.4](../content/book/1-2/4.md) · [1.2.5](../content/book/1-2/5.md)
- 1.3 概率论（6/6）　[1.3.1](../content/book/1-3/1.md) · [1.3.2](../content/book/1-3/2.md) · [1.3.3](../content/book/1-3/3.md) · [1.3.4](../content/book/1-3/4.md) · [1.3.5](../content/book/1-3/5.md) · [1.3.6](../content/book/1-3/6.md)
- 1.4 统计学与推断（5/5）　[1.4.1](../content/book/1-4/1.md) · [1.4.2](../content/book/1-4/2.md) · [1.4.3](../content/book/1-4/3.md) · [1.4.4](../content/book/1-4/4.md) · [1.4.5](../content/book/1-4/5.md)
- 1.5 信息论（4/4）　[1.5.1](../content/book/1-5/1.md) · [1.5.2](../content/book/1-5/2.md) · [1.5.3](../content/book/1-5/3.md) · [1.5.4](../content/book/1-5/4.md)
- 1.6 优化理论（4/4）　[1.6.1](../content/book/1-6/1.md) · [1.6.2](../content/book/1-6/2.md) · [1.6.3](../content/book/1-6/3.md) · [1.6.4](../content/book/1-6/4.md)
- 1.7 数值计算与浮点（3/3）　[1.7.1](../content/book/1-7/1.md) · [1.7.2](../content/book/1-7/2.md) · [1.7.3](../content/book/1-7/3.md)
- 2.1 Python 核心与进阶（5/5）　[2.1.1](../content/book/2-1/1.md) · [2.1.2](../content/book/2-1/2.md) · [2.1.3](../content/book/2-1/3.md) · [2.1.4](../content/book/2-1/4.md) · [2.1.5](../content/book/2-1/5.md)
- 2.2 Linux、Shell 与系统基础（4/4）　[2.2.1](../content/book/2-2/1.md) · [2.2.2](../content/book/2-2/2.md) · [2.2.3](../content/book/2-2/3.md) · [2.2.4](../content/book/2-2/4.md)
- 2.3 网络与分布式系统基础（3/3）　[2.3.1](../content/book/2-3/1.md) · [2.3.2](../content/book/2-3/2.md) · [2.3.3](../content/book/2-3/3.md)
- 2.4 数据结构与算法（面向 LLM 工程）（2/2）　[2.4.1](../content/book/2-4/1.md) · [2.4.2](../content/book/2-4/2.md)
- 2.5 NumPy 与科学计算（3/3）　[2.5.1](../content/book/2-5/1.md) · [2.5.2](../content/book/2-5/2.md) · [2.5.3](../content/book/2-5/3.md)
- 2.6 PyTorch 核心（4/4）　[2.6.1](../content/book/2-6/1.md) · [2.6.2](../content/book/2-6/2.md) · [2.6.3](../content/book/2-6/3.md) · [2.6.4](../content/book/2-6/4.md)
- 2.7 GPU 与 CUDA 入门（3/3）　[2.7.1](../content/book/2-7/1.md) · [2.7.2](../content/book/2-7/2.md) · [2.7.3](../content/book/2-7/3.md)

## Vol. II 语言与模型

- 3.1 机器学习概论（3/3）　[3.1.1](../content/book/3-1/1.md) · [3.1.2](../content/book/3-1/2.md) · [3.1.3](../content/book/3-1/3.md)
- 3.2 经典机器学习模型（4/4）　[3.2.1](../content/book/3-2/1.md) · [3.2.2](../content/book/3-2/2.md) · [3.2.3](../content/book/3-2/3.md) · [3.2.4](../content/book/3-2/4.md)
- 3.3 评估指标与实验方法（2/2）　[3.3.1](../content/book/3-3/1.md) · [3.3.2](../content/book/3-3/2.md)
- 3.4 神经网络基础（4/4）　[3.4.1](../content/book/3-4/1.md) · [3.4.2](../content/book/3-4/2.md) · [3.4.3](../content/book/3-4/3.md) · [3.4.4](../content/book/3-4/4.md)
- 3.5 反向传播（3/3）　[3.5.1](../content/book/3-5/1.md) · [3.5.2](../content/book/3-5/2.md) · [3.5.3](../content/book/3-5/3.md)
- 3.6 优化器与训练技巧（3/3）　[3.6.1](../content/book/3-6/1.md) · [3.6.2](../content/book/3-6/2.md) · [3.6.3](../content/book/3-6/3.md)
- 3.7 正则化与归一化（2/2）　[3.7.1](../content/book/3-7/1.md) · [3.7.2](../content/book/3-7/2.md)
- 3.8 卷积神经网络（3/3）　[3.8.1](../content/book/3-8/1.md) · [3.8.2](../content/book/3-8/2.md) · [3.8.3](../content/book/3-8/3.md)
- 3.9 循环神经网络（2/2）　[3.9.1](../content/book/3-9/1.md) · [3.9.2](../content/book/3-9/2.md)
- 3.10 生成模型基础（4/4）　[3.10.1](../content/book/3-10/1.md) · [3.10.2](../content/book/3-10/2.md) · [3.10.3](../content/book/3-10/3.md) · [3.10.4](../content/book/3-10/4.md)
- 3.11 表征学习与自监督（3/3）　[3.11.1](../content/book/3-11/1.md) · [3.11.2](../content/book/3-11/2.md) · [3.11.3](../content/book/3-11/3.md)
- 3.12 强化学习基础（4/4）　[3.12.1](../content/book/3-12/1.md) · [3.12.2](../content/book/3-12/2.md) · [3.12.3](../content/book/3-12/3.md) · [3.12.4](../content/book/3-12/4.md)
- 4.1 语言与文本处理（3/3）　[4.1.1](../content/book/4-1/1.md) · [4.1.2](../content/book/4-1/2.md) · [4.1.3](../content/book/4-1/3.md)
- 4.2 分词与 Tokenization（3/3）　[4.2.1](../content/book/4-2/1.md) · [4.2.2](../content/book/4-2/2.md) · [4.2.3](../content/book/4-2/3.md)
- 4.3 词向量与嵌入（3/3）　[4.3.1](../content/book/4-3/1.md) · [4.3.2](../content/book/4-3/2.md) · [4.3.3](../content/book/4-3/3.md)
- 4.4 传统语言模型（2/2）　[4.4.1](../content/book/4-4/1.md) · [4.4.2](../content/book/4-4/2.md)
- 4.5 序列到序列与注意力（3/3）　[4.5.1](../content/book/4-5/1.md) · [4.5.2](../content/book/4-5/2.md) · [4.5.3](../content/book/4-5/3.md)
- 4.6 NLP 任务评估（1/1）　[4.6.1](../content/book/4-6/1.md)
- 5.1 整体架构（3/3）　[5.1.1](../content/book/5-1/1.md) · [5.1.2](../content/book/5-1/2.md) · [5.1.3](../content/book/5-1/3.md)
- 5.2 自注意力机制（4/4）　[5.2.1](../content/book/5-2/1.md) · [5.2.2](../content/book/5-2/2.md) · [5.2.3](../content/book/5-2/3.md) · [5.2.4](../content/book/5-2/4.md)
- 5.3 位置编码（4/4）　[5.3.1](../content/book/5-3/1.md) · [5.3.2](../content/book/5-3/2.md) · [5.3.3](../content/book/5-3/3.md) · [5.3.4](../content/book/5-3/4.md)
- 5.4 前馈网络与激活（3/3）　[5.4.1](../content/book/5-4/1.md) · [5.4.2](../content/book/5-4/2.md) · [5.4.3](../content/book/5-4/3.md)
- 5.5 归一化与残差结构（3/3）　[5.5.1](../content/book/5-5/1.md) · [5.5.2](../content/book/5-5/2.md) · [5.5.3](../content/book/5-5/3.md)
- 5.6 输入输出层与解码（3/3）　[5.6.1](../content/book/5-6/1.md) · [5.6.2](../content/book/5-6/2.md) · [5.6.3](../content/book/5-6/3.md)
- 5.7 注意力变体与高效注意力（4/4）　[5.7.1](../content/book/5-7/1.md) · [5.7.2](../content/book/5-7/2.md) · [5.7.3](../content/book/5-7/3.md) · [5.7.4](../content/book/5-7/4.md)
- 5.8 手写 Transformer：从零到 GPT（4/4）　[5.8.1](../content/book/5-8/1.md) · [5.8.2](../content/book/5-8/2.md) · [5.8.3](../content/book/5-8/3.md) · [5.8.4](../content/book/5-8/4.md)
- 5.9 经典架构变体速览（2/2）　[5.9.1](../content/book/5-9/1.md) · [5.9.2](../content/book/5-9/2.md)
- 5.10 2026 架构全景：稀疏、线性与混合注意力（6/6）　[5.10.1](../content/book/5-10/1.md) · [5.10.2](../content/book/5-10/2.md) · [5.10.3](../content/book/5-10/3.md) · [5.10.4](../content/book/5-10/4.md) · [5.10.5](../content/book/5-10/5.md) · [5.10.6](../content/book/5-10/6.md)

## Vol. III 训练与对齐

- 6.1 预训练范式与历史脉络（2/2）　[6.1.1](../content/book/6-1/1.md) · [6.1.2](../content/book/6-1/2.md)
- 6.2 预训练目标（2/2）　[6.2.1](../content/book/6-2/1.md) · [6.2.2](../content/book/6-2/2.md)
- 6.3 预训练数据（4/4）　[6.3.1](../content/book/6-3/1.md) · [6.3.2](../content/book/6-3/2.md) · [6.3.3](../content/book/6-3/3.md) · [6.3.4](../content/book/6-3/4.md)
- 6.4 Scaling Laws（3/3）　[6.4.1](../content/book/6-4/1.md) · [6.4.2](../content/book/6-4/2.md) · [6.4.3](../content/book/6-4/3.md)
- 6.5 训练配方与超参数（3/3）　[6.5.1](../content/book/6-5/1.md) · [6.5.2](../content/book/6-5/2.md) · [6.5.3](../content/book/6-5/3.md)
- 6.6 训练稳定性与故障（3/3）　[6.6.1](../content/book/6-6/1.md) · [6.6.2](../content/book/6-6/2.md) · [6.6.3](../content/book/6-6/3.md)
- 6.7 混合专家模型 MoE（3/3）　[6.7.1](../content/book/6-7/1.md) · [6.7.2](../content/book/6-7/2.md) · [6.7.3](../content/book/6-7/3.md)
- 6.8 代表模型解剖（4/4）　[6.8.1](../content/book/6-8/1.md) · [6.8.2](../content/book/6-8/2.md) · [6.8.3](../content/book/6-8/3.md) · [6.8.4](../content/book/6-8/4.md)
- 6.9 小模型、蒸馏与高效预训练（3/3）　[6.9.1](../content/book/6-9/1.md) · [6.9.2](../content/book/6-9/2.md) · [6.9.3](../content/book/6-9/3.md)
- 6.10 2026 预训练与中期训练配方（6/6）　[6.10.1](../content/book/6-10/1.md) · [6.10.2](../content/book/6-10/2.md) · [6.10.3](../content/book/6-10/3.md) · [6.10.4](../content/book/6-10/4.md) · [6.10.5](../content/book/6-10/5.md) · [6.10.6](../content/book/6-10/6.md)
- 6.11 2026 模型图谱：谁在做什么（4/4）　[6.11.1](../content/book/6-11/1.md) · [6.11.2](../content/book/6-11/2.md) · [6.11.3](../content/book/6-11/3.md) · [6.11.4](../content/book/6-11/4.md)
- 7.1 显存与算力账本（3/3）　[7.1.1](../content/book/7-1/1.md) · [7.1.2](../content/book/7-1/2.md) · [7.1.3](../content/book/7-1/3.md)
- 7.2 混合精度与低精度训练（3/3）　[7.2.1](../content/book/7-2/1.md) · [7.2.2](../content/book/7-2/2.md) · [7.2.3](../content/book/7-2/3.md)
- 7.3 数据并行与 ZeRO / FSDP（3/3）　[7.3.1](../content/book/7-3/1.md) · [7.3.2](../content/book/7-3/2.md) · [7.3.3](../content/book/7-3/3.md)
- 7.4 张量并行（2/2）　[7.4.1](../content/book/7-4/1.md) · [7.4.2](../content/book/7-4/2.md)
- 7.5 流水线并行（2/2）　[7.5.1](../content/book/7-5/1.md) · [7.5.2](../content/book/7-5/2.md)
- 7.6 序列、上下文与专家并行（3/3）　[7.6.1](../content/book/7-6/1.md) · [7.6.2](../content/book/7-6/2.md) · [7.6.3](../content/book/7-6/3.md)
- 7.7 通信与网络（3/3）　[7.7.1](../content/book/7-7/1.md) · [7.7.2](../content/book/7-7/2.md) · [7.7.3](../content/book/7-7/3.md)
- 7.8 内核与算子优化（3/3）　[7.8.1](../content/book/7-8/1.md) · [7.8.2](../content/book/7-8/2.md) · [7.8.3](../content/book/7-8/3.md)
- 7.9 训练框架与实践（4/4）　[7.9.1](../content/book/7-9/1.md) · [7.9.2](../content/book/7-9/2.md) · [7.9.3](../content/book/7-9/3.md) · [7.9.4](../content/book/7-9/4.md)
- 7.10 2026 硬件与低精度训练系统（6/6）　[7.10.1](../content/book/7-10/1.md) · [7.10.2](../content/book/7-10/2.md) · [7.10.3](../content/book/7-10/3.md) · [7.10.4](../content/book/7-10/4.md) · [7.10.5](../content/book/7-10/5.md) · [7.10.6](../content/book/7-10/6.md)
- 8.1 监督微调 SFT（3/3）　[8.1.1](../content/book/8-1/1.md) · [8.1.2](../content/book/8-1/2.md) · [8.1.3](../content/book/8-1/3.md)
- 8.2 参数高效微调 PEFT（4/4）　[8.2.1](../content/book/8-2/1.md) · [8.2.2](../content/book/8-2/2.md) · [8.2.3](../content/book/8-2/3.md) · [8.2.4](../content/book/8-2/4.md)
- 8.3 RLHF 全流程（6/6）　[8.3.1](../content/book/8-3/1.md) · [8.3.2](../content/book/8-3/2.md) · [8.3.3](../content/book/8-3/3.md) · [8.3.4](../content/book/8-3/4.md) · [8.3.5](../content/book/8-3/5.md) · [8.3.6](../content/book/8-3/6.md)
- 8.4 直接偏好优化 DPO 及变体（3/3）　[8.4.1](../content/book/8-4/1.md) · [8.4.2](../content/book/8-4/2.md) · [8.4.3](../content/book/8-4/3.md)
- 8.5 强化学习算法在 LLM 中的应用（3/3）　[8.5.1](../content/book/8-5/1.md) · [8.5.2](../content/book/8-5/2.md) · [8.5.3](../content/book/8-5/3.md)
- 8.6 推理模型与 RLVR（3/3）　[8.6.1](../content/book/8-6/1.md) · [8.6.2](../content/book/8-6/2.md) · [8.6.3](../content/book/8-6/3.md)
- 8.7 奖励模型与过程监督（3/3）　[8.7.1](../content/book/8-7/1.md) · [8.7.2](../content/book/8-7/2.md) · [8.7.3](../content/book/8-7/3.md)
- 8.8 合成数据与蒸馏（3/3）　[8.8.1](../content/book/8-8/1.md) · [8.8.2](../content/book/8-8/2.md) · [8.8.3](../content/book/8-8/3.md)

## Vol. IV 推理与应用

- 9.1 自回归推理原理（3/3）　[9.1.1](../content/book/9-1/1.md) · [9.1.2](../content/book/9-1/2.md) · [9.1.3](../content/book/9-1/3.md)
- 9.2 KV Cache 与显存管理（3/3）　[9.2.1](../content/book/9-2/1.md) · [9.2.2](../content/book/9-2/2.md) · [9.2.3](../content/book/9-2/3.md)
- 9.3 量化（3/3）　[9.3.1](../content/book/9-3/1.md) · [9.3.2](../content/book/9-3/2.md) · [9.3.3](../content/book/9-3/3.md)
- 9.4 推理引擎（3/3）　[9.4.1](../content/book/9-4/1.md) · [9.4.2](../content/book/9-4/2.md) · [9.4.3](../content/book/9-4/3.md)
- 9.5 加速解码（2/2）　[9.5.1](../content/book/9-5/1.md) · [9.5.2](../content/book/9-5/2.md)
- 9.6 分离式与分布式推理（3/3）　[9.6.1](../content/book/9-6/1.md) · [9.6.2](../content/book/9-6/2.md) · [9.6.3](../content/book/9-6/3.md)
- 9.7 模型压缩与结构化加速（2/2）　[9.7.1](../content/book/9-7/1.md) · [9.7.2](../content/book/9-7/2.md)
- 9.8 服务化、成本与可靠性（3/3）　[9.8.1](../content/book/9-8/1.md) · [9.8.2](../content/book/9-8/2.md) · [9.8.3](../content/book/9-8/3.md)
- 9.9 端侧与边缘部署（2/2）　[9.9.1](../content/book/9-9/1.md) · [9.9.2](../content/book/9-9/2.md)
- 9.10 2026 推理系统前沿（7/7）　[9.10.1](../content/book/9-10/1.md) · [9.10.2](../content/book/9-10/2.md) · [9.10.3](../content/book/9-10/3.md) · [9.10.4](../content/book/9-10/4.md) · [9.10.5](../content/book/9-10/5.md) · [9.10.6](../content/book/9-10/6.md) · [9.10.7](../content/book/9-10/7.md)
- 10.1 提示工程（4/4）　[10.1.1](../content/book/10-1/1.md) · [10.1.2](../content/book/10-1/2.md) · [10.1.3](../content/book/10-1/3.md) · [10.1.4](../content/book/10-1/4.md)
- 10.2 结构化输出与工具调用（3/3）　[10.2.1](../content/book/10-2/1.md) · [10.2.2](../content/book/10-2/2.md) · [10.2.3](../content/book/10-2/3.md)
- 10.3 检索增强生成 RAG（5/5）　[10.3.1](../content/book/10-3/1.md) · [10.3.2](../content/book/10-3/2.md) · [10.3.3](../content/book/10-3/3.md) · [10.3.4](../content/book/10-3/4.md) · [10.3.5](../content/book/10-3/5.md)
- 10.4 嵌入模型与向量数据库（3/3）　[10.4.1](../content/book/10-4/1.md) · [10.4.2](../content/book/10-4/2.md) · [10.4.3](../content/book/10-4/3.md)
- 10.5 智能体 Agent（5/5）　[10.5.1](../content/book/10-5/1.md) · [10.5.2](../content/book/10-5/2.md) · [10.5.3](../content/book/10-5/3.md) · [10.5.4](../content/book/10-5/4.md) · [10.5.5](../content/book/10-5/5.md)
- 10.6 工具协议与 Agent 生态（2/2）　[10.6.1](../content/book/10-6/1.md) · [10.6.2](../content/book/10-6/2.md)
- 10.7 记忆与上下文工程（3/3）　[10.7.1](../content/book/10-7/1.md) · [10.7.2](../content/book/10-7/2.md) · [10.7.3](../content/book/10-7/3.md)
- 10.8 多智能体与工作流编排（2/2）　[10.8.1](../content/book/10-8/1.md) · [10.8.2](../content/book/10-8/2.md)
- 10.9 代码模型与编程 Agent（2/2）　[10.9.1](../content/book/10-9/1.md) · [10.9.2](../content/book/10-9/2.md)
- 10.10 应用开发栈与最佳实践（2/2）　[10.10.1](../content/book/10-10/1.md) · [10.10.2](../content/book/10-10/2.md)
- 10.11 典型场景与行业应用（2/2）　[10.11.1](../content/book/10-11/1.md) · [10.11.2](../content/book/10-11/2.md)
- 10.12 Agent 标准与生态（2026）（4/4）　[10.12.1](../content/book/10-12/1.md) · [10.12.2](../content/book/10-12/2.md) · [10.12.3](../content/book/10-12/3.md) · [10.12.4](../content/book/10-12/4.md)
- 10.13 Harness 工程与长程 Agent（5/5）　[10.13.1](../content/book/10-13/1.md) · [10.13.2](../content/book/10-13/2.md) · [10.13.3](../content/book/10-13/3.md) · [10.13.4](../content/book/10-13/4.md) · [10.13.5](../content/book/10-13/5.md)
- 10.14 检索增强的 2026 实践（4/4）　[10.14.1](../content/book/10-14/1.md) · [10.14.2](../content/book/10-14/2.md) · [10.14.3](../content/book/10-14/3.md) · [10.14.4](../content/book/10-14/4.md)
- 11.1 视觉编码与 ViT（2/2）　[11.1.1](../content/book/11-1/1.md) · [11.1.2](../content/book/11-1/2.md)
- 11.2 对比学习与图文对齐（1/1）　[11.2.1](../content/book/11-2/1.md)
- 11.3 视觉语言大模型 VLM（3/3）　[11.3.1](../content/book/11-3/1.md) · [11.3.2](../content/book/11-3/2.md) · [11.3.3](../content/book/11-3/3.md)
- 11.4 扩散模型与图像生成（3/3）　[11.4.1](../content/book/11-4/1.md) · [11.4.2](../content/book/11-4/2.md) · [11.4.3](../content/book/11-4/3.md)

## Vol. V 评测与实践

- 12.1 评测基础（2/2）　[12.1.1](../content/book/12-1/1.md) · [12.1.2](../content/book/12-1/2.md)
- 12.2 基准全景（6/6）　[12.2.1](../content/book/12-2/1.md) · [12.2.2](../content/book/12-2/2.md) · [12.2.3](../content/book/12-2/3.md) · [12.2.4](../content/book/12-2/4.md) · [12.2.5](../content/book/12-2/5.md) · [12.2.6](../content/book/12-2/6.md)
- 12.3 LLM-as-Judge 与人类评估（2/2）　[12.3.1](../content/book/12-3/1.md) · [12.3.2](../content/book/12-3/2.md)
- 12.4 污染、可复现与评测工程（2/2）　[12.4.1](../content/book/12-4/1.md) · [12.4.2](../content/book/12-4/2.md)
- 12.5 能力与风险评估（2/2）　[12.5.1](../content/book/12-5/1.md) · [12.5.2](../content/book/12-5/2.md)
- 12.6 2026 评测：基准饱和与新一代 Agent 基准（5/5）　[12.6.1](../content/book/12-6/1.md) · [12.6.2](../content/book/12-6/2.md) · [12.6.3](../content/book/12-6/3.md) · [12.6.4](../content/book/12-6/4.md) · [12.6.5](../content/book/12-6/5.md)
- 13.1 幻觉与可信性（3/3）　[13.1.1](../content/book/13-1/1.md) · [13.1.2](../content/book/13-1/2.md) · [13.1.3](../content/book/13-1/3.md)
- 13.2 越狱、提示注入与安全防御（2/2）　[13.2.1](../content/book/13-2/1.md) · [13.2.2](../content/book/13-2/2.md)
- 13.3 对齐理论与方法（3/3）　[13.3.1](../content/book/13-3/1.md) · [13.3.2](../content/book/13-3/2.md) · [13.3.3](../content/book/13-3/3.md)
- 13.4 机制可解释性（4/4）　[13.4.1](../content/book/13-4/1.md) · [13.4.2](../content/book/13-4/2.md) · [13.4.3](../content/book/13-4/3.md) · [13.4.4](../content/book/13-4/4.md)
- 13.5 隐私、版权与记忆（2/2）　[13.5.1](../content/book/13-5/1.md) · [13.5.2](../content/book/13-5/2.md)
- 13.6 偏见、公平与社会影响（2/2）　[13.6.1](../content/book/13-6/1.md) · [13.6.2](../content/book/13-6/2.md)
- 13.7 治理、合规与标准（2/2）　[13.7.1](../content/book/13-7/1.md) · [13.7.2](../content/book/13-7/2.md)
- 13.8 2026 Agent 安全与治理落地（4/4）　[13.8.1](../content/book/13-8/1.md) · [13.8.2](../content/book/13-8/2.md) · [13.8.3](../content/book/13-8/3.md) · [13.8.4](../content/book/13-8/4.md)
- 14.1 长上下文建模（2/2）　[14.1.1](../content/book/14-1/1.md) · [14.1.2](../content/book/14-1/2.md)
- 14.2 状态空间模型、线性注意力与混合架构（3/3）　[14.2.1](../content/book/14-2/1.md) · [14.2.2](../content/book/14-2/2.md) · [14.2.3](../content/book/14-2/3.md)
