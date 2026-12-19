# LLM 全书写作进度

由 `python tools/book_progress.py` 从大纲和可发布正文生成。知识点数只统计已有对应正文锚点的条目。代码、资料和教学质量另行复核。

| 卷 | 章节 | 正文小节 | 对应知识点 | 下一个未写小节 |
|---|---:|---:|---:|---|
| Vol. I 数学与编程 | 7/14 | 33/57 | 316/540 | 2.1.1 语言基础 |
| Vol. II 语言与模型 | 13/28 | 41/88 | 334/728 | 4.1.1 语言学基础 |
| Vol. III 训练与对齐 | 14/33 | 48/112 | 389/861 | 6.11.1 方法论：怎么读"模型图谱" |
| Vol. IV 推理与应用 | 12/34 | 38/102 | 297/781 | 10.3.1 基础架构 |
| Vol. V 评测与实践 | 7/29 | 22/84 | 152/617 | 13.2.1 攻击 |

共 138 章，182/443 节已有正文，剩余 261 节。

## Vol. I 数学与编程

- 1.1 线性代数（6/6）　[1.1.1](../content/book/1-1/1.md) · [1.1.2](../content/book/1-1/2.md) · [1.1.3](../content/book/1-1/3.md) · [1.1.4](../content/book/1-1/4.md) · [1.1.5](../content/book/1-1/5.md) · [1.1.6](../content/book/1-1/6.md)
- 1.2 微积分与矩阵微分（5/5）　[1.2.1](../content/book/1-2/1.md) · [1.2.2](../content/book/1-2/2.md) · [1.2.3](../content/book/1-2/3.md) · [1.2.4](../content/book/1-2/4.md) · [1.2.5](../content/book/1-2/5.md)
- 1.3 概率论（6/6）　[1.3.1](../content/book/1-3/1.md) · [1.3.2](../content/book/1-3/2.md) · [1.3.3](../content/book/1-3/3.md) · [1.3.4](../content/book/1-3/4.md) · [1.3.5](../content/book/1-3/5.md) · [1.3.6](../content/book/1-3/6.md)
- 1.4 统计学与推断（5/5）　[1.4.1](../content/book/1-4/1.md) · [1.4.2](../content/book/1-4/2.md) · [1.4.3](../content/book/1-4/3.md) · [1.4.4](../content/book/1-4/4.md) · [1.4.5](../content/book/1-4/5.md)
- 1.5 信息论（4/4）　[1.5.1](../content/book/1-5/1.md) · [1.5.2](../content/book/1-5/2.md) · [1.5.3](../content/book/1-5/3.md) · [1.5.4](../content/book/1-5/4.md)
- 1.6 优化理论（4/4）　[1.6.1](../content/book/1-6/1.md) · [1.6.2](../content/book/1-6/2.md) · [1.6.3](../content/book/1-6/3.md) · [1.6.4](../content/book/1-6/4.md)
- 1.7 数值计算与浮点（3/3）　[1.7.1](../content/book/1-7/1.md) · [1.7.2](../content/book/1-7/2.md) · [1.7.3](../content/book/1-7/3.md)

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
- 5.2 自注意力机制（4/4）　[5.2.1](../content/book/5-2/1.md) · [5.2.2](../content/book/5-2/2.md) · [5.2.3](../content/book/5-2/3.md) · [5.2.4](../content/book/5-2/4.md)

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
- 7.1 显存与算力账本（3/3）　[7.1.1](../content/book/7-1/1.md) · [7.1.2](../content/book/7-1/2.md) · [7.1.3](../content/book/7-1/3.md)
- 7.2 混合精度与低精度训练（3/3）　[7.2.1](../content/book/7-2/1.md) · [7.2.2](../content/book/7-2/2.md) · [7.2.3](../content/book/7-2/3.md)
- 8.3 RLHF 全流程（6/6）　[8.3.1](../content/book/8-3/1.md) · [8.3.2](../content/book/8-3/2.md) · [8.3.3](../content/book/8-3/3.md) · [8.3.4](../content/book/8-3/4.md) · [8.3.5](../content/book/8-3/5.md) · [8.3.6](../content/book/8-3/6.md)
- 8.4 直接偏好优化 DPO 及变体（3/3）　[8.4.1](../content/book/8-4/1.md) · [8.4.2](../content/book/8-4/2.md) · [8.4.3](../content/book/8-4/3.md)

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

## Vol. V 评测与实践

- 12.1 评测基础（2/2）　[12.1.1](../content/book/12-1/1.md) · [12.1.2](../content/book/12-1/2.md)
- 12.2 基准全景（6/6）　[12.2.1](../content/book/12-2/1.md) · [12.2.2](../content/book/12-2/2.md) · [12.2.3](../content/book/12-2/3.md) · [12.2.4](../content/book/12-2/4.md) · [12.2.5](../content/book/12-2/5.md) · [12.2.6](../content/book/12-2/6.md)
- 12.3 LLM-as-Judge 与人类评估（2/2）　[12.3.1](../content/book/12-3/1.md) · [12.3.2](../content/book/12-3/2.md)
- 12.4 污染、可复现与评测工程（2/2）　[12.4.1](../content/book/12-4/1.md) · [12.4.2](../content/book/12-4/2.md)
- 12.5 能力与风险评估（2/2）　[12.5.1](../content/book/12-5/1.md) · [12.5.2](../content/book/12-5/2.md)
- 12.6 2026 评测：基准饱和与新一代 Agent 基准（5/5）　[12.6.1](../content/book/12-6/1.md) · [12.6.2](../content/book/12-6/2.md) · [12.6.3](../content/book/12-6/3.md) · [12.6.4](../content/book/12-6/4.md) · [12.6.5](../content/book/12-6/5.md)
- 13.1 幻觉与可信性（3/3）　[13.1.1](../content/book/13-1/1.md) · [13.1.2](../content/book/13-1/2.md) · [13.1.3](../content/book/13-1/3.md)
