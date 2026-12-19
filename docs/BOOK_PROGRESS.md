# LLM 全书写作进度

由 `python tools/book_progress.py` 从大纲和可发布正文生成。知识点数只统计已有对应正文锚点的条目。代码、资料和教学质量另行复核。

| 卷 | 章节 | 正文小节 | 对应知识点 | 下一个未写小节 |
|---|---:|---:|---:|---|
| Vol. I 数学与编程 | 3/14 | 17/57 | 179/540 | 1.4.1 描述统计 |
| Vol. II 语言与模型 | 5/28 | 17/88 | 142/728 | 3.5.1 反向传播原理 |
| Vol. III 训练与对齐 | 6/33 | 20/112 | 164/861 | 6.5.1 核心超参 |
| Vol. IV 推理与应用 | 5/34 | 14/102 | 123/781 | 9.6.1 并行推理 |
| Vol. V 评测与实践 | 3/29 | 10/84 | 71/617 | 12.4.1 污染 |

共 138 章，78/443 节已有正文，剩余 365 节。

## Vol. I 数学与编程

- 1.1 线性代数（6/6）　[1.1.1](../content/book/1-1/1.md) · [1.1.2](../content/book/1-1/2.md) · [1.1.3](../content/book/1-1/3.md) · [1.1.4](../content/book/1-1/4.md) · [1.1.5](../content/book/1-1/5.md) · [1.1.6](../content/book/1-1/6.md)
- 1.2 微积分与矩阵微分（5/5）　[1.2.1](../content/book/1-2/1.md) · [1.2.2](../content/book/1-2/2.md) · [1.2.3](../content/book/1-2/3.md) · [1.2.4](../content/book/1-2/4.md) · [1.2.5](../content/book/1-2/5.md)
- 1.3 概率论（6/6）　[1.3.1](../content/book/1-3/1.md) · [1.3.2](../content/book/1-3/2.md) · [1.3.3](../content/book/1-3/3.md) · [1.3.4](../content/book/1-3/4.md) · [1.3.5](../content/book/1-3/5.md) · [1.3.6](../content/book/1-3/6.md)

## Vol. II 语言与模型

- 3.1 机器学习概论（3/3）　[3.1.1](../content/book/3-1/1.md) · [3.1.2](../content/book/3-1/2.md) · [3.1.3](../content/book/3-1/3.md)
- 3.2 经典机器学习模型（4/4）　[3.2.1](../content/book/3-2/1.md) · [3.2.2](../content/book/3-2/2.md) · [3.2.3](../content/book/3-2/3.md) · [3.2.4](../content/book/3-2/4.md)
- 3.3 评估指标与实验方法（2/2）　[3.3.1](../content/book/3-3/1.md) · [3.3.2](../content/book/3-3/2.md)
- 3.4 神经网络基础（4/4）　[3.4.1](../content/book/3-4/1.md) · [3.4.2](../content/book/3-4/2.md) · [3.4.3](../content/book/3-4/3.md) · [3.4.4](../content/book/3-4/4.md)
- 5.2 自注意力机制（4/4）　[5.2.1](../content/book/5-2/1.md) · [5.2.2](../content/book/5-2/2.md) · [5.2.3](../content/book/5-2/3.md) · [5.2.4](../content/book/5-2/4.md)

## Vol. III 训练与对齐

- 6.1 预训练范式与历史脉络（2/2）　[6.1.1](../content/book/6-1/1.md) · [6.1.2](../content/book/6-1/2.md)
- 6.2 预训练目标（2/2）　[6.2.1](../content/book/6-2/1.md) · [6.2.2](../content/book/6-2/2.md)
- 6.3 预训练数据（4/4）　[6.3.1](../content/book/6-3/1.md) · [6.3.2](../content/book/6-3/2.md) · [6.3.3](../content/book/6-3/3.md) · [6.3.4](../content/book/6-3/4.md)
- 6.4 Scaling Laws（3/3）　[6.4.1](../content/book/6-4/1.md) · [6.4.2](../content/book/6-4/2.md) · [6.4.3](../content/book/6-4/3.md)
- 8.3 RLHF 全流程（6/6）　[8.3.1](../content/book/8-3/1.md) · [8.3.2](../content/book/8-3/2.md) · [8.3.3](../content/book/8-3/3.md) · [8.3.4](../content/book/8-3/4.md) · [8.3.5](../content/book/8-3/5.md) · [8.3.6](../content/book/8-3/6.md)
- 8.4 直接偏好优化 DPO 及变体（3/3）　[8.4.1](../content/book/8-4/1.md) · [8.4.2](../content/book/8-4/2.md) · [8.4.3](../content/book/8-4/3.md)

## Vol. IV 推理与应用

- 9.1 自回归推理原理（3/3）　[9.1.1](../content/book/9-1/1.md) · [9.1.2](../content/book/9-1/2.md) · [9.1.3](../content/book/9-1/3.md)
- 9.2 KV Cache 与显存管理（3/3）　[9.2.1](../content/book/9-2/1.md) · [9.2.2](../content/book/9-2/2.md) · [9.2.3](../content/book/9-2/3.md)
- 9.3 量化（3/3）　[9.3.1](../content/book/9-3/1.md) · [9.3.2](../content/book/9-3/2.md) · [9.3.3](../content/book/9-3/3.md)
- 9.4 推理引擎（3/3）　[9.4.1](../content/book/9-4/1.md) · [9.4.2](../content/book/9-4/2.md) · [9.4.3](../content/book/9-4/3.md)
- 9.5 加速解码（2/2）　[9.5.1](../content/book/9-5/1.md) · [9.5.2](../content/book/9-5/2.md)

## Vol. V 评测与实践

- 12.1 评测基础（2/2）　[12.1.1](../content/book/12-1/1.md) · [12.1.2](../content/book/12-1/2.md)
- 12.2 基准全景（6/6）　[12.2.1](../content/book/12-2/1.md) · [12.2.2](../content/book/12-2/2.md) · [12.2.3](../content/book/12-2/3.md) · [12.2.4](../content/book/12-2/4.md) · [12.2.5](../content/book/12-2/5.md) · [12.2.6](../content/book/12-2/6.md)
- 12.3 LLM-as-Judge 与人类评估（2/2）　[12.3.1](../content/book/12-3/1.md) · [12.3.2](../content/book/12-3/2.md)
