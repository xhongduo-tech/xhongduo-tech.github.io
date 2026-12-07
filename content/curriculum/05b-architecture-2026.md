---
part: 5
title: Transformer 架构精讲
subtitle: 每个张量的 shape、每个模块的动机、每个变体的取舍 —— 到能手写一个 GPT 为止
---
## 5.10 2026 架构全景：稀疏、线性与混合注意力 {pace=13}
> goal: 能讲清 2026 年前沿开源模型在"注意力 / FFN / 残差 / 记忆"四个轴上的共同走向，并能为给定的上下文长度与硬件预算选出合适的注意力路线。
> lab: 选 3 个开源模型（建议 DeepSeek-V4、Qwen3.8、Kimi K3 或 Gemma 4），从各自 config.json 手算每层 KV 缓存字节数与 128K / 1M 上下文下的总缓存，填入同一张对比表。
> verified: 2026-12-07
> src: DeepSeek-V4 技术报告（Million-Token Context Intelligence） · Reading Open-Weight Recipes: A Lab-by-Lab Atlas of 2025–26 Model Reports（M. Z. Ma，2026-10-25 更新） · Conditional Memory via Scalable Lookup（DeepSeek Engram） · [Kimi Linear](https://arxiv.org/abs/2510.26692) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464)
### 全局趋势
- 2026 年的共识：几乎所有前沿开源主线都是稀疏 MoE，Gemma 4 同时提供稠密与 MoE 两条线
- MoE 激活比例走低：约 3%–6% 参数被激活，总参数增长快于激活参数
- 规模刻度：Kimi K3 约 2.8T 总参 / 104B 激活，Qwen3.8 约 2.4T / 95B，DeepSeek-V4-Pro 约 1.6T / 49B
- 稠密模型并未消失：仍有稠密旗舰与小模型（如 Mistral Medium 3.5 的稠密路线）
- 上下文长度从 128K 台阶式迈向 1M，长上下文成为"架构问题"而不是"数据问题"
- 架构分化的四个轴：注意力（省 KV）、FFN（稀疏与记忆）、残差（连接方式）、训练目标（MTP 等）
- 如何读 config.json：从层数、头数、KV 头数、专家数、激活专家数推出缓存与算力
- 为什么"总参 / 激活参数"必须同时报告：显存由总参决定，单 token 算力由激活参决定
### 路线一：稀疏注意力（只读重要的 KV）
- 稀疏注意力的核心问题：如何以低成本找出该读哪些 token
- DeepSeek Sparse Attention（DSA）：lightning indexer 打分 + top-k 选择（V3.2 引入）
- Lightning indexer 的结构：少量小头、低精度（FP8）计算、O(L²) 但常数极小
- DSA 的"改造式落地"：在稠密模型上先做 indexer 暖启动，再做稀疏继续训练
- GLM-5 系列采用 DSA：把稀疏注意力当成长上下文降本的标准件
- DeepSeek-V4 的 CSA（压缩稀疏注意力）：先按块压缩 KV，再在压缩后的 KV 上做 top-k 选择
- DeepSeek-V4 的 HCA（重压缩注意力）：更大的压缩比，保留全局粗粒度视野
- CSA 与 HCA 交错堆叠、再叠加滑动窗口分支：局部精读 + 稀疏检索 + 全局粗读
- DeepSeek-V4 把 KV 缓存压到稠密基线的极小比例（官方称约两个百分点量级）
- V4 的 KV 存储精度：大部分 FP8，RoPE 维度保持 BF16；indexer 使用 FP4
- MiniMax M3 回到稀疏注意力路线（MSA）：线性混合并非唯一答案
- 稀疏注意力的评估陷阱：RULER / 大海捞针好看，多跳聚合与真实长任务才见真章
### 路线二：线性 / 状态空间 + 少量全注意力的混合
- 为什么线性注意力会回潮：KV 缓存变成固定大小的状态，decode 成本与长度无关
- Gated DeltaNet 回顾：delta 规则的状态更新 + 门控衰减
- Qwen 系列的 3:1 混合：每 3 层 Gated DeltaNet 配 1 层带门控的全注意力
- Kimi Delta Attention（KDA）：更细粒度（按通道）的门控 delta 规则
- Kimi K3 的 3:1 混合：KDA 层与 Gated MLA 层按 3:1 交错，上下文 1M
- Ling 系列的更激进比例（约 7:1 的 KDA 与 MLA）
- Nemotron 系列：Mamba-2 为主、仅少量注意力层的混合 MoE
- 混合模型的代价：召回类任务偏弱、需要少量全注意力层兜底
- 混合模型的工程代价：前缀缓存要保存"状态快照"而非 KV 块，推理引擎要重新设计
- 状态快照粒度的取舍：保存间隔越密越省重算、越耗显存
- 线性层的算子：chunkwise 并行训练与 recurrent 推理的双形态
- 训练时线性层的数值稳定性：门控范围、状态精度（通常需更高精度累加）
### 路线三：滑窗 + 全局的比例设计
- 滑动窗口注意力（SWA）与全局层按固定比例交错
- 常见比例：5:1（Gemma 系列、MiMo、Inkling 等）与 3:1（部分国产模型）
- 全局层不使用 RoPE（NoPE）：让长度外推完全由全局层的内容寻址承担
- 窗口大小的选择：512 / 1024 / 4096 的缓存与质量折中
- SWA 的缓存上界：只缓存最近 W 个 token，可预先估算每请求显存
- 滑窗 + 少量 sink token：为何要保留起始 token
- 三条路线的对比表：KV 随长度的增长率、召回能力、工程复杂度
- 选型启发：长文档召回优先选稀疏，成本优先选线性混合，部署简单优先选滑窗
### 路线之外：FFN、残差与记忆
- DeepSeek Engram：以哈希 n-gram 查表实现"条件记忆"，为稀疏性增加第二个轴（计算 vs 记忆）
- n-gram embedding 表放在主机内存：用便宜的内存换参数量，推理时异步预取
- Qwen3.8-Flash 系列的 n-gram embedding 设计（以官方配置为准）
- mHC（流形约束超连接）：把残差流拓宽为多路，并约束混合矩阵保持稳定
- 超连接的动机：残差通路是"信息高速路"，加宽它比加深网络更便宜
- mHC 的约束：双随机矩阵（Sinkhorn 投影），避免多层叠加后信号爆炸或消失
- 因果编码器–解码器（V4.1-Flash 一类的设计）：prefill 与 decode 使用不同宽度的子网络
- 多 token 预测（MTP）的现状：既是训练信号，也是推测解码的草稿头
- 无辅助损失的 MoE 负载均衡（bias 更新）已成事实标准
- 细粒度专家 + 共享专家：专家数从 64 → 256 → 384+ 的演化
- 专家并行与路由：为何 top-k 小、专家多会改变通信形态（见 7.10）
- 量化感知的架构设计：为 NVFP4 / MXFP4 预留的维度对齐与缩放块
### 动手：缓存与算力的手算
- 公式回顾：MHA / GQA / MLA 每 token 每层 KV 字节数
- 线性混合模型的缓存公式：固定状态大小 + 少量全注意力层的 KV
- 稀疏注意力的算力公式：O(L·k) 与 indexer 的 O(L²) 小常数项
- 1M 上下文的显存账：单请求 KV 在 FP8 / FP4 下各占多少
- 画一张"上下文长度 vs 每 token decode 成本"的曲线，对比三条路线
