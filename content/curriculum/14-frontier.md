---
part: 14
title: 前沿专题
subtitle: 长上下文、状态空间模型、测试时扩展、扩散语言模型、持续学习、AI for Science 与研究方法
---
## 14.1 长上下文建模 {pace=13}
> goal: 理解长上下文的训练、评测与瓶颈，知道「声称的窗口」与「有效窗口」的差别。
> lab: 用 RULER 风格任务（多针检索、变量追踪、聚合）测量一个模型的有效上下文长度，并画出性能随长度衰减曲线。
### 技术
- 长上下文的价值与成本：二次复杂度与 KV 显存 ~12
- 位置编码外推与持续预训练：PI / NTK / YaRN / base 调整 ~15
- 分阶段长度扩展：短上下文主训练 + 长上下文少量训练 ~15
- 长文数据：自然长文 vs 拼接 vs 合成 ~15
- 长上下文的注意力：滑窗 + 全局混合 ~12
- 稀疏注意力用于长上下文：NSA、MoBA、DSA ~20
- 上下文并行训练与推理 ~15
- KV cache 压缩与检索：Quest、InfiniGen、RetrievalAttention ~15
- 分块 / 递归记忆：Transformer-XL、Memorizing Transformer、Infini-attention
- 循环 / 压缩 token：Gist、AutoCompressor、Activation Beacon
- 百万 token 模型：Gemini、LLaMA-4 Scout、MiniMax-01、Qwen-Long ~12
### 评测与现象
- Needle-in-a-Haystack 的局限
- RULER：多维度的长上下文能力 ~15
- 迷失在中间（Lost in the Middle）~12
- 长上下文 vs RAG：何时选哪个 ~12
- 长文本推理与多跳：LongBench v2、HELMET ~12
- 长输出生成：LongWriter
- 上下文长度的实际可用度与「有效上下文」
- 注意力 sink 与长上下文的稳定性
- 长上下文指令跟随的退化

## 14.2 状态空间模型、线性注意力与混合架构 {pace=14}
> goal: 理解 Mamba 等次二次架构的原理、优势与局限，以及混合架构为什么成为现实路线。
> lab: 实现一个简化的选择性 SSM（selective scan）层，在合成的 associative recall 任务上与 Transformer 对比，观察召回能力差异。
### SSM
- 连续状态空间模型与离散化（ZOH）~20
- S4：结构化状态空间与 HiPPO 初始化 ~20
- SSM 的两种视图：循环与卷积 ~15
- Mamba：选择性（输入相关）SSM ~25
- 硬件感知的并行扫描（parallel scan）~20
- Mamba-2 与结构化状态空间对偶（SSD）~25
- SSM 与线性注意力的统一视角 ~20
- 状态大小与记忆容量：为何召回较弱 ~15
### 线性循环与新型序列层
- RWKV：线性 RNN 的复兴 ~15
- RetNet：保留机制
- GLA、HGRN、Based
- DeltaNet 与 Gated DeltaNet：delta rule 更新 ~25
- TTT（Test-Time Training）层：把隐状态当作在线学习的模型 ~20
- Titans、Atlas：神经长期记忆 ~15
- xLSTM：扩展的 LSTM
- 线性注意力的内核与分块训练（chunkwise）~15
### 混合架构
- 混合动机：SSM 的效率 + 注意力的精确召回 ~12
- Jamba：Mamba + Attention + MoE ~12
- Zamba、Samba、Hymba、Nemotron-H
- Qwen3-Next、MiniMax-M1：线性 + 全注意力交错 ~15
- 混合比例的选择与消融
- 混合模型的推理系统支持：状态缓存
- 与 Transformer 的对比：训练效率、长上下文、质量 ~12
- 蒸馏 Transformer 到线性 / 混合架构：LoLCATs、MambaInLlama

## 14.3 测试时计算与推理扩展 {pace=13}
> goal: 理解「用推理算力换智能」的各种方式，能分析成本—效果曲线。
> lab: 在数学题上比较 best-of-n、多数投票、PRM 引导搜索与长思维链，在相同总 token 预算下画出准确率曲线。
### 方法
- 测试时计算 scaling：与预训练 scaling 的互补 ~15
- 并行采样：Best-of-N、多数投票（自一致性）~12
- 验证器引导：ORM / PRM 重排 ~12
- 序列修订：自我修正的有效性与局限
- 搜索：Beam、MCTS、Tree of Thoughts 在 LLM 上的使用 ~15
- 长思维链：串行扩展思考长度 ~15
- 预算强制（s1）：用「Wait」延长思考 ~12
- 计算最优的测试时分配：按题目难度自适应 ~15
- 并行思考与聚合：Parallel-R1、Self-Consistency 的变体
- 隐式推理：连续潜空间推理（Coconut）~15
- 循环深度模型：以迭代换深度（Huginn、Looped Transformer）~15
### 分析
- pass@k 与 maj@k 的关系
- 推理 scaling 曲线的形状与饱和
- 推理成本：token、延迟与价格
- 推理预算控制与「思考努力」档位
- 小模型 + 多算力 vs 大模型 + 少算力 ~12
- 蒸馏推理能力的有效性与边界
- 过度思考与不必要的长推理 ~12
- 思维链可见性：展示、摘要与隐藏的取舍
- 隐式推理的可监控性风险

## 14.4 扩散语言模型与非自回归生成 {pace=13}
> goal: 理解离散扩散与掩码扩散语言模型，评估其作为自回归模型替代的潜力。
> lab: 实现一个小型掩码扩散语言模型（MDLM 风格）：随机掩码训练 + 迭代去掩码采样，与同尺寸自回归模型对比生成质量与速度。
### 离散扩散
- 为什么想要非自回归：并行解码、可修订、双向上下文 ~12
- 离散扩散的前向过程：均匀噪声 vs 吸收（掩码）~20
- D3PM 与 SEDD：得分熵 ~20
- 掩码扩散语言模型 MDLM 与简化的目标 ~25
- 采样：迭代去掩码与置信度调度 ~15
- 块扩散（Block Diffusion）：自回归与扩散混合 ~15
- LLaDA、Dream：规模化的扩散 LLM ~20
- Mercury、Gemini Diffusion：商业化探索
- 诅咒：反转诅咒的缓解、任意顺序生成
### 问题与展望
- 扩散 LLM 的训练效率与似然评估
- KV cache 与加速（Fast-dLLM、dKV-Cache）~15
- 与自回归在推理、长度控制上的差距
- 后训练：扩散 LLM 的 RL 与对齐难点 ~15
- 其他非自回归：Mask-Predict、插入式 / 编辑式生成
- 多 token 预测与自回归的并行化
- 开放问题

## 14.5 持续学习、自我改进与记忆 {pace=12}
> goal: 理解模型如何在部署后继续学习，以及自我改进范式的可能与风险。
> lab: 在一个小模型上演示灾难性遗忘：顺序微调两个任务，再对比经验回放、LoRA 隔离与权重合并的缓解效果。
### 持续学习
- 灾难性遗忘与稳定性—可塑性困境 ~12
- 经验回放与正则化方法（EWC）~12
- 参数隔离：任务专属 LoRA / 适配器 ~12
- 模型合并作为持续学习的手段
- 知识更新：编辑 vs 微调 vs RAG ~15
- 持续预训练的遗忘与数据重放 ~12
- 测试时训练与在线适应 ~15
- 参数化记忆 vs 外部记忆：Memory Layers ~15
### 自我改进
- 自我生成数据：STaR、ReST-EM、Self-Play 微调 ~15
- 自我奖励语言模型 ~12
- 自我对弈：对抗式 / 博弈式训练（SPIN、SPAG）
- 代码 / 数学中的自博弈与零数据（Absolute Zero）~15
- 课程自动生成与任务出题者
- 自我进化 Agent：技能库（Voyager）、经验记忆 ~12
- 从经验中学习：「经验时代」的设想 ~12
- 自我改进的上限与退化风险
- AI 自动化 AI 研究：AI Scientist 与研究 Agent ~15

## 14.6 AI for Science 与推理前沿 {pace=11}
> goal: 了解大模型在数学、科学与形式化推理上的前沿进展与方法论。
> lab: 用 Lean 4 + 一个 LLM 证明器，尝试自动证明 10 个基础引理，并分析失败类型。
### 数学与形式化
- 数学推理的评测与饱和：MATH → AIME → 竞赛 ~12
- 形式化证明：Lean 4、Isabelle、Coq 基础 ~15
- LLM + 证明助手：AlphaProof、DeepSeek-Prover、Kimina-Prover、Seed-Prover ~20
- 自动形式化（autoformalization）~12
- 几何：AlphaGeometry
- 数学发现：FunSearch、AlphaEvolve ~15
- 非形式化证明的自动评审
### 科学与工程
- 蛋白质结构：AlphaFold 2 / 3 与基础模型 ~15
- 蛋白语言模型：ESM
- 材料与化学：GNoME、分子生成与性质预测
- 气象预测：GraphCast、Pangu、FourCastNet
- 生物医学：医学问答与临床基础模型的风险
- 科学文献 Agent：文献综述、假设生成 ~12
- 实验自动化与自驱动实验室
- 代码与算法发现：AlphaEvolve 的 Kernel 优化
- AI 辅助芯片设计与系统优化

## 14.7 架构与训练的新方向 {pace=12}
> goal: 跟踪架构、优化器、训练范式的新思路，培养对「什么可能成为下一个标配」的判断。
> lab: 选择一个新方法（如 Muon、MLA、NSA、Looped Transformer），在 100M 规模上复现并做与基线的对比消融，写一页实验报告。
### 架构
- 稀疏化的新路线：超稀疏 MoE 与细粒度专家 ~12
- 注意力替代与增强：差分注意力、门控注意力 ~15
- 多 token 预测与 MTP 模块 ~12
- Hyper-connections / mHC：改进残差连接 ~15
- 层共享与递归：Universal Transformer、Mixture-of-Recursions ~12
- Byte Latent Transformer：动态 patch 的无 tokenizer 模型 ~15
- 大概念模型（LCM）：句子级建模
- 模型自带的记忆与检索：RETRO、Memory Layers
- 参数化路由与动态深度：Mixture-of-Depths
- 原生稀疏 / 低比特架构：BitNet b1.58 ~12
### 训练与优化
- Muon 优化器与谱范数思想（已成为 2026 主流，详见 6.10） ~20
- Shampoo / SOAP / PSGD：二阶预条件 ~15
- 学习率调度：WSD 与无调度（Schedule-Free）~12
- 权重衰减与参数范数动态
- 数据课程与在线数据选择
- 小批量 / 大批量与 critical batch size 再探
- FP8 / FP4 原生训练 ~12
- 低通信分布式训练：DiLoCo、去中心化训练 ~15
- 联邦 / 众筹训练的可行性
### 后训练新思路
- RL 的 scaling：算力与数据的配比 ~15
- 环境扩展：大规模可验证环境与 RL gym ~15
- 多智能体 RL 与自博弈
- 从人类反馈到可验证反馈的转移
- 偏好、规则与宪法的混合监督
- RL 的样本效率与 off-policy 改进
- Agentic RL：长程、多轮、工具环境 ~15

## 14.8 研究方法与开放问题 {pace=10}
> goal: 具备独立做研究的基本功：提出问题、设计实验、复现、写作与判断开放问题的价值。
> lab: 选一个开放问题，写出 2 页研究提案：动机、假设、最小可验证实验、预期结果、失败判据。
### 研究方法
- 如何提出好问题：从瓶颈、反例与未解释的现象出发 ~12
- 小规模验证与外推风险
- 实验设计：基线、消融、多种子与统计检验 ~12
- 复现论文的流程与常见失败原因 ~12
- 负结果的价值与记录
- 写作：技术报告 / 论文的结构与图表 ~12
- 开源与协作：提交 PR、参与社区
- 算力受限下的研究策略
- 研究品味：判断可扩展性与简洁性
### 开放问题
- 缩放定律是否会触顶：数据墙与合成数据
- 涌现与能力预测
- 推理能力的本质：模式匹配 vs 算法执行
- 世界模型：LLM 是否构建了世界模型
- 长期规划与可靠的 Agent
- 持续学习：能否像人一样稳定地增量学习
- 对齐的可验证性
- 可解释性能否扩展到前沿模型
- 能耗与效率：模型与硬件的协同演化
- 评测：如何评估超越人类的能力
- 开源生态与前沿差距的演化
