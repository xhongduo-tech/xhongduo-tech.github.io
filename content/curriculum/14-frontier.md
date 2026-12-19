---
part: 14
title: 前沿专题
subtitle: 长上下文、状态空间模型、测试时扩展、扩散语言模型、持续学习、AI for Science 与研究方法
---
## 14.1 长上下文建模 {pace=13}
> goal: 为一份活动年鉴核算长度、显存与检索代价，区分模型配置、服务限制和具体任务上有效的长度。
> lab: 实测 SmolLM2 的单条查找、多条交集、变量追踪和汇总。固定长度和候选词，改变问法、线索位置与干扰项，画出长度曲线。
> verified: 2026-12-19
> src: [RULER](https://arxiv.org/abs/2404.06654) · [迷失在中间](https://arxiv.org/abs/2307.03172) · [HELMET](https://arxiv.org/abs/2410.02694) · [LongBench v2](https://arxiv.org/abs/2412.15204) · [LongWriter](https://arxiv.org/abs/2408.07055) · [StreamingLLM](https://arxiv.org/abs/2309.17453) · [位置插值](https://arxiv.org/abs/2306.15595) · [YaRN](https://arxiv.org/abs/2309.00071) · [LongRoPE](https://arxiv.org/abs/2402.13753) · [LongLoRA](https://arxiv.org/abs/2309.12307) · [Longformer](https://arxiv.org/abs/2004.05150) · [NSA](https://arxiv.org/abs/2502.11089) · [MoBA](https://arxiv.org/abs/2502.13189) · [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) · [Ring Attention](https://arxiv.org/abs/2310.01889) · [Ulysses](https://arxiv.org/abs/2309.14509) · [Quest](https://arxiv.org/abs/2406.10774) · [InfiniGen](https://arxiv.org/abs/2406.19707) · [RetrievalAttention](https://arxiv.org/abs/2409.10516) · [Transformer-XL](https://arxiv.org/abs/1901.02860) · [Memorizing Transformers](https://arxiv.org/abs/2203.08913) · [Infini-attention](https://arxiv.org/abs/2404.07143) · [Gist](https://arxiv.org/abs/2304.08467) · [AutoCompressors](https://arxiv.org/abs/2305.14788) · [Activation Beacon](https://arxiv.org/abs/2401.03462) · [MiniMax-01](https://arxiv.org/abs/2501.08313) · [Gemini 1.5](https://arxiv.org/abs/2403.05530) · [Llama 4 Scout](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) · [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/blob/main/config.json) · [Llama 3](https://arxiv.org/abs/2407.21783) · [长序列推理](https://arxiv.org/abs/2411.01783) · [LiquidCP](https://arxiv.org/abs/2611.04401) · [HANDBOOK.md](https://arxiv.org/abs/2607.25398) · [Qwen-Long](https://help.aliyun.com/zh/model-studio/qwen-long)
### 把一份活动年鉴装进上下文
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
### 能把整本书读对多少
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
> goal: 从一条会遗忘的记录推到输入相关的状态更新，动手判断混合层如何找回历史键值。
> lab: 训练四个等参数的两层模型，按三组种子比较关联召回。保持权重不变，单独移除混合模型末位查询对历史键值的直接访问。
> verified: 2026-12-19
> src: [S4](https://arxiv.org/abs/2111.00396) · [HiPPO](https://arxiv.org/abs/2008.07669) · [Mamba](https://arxiv.org/abs/2312.00752) · [Mamba-2](https://arxiv.org/abs/2405.21060) · [线性注意力](https://arxiv.org/abs/2006.16236) · [RWKV](https://arxiv.org/abs/2305.13048) · [RetNet](https://arxiv.org/abs/2307.08621) · [GLA](https://arxiv.org/abs/2312.06635) · [HGRN](https://arxiv.org/abs/2311.04823) · [Based](https://arxiv.org/abs/2402.18668) · [DeltaNet](https://arxiv.org/abs/2406.06484) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [TTT](https://arxiv.org/abs/2407.04620) · [Titans](https://arxiv.org/abs/2501.00663) · [Atlas](https://arxiv.org/abs/2505.23735) · [xLSTM](https://arxiv.org/abs/2405.04517) · [Jamba](https://arxiv.org/abs/2403.19887) · [Zamba](https://arxiv.org/abs/2405.16712) · [Samba](https://arxiv.org/abs/2406.07522) · [Hymba](https://arxiv.org/abs/2411.13676) · [Nemotron-H](https://arxiv.org/abs/2504.03624) · [MiniMax-M1](https://arxiv.org/abs/2506.13585) · [Qwen3-Next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) · [混合缓存](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/) · [Zoology](https://arxiv.org/abs/2312.04927) · [线性记忆](https://arxiv.org/abs/2609.33093) · [混合层分工](https://arxiv.org/abs/2612.01267) · [前缀隔离](https://arxiv.org/abs/2612.20573) · [状态快照](https://arxiv.org/abs/2612.07603) · [LoLCATs](https://arxiv.org/abs/2410.10254) · [MambaInLlama](https://arxiv.org/abs/2408.15237) · [跨架构蒸馏](https://arxiv.org/abs/2604.14191)
### 一条记录怎样留下来
- 连续状态空间模型与离散化（ZOH）~20
- S4：结构化状态空间与 HiPPO 初始化 ~20
- SSM 的两种视图：循环与卷积 ~15
- Mamba：选择性（输入相关）SSM ~25
- 硬件感知的并行扫描（parallel scan）~20
- Mamba-2 与结构化状态空间对偶（SSD）~25
- SSM 与线性注意力的统一视角 ~20
- 状态大小与记忆容量：为何召回较弱 ~15
### 把一行状态改成一张可写的表
- RWKV：线性 RNN 的复兴 ~15
- RetNet：保留机制
- GLA、HGRN、Based
- DeltaNet 与 Gated DeltaNet：delta rule 更新 ~25
- TTT（Test-Time Training）层：把隐状态当作在线学习的模型 ~20
- Titans、Atlas：神经长期记忆 ~15
- xLSTM：扩展的 LSTM
- 线性注意力的内核与分块训练（chunkwise）~15
### 混合模型里的答案究竟从哪里来
- 混合动机：SSM 的效率 + 注意力的精确召回 ~12
- Jamba：Mamba + Attention + MoE ~12
- Zamba、Samba、Hymba、Nemotron-H
- Qwen3-Next、MiniMax-M1：线性 + 全注意力交错 ~15
- 混合比例的选择与消融
- 混合模型的推理系统支持：状态缓存
- 与 Transformer 的对比：训练效率、长上下文、质量 ~12
- 蒸馏 Transformer 到线性 / 混合架构：LoLCATs、MambaInLlama

## 14.3 测试时计算与推理扩展 {pace=13}
> goal: 区分多抽样、逐步搜索、串行计算与隐状态迭代。按具体任务比较正确数、等待、选择偏差和额外评卷开销。
> lab: 同一组整数书卡，用四档输出预算比较结果评卷、投票、过程引导搜索和多行串行演算。逐题核对正误转移并画出曲线。
> verified: 2026-12-20
> src: [测试时分配](https://arxiv.org/abs/2408.03314) · [自一致性](https://arxiv.org/abs/2203.11171) · [过程监督](https://arxiv.org/abs/2305.20050) · [自我修正](https://arxiv.org/abs/2310.01798) · [Tree of Thoughts](https://arxiv.org/abs/2305.10601) · [s1](https://arxiv.org/abs/2501.19393) · [Parallel-R1](https://arxiv.org/abs/2509.07980) · [Coconut](https://arxiv.org/abs/2412.06769) · [Huginn](https://arxiv.org/abs/2502.05171) · [循环深度](https://arxiv.org/abs/2604.07822) · [pass@k](https://arxiv.org/abs/2107.03374) · [蒸馏与推理](https://arxiv.org/abs/2501.12948) · [过度思考](https://arxiv.org/abs/2412.21187) · [MonitorBench](https://arxiv.org/abs/2603.28590) · [可监控性](https://arxiv.org/abs/2512.18311) · [推理预算综述](https://arxiv.org/abs/2608.04001) · [CoBa](https://arxiv.org/abs/2608.07424) · [测量思考开销](https://arxiv.org/abs/2605.16938) · [自我修订训练](https://arxiv.org/abs/2409.12917) · [可验证搜索](https://arxiv.org/abs/2406.06592) · [逐条对照程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/contrast_book_13_14.py)
### 同一份预算用来再写一份，还是多算一步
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
### 读懂四条曲线与看不见的成本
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
> goal: 用六格账单区分左到右生成、双向填空和块扩散，理解遮挡训练、选格与重算各自的代价。
> lab: 用同一批书卡训练等参数量的因果模型和掩码模型。每轮确认一、二、三、六格，分别核对格式、总分、整行及 CPU 批量用时。
> verified: 2026-12-20
> src: [D3PM](https://arxiv.org/abs/2107.03006) · [SEDD](https://arxiv.org/abs/2310.16834) · [MDLM](https://arxiv.org/abs/2406.07524) · [Block Diffusion](https://arxiv.org/abs/2503.09573) · [LLaDA](https://arxiv.org/abs/2502.09992) · [Dream](https://arxiv.org/abs/2508.15487) · [Fast-dLLM](https://arxiv.org/abs/2505.22618) · [dKV-Cache](https://arxiv.org/abs/2505.15781) · [Mask-Predict](https://arxiv.org/abs/1904.09324) · [Insertion Transformer](https://arxiv.org/abs/1902.03249) · [Levenshtein Transformer](https://arxiv.org/abs/1905.11006) · [多词元预测](https://arxiv.org/abs/2404.19737) · [反转诅咒](https://arxiv.org/abs/2309.12288) · [Gemini Diffusion](https://deepmind.google/models/gemini-diffusion/) · [Mercury](https://www.inceptionlabs.ai/introducing-mercury) · [现代扩散语言模型](https://arxiv.org/abs/2610.33391) · [强化学习稳定性](https://arxiv.org/abs/2603.06743) · [结构掩码](https://arxiv.org/abs/2609.25927)
### 把一行账单变成六道填空题
- 为什么想要非自回归：并行解码、可修订、双向上下文 ~12
- 离散扩散的前向过程：均匀噪声 vs 吸收（掩码）~20
- D3PM 与 SEDD：得分熵 ~20
- 掩码扩散语言模型 MDLM 与简化的目标 ~25
- 采样：迭代去掩码与置信度调度 ~15
- 块扩散（Block Diffusion）：自回归与扩散混合 ~15
- LLaDA、Dream：规模化的扩散 LLM ~20
- Mercury、Gemini Diffusion：商业化探索
- 反转诅咒、条件填空与任意顺序生成的能力边界
### 少跑几轮，是否真的能更快交卷
- 扩散 LLM 的训练效率与似然评估
- KV cache 与加速（Fast-dLLM、dKV-Cache）~15
- 自回归与扩散在推理和长度控制上的差异
- 后训练：扩散 LLM 的 RL 与对齐难点 ~15
- 其他非自回归：Mask-Predict、插入式 / 编辑式生成
- 多 token 预测与自回归的并行化
- 开放问题

## 14.5 持续学习、自我改进与记忆 {pace=12}
> goal: 追踪同一位助手先后学两套计分规则，判断它记住了什么，再设计一道能揭穿错误规则的题。
> lab: 让一个小网络依次学习两家店的积分，比较回放、重要参数约束、按店切换低秩适配器和权重插值。用两套划分复测遗忘，再为四种候选规则安排测试题。
> verified: 2026-12-20
> src: [EWC](https://arxiv.org/abs/1612.00796) · [LoRA](https://arxiv.org/abs/2106.09685) · [任务向量](https://arxiv.org/abs/2212.04089) · [ROME](https://arxiv.org/abs/2202.05262) · [持续预训练](https://arxiv.org/abs/2403.08763) · [间隔回放](https://arxiv.org/abs/2608.17530) · [测试时训练](https://arxiv.org/abs/1909.13231) · [Memory Layers](https://arxiv.org/abs/2412.09764) · [遗忘与回放](https://arxiv.org/abs/2605.26097) · [STaR](https://arxiv.org/abs/2203.14465) · [ReST-EM](https://arxiv.org/abs/2312.06585) · [自我奖励](https://arxiv.org/abs/2401.10020) · [SPIN](https://arxiv.org/abs/2401.01335) · [SPAG](https://arxiv.org/abs/2404.10642) · [Absolute Zero](https://arxiv.org/abs/2505.03335) · [Voyager](https://arxiv.org/abs/2305.16291) · [AI Scientist](https://arxiv.org/abs/2408.06292) · [AI Scientist v2](https://arxiv.org/abs/2504.08066) · [递归训练风险](https://arxiv.org/abs/2305.17493) · [积累与替换](https://arxiv.org/abs/2404.01413) · [出题与解题](https://arxiv.org/abs/1909.12892) · [经验时代](https://storage.googleapis.com/deepmind-media/Era-of-Experience%20/The%20Era%20of%20Experience%20Paper.pdf)
### 学会新店的积分，还能回老店值班吗
- 灾难性遗忘与稳定性—可塑性困境 ~12
- 经验回放与正则化方法（EWC）~12
- 参数隔离：任务专属 LoRA / 适配器 ~12
- 模型合并作为持续学习的手段
- 知识更新：编辑 vs 微调 vs RAG ~15
- 持续预训练的遗忘与数据重放 ~12
- 测试时训练与在线适应 ~15
- 参数化记忆 vs 外部记忆：Memory Layers ~15
### 谁能出一道让助手改口的题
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
> goal: 用一张积分卡区分报对答案、证明命题、验证建模假设。把同样的检查带到天气、材料、医学和系统优化。
> lab: 用本地 0.5B 代码模型从十种策略里为十道引理挑选证明，逐次交 Lean 4 检查。对照固定顺序和失败后的补证，区分策略选择和验证器的贡献。
> verified: 2026-12-20
> src: [MATH](https://arxiv.org/abs/2103.03874) · [AIME](https://maa.org/maa-invitational-competitions/) · [Lean 策略](https://lean-lang.org/doc/reference/latest/Tactic-Proofs/Tactic-Reference/) · [Isabelle](https://isabelle.in.tum.de/) · [Rocq](https://rocq-prover.org/about) · [AlphaProof](https://deepmind.google/blog/ai-solves-imo-problems-at-silver-medal-level/) · [DeepSeek-Prover-V2](https://arxiv.org/abs/2504.21801) · [Kimina-Prover](https://arxiv.org/abs/2504.11354) · [Seed-Prover](https://arxiv.org/abs/2507.23726) · [Seed-Prover 1.5](https://arxiv.org/abs/2512.17260) · [形式化语义评估](https://arxiv.org/abs/2608.29270) · [AlphaGeometry](https://deepmind.google/blog/alphageometry-an-olympiad-level-ai-system-for-geometry/) · [FunSearch](https://deepmind.google/blog/funsearch-making-new-discoveries-in-mathematical-sciences-using-large-language-models/) · [AlphaEvolve](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/) · [证明评分](https://arxiv.org/abs/2610.36767) · [答案与验证](https://arxiv.org/abs/2612.02543) · [AlphaFold 2](https://pubmed.ncbi.nlm.nih.gov/34265844/) · [AlphaFold 3](https://pubmed.ncbi.nlm.nih.gov/38718835/) · [ESMFold](https://pubmed.ncbi.nlm.nih.gov/36927031/) · [GNoME](https://deepmind.google/blog/millions-of-new-materials-discovered-with-deep-learning/) · [分子性质预测](https://arxiv.org/abs/1904.01561) · [FourCastNet](https://arxiv.org/abs/2202.11214) · [Pangu-Weather](https://pubmed.ncbi.nlm.nih.gov/37407823/) · [GraphCast](https://arxiv.org/abs/2212.12794) · [医疗评估](https://www.who.int/publications/i/item/9789240084759) · [文献综述评测](https://arxiv.org/abs/2608.21374) · [自驱动实验室](https://www.nature.com/articles/s44160-026-01053-0) · [AlphaChip](https://deepmind.google/blog/how-alphachip-transformed-computer-chip-design/) · [Qwen 量化权重](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF)
### 一百张收据能证明所有情况吗
- 数学推理的评测与饱和：MATH → AIME → 竞赛 ~12
- 形式化证明：Lean 4、Isabelle、Coq 基础 ~15
- LLM + 证明助手：AlphaProof、DeepSeek-Prover、Kimina-Prover、Seed-Prover ~20
- 自动形式化（autoformalization）~12
- 几何：AlphaGeometry
- 数学发现：FunSearch、AlphaEvolve ~15
- 非形式化证明的自动评审
### 没有标准答案时，谁来验收预测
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
> goal: 比较同样计算深度下参数共享的代价。用逐卡预测分辨模型结构、更新方法和反馈信号分别改变了什么。
> lab: 在约一亿参数的基线上比较十四层与七层复用。再用三个初值比较选类别和报数取整，逐卡复算命中和绝对误差，写一页实验报告。
> verified: 2026-12-20
> src: [DeepSeekMoE](https://arxiv.org/abs/2401.06066) · [2026 年的一组预训练实验](https://arxiv.org/abs/2609.08690) · [差分注意力](https://arxiv.org/abs/2410.05258) · [门控注意力](https://arxiv.org/abs/2505.06708) · [多 token 预测](https://arxiv.org/abs/2404.19737) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [Hyper-Connections](https://arxiv.org/abs/2409.19606) · [mHC](https://arxiv.org/abs/2512.24880) · [xHC](https://arxiv.org/abs/2607.14530) · [Universal Transformer](https://arxiv.org/abs/1807.03819) · [Mixture-of-Recursions](https://arxiv.org/abs/2507.10524) · [Attractor Models](https://arxiv.org/abs/2605.12466) · [Byte Latent Transformer](https://arxiv.org/abs/2412.09871) · [大概念模型 LCM](https://arxiv.org/abs/2412.08821) · [RETRO](https://arxiv.org/abs/2112.04426) · [Memory Layers](https://arxiv.org/abs/2412.09764) · [Mixture-of-Depths](https://arxiv.org/abs/2404.02258) · [BitNet b1.58](https://arxiv.org/abs/2402.17764) · [2B4T 技术报告](https://arxiv.org/abs/2504.12285) · [Muon](https://arxiv.org/abs/2502.16982) · [Shampoo](https://arxiv.org/abs/1802.09568) · [SOAP](https://arxiv.org/abs/2409.11321) · [PSGD](https://arxiv.org/abs/1512.04202) · [MiniCPM](https://arxiv.org/abs/2404.06395) · [对 WSD 的分析](https://arxiv.org/abs/2410.05192) · [Schedule-Free](https://arxiv.org/abs/2405.15682) · [AdamW](https://arxiv.org/abs/1711.05101) · [DoReMi](https://arxiv.org/abs/2305.10429) · [2026 年的 OP-Mix](https://arxiv.org/abs/2605.15220) · [临界批量研究](https://arxiv.org/abs/1812.06162) · [2026 年的 NVFP4 对照](https://arxiv.org/abs/2610.24343) · [DiLoCo](https://arxiv.org/abs/2311.08105) · [Decoupled DiLoCo](https://arxiv.org/abs/2604.21428) · [FedAvg](https://arxiv.org/abs/1602.05629) · [开放协作训练](https://arxiv.org/abs/2106.10207) · [2026 年的 IsoCompute Playbook](https://arxiv.org/abs/2603.12151) · [SETA](https://arxiv.org/abs/2607.10891) · [非零和谈判实验](https://arxiv.org/abs/2406.18872) · [SPIN](https://arxiv.org/abs/2401.01335) · [DeepSeek-R1 报告](https://arxiv.org/abs/2501.12948) · [关于系统性验证错误的实验](https://arxiv.org/abs/2605.02909) · [Constitutional AI](https://arxiv.org/abs/2212.08073) · [2026 年的经验回放研究](https://arxiv.org/abs/2604.08706) · [TRACE](https://arxiv.org/abs/2607.13988)
### 同一叠七层读两遍，能学会双倍积分吗
- 稀疏化的新路线：超稀疏 MoE 与细粒度专家 ~12
- 注意力替代与增强：差分注意力、门控注意力 ~15
- 多 token 预测与 MTP 模块 ~12
- Hyper-connections / mHC：改进残差连接 ~15
- 层共享与递归：Universal Transformer、Mixture-of-Recursions 与一亿参数对照 ~12
- Byte Latent Transformer 用动态字节块替代固定子词表 ~15
- 大概念模型（LCM）：句子级建模
- 模型自带的记忆与检索：RETRO、Memory Layers
- 参数化路由与动态深度：Mixture-of-Depths
- BitNet b1.58 的三值权重、实际位宽与稀疏计算 ~12
### 把总分报错两分和二十分，老师怎样改卷
- Muon 的近似正交化与谱范数 ~20
- Shampoo、SOAP 与 PSGD 的预条件如何利用梯度统计和曲率 ~15
- 学习率调度：WSD 与 Schedule-Free ~12
- 权重衰减与参数范数动态
- 数据课程与在线选择，用三个初值比较分类和回归
- 小批量 / 大批量与 critical batch size 再探
- FP8 / FP4 原生训练 ~12
- 低通信分布式训练：DiLoCo、去中心化训练 ~15
- 联邦 / 众筹训练的可行性
### 柜台只回对错，六十四次试答怎样分
- RL 的 scaling：算力与数据的配比 ~15
- 环境扩展：大规模可验证环境与 RL gym ~15
- 多智能体 RL 与自博弈
- 人类反馈、可验证奖励与验证器的适用范围
- 偏好、规则与宪法的混合监督
- RL 的样本效率与 off-policy 改进
- Agentic RL：长程、多轮、工具环境 ~15

## 14.8 研究方法与开放问题 {pace=10}
> goal: 把一条看似漂亮的成绩写成可反驳的假设，亲手设计对照，再把开放问题缩小到一次能做完的实验。
> lab: 复查十道证明题的 200 次策略选择，辨认提示与位置的混淆。用一份两页研究提案预先写明新实验的动机、假设、预算和失败判据。
> verified: 2026-12-20
> src: [选择位置](https://arxiv.org/abs/2308.11483) · [评测稳健性](https://arxiv.org/abs/2309.03882) · [顺序敏感性](https://arxiv.org/abs/2608.11947) · [基准方差](https://arxiv.org/abs/2103.03098) · [复现实验清单](https://neurips.cc/public/guides/PaperChecklist) · [配对检验](https://aclanthology.org/P18-1128/) · [协作提案](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/about-pull-requests) · [数据约束](https://arxiv.org/abs/2211.04325) · [保留原始数据](https://arxiv.org/abs/2404.01413) · [涌现能力](https://arxiv.org/abs/2206.07682) · [指标效应](https://arxiv.org/abs/2304.15004) · [黑白棋](https://arxiv.org/abs/2210.13382) · [后续检验](https://arxiv.org/abs/2503.04421) · [长任务](https://arxiv.org/abs/2503.14499) · [持续学习](https://arxiv.org/abs/2605.26097) · [可核查推理](https://arxiv.org/abs/2305.20050) · [稀疏表示](https://arxiv.org/abs/2606.06333) · [推理能耗](https://arxiv.org/abs/2509.20241) · [证明评分](https://arxiv.org/abs/2610.36767) · [开放定义](https://opensource.org/ai/open-source-ai-definition)
### 它真的读题了吗
- 如何提出好问题：从瓶颈、反例与未解释的现象出发 ~12
- 小规模验证与外推风险
- 实验设计：基线、消融、多种子与统计检验 ~12
- 复现论文的流程与常见失败原因 ~12
- 负结果的价值与记录
- 写作：技术报告 / 论文的结构与图表 ~12
- 开源与协作：提交 PR、参与社区
- 算力受限下的研究策略
- 研究品味：判断可扩展性与简洁性
### 怎样把开放问题缩到一张实验桌上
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
