---
part: 6
title: 预训练：数据、目标与规模定律
subtitle: 大模型的「内功」从哪来 —— 数据工程、训练配方、Scaling Laws、MoE 与代表模型解剖
---
## 6.1 预训练范式与历史脉络 {pace=10}
> goal: 从 GPT、BERT 到 DeepSeek 和 o1，分清训练数据、参数、输入示范和推理预算各改变什么。
> lab: 从 2017 年起做一张标明来源的年表，核算三次训练的参数与数据乘积，再给书店估一笔算力预算。
> verified: 2026-12-19
> src: [Transformer](https://arxiv.org/abs/1706.03762) · [GPT](https://openai.com/index/language-unsupervised/) · [BERT](https://arxiv.org/abs/1810.04805) · [GPT-2](https://openai.com/index/better-language-models/) · [T5](https://arxiv.org/abs/1910.10683) · [RoBERTa](https://arxiv.org/abs/1907.11692) · [GPT-3](https://arxiv.org/abs/2005.14165) · [Kaplan 等](https://arxiv.org/abs/2001.08361) · [Gopher](https://arxiv.org/abs/2112.11446) · [MT-NLG](https://arxiv.org/abs/2201.11990) · [2021 年发布](https://www.microsoft.com/en-us/research/blog/using-deepspeed-and-megatron-to-train-megatron-turing-nlg-530b-the-worlds-largest-and-most-powerful-generative-language-model/) · [Codex](https://arxiv.org/abs/2107.03374) · [Chinchilla](https://arxiv.org/abs/2203.15556) · [InstructGPT](https://arxiv.org/abs/2203.02155) · [ChatGPT](https://openai.com/index/chatgpt/) · [LLaMA](https://arxiv.org/abs/2302.13971) · [Mistral 7B](https://arxiv.org/abs/2310.06825) · [GPT-4](https://arxiv.org/abs/2303.08774) · [Claude](https://www.anthropic.com/news/introducing-claude) · [Llama 3](https://arxiv.org/abs/2407.21783) · [Qwen2](https://arxiv.org/abs/2407.10671) · [DeepSeek-V2](https://arxiv.org/abs/2405.04434) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [o1](https://openai.com/index/learning-to-reason-with-llms/) · [DeepSeek-R1](https://arxiv.org/abs/2501.12948) · [Qwen2.5-VL](https://arxiv.org/abs/2502.13923) · [Kimi K2](https://arxiv.org/abs/2507.20534) · [Olmo-core 3](https://allenai.org/blog/olmocore3) · [语言建模与压缩](https://arxiv.org/abs/2309.10668) · [涌现能力](https://arxiv.org/abs/2206.07682) · [评分与涌现](https://arxiv.org/abs/2304.15004) · [Sutton](https://www.cs.utexas.edu/~eunsol/courses/data/bitter_lesson.pdf) · [重复语料的两个对照](https://arxiv.org/abs/2610.05591)
### 两行例子就能答对，模型经历了哪些改变
- 2017：Transformer 诞生
- 2018：GPT-1 与 BERT：预训练后怎样迁移到新任务 ~12
- 2019：GPT-2 的零样本测试、T5 与 RoBERTa
- 2020：GPT-3：少样本上下文学习 ~15
- 2020：Scaling Laws（Kaplan）
- 2021：Gopher、Megatron-Turing 与 Codex
- 2022：Chinchilla：重新校准数据与参数的比例 ~15
- 2022：InstructGPT 与 ChatGPT 的人类反馈
- 2023：LLaMA、Mistral、GPT-4 与 Claude 的公开信息
- 2024：Llama 3、Qwen2、DeepSeek-V2/V3 的长上下文与 MoE
- 2024：o1：推理时计算与强化学习范式 ~12
- 2025：DeepSeek-R1、智能体工具与多模态输入
- 2026：从 Olmo-core 3 的吞吐实验看怎样比较开放权重与接口模型
### 从预测一张卡片到估算训练费用
- 预测与压缩：给常见答案分配更短的编码
- 自监督目标：下一个 token 预测（NTP）
- 预测训练中的知识、推理与代码：怎样区别背诵和迁移
- 基座模型（Base）与对话模型（Chat / Instruct）的区别
- 预训练与后训练的材料、反馈和能力边界
- 涌现能力与评分门槛 ~15
- 预训练算力的量级：FLOPs、GPU-days、成本
- 《苦涩的教训》与多轮预训练的成本

## 6.2 预训练目标 {pace=11}
> goal: 给一张书卡画出可见范围和计分位置，找出标签错位与跨文档泄漏。
> lab: 在同一批卡片上，按 CLM、MLM、片段恢复与 Prefix-LM 的可见条件训练四个同尺寸小模型，比较两例微调前后的答案。
> verified: 2026-12-19
> src: [BERT](https://arxiv.org/abs/1810.04805) · [XLNet](https://arxiv.org/abs/1906.08237) · [T5](https://arxiv.org/abs/1910.10683) · [UL2](https://arxiv.org/abs/2205.05131) · [FIM](https://arxiv.org/abs/2207.14255) · [并行 MTP](https://arxiv.org/abs/2404.19737) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [后加 MTP](https://arxiv.org/abs/2610.00888) · [ELECTRA](https://arxiv.org/abs/2003.10555) · [SimCSE](https://arxiv.org/abs/2104.08821) · [Transformers v5.27.1](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/loss/loss_utils.py#L54-L68) · [FlexAttention](https://pytorch.org/blog/flexattention/) · [固定窗口 PPL](https://huggingface.co/docs/transformers/en/perplexity) · [T5X](https://github.com/google-research/t5x/blob/main/t5x/losses.py) · [Switch Transformer](https://arxiv.org/abs/2101.03961)
### 同一张卡能出哪些题
- 因果语言建模（CLM / NTP）：交叉熵 ~12
- 掩码语言建模（MLM）：抽取 15% 的目标与 80/10/10 规则 ~12
- 置换语言建模（XLNet）
- Span Corruption 与 T5 的 sentinel
- 前缀语言建模
- UL2 的 Mixture-of-Denoisers ~12
- 填空式 FIM（Fill-in-the-Middle）：代码补全的关键 ~15
- 多 token 预测（MTP）：DeepSeek-V3 与 Meta ~15
- 去噪与替换检测：ELECTRA
- 对比式预训练与句子级任务
- CLM 与生成方向的一致性、计分密度和少样本对照实验
### 两张卡拼在一起，怎样计分才公平
- 逐 token 交叉熵与平均方式（按 token / 按序列）
- 损失遮罩：padding、跨文档、特殊 token
- 序列打包（packing）与注意力隔离 ~12
- loss 与 perplexity、bits-per-byte 的换算
- 验证集构造：同分布与分布外
- 下游任务得分与全文损失为何会背离
- 损失尖峰（loss spike）的监控
- Z-loss 与辅助损失

## 6.3 预训练数据 {pace=12}
> goal: 理解「数据即模型」：知道数据来自哪里、怎么清洗、怎么配比、怎么评估质量。
> lab: 从 Common Crawl 的一个 WARC 分片出发，实现抽取—语言识别—质量过滤—去重的最小流水线，并统计各阶段留存率。
### 数据来源
- 网页：Common Crawl 与 WARC / WET 格式 ~12
- 精选语料：书籍、论文、百科、新闻
- 代码：GitHub、Stack Exchange、The Stack
- 数学与科学：arXiv、OpenWebMath、教科书
- 多语言：mC4、CC-100、ROOTS
- 对话与论坛：Reddit、StackOverflow
- 合成数据与教科书式数据（Phi 路线）~15
- 多模态图文对：LAION、DataComp
- 公开数据集：The Pile、RedPajama、RefinedWeb、FineWeb、DCLM、Dolma ~15
- 中文数据：悟道、SkyPile、MAP-CC 等
- 许可与合规：版权、robots.txt、PII
### 清洗流水线
- HTML 正文抽取：trafilatura、jusText
- URL / 域名黑名单与白名单
- 语言识别与语种过滤
- 启发式质量规则：长度、符号比例、重复行、停用词比例 ~12
- Gopher / C4 / RefinedWeb 过滤规则对比
- 模型式质量过滤：fastText 分类器、perplexity 过滤 ~15
- 教育价值打分（FineWeb-Edu）~15
- LLM-as-annotator 做大规模质量标注
- 毒性、成人、暴力内容过滤
- PII 脱敏：邮箱、电话、证件号
- 去除模板与样板文本
- 数据管线工具：datatrove、Spark、Ray
### 去重与污染
- 精确去重：哈希
- 近似去重：MinHash + LSH ~20
- 子串级去重：后缀数组
- 段落级、文档级、跨数据集去重
- 去重对记忆与性能的影响 ~12
- 评测集污染检测：n-gram 重叠
- 训练数据抽取攻击与记忆（预览）
- 多 epoch 重复数据的收益与风险 ~12
### 配比与课程
- 数据混合比例（data mixture）的影响 ~15
- 域权重搜索：DoReMi、RegMix ~15
- 代码比例对推理能力的影响
- 多语言比例与语言间迁移
- 退火阶段（annealing）：末期注入高质量数据 ~15
- 课程学习：由易到难 vs 随机
- 数据量与质量的权衡：Token 预算
- 数据受限条件下的 scaling（数据墙）~12
- 数据分词后统计：总 token 数、域分布
- 数据版本管理与可追溯
- 小规模代理实验指导大规模决策

## 6.4 Scaling Laws {pace=13}
> goal: 会读、会拟合、会用 scaling law 做算力分配和预测。
> lab: 在 5 个模型尺度上训练，拟合 L(N, D) 幂律曲线，并预测一个更大模型的 loss 再验证。
### 基本定律
- Kaplan 2020：loss 与 N、D、C 的幂律 ~15
- 幂律的含义：对数坐标下的直线
- 不可约损失与可约损失
- Chinchilla：计算最优的 N 与 D 比例 ~20
- 20 tokens / parameter 的经验法则
- Hoffmann 的三种拟合方法 ~15
- 参数化形式 L = E + A/N^α + B/D^β
- 计算预算 C ≈ 6ND 下的最优分配
### 超越 Chinchilla
- 为何实际模型远超 20 tokens/param：推理成本考量 ~15
- 过训练（overtraining）与推理最优
- LLaMA-3 的 15T token 训练 8B 模型
- 数据重复下的 scaling
- 下游任务 scaling 与「涌现」
- 架构对 scaling 的影响：MoE、稀疏
- 精度与 scaling：低精度训练的 laws
- 学习率调度对 scaling 拟合的影响
- 迁移与微调的 scaling
- RL / 推理时计算的 scaling（预览）~15
### 实操
- 设计缩放实验网格
- IsoFLOP 曲线
- 拟合方法与不确定度估计
- 小模型预测大模型：可靠性边界
- 用 μP 迁移超参到大模型 ~15
- 预测下游指标：loss → 任务准确率 ~12
- 批量大小与临界批量的 scaling
- 失败案例：外推失效、数据质量突变

## 6.5 训练配方与超参数 {pace=12}
> goal: 拿到一个模型规模和 token 预算，能给出一份靠谱的完整训练配置。
> lab: 为一个 1B 参数、100B token 的预训练写出完整超参表（含学习率、batch、warmup、调度、weight decay）并逐项论证。
### 核心超参
- 全局 batch size（按 token 计）：2M–16M 的常见范围 ~12
- 学习率峰值与模型规模的关系
- Warmup 步数与长度
- 学习率衰减：cosine 到 10%、线性、WSD（warmup-stable-decay）~15
- 最终学习率与衰减比例
- AdamW 超参：β1=0.9、β2=0.95、ε、权重衰减 0.1 ~12
- 梯度裁剪阈值 1.0
- 序列长度：先短后长的渐进策略
- 上下文长度的分阶段扩展 ~12
- Dropout 在预训练中通常关闭
- 嵌入层 / 偏置 / 归一化参数不做 weight decay
### 训练阶段
- 主训练阶段
- 退火 / 冷却阶段与高质量数据 ~12
- 长上下文扩展阶段
- 持续预训练（continued pre-training）与领域适配 ~15
- 学习率重新 warmup 与灾难性遗忘
- 回放（replay）数据的比例
- 模型合并：权重平均与 WSD checkpoint 合并
- 中期训练（mid-training）概念
### 实验方法
- 小模型消融：固定算力、变一个变量
- 评估早期信号：loss、困惑度、few-shot 基准
- 批量大小扫描
- 学习率扫描与最优点位置
- 随机种子的影响
- 超参迁移（μP / u-μP）~15
- 实验记录与决策日志

## 6.6 训练稳定性与故障 {pace=12}
> goal: 能诊断并处理大规模训练中的 loss spike、发散和硬件故障。
> lab: 复现一个由学习率过大或 bf16 溢出导致的 loss spike，并用 z-loss / QK-Norm / 梯度裁剪分别缓解。
### 不稳定现象
- Loss spike 的典型形态与成因 ~15
- 发散（divergence）与 NaN
- 注意力 logits 增长与熵坍缩 ~12
- 输出 logits 漂移与 z-loss
- 大激活 / 离群维度
- Adam 的 β2 与更新突变
- 数据坏批次引发的尖峰
- 损失平台与慢学习
- 训练–推理数值不一致
### 防御手段
- QK-Norm、logit soft-cap
- 嵌入层梯度缩小
- 更低学习率 / 更长 warmup
- 跳过坏数据批次并回滚 ~12
- 回退到最近 checkpoint 并重排数据
- 混合精度的敏感算子保持高精度
- 梯度范数与参数范数监控 ~12
- 权重衰减与参数尺度控制
- 初始化与 μP 带来的稳定性
### 大规模运维
- 硬件故障率：GPU / 网卡 / 光模块 / 内存 ECC ~12
- 静默数据错误（SDC）的检测
- 节点掉线与弹性训练
- 检查点策略：频率、异步、分片
- 数据加载器状态的保存与恢复（确保不重不漏）
- 监控大盘：loss、吞吐、MFU、温度、通信时间 ~12
- 慢节点（straggler）检测
- 训练日志阅读：LLaMA-3、OPT-175B、BLOOM 的 chronicles ~15
- 事后复盘模板

## 6.7 混合专家模型 MoE {pace=13}
> goal: 理解 MoE 的稀疏激活原理、路由与负载均衡，并读懂 DeepSeek-V3 / Mixtral 的设计。
> lab: 实现一个带 top-2 路由与负载均衡损失的 MoE FFN 层，并统计专家利用率与 token 掉落率。
### 基本原理
- 稀疏激活：总参数 vs 激活参数 ~12
- 稀疏门控 MoE（Shazeer 2017）
- 路由器（gate）：线性层 + softmax + top-k ~15
- 专家 = FFN；注意力通常仍是稠密
- 容量因子与 token 丢弃
- Switch Transformer：top-1 路由
- GShard 与 GLaM
- MoE 的计算量与参数量：FLOPs 取决于激活参数
- MoE 的效果：同算力更低 loss
### 路由与均衡
- 负载均衡辅助损失 ~15
- Expert Choice 路由 ~12
- 路由的随机性、噪声与 jitter
- 路由坍缩与专家死亡
- 无辅助损失的均衡：偏置调整（DeepSeek-V3）~20
- 序列级 / 批级均衡
- 共享专家 + 细粒度专家（DeepSeekMoE）~20
- 专家专业化的分析
- 前几层稠密、后几层 MoE 的设计
- 路由 z-loss
### 工程
- 专家并行（EP）与 All-to-All 通信 ~20
- 通信与计算重叠
- 训练中的负载不均与 straggler
- 推理中的 MoE：专家显存占用与批处理 ~15
- 专家卸载与动态加载
- MoE 的微调与 RLHF 的难点
- 把稠密模型升级为 MoE（upcycling）~12
- 细粒度量化与 MoE
- 代表模型：Mixtral、DeepSeek-V3、Qwen-MoE、Grok、Kimi K2、GPT-OSS ~15

## 6.8 代表模型解剖 {pace=13}
> goal: 读懂主流开源模型的技术报告，能复述每个模型的独特设计与训练配方。
> lab: 精读 LLaMA-3 技术报告，列出 20 条「可直接借鉴的工程细节」并分类。
### GPT 系列
- GPT-1 / 2 / 3 的架构与数据
- GPT-3 的 few-shot 评估设计 ~12
- InstructGPT 的三阶段流程
- GPT-4 技术报告披露的信息与可预测扩展 ~12
- 推理模型 o1 / o3 系列的公开信息
- GPT-OSS 的开源架构
### LLaMA 系列
- LLaMA-1：公开数据训练的高效模型
- LLaMA-2：RLHF 与 Ghost Attention
- LLaMA-3 / 3.1：15T tokens、128K 词表、405B 稠密模型 ~20
- LLaMA-3 的数据管线与后训练流程 ~15
- LLaMA-3 的并行与故障统计
- LLaMA-4：MoE 与原生多模态（公开信息）
### 国产与其他开源
- Qwen 1 / 2 / 2.5 / 3 的演进与数据规模 ~12
- DeepSeek-LLM → V2 → V3 → R1 的演进 ~20
- DeepSeek-V3 的 FP8 训练与 DualPipe ~20
- Kimi、GLM、Yi、Baichuan、MiniMax 的特点
- Mistral / Mixtral 与 Ministral
- Gemma 1 / 2 / 3
- Phi 系列：教科书数据 ~12
- OLMo / OLMo-2 / Pythia：完全开放训练过程
- Falcon、MPT、StarCoder、DeepSeek-Coder
- 闭源模型的公开信息：Claude、Gemini 技术报告要点
### 读报告的方法
- 技术报告的标准结构
- 提取：数据、架构、训练、后训练、评测
- 对比表的建立
- 识别「没说的部分」

## 6.9 小模型、蒸馏与高效预训练 {pace=12}
> goal: 理解在有限算力下训练强小模型的方法，以及端侧模型的设计空间。
> lab: 用一个 7B 教师通过 logits 蒸馏训练 0.5B 学生，并与同 token 预算的直接预训练对比。
### 小模型策略
- 小模型的价值：端侧、低成本、专用
- 过训练小模型：SmolLM、Qwen-0.5B、Phi
- 高质量数据主导：教科书与合成数据
- 深而窄 vs 浅而宽（MobileLLM）
- 词表大小对小模型的比例问题
- 剪枝 + 蒸馏：Minitron / Sheared LLaMA ~15
- 预训练中的蒸馏：Gemma-2 / LLaMA-3.2 ~15
### 蒸馏
- Logits 蒸馏（KL）
- 序列级蒸馏
- 中间层 / 注意力蒸馏
- 在线策略蒸馏 on-policy distillation ~15
- 师生容量差距问题
- 跨 tokenizer 蒸馏
### 高效训练
- 参数高效的预训练：低秩、稀疏
- 渐进式增长：先小后大（模型增长）
- 权重继承与模型扩展（深度堆叠）~12
- 低精度训练：FP8 / FP4 预训练 ~15
- 数据高效：选择性训练、数据剪枝
- 小算力预算的科研：预算分配与可复现基线
