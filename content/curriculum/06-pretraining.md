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
> goal: 追溯一份网页资料的来源，定位清洗中丢失的条件，区分重复、勘误和测验污染，再按任务分配训练量。
> lab: 读取一个 Common Crawl 分片开头的 1 MiB，核算五步留存率，再在离线卡片上验证去重和配比。固定讲解需求总量，交换两个入口的读者，复核最优配比。
> verified: 2026-12-20
> src: [Common Crawl 的归档](https://commoncrawl.org/get-started) · [2026 年 12 月批次](https://blog.commoncrawl.org/blog/december-2026-crawl-archive-now-available) · [The Stack](https://arxiv.org/abs/2211.15533) · [OpenWebMath](https://arxiv.org/abs/2310.06786) · [mC4](https://arxiv.org/abs/2010.11934) · [CC-100](https://data.statmt.org/cc-100/) · [ROOTS](https://arxiv.org/abs/2303.03915) · [Phi-1 的工作](https://arxiv.org/abs/2306.11644) · [LAION-5B](https://arxiv.org/abs/2210.08402) · [DataComp](https://arxiv.org/abs/2304.14108) · [The Pile](https://arxiv.org/abs/2101.00027) · [Dolma](https://arxiv.org/abs/2402.00159) · [RefinedWeb](https://arxiv.org/abs/2306.01116) · [FineWeb-Edu 的原始实验](https://arxiv.org/abs/2406.17557) · [RedPajama](https://arxiv.org/abs/2411.12372) · [DCLM](https://arxiv.org/abs/2406.11794) · [悟道语料的论文](https://doi.org/10.1016/j.aiopen.2021.06.001) · [SkyPile-150B](https://huggingface.co/datasets/Skywork/SkyPile-150B) · [MAP-CC](https://huggingface.co/datasets/m-a-p/MAP-CC) · [robots.txt 协议](https://www.rfc-editor.org/rfc/rfc9309.html) · [归档服务条款](https://commoncrawl.org/terms-of-use) · [Trafilatura](https://trafilatura.readthedocs.io/en/latest/) · [jusText](https://github.com/miso-belica/jusText) · [fastText 的语言识别模型](https://fasttext.cc/docs/en/language-identification.html) · [T5 的原始英文 C4](https://arxiv.org/abs/1910.10683) · [Gopher 的 MassiveText](https://arxiv.org/abs/2112.11446) · [DataTrove](https://github.com/huggingface/datatrove) · [Spark](https://spark.apache.org/docs/latest/sql-programming-guide.html) · [Ray Data](https://docs.ray.io/en/latest/data/data.html) · [Lee 等人的去重实验](https://arxiv.org/abs/2107.06499) · [近期关于评测污染的研究](https://arxiv.org/abs/2609.02899) · [有关记忆的研究](https://arxiv.org/abs/2202.07646) · [数据受限训练的实验](https://arxiv.org/abs/2305.16264) · [多轮预训练](https://arxiv.org/abs/2610.05591) · [DoReMi](https://arxiv.org/abs/2305.10429) · [RegMix](https://arxiv.org/abs/2407.01492) · [混合实验设计研究](https://arxiv.org/abs/2608.23922) · [代码配比的对照研究](https://arxiv.org/abs/2408.10914) · [Llama 3 技术报告](https://arxiv.org/abs/2407.21783) · [受限配比实验](https://arxiv.org/abs/2605.12715) · [WARC 格式](https://commoncrawl.org/blog/navigating-the-warc-file-format) · [MinHash 分组实现](https://github.com/huggingface/datatrove/blob/main/src/datatrove/pipeline/dedup/minhash.py) · [FineWeb-Edu 数据卡](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)
### 一张书卡从哪里来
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
### 从抓取的响应里留下可用正文
- HTML 正文抽取：trafilatura、jusText
- 网址与域名的允许、排除和待核实名单
- 语言识别与语种过滤
- 启发式质量规则：长度、符号比例、重复行、停用词比例 ~12
- Gopher、C4 和 RefinedWeb 的过滤规则
- 模型式质量过滤：fastText 分类器、perplexity 过滤 ~15
- 教育价值打分（FineWeb-Edu）~15
- LLM-as-annotator 做大规模质量标注
- 毒性、成人、暴力内容过滤
- PII 脱敏：邮箱、电话、证件号
- 去除模板与样板文本
- 数据管线工具：datatrove、Spark、Ray
### 副本、勘误和测验泄漏怎样分辨
- 精确去重：哈希
- 近似去重：MinHash + LSH ~20
- 子串级去重：后缀数组
- 段落级、文档级、跨数据集去重
- 去重对记忆与性能的影响 ~12
- 评测集污染检测：n-gram 重叠
- 训练数据抽取风险与逐字记忆的内部验收
- 多 epoch 重复数据的收益与风险 ~12
### 最后一千次练习该读什么
- 数据混合比例（data mixture）的影响 ~15
- 域权重搜索：DoReMi、RegMix ~15
- 代码比例对推理能力的影响
- 多语言比例与语言间迁移
- 退火阶段（annealing）：末期注入高质量数据 ~15
- 课程学习：由易到难 vs 随机
- 数据量与质量的权衡：Token 预算
- 数据受限时如何比较重复与补充材料~12
- 分词后重算 token 总量、领域占比和有效标签数
- 数据版本管理与可追溯
- 小规模代理实验指导大规模决策

## 6.4 Scaling Laws {pace=13}
> goal: 给定预算，在模型大小和阅读量之间做选择，算进服务费后重新比较，并用留出的尺度检查外推误差。
> lab: 比较不同客流下的模型报价。训练五档分组概率模型，拟合 L(N, D) 并验收第六档。对第七档的重复数据实验同时做精确枚举和成对训练。
> verified: 2026-12-20
> src: [Kaplan 等人 2020 年的研究](https://arxiv.org/abs/2001.08361) · [Chinchilla](https://arxiv.org/abs/2203.15556) · [考虑服务成本的研究](https://arxiv.org/abs/2401.00448) · [Llama 3 8B 模型卡](https://huggingface.co/meta-llama/Meta-Llama-3-8B) · [技术报告](https://arxiv.org/abs/2407.21783) · [多轮实验](https://arxiv.org/abs/2610.05591) · [2026 年的一项 MoE 研究](https://aclanthology.org/2026.emnlp-main.1227/) · [稀疏比例与调参](https://arxiv.org/abs/2609.08690) · [精度相关的规模研究](https://arxiv.org/abs/2411.04330) · [关于学习率退火的拟合](https://arxiv.org/abs/2408.11029) · [复查 Kaplan 与 Chinchilla 差异的研究](https://arxiv.org/abs/2406.19146) · [迁移学习](https://arxiv.org/abs/2102.01293) · [测试时计算研究](https://arxiv.org/abs/2408.03314) · [DeepSeek-R1](https://arxiv.org/abs/2501.12948) · [最大更新参数化（μP）](https://arxiv.org/abs/2203.03466) · [μP 官方实现](https://github.com/microsoft/mup) · [模型阶梯实验](https://arxiv.org/abs/2412.04403) · [临界批量的研究](https://arxiv.org/abs/1812.06162) · [2026 年的分词与算力对照](https://arxiv.org/abs/2605.01188)
### 两份训练报价，哪一份更合算
- Kaplan 2020：loss 与 N、D、C 的幂律 ~15
- 幂律的含义：对数坐标下的直线
- 不可约损失与可约损失
- Chinchilla：计算最优的 N 与 D 比例 ~20
- 20 tokens / parameter 的经验法则
- Hoffmann 的三种拟合方法 ~15
- 参数化形式 L = E + A/N^α + B/D^β
- 计算预算 C ≈ 6ND 下的最优分配
### 加上服务费用，原来的选择还成立吗
- 何时值得超过每参数 20 个 token：把推理成本计入预算 ~15
- 过训练（overtraining）与推理最优
- 初代 Llama 3 8B 的 15T+ 训练量
- 数据重复下的 scaling
- 下游任务 scaling 与「涌现」
- 架构对 scaling 的影响：MoE、稀疏
- 精度、存储和训练损失的规模关系
- 学习率调度对 scaling 拟合的影响
- 迁移与微调的 scaling
- RL / 推理时计算的 scaling（预览）~15
### 拿五档模型预测第六档
- 设计缩放实验网格
- IsoFLOP 曲线
- 拟合方法与不确定度估计
- 小模型预测大模型：可靠性边界
- 用 μP 检验不同宽度间的超参数迁移 ~15
- 预测下游指标：loss → 任务准确率 ~12
- 批量、更新步数与临界批量
- 失败案例：外推失效、数据质量突变

## 6.5 训练配方与超参数 {pace=12}
> goal: 给定总阅读量，算清批量、更新次数和预热进度，再用小实验筛选候选设置。
> lab: 核算约十亿参数、一千亿次预测的试训表，在小模型上交叉试验三种批量与五档学习率。
> verified: 2026-12-19
> src: [原始 OLMo](https://arxiv.org/abs/2402.00838) · [Llama 3 训练报告](https://arxiv.org/abs/2407.21783) · [WSD](https://arxiv.org/abs/2410.05192) · [初代 LLaMA 配方](https://arxiv.org/abs/2302.13971) · [AdamW 原论文](https://arxiv.org/abs/1711.05101) · [PyTorch 的 AdamW 算式](https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html) · [持续预训练的对照研究](https://arxiv.org/abs/2403.08763) · [2026 年的回放研究](https://arxiv.org/abs/2609.40089) · [关于检查点合并的研究](https://arxiv.org/abs/2507.17634) · [Olmo 3 技术报告](https://arxiv.org/abs/2512.13961) · [μP](https://arxiv.org/abs/2203.03466) · [u-μP](https://arxiv.org/abs/2407.17465) · [μP 实现](https://github.com/microsoft/mup)
### 八台机器一起读，多久改一次参数
- 微批、梯度累积与按有效 token 计的全局批量 ~12
- 学习率峰值与模型规模的关系
- Warmup 步数与长度
- 学习率衰减：cosine 到 10%、线性、WSD（warmup-stable-decay）~15
- 最终学习率与衰减比例
- AdamW 超参：β1=0.9、β2=0.95、ε、权重衰减 0.1 ~12
- 全局梯度范数裁剪与阈值选择
- 序列长度：先短后长的渐进策略
- 上下文长度的分阶段扩展 ~12
- Dropout 的取舍与评估模式
- 共享嵌入、偏置和归一化参数的衰减分组
### 五万步的教材、调度和验收题
- 主训练阶段
- 退火 / 冷却阶段与高质量数据 ~12
- 长上下文扩展阶段
- 持续预训练（continued pre-training）与领域适配 ~15
- 学习率重新 warmup 与灾难性遗忘
- 回放（replay）数据的比例
- 模型合并：权重平均、概率平均与 WSD 检查点
- 中期训练（mid-training）概念
### 只试一个学习率，会错过什么
- 小模型消融：对齐阅读量与计算预算
- 评估早期信号：loss、困惑度、few-shot 基准
- 批量大小扫描
- 学习率扫描与最优点位置
- 随机种子的影响
- 超参迁移（μP / u-μP）~15
- 实验记录与决策日志

## 6.6 训练稳定性与故障 {pace=12}
> goal: 从异常出现的第一个时刻追查数据、更新与设备问题，验证恢复后能否继续原来的训练。
> lab: 复现过大学习率引起的九倍损失，分别验证梯度裁剪、QK-Norm 与 Z-loss 的适用条件，再模拟一次掉线恢复。
> verified: 2026-12-19
> src: [注意力熵坍缩](https://arxiv.org/abs/2303.06296) · [训练中的精度与尖峰](https://arxiv.org/abs/2610.38277) · [QK-Norm](https://arxiv.org/abs/2010.04245) · [限幅与 Gemma 2](https://arxiv.org/abs/2408.00118) · [GLM-130B 的训练记录](https://arxiv.org/abs/2210.02414) · [Z-loss](https://github.com/google-research/t5x/blob/main/t5x/losses.py) · [PyTorch 混合精度示例](https://docs.pytorch.org/docs/2.16/notes/amp_examples.html) · [数值精度说明](https://docs.pytorch.org/docs/2.16/notes/numerical_accuracy.html) · [2026 年有关有效学习率的研究](https://arxiv.org/abs/2608.24814) · [NVIDIA Xid](https://docs.nvidia.com/deploy/xid-errors/index.html) · [2026 年的 TrainSDC 研究](https://arxiv.org/abs/2608.30769) · [torchrun 的弹性启动说明](https://docs.pytorch.org/docs/2.16/distributed/elastic/run.html) · [PyTorch 分布式检查点文档](https://docs.pytorch.org/docs/2.16/distributed/checkpoint.html) · [TorchData 的状态化加载器](https://docs.pytorch.org/data/main/torchdata.stateful_dataloader.html) · [PyTorch 分布式通信说明](https://docs.pytorch.org/docs/2.16/distributed.html) · [Llama 3 技术报告](https://arxiv.org/abs/2407.21783) · [OPT-175B 的报告](https://arxiv.org/abs/2205.01068) · [BLOOM 的训练报告](https://arxiv.org/abs/2211.05100)
### 为什么第十三步的损失变成了九倍
- Loss spike 的典型形态与成因 ~15
- 发散（divergence）与 NaN
- 注意力 logits 增长与熵坍缩 ~12
- 输出 logits 漂移与 z-loss
- 大激活 / 离群维度
- Adam 的 β2 与更新突变
- 数据坏批次引发的尖峰
- 损失平台与慢学习
- 训练–推理数值不一致
### 哪一种改动能修复这次异常
- QK-Norm、logit soft-cap
- 嵌入层梯度缩小
- 更低学习率 / 更长 warmup
- 跳过坏数据批次并回滚 ~12
- 回退到最近 checkpoint 并重排数据
- 混合精度的敏感算子保持高精度
- 梯度范数与参数范数监控 ~12
- 权重衰减与参数尺度控制
- 初始化与 μP 带来的稳定性
### 八份分片只写完七份，怎样恢复
- 硬件故障与作业中断：GPU、网卡、光模块和显存 ECC ~12
- 静默数据错误（SDC）的检测
- 节点掉线与弹性训练
- 检查点策略：频率、异步、分片
- 数据加载器、预取和游标恢复，验证已提交样本不重不漏
- 监控大盘：loss、吞吐、MFU、温度、通信时间 ~12
- 慢节点（straggler）检测
- 读训练记录：Llama 3、OPT-175B 与 BLOOM 的分母 ~15
- 事后复盘模板

## 6.7 混合专家模型 MoE {pace=13}
> goal: 从八张卡片的去向算出每个专家收到的任务数，核对激活参数、漏单与跨机传输。
> lab: 实现双选前馈层和均衡损失，区分三种掉落率，穷举两台机器的六种摆法。
> verified: 2026-12-20
> src: [Shazeer 等人的稀疏门控层](https://arxiv.org/abs/1701.06538) · [Mixtral](https://arxiv.org/abs/2401.04088) · [Switch Transformer](https://arxiv.org/abs/2101.03961) · [GShard](https://arxiv.org/abs/2006.16668) · [GLaM](https://arxiv.org/abs/2112.06905) · [Expert Choice](https://arxiv.org/abs/2202.09368) · [DeepSeek-V3 报告第 2.1.2 节](https://arxiv.org/abs/2412.19437) · [DeepSeekMoE](https://arxiv.org/abs/2401.06066) · [DeepSeek-V4-Flash 的公开配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) · [参考实现](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/inference/model.py) · [ST-MoE](https://arxiv.org/abs/2202.08906) · [Megatron Core 的 MoE 文档](https://docs.nvidia.com/megatron/moe) · [Mixtral 配置](https://huggingface.co/mistralai/Mixtral-8x7B-v0.1/blob/main/config.json) · [稀疏升级](https://arxiv.org/abs/2212.05055) · [gpt-oss 模型卡](https://arxiv.org/abs/2508.10925) · [Grok-1](https://github.com/xai-org/grok-1/blob/main/run.py) · [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) · [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json) · [Kimi K2 Base](https://huggingface.co/moonshotai/Kimi-K2-Base/blob/main/config.json) · [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json) · [2026 年的一组 MoE 预训练实验](https://arxiv.org/abs/2609.08690)
### 八张卡为什么用不满十六个空位
- 稀疏激活与每个位置用到的参数 ~12
- 稀疏门控 MoE（Shazeer 2017）
- 路由器（gate）：线性层 + softmax + top-k ~15
- 前馈专家与公共注意力
- 容量因子与 token 丢弃
- Switch Transformer：top-1 路由
- GShard 与 GLaM
- MoE 的参数量与矩阵乘法开销
- 比较相同计算预算与相同时间预算下的验证损失
### 门能学会绕开队伍吗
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
### 换个座位，关店时间会提前吗
- 专家并行（EP）与 All-to-All 通信 ~20
- 通信与计算重叠
- 训练中的负载不均与 straggler
- 推理中的 MoE：专家显存占用与批处理 ~15
- 专家卸载与动态加载
- MoE 的微调与 RLHF 的难点
- 把稠密模型升级为 MoE（upcycling）~12
- 细粒度量化与 MoE
- 代表模型：Mixtral、DeepSeek-V3、Qwen-MoE、Grok、Kimi K2、gpt-oss ~15

## 6.8 代表模型解剖 {pace=13}
> goal: 分开记录训练量、激活量、评测条件与运行开销，能指出技术报告支持和没有支持的判断。
> lab: 用 Llama 3 报告整理二十项工程检查，再为 16 GiB 的分店核算离线运行条件。
> verified: 2026-12-19
> src: [2018 年的 GPT](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) · [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) · [GPT-3](https://arxiv.org/abs/2005.14165) · [InstructGPT](https://arxiv.org/abs/2203.02155) · [GPT-4 技术报告第 3 节](https://arxiv.org/abs/2303.08774) · [OpenAI o1 系统卡](https://arxiv.org/abs/2412.16720) · [o3 与 o4-mini 系统卡](https://openai.com/index/o3-o4-mini-system-card/) · [gpt-oss 模型卡表 1](https://arxiv.org/abs/2508.10925) · [第一代 LLaMA](https://arxiv.org/abs/2302.13971) · [第二代 Llama 2](https://arxiv.org/abs/2307.09288) · [The Llama 3 Herd of Models 第三版 PDF](https://arxiv.org/pdf/2407.21783v3) · [Llama 3.1 405B 模型卡](https://huggingface.co/meta-llama/Llama-3.1-405B) · [Llama 4 的模型卡](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) · [Qwen](https://arxiv.org/abs/2309.16609) · [Qwen2](https://arxiv.org/abs/2407.10671) · [Qwen2.5](https://arxiv.org/abs/2412.15115) · [Qwen3](https://arxiv.org/abs/2505.09388) · [Qwen3.5-Omni](https://arxiv.org/abs/2604.15804) · [DeepSeek LLM](https://arxiv.org/abs/2401.02954) · [V2](https://arxiv.org/abs/2405.04434) · [V3](https://arxiv.org/abs/2412.19437) · [R1](https://arxiv.org/abs/2501.12948) · [Kimi K2](https://arxiv.org/abs/2507.20534) · [GLM-5](https://arxiv.org/abs/2602.15763) · [Yi](https://arxiv.org/abs/2403.04652) · [Baichuan 2](https://arxiv.org/abs/2309.10305) · [MiniMax-01](https://arxiv.org/abs/2501.08313) · [Mistral 7B v0.1](https://arxiv.org/abs/2310.06825) · [Mixtral 8×7B](https://arxiv.org/abs/2401.04088) · [Ministral 3B 与 8B 的早期版本](https://mistral.ai/news/ministraux) · [初代 Gemma](https://arxiv.org/abs/2403.08295) · [Gemma 2](https://arxiv.org/abs/2408.00118) · [Gemma 3](https://arxiv.org/abs/2503.19786) · [Phi-1](https://arxiv.org/abs/2306.11644) · [Pythia](https://arxiv.org/abs/2304.01373) · [OLMo](https://arxiv.org/abs/2402.00838) · [OLMo 2](https://arxiv.org/abs/2501.00656) · [Olmo 3](https://github.com/allenai/OLMo-core) · [Falcon](https://arxiv.org/abs/2311.16867) · [MPT-7B 的发布文章](https://www.databricks.com/blog/mpt-7b) · [StarCoder](https://arxiv.org/abs/2305.06161) · [DeepSeek-Coder](https://arxiv.org/abs/2401.14196) · [Claude 4 系统卡](https://www-cdn.anthropic.com/6d8a8055020700718b0c49369f60816ba2a7c285/Claude%204%20System%20Card.pdf) · [Gemini 1.5 报告](https://arxiv.org/abs/2403.05530) · [公开配置](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json)
### GPT 各代分别改了哪一项
- GPT-1 / 2 / 3 的架构与数据
- GPT-3 的 few-shot 评估设计 ~12
- InstructGPT 的三阶段流程
- GPT-4 技术报告披露的信息与可预测扩展 ~12
- 推理模型 o1 / o3 系列的公开信息
- gpt-oss 的公开架构、总参数和激活量
### 从 Llama 的训练记录提取二十项检查
- LLaMA-1：公开数据训练的高效模型
- LLaMA-2：RLHF 与 Ghost Attention
- Llama 3 / 3.1：405B 稠密模型的训练量、词表和窗口 ~20
- LLaMA-3 的数据管线与后训练流程 ~15
- LLaMA-3 的并行与故障统计
- LLaMA-4：MoE 与原生多模态（公开信息）
### 换一份报告，哪些数字还可比
- Qwen 1 / 2 / 2.5 / 3 的演进与数据规模 ~12
- DeepSeek-LLM → V2 → V3 → R1 的演进 ~20
- DeepSeek-V3 的 FP8 训练与 DualPipe ~20
- Kimi、GLM、Yi、Baichuan、MiniMax 的特点
- Mistral / Mixtral 与 Ministral
- Gemma 1 / 2 / 3
- Phi 系列：教科书数据 ~12
- OLMo、OLMo 2、Pythia 的训练材料与中间检查点
- Falcon、MPT、StarCoder、DeepSeek-Coder
- 闭源模型的公开信息：Claude、Gemini 技术报告要点
### 给分店写一页有条件的选型意见
- 技术报告的标准结构
- 提取：数据、架构、训练、后训练、评测
- 对比表的建立
- 识别「没说的部分」

## 6.9 小模型、蒸馏与高效预训练 {pace=12}
> goal: 为 16 GiB 的分店选择小助手，区分模型缩小、蒸馏和减少训练开销的不同条件。
> lab: 估算 7B 教师与 0.5B 学生的预算，在两参数学生上实跑同阅读量的直接训练和蒸馏，并测试过期教师。
> verified: 2026-12-19
> src: [SmolLM2 报告第 6 节](https://arxiv.org/abs/2502.02737) · [Qwen2 表 1](https://arxiv.org/abs/2407.10671) · [Phi-1](https://arxiv.org/abs/2306.11644) · [MobileLLM](https://arxiv.org/abs/2402.14905) · [公开的 SmolLM2-135M 配置](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/config.json) · [Minitron 的研究](https://arxiv.org/abs/2407.14679) · [Sheared LLaMA](https://arxiv.org/abs/2310.06694) · [Gemma 2](https://arxiv.org/abs/2408.00118) · [Llama 3.2 官方模型卡](https://github.com/meta-llama/llama-models/blob/main/models/llama3_2/MODEL_CARD.md) · [知识蒸馏](https://arxiv.org/abs/1503.02531) · [序列级蒸馏](https://arxiv.org/abs/1606.07947) · [中间层和注意力蒸馏](https://arxiv.org/abs/1909.10351) · [在策略蒸馏](https://arxiv.org/abs/2306.13649) · [2026 年一项预训练研究](https://arxiv.org/abs/2611.11598) · [2026 年的预训练对照](https://arxiv.org/abs/2605.23857) · [2026 年的字节前缀方法](https://arxiv.org/abs/2607.22334) · [LoRA](https://arxiv.org/abs/2106.09685) · [GaLore](https://arxiv.org/abs/2403.03507) · [模型增长研究](https://arxiv.org/abs/2303.00980) · [关于深度增长与层重复的研究](https://arxiv.org/abs/2610.31421) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [Nemotron 3 Super](https://docs.nvidia.com/nemotron/nightly/nemotron/super3/pretrain.html)
### 分店的小助手怎样省下空间
- 小模型的价值：端侧、低成本、专用
- 过训练小模型：SmolLM、Qwen-0.5B、Phi
- 高质量数据、教材与合成样例
- 深而窄 vs 浅而宽（MobileLLM）
- 词表大小对小模型的比例问题
- 结构化剪枝与恢复训练：Minitron、Sheared LLaMA ~15
- 预训练中的蒸馏：Gemma-2 / LLaMA-3.2 ~15
### 老师只说第一名，学生会丢掉什么
- Logits 蒸馏（KL）
- 序列级蒸馏
- 中间层 / 注意力蒸馏
- 在策略蒸馏与学生生成的前文 ~15
- 师生容量差距问题
- 跨 tokenizer 蒸馏
### 同样看一百遍，费用算给谁
- 低秩与稀疏分别节省什么
- 渐进式增长：先小后大（模型增长）
- 权重继承与模型扩展（深度堆叠）~12
- 低精度训练：FP8 / FP4 预训练 ~15
- 数据高效：选择性训练、数据剪枝
- 小算力预算的科研：预算分配与可复现基线
