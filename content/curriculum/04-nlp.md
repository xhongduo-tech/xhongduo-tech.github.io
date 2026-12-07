---
part: 4
title: 自然语言处理基础
subtitle: 文本如何变成数字：分词、词向量、语言模型、序列到序列与注意力的诞生
---
## 4.1 语言与文本处理 {pace=9}
> goal: 理解自然语言的结构性质，并能完成文本清洗与基础统计。
> lab: 对一份中英混合语料做清洗、统计词频，验证 Zipf 定律并画出 log-log 图。
### 语言学基础
- 语音、词法、句法、语义、语用五个层次
- 语素、词、短语、句子、篇章
- 词性（POS）与句法树：成分句法与依存句法
- 歧义：词汇歧义、结构歧义、指代歧义
- 语义：词义、组合语义、分布式语义假设 ~12
- 语用：意图、会话含义、言语行为
- 中文特点：无空格分词、词边界、量词、语序
- 多语言：形态丰富语言、黏着语、孤立语
- 书写系统：字母、音节文字、表意文字
### 文本处理
- Unicode、UTF-8 编码与代码点 ~12
- 规范化：NFC / NFD / NFKC / NFKD
- 大小写、标点、空白处理
- 繁简转换、全半角
- 正则表达式
- 句子切分与篇章切分
- 去重：精确去重与近似去重
- 语言识别：fastText langid
- 文本清洗：HTML、噪声、乱码、模板文本
- 统计规律：Zipf 定律与 Heaps 定律
- 词袋模型与 TF-IDF
- n-gram 统计与共现矩阵
### 经典 NLP 任务
- 文本分类、情感分析
- 命名实体识别 NER
- 关系抽取与信息抽取
- 机器翻译
- 摘要生成
- 问答：抽取式、生成式、开放域
- 阅读理解
- 共指消解
- 语义解析与 Text-to-SQL
- 对话系统：任务型与闲聊
- 自然语言推断 NLI

## 4.2 分词与 Tokenization {pace=12}
> goal: 彻底搞懂 tokenizer：为什么需要、怎么训练、有哪些坑，并能手写 BPE。
> lab: 从零实现 byte-level BPE 的训练与编码 / 解码，并与 tiktoken 或 HF tokenizers 对齐结果。
### 为什么要分词
- 词级、字符级、字节级的取舍
- OOV 问题与开放词表
- 词表大小与序列长度的权衡
- 压缩率（字节 / token）作为指标 ~12
- 分词对模型能力的影响：算术、拼写、多语言
- 分词是 LLM 很多怪异行为的根源
### 主流算法
- BPE：字节对编码的训练流程 ~20
- BPE 的合并规则表与编码过程
- Byte-level BPE：256 个基础字节 ~15
- WordPiece：基于似然的合并
- Unigram Language Model：EM 剪枝 ~15
- SentencePiece：把空格当作符号
- 预分词（pre-tokenization）与正则切分模式 ~12
- 特殊 token：BOS / EOS / PAD / UNK / SEP / MASK
- 添加自定义 token 与 resize embedding
- BPE-dropout 与分词正则化
### 工程与细节
- tiktoken、HF tokenizers、SentencePiece 的使用
- 训练 tokenizer 的语料选择与采样
- 词表大小的选择：32k / 50k / 100k / 150k+
- 多语言词表设计与语种均衡
- 中文 tokenization 的现状：字、词与字节
- 代码与数字的切分：逐位数字切分的利弊 ~12
- 空白与缩进 token 对代码模型的影响
- 聊天模板与角色 token（chat template） ~12
- 训练 / 推理 tokenization 不一致的坑
- Token healing 与前缀边界问题
- 词表扩充与适配新语言 ~12
- 字符串长度 / token 数估算与 API 计费
- 无 tokenizer 方法：ByT5、Charformer、BLT（预览）
- 视觉 / 音频 tokenization（预览）

## 4.3 词向量与嵌入 {pace=11}
> goal: 理解分布式表示的由来，并能训练与评估词向量。
> lab: 实现 skip-gram with negative sampling，在小语料上训练并做类比任务与最近邻可视化。
### 离散到连续
- one-hot 的局限
- 分布式假设：「观其伴而知其意」
- 共现矩阵与 PMI / PPMI
- 基于 SVD 的 LSA
- 神经语言模型（Bengio 2003）中的 embedding
### 词向量模型
- Word2Vec：CBOW 与 Skip-gram ~15
- 负采样与层次 softmax ~15
- 子采样高频词
- GloVe：全局共现的对数双线性模型 ~12
- fastText：子词 n-gram
- 词向量的类比性质与线性结构
- 词向量隐含的偏见
- 评估：词相似度、类比、下游任务
- 嵌入维度的选择
### 上下文化表示
- 静态嵌入的一词多义问题
- ELMo：双向 LSTM 的上下文表示 ~12
- ULMFiT 与迁移学习的开端
- 从静态到上下文：BERT 之前的最后一步
- 句向量：平均池化、SIF、Sentence-BERT ~12
- 跨语言词嵌入与对齐
- 嵌入空间的各向异性

## 4.4 传统语言模型 {pace=11}
> goal: 把「语言模型」定义清楚：它是什么、怎么评估、传统方法的上限在哪里。
> lab: 实现带 Kneser–Ney 平滑的 trigram 语言模型，在测试集上计算困惑度并采样文本。
### 统计语言模型
- 语言模型的定义：P(w1…wn) 的建模
- 链式法则与马尔可夫假设
- unigram / bigram / trigram 与 n-gram
- 极大似然估计与稀疏性问题
- 平滑：加一、Good–Turing、插值、回退
- Kneser–Ney 平滑 ~15
- 困惑度的计算与解读 ~12
- 大规模 n-gram：Google Web 1T、KenLM
- 采样与生成：n-gram 的「胡说」
- 缓存与主题自适应模型（了解）
### 神经语言模型
- 前馈神经语言模型（NNLM）
- RNN 语言模型
- 字符级 vs 词级语言模型
- Softmax 加速：adaptive softmax、sampled softmax
- Mikolov RNNLM 与 LSTM LM
- 语言模型作为通用 NLP 预训练目标
- 条件语言模型与语言模型的统一视角：一切皆下一个 token
- 长程依赖与上下文长度的早期探索
- 训练与评估：bits-per-token、数据集（PTB、WikiText、One Billion Word）

## 4.5 序列到序列与注意力 {pace=12}
> goal: 理解注意力机制是如何作为 Seq2Seq 瓶颈的解药而诞生的。
> lab: 实现带 Bahdanau 注意力的 GRU Seq2Seq 做日期格式转换，并可视化注意力对齐矩阵。
### Seq2Seq
- 编码器–解码器架构
- 定长向量瓶颈与长句退化
- 反转输入等小技巧
- 解码：贪心、Beam Search、长度惩罚
- 覆盖惩罚与重复问题
- 指针网络与 Copy 机制
- 神经机器翻译的演进：GNMT
### 注意力的诞生
- 对齐的思想：解码时回看源句
- Bahdanau（加性）注意力 ~15
- Luong（乘性）注意力
- 注意力权重的可视化与对齐解释
- 软注意力 vs 硬注意力
- 全局注意力与局部注意力
- 自注意力的萌芽：Cheng 2016、Decomposable Attention
- 记忆网络与神经图灵机（了解）
- 卷积 Seq2Seq（ConvS2S）
- 从「RNN + 注意力」到「只有注意力」的转折
### 预训练前夜
- 迁移学习在 NLP 中的早期失败与成功
- 多任务学习与 decaNLP
- 语言模型预训练的两种路线：feature-based 与 fine-tuning
- GPT-1 与 BERT 的登场（预览）

## 4.6 NLP 任务评估 {pace=9}
> goal: 熟悉 NLP 与生成任务的传统评估指标及其局限。
> lab: 对同一组翻译结果分别计算 BLEU、chrF、BERTScore，并与人工偏好做相关性分析。
### 指标
- BLEU：n-gram 精确率与简短惩罚 ~12
- ROUGE：召回导向
- METEOR 与 chrF
- BERTScore 与基于嵌入的指标
- COMET、BLEURT 等学习型指标
- 精确匹配（EM）与 F1 在问答中的使用
- pass@k 在代码生成中的使用 ~12
- 困惑度作为内在指标的局限
- 人工评估：偏好、绝对打分、一致性（Kappa）
- 经典基准：GLUE、SuperGLUE、SQuAD
- 指标的饱和与 Goodhart 定律
