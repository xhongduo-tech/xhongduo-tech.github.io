---
part: 4
title: 自然语言处理基础
subtitle: 文本如何变成数字：分词、词向量、语言模型、序列到序列与注意力的诞生
---
## 4.1 语言与文本处理 {pace=9}
> goal: 从一条查书留言里找出对象、条件和意图，区分原文、检索键与可用来回答的证据。
> lab: 清洗两份中英训练集，复算词频、Zipf 和 Heaps 双对数图，再用库存快照验收三种查询结果。
> verified: 2026-12-19
> src: [语言处理教材](https://web.stanford.edu/~jurafsky/slp3/) · [土耳其语领属形态](https://universaldependencies.org/tr/feat/Number-psor.html) · [东亚文字](https://www.unicode.org/versions/Unicode18.0.0/core-spec/chapter-18/) · [Unicode 规范化](https://www.unicode.org/reports/tr15/) · [文本边界](https://www.unicode.org/reports/tr29/) · [OpenCC](https://github.com/BYVoid/OpenCC) · [去重研究](https://arxiv.org/abs/2107.06499) · [fastText 语言识别](https://fasttext.cc/docs/en/language-identification.html) · [UD 发布记录](https://universaldependencies.org/) · [中文 GSD](https://universaldependencies.org/treebanks/zh_gsd/index.html) · [英语 EWT](https://universaldependencies.org/treebanks/en_ewt/index.html) · [CoNLL-U 格式](https://universaldependencies.org/format.html) · [Zipf 和 Heaps 的关系](https://arxiv.org/abs/1412.4577) · [词袋与 TF-IDF](https://scikit-learn.org/stable/modules/feature_extraction.html) · [Python SQLite](https://docs.python.org/3/library/sqlite3.html)
### 读者问还有两本，店员该把书留下吗
- 语音、词法、句法、语义、语用五个层次
- 语素、词、短语、句子、篇章
- 词性（POS）与句法树：成分句法与依存句法
- 歧义：词汇歧义、结构歧义、指代歧义
- 语义：词义、组合语义、分布假说与分布式表示 ~12
- 语用：意图、会话含义、言语行为
- 中文特点：无空格分词、词边界、量词、语序
- 多语言：形态丰富语言、黏着语、孤立语
- 书写系统：字母、音节文字与汉字的形音义
### 从两个相同的店名到二十六万个词次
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
### 找到书名以后，还缺哪份证据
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
> goal: 给出一条留言的词元预算，解释半个汉字、模板和续写边界怎样改变实际编号与开销。
> lab: 手写字节级 BPE，训练三张中英配比不同的词表，逐号与 tiktoken 比对，再核算两种语言各自的长度。
> verified: 2026-12-19
> src: [BPE 与开放词表](https://aclanthology.org/P16-1162/) · [WordPiece 教学近似](https://huggingface.co/learn/llm-course/en/chapter6/6) · [Unigram 与采样](https://arxiv.org/abs/1804.10959) · [BPE-dropout](https://arxiv.org/abs/1910.13267) · [SentencePiece](https://arxiv.org/abs/1808.06226) · [规范化配置](https://github.com/google/sentencepiece) · [tiktoken](https://github.com/openai/tiktoken) · [Tokenizers 1.0](https://pypi.org/project/tokenizers/1.0.0/) · [算术分组](https://arxiv.org/abs/2402.14903) · [书写系统与长度](https://arxiv.org/abs/2602.11174) · [词表扩充](https://huggingface.co/docs/transformers/main_classes/tokenizer) · [调整嵌入表](https://huggingface.co/docs/transformers/main_classes/model) · [对话模板](https://huggingface.co/docs/transformers/chat_templating) · [生成选项](https://huggingface.co/docs/transformers/main_classes/text_generation) · [ByT5](https://arxiv.org/abs/2105.13626) · [Charformer](https://arxiv.org/abs/2106.12672) · [BLT](https://arxiv.org/abs/2412.09871) · [VQ-VAE](https://arxiv.org/abs/1711.00937) · [EnCodec](https://arxiv.org/abs/2210.13438)
### 两步能写完「点积」吗
- 词级、字符级、字节级的取舍
- OOV 问题与开放词表
- 词表大小与序列长度的权衡
- 压缩率（字节 / token）作为指标 ~12
- 分词对模型能力的影响：算术、拼写、多语言
- 区分分词边界、解码错误、预算截断和模型错误
### 从三个汉字开始训练分词器
- BPE：字节对编码的训练流程 ~20
- BPE 的合并规则表与编码过程
- Byte-level BPE：256 个基础字节 ~15
- WordPiece：似然动机、近似分数与最长匹配
- Unigram Language Model：EM 剪枝 ~15
- SentencePiece：把空格当作符号
- 预分词（pre-tokenization）与正则切分模式 ~12
- 特殊 token：BOS / EOS / PAD / UNK / SEP / MASK
- 添加自定义 token 与 resize embedding
- BPE-dropout 与分词正则化
### 换一批训练句，给同一条留言重新计价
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
> goal: 从邻词计数构造词向量，解释什么样的上下文会让两个词靠近，并判断何时需要整句线索。
> lab: 手写负采样 Skip-gram，在英语 EWT 上训练 32 维和 64 维词表，画近邻图并逐题检查 36 道类比。
> verified: 2026-12-19
> src: [截断 SVD 与 LSA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.TruncatedSVD.html) · [神经概率语言模型](https://jmlr.org/papers/v3/bengio03a.html) · [Word2Vec](https://arxiv.org/abs/1301.3781) · [负采样与子采样](https://arxiv.org/abs/1310.4546) · [GloVe](https://aclanthology.org/D14-1162/) · [fastText 词向量](https://aclanthology.org/Q17-1010/) · [词向量偏见](https://arxiv.org/abs/1607.06520) · [词级评估](https://aclanthology.org/2026.starsem-conference.32/) · [ELMo](https://aclanthology.org/N18-1202/) · [ULMFiT](https://aclanthology.org/P18-1031/) · [BERT](https://aclanthology.org/N19-1423/) · [SIF](https://github.com/PrincetonML/SIF) · [Sentence-BERT](https://aclanthology.org/D19-1410/) · [跨语言对齐](https://arxiv.org/abs/1702.03859) · [空间各向异性](https://aclanthology.org/D19-1006/) · [英语 EWT](https://universaldependencies.org/treebanks/en_ewt/index.html)
### 给词重新编号以后，谁还和谁接近
- one-hot 的局限
- 分布假说与上下文的选择
- 共现矩阵与 PMI / PPMI
- 基于 SVD 的 LSA
- 神经语言模型（Bengio 2003）中的 embedding
### 从 day 到 days，能推到 weeks 吗
- Word2Vec：CBOW 与 Skip-gram ~15
- 负采样与层次 softmax ~15
- 子采样高频词
- GloVe：全局共现的对数双线性模型 ~12
- fastText：子词 n-gram
- 词向量的类比性质与线性结构
- 词向量隐含的偏见
- 评估：词相似度、类比、下游任务
- 嵌入维度的选择
### 读书和订座，为什么都写 book
- 静态嵌入的一词多义问题
- ELMo：双向 LSTM 的上下文表示 ~12
- ULMFiT 与语言模型迁移学习
- 从静态到上下文：ELMo 和 BERT 在哪里合并双向信息
- 句向量：平均池化、SIF、Sentence-BERT ~12
- 跨语言词嵌入与对齐
- 嵌入空间的各向异性

## 4.4 传统语言模型 {pace=11}
> goal: 为一段完整留言分配概率，解释遇到新搭配怎样留出概率，以及哪些条件不同就不能直接比困惑度。
> lab: 手算八张便条的插值 Kneser–Ney，在 17,901 个位置上比较三元模型和两种神经网络，并从三元模型采样。
> verified: 2026-12-19
> src: [n-gram 与平滑](https://web.stanford.edu/~jurafsky/slp3/old_feb24/3.pdf) · [平滑对照研究](https://aclanthology.org/P96-1041/) · [Kneser–Ney](https://www.nltk.org/api/nltk.lm.smoothing.html) · [Web 1T](https://catalog.ldc.upenn.edu/LDC2006T13) · [KenLM](https://aclanthology.org/W11-2123/) · [Infini-gram](https://arxiv.org/abs/2401.17377) · [连续缓存](https://arxiv.org/abs/1612.04426) · [前馈语言模型](https://jmlr.org/papers/v3/bengio03a.html) · [循环语言模型](https://www.isca-archive.org/interspeech_2010/mikolov10_interspeech.html) · [LSTM 正则化](https://arxiv.org/abs/1409.2329) · [自适应 softmax](https://arxiv.org/abs/1609.04309) · [采样 softmax](https://www.tensorflow.org/api_docs/python/tf/nn/sampled_softmax_loss) · [ULMFiT](https://aclanthology.org/P18-1031/) · [长程依赖](https://arxiv.org/abs/1211.5063) · [PTB](https://catalog.ldc.upenn.edu/LDC99T42) · [WikiText](https://arxiv.org/abs/1609.07843) · [十亿词基准](https://arxiv.org/abs/1312.3005) · [困惑度与任务表现](https://aclanthology.org/2026.emnlp-main.110/) · [英语 EWT](https://universaldependencies.org/treebanks/en_ewt/index.html)
### 给没见过的搭配留多少概率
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
### 两种神经网络能超过查表吗
- 前馈神经语言模型（NNLM）
- RNN 语言模型
- 字符级 vs 词级语言模型
- Softmax 加速：adaptive softmax、sampled softmax
- Mikolov RNNLM 与 LSTM LM
- 语言模型作为通用 NLP 预训练目标
- 条件语言模型：给定输入，逐步预测输出词元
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
