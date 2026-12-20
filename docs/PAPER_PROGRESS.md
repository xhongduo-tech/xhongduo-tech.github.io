# 论文精读覆盖情况

[进入精读目录](https://xhongduo-tech.github.io/article/)　核心 48 篇，拓展 109 篇，共 2778 条原文批注和 157 组自测。

全书各章的资料区有 1,249 条可按来源标识合并的 arXiv、ACL Anthology 和 PMLR 记录。加入精读稿后共 1,249 条，仍有 1,092 条未关联精读。不同出版版本可能分别计数，其他来源和只在正文出现的链接未计入。引用章数只能说明在本书中的复用程度。

## 各卷引用

一篇论文在同一卷内只计一次，跨卷引用分别计入各卷。按原始引用统计，精读稿另列的推荐章节不参与计数。

| 卷 | 来源记录 | 有精读 | 未关联 |
|---|---:|---:|---:|
| Vol. I 数学与编程 | 48 | 16 | 32 |
| Vol. II 语言与模型 | 327 | 73 | 254 |
| Vol. III 训练与对齐 | 323 | 79 | 244 |
| Vol. IV 推理与应用 | 390 | 65 | 325 |
| Vol. V 评测与实践 | 413 | 68 | 345 |

## 逐段稿与选段稿

逐段稿列明正文、附录与图表范围，附有可运行算例和延伸文献。其余稿件讲解选段。核心篇均附有教学实验，实验用于复核关键计算或假设。

| 论文 | 批注数 | 逐段精读范围 |
|---|---:|---|
| [word2vec](https://xhongduo-tech.github.io/article/1301.3781/) | 68 | 按第 3 版从摘要读到第 7 节，逐段讲解正文、五个编号公式、图 1、表 1 至 8。保留链接和致谢的用途说明，文献表不逐条注释。 |
| [BPE](https://xhongduo-tech.github.io/article/1508.07909/) | 98 | 按第五版第 1 至 9 页逐段覆盖摘要、正文、算法 1、三幅图、五张表、方法脚注和致谢，略去署名、资助脚注与参考文献逐条解读。 |
| [Transformer](https://xhongduo-tech.github.io/article/1706.03762/) | 106 | 按 arXiv 第七版逐段覆盖摘要、第 1 至 7 节、致谢、四张表与五幅图，含附录三幅注意力图和方法脚注，略去署名单位、出版声明与参考文献逐条解读。 |
| [GLU 与 SwiGLU](https://xhongduo-tech.github.io/article/2002.05202/) | 30 | 精读摘要、正文第 1 至 4 节、公式 1 至 6、四张实验表与三条脚注。第 4、5 页的文献清单供查阅。 |
| [知识蒸馏](https://xhongduo-tech.github.io/article/1503.02531/) | 64 | 按首版第 1 至 9 页逐段精读摘要、引言、方法、实验、讨论与致谢，覆盖五个编号公式和五张表，略去作者单位脚注与逐条参考文献。 |
| [PPO](https://xhongduo-tech.github.io/article/1707.06347/) | 113 | 按 arXiv 第 2 版逐段读摘要、第 1 至 7 节及附录 A、B，覆盖式 1 至 12、算法 1、六幅图和六张表，并按显示精度复算 49 款游戏的末段胜负，略去致谢和参考文献。 |
| [DPO](https://xhongduo-tech.github.io/article/2305.18290/) | 208 | 按 arXiv 第 2 版逐段读摘要、正文第 1 至 7 节和附录 A 至 D，覆盖式 1 至 22、图 1 至 5、表 1 至 10 及问卷计数，略去逐条书目、人名和样例全文翻译。 |
| [DeepSeek-R1](https://xhongduo-tech.github.io/article/2501.12948/) | 87 | 逐段阅读第 1 版摘要及正文第 1 至 5 节，含三幅图、六张表、三个编号公式、评测估计量和局限。第 17 至 22 页书目与贡献者名单不逐条批注。 |
| [GPipe](https://xhongduo-tech.github.io/article/1811.06965/) | 95 | 对照第 1 版逐段读第 1 至 9 页的摘要、引言、相关工作、方法、实验、讨论与结论，含全部四幅图、三张表及实验脚注，略去作者信息、致谢和参考文献。 |
| [FlashAttention](https://xhongduo-tech.github.io/article/2205.14135/) | 221 | 对照第 1 版逐段读摘要、正文及附录 A 至 E，覆盖式 1 至 6、算法 0 至 5、全部证明、4 幅图、20 张表、4 条脚注和实现致谢，略去署名、资助声明及参考文献表。 |
| [投机解码](https://xhongduo-tech.github.io/article/2211.17192/) | 137 | 逐段核读第 1 版摘要、正文第 1 至 6 节和附录 A.1 至 A.4，覆盖算法 1、五幅图、四张表及采样证明，略去致谢与参考文献。 |
| [BitNet b1.58](https://xhongduo-tech.github.io/article/2402.17764/) | 64 | 按第 1 版逐段读第 1 至 6 页的摘要、正文和未来方向，含三幅图、四张表、三条编号公式及技术链接脚注，略去作者信息和参考文献表。 |

## 来源阅读优先级

优先指主线方法、基础文献和关键验证，进阶指重要变体或对照，专题供具体任务查阅。按书内学习依赖划分，不代表论文引用排名。

| 阅读次序 | 已有精读 | 仅原文 |
|---|---:|---:|
| 优先 | 63 | 132 |
| 进阶 | 94 | 376 |
| 专题 | 0 | 584 |

## 阅读顺序

| 专题 | 层次 | 精读与原文 | 批注数 |
|---|---|---|---:|
| 基础方法 | 核心 | [word2vec](https://xhongduo-tech.github.io/article/1301.3781/) · [v3](https://arxiv.org/abs/1301.3781v3) | 68 |
| 基础方法 | 核心 | [BPE](https://xhongduo-tech.github.io/article/1508.07909/) · [v5](https://arxiv.org/abs/1508.07909v5) | 98 |
| 基础方法 | 拓展 | [Seq2Seq](https://xhongduo-tech.github.io/article/1409.3215/) · [v3](https://arxiv.org/abs/1409.3215v3) | 9 |
| 模型架构 | 核心 | [神经机器翻译与对齐](https://xhongduo-tech.github.io/article/1409.0473/) · [v7](https://arxiv.org/abs/1409.0473v7) | 11 |
| 模型架构 | 拓展 | [ResNet](https://xhongduo-tech.github.io/article/1512.03385/) · [v1](https://arxiv.org/abs/1512.03385v1) | 11 |
| 基础方法 | 核心 | [LayerNorm](https://xhongduo-tech.github.io/article/1607.06450/) · [v1](https://arxiv.org/abs/1607.06450v1) | 11 |
| 模型架构 | 拓展 | [RMSNorm](https://xhongduo-tech.github.io/article/1910.07467/) · [v1](https://arxiv.org/abs/1910.07467v1) | 9 |
| 基础方法 | 拓展 | [Adam](https://xhongduo-tech.github.io/article/1412.6980/) · [v9](https://arxiv.org/abs/1412.6980v9) | 11 |
| 基础方法 | 拓展 | [AdamW](https://xhongduo-tech.github.io/article/1711.05101/) · [v3](https://arxiv.org/abs/1711.05101v3) | 9 |
| 模型架构 | 核心 | [Transformer](https://xhongduo-tech.github.io/article/1706.03762/) · [v7](https://arxiv.org/abs/1706.03762v7) | 106 |
| 模型架构 | 核心 | [GLU 与 SwiGLU](https://xhongduo-tech.github.io/article/2002.05202/) · [v1](https://arxiv.org/abs/2002.05202v1) | 30 |
| 模型架构 | 拓展 | [QKNorm](https://xhongduo-tech.github.io/article/2010.04245/) · [v1](https://arxiv.org/abs/2010.04245v1) | 9 |
| 模型架构 | 核心 | [RoPE](https://xhongduo-tech.github.io/article/2104.09864/) · [v5](https://arxiv.org/abs/2104.09864v5) | 11 |
| 基础方法 | 拓展 | [ULMFiT](https://xhongduo-tech.github.io/article/1801.06146/) · [v5](https://arxiv.org/abs/1801.06146v5) | 9 |
| 基础方法 | 拓展 | [ELMo](https://xhongduo-tech.github.io/article/1802.05365/) · [v2](https://arxiv.org/abs/1802.05365v2) | 10 |
| 预训练 | 核心 | [BERT](https://xhongduo-tech.github.io/article/1810.04805/) · [v2](https://arxiv.org/abs/1810.04805v2) | 31 |
| 预训练 | 拓展 | [T5](https://xhongduo-tech.github.io/article/1910.10683/) · [v1](https://arxiv.org/abs/1910.10683v1) | 11 |
| 预训练 | 核心 | [GPT-3](https://xhongduo-tech.github.io/article/2005.14165/) · [v4](https://arxiv.org/abs/2005.14165v4) | 11 |
| 预训练 | 核心 | [Scaling Laws](https://xhongduo-tech.github.io/article/2001.08361/) · [v1](https://arxiv.org/abs/2001.08361v1) | 10 |
| 预训练 | 核心 | [Chinchilla](https://xhongduo-tech.github.io/article/2203.15556/) · [v1](https://arxiv.org/abs/2203.15556v1) | 11 |
| 预训练 | 拓展 | [μP 与 μTransfer](https://xhongduo-tech.github.io/article/2203.03466/) · [v2](https://arxiv.org/abs/2203.03466v2) | 11 |
| 模型架构 | 拓展 | [Switch Transformer](https://xhongduo-tech.github.io/article/2101.03961/) · [v3](https://arxiv.org/abs/2101.03961v3) | 12 |
| 预训练 | 核心 | [LLaMA](https://xhongduo-tech.github.io/article/2302.13971/) · [v1](https://arxiv.org/abs/2302.13971v1) | 11 |
| 预训练 | 核心 | [GPT-4](https://xhongduo-tech.github.io/article/2303.08774/) · [v6](https://arxiv.org/abs/2303.08774v6) | 12 |
| 预训练 | 核心 | [Qwen2](https://xhongduo-tech.github.io/article/2407.10671/) · [v1](https://arxiv.org/abs/2407.10671v1) | 10 |
| 预训练 | 拓展 | [Gemma 2](https://xhongduo-tech.github.io/article/2408.00118/) · [v1](https://arxiv.org/abs/2408.00118v1) | 9 |
| 预训练 | 拓展 | [Phi-1](https://xhongduo-tech.github.io/article/2306.11644/) · [v1](https://arxiv.org/abs/2306.11644v1) | 9 |
| 模型架构 | 拓展 | [Mistral 7B](https://xhongduo-tech.github.io/article/2310.06825/) · [v1](https://arxiv.org/abs/2310.06825v1) | 9 |
| 预训练 | 拓展 | [Kimi K2](https://xhongduo-tech.github.io/article/2507.20534/) · [v1](https://arxiv.org/abs/2507.20534v1) | 11 |
| 基础方法 | 核心 | [知识蒸馏](https://xhongduo-tech.github.io/article/1503.02531/) · [v1](https://arxiv.org/abs/1503.02531v1) | 64 |
| 预训练 | 拓展 | [多词元预测](https://xhongduo-tech.github.io/article/2404.19737/) · [v1](https://arxiv.org/abs/2404.19737v1) | 10 |
| 预训练 | 核心 | [Olmo 3](https://xhongduo-tech.github.io/article/2512.13961/) · [v1](https://arxiv.org/abs/2512.13961v1) | 9 |
| 预训练 | 核心 | [gpt-oss](https://xhongduo-tech.github.io/article/2508.10925/) · [v1](https://arxiv.org/abs/2508.10925v1) | 10 |
| 对齐与推理 | 核心 | [LoRA](https://xhongduo-tech.github.io/article/2106.09685/) · [v2](https://arxiv.org/abs/2106.09685v2) | 21 |
| 对齐与推理 | 拓展 | [QLoRA](https://xhongduo-tech.github.io/article/2305.14314/) · [v1](https://arxiv.org/abs/2305.14314v1) | 10 |
| 对齐与推理 | 核心 | [PPO](https://xhongduo-tech.github.io/article/1707.06347/) · [v2](https://arxiv.org/abs/1707.06347v2) | 113 |
| 对齐与推理 | 核心 | [InstructGPT](https://xhongduo-tech.github.io/article/2203.02155/) · [v1](https://arxiv.org/abs/2203.02155v1) | 41 |
| 对齐与推理 | 核心 | [Llama 2](https://xhongduo-tech.github.io/article/2307.09288/) · [v2](https://arxiv.org/abs/2307.09288v2) | 10 |
| 预训练 | 拓展 | [Llama 3](https://xhongduo-tech.github.io/article/2407.21783/) · [v3](https://arxiv.org/abs/2407.21783v3) | 11 |
| 对齐与推理 | 核心 | [DPO](https://xhongduo-tech.github.io/article/2305.18290/) · [v2](https://arxiv.org/abs/2305.18290v2) | 208 |
| 对齐与推理 | 拓展 | [SPIN](https://xhongduo-tech.github.io/article/2401.01335/) · [v1](https://arxiv.org/abs/2401.01335v1) | 9 |
| 对齐与推理 | 拓展 | [TRACE](https://xhongduo-tech.github.io/article/2607.13988/) · [v1](https://arxiv.org/abs/2607.13988v1) | 10 |
| 评测与安全 | 拓展 | [Constitutional AI](https://xhongduo-tech.github.io/article/2212.08073/) · [v1](https://arxiv.org/abs/2212.08073v1) | 10 |
| 对齐与推理 | 核心 | [思维链提示](https://xhongduo-tech.github.io/article/2201.11903/) · [v6](https://arxiv.org/abs/2201.11903v6) | 10 |
| 对齐与推理 | 核心 | [自一致性](https://xhongduo-tech.github.io/article/2203.11171/) · [v1](https://arxiv.org/abs/2203.11171v1) | 10 |
| 检索与应用 | 拓展 | [思维树](https://xhongduo-tech.github.io/article/2305.10601/) · [v1](https://arxiv.org/abs/2305.10601v1) | 9 |
| 对齐与推理 | 拓展 | [逐步验证](https://xhongduo-tech.github.io/article/2305.20050/) · [v1](https://arxiv.org/abs/2305.20050v1) | 11 |
| 对齐与推理 | 拓展 | [DeepSeekMath](https://xhongduo-tech.github.io/article/2402.03300/) · [v2](https://arxiv.org/abs/2402.03300v2) | 22 |
| 对齐与推理 | 核心 | [DeepSeek-R1](https://xhongduo-tech.github.io/article/2501.12948/) · [v1](https://arxiv.org/abs/2501.12948v1) | 87 |
| 对齐与推理 | 拓展 | [验证器的系统性误判](https://xhongduo-tech.github.io/article/2605.02909/) · [v3](https://arxiv.org/abs/2605.02909v3) | 12 |
| 对齐与推理 | 拓展 | [s1](https://xhongduo-tech.github.io/article/2501.19393/) · [v1](https://arxiv.org/abs/2501.19393v1) | 12 |
| 系统工程 | 核心 | [Megatron-LM](https://xhongduo-tech.github.io/article/1909.08053/) · [v1](https://arxiv.org/abs/1909.08053v1) | 10 |
| 系统工程 | 核心 | [ZeRO](https://xhongduo-tech.github.io/article/1910.02054/) · [v3](https://arxiv.org/abs/1910.02054v3) | 9 |
| 系统工程 | 核心 | [GPipe](https://xhongduo-tech.github.io/article/1811.06965/) · [v1](https://arxiv.org/abs/1811.06965v1) | 95 |
| 系统工程 | 核心 | [GPTQ](https://xhongduo-tech.github.io/article/2210.17323/) · [v1](https://arxiv.org/abs/2210.17323v1) | 10 |
| 系统工程 | 拓展 | [LLM.int8()](https://xhongduo-tech.github.io/article/2208.07339/) · [v1](https://arxiv.org/abs/2208.07339v1) | 9 |
| 系统工程 | 拓展 | [AWQ](https://xhongduo-tech.github.io/article/2306.00978/) · [v1](https://arxiv.org/abs/2306.00978v1) | 9 |
| 系统工程 | 拓展 | [NVFP4 预训练](https://xhongduo-tech.github.io/article/2610.24343/) · [v1](https://arxiv.org/abs/2610.24343v1) | 12 |
| 系统工程 | 拓展 | [MQA](https://xhongduo-tech.github.io/article/1911.02150/) · [v1](https://arxiv.org/abs/1911.02150v1) | 12 |
| 系统工程 | 拓展 | [GQA](https://xhongduo-tech.github.io/article/2305.13245/) · [v1](https://arxiv.org/abs/2305.13245v1) | 11 |
| 系统工程 | 核心 | [FlashAttention](https://xhongduo-tech.github.io/article/2205.14135/) · [v1](https://arxiv.org/abs/2205.14135v1) | 221 |
| 系统工程 | 拓展 | [FlashAttention-2](https://xhongduo-tech.github.io/article/2307.08691/) · [v1](https://arxiv.org/abs/2307.08691v1) | 9 |
| 系统工程 | 拓展 | [Ring Attention](https://xhongduo-tech.github.io/article/2310.01889/) · [v1](https://arxiv.org/abs/2310.01889v1) | 9 |
| 系统工程 | 核心 | [PagedAttention](https://xhongduo-tech.github.io/article/2309.06180/) · [v1](https://arxiv.org/abs/2309.06180v1) | 36 |
| 系统工程 | 核心 | [投机解码](https://xhongduo-tech.github.io/article/2211.17192/) · [v1](https://arxiv.org/abs/2211.17192v1) | 137 |
| 系统工程 | 拓展 | [SGLang](https://xhongduo-tech.github.io/article/2312.07104/) · [v1](https://arxiv.org/abs/2312.07104v1) | 11 |
| 系统工程 | 拓展 | [StreamingLLM](https://xhongduo-tech.github.io/article/2309.17453/) · [v1](https://arxiv.org/abs/2309.17453v1) | 10 |
| 模型架构 | 拓展 | [DeepSeek-V2](https://xhongduo-tech.github.io/article/2405.04434/) · [v1](https://arxiv.org/abs/2405.04434v1) | 9 |
| 系统工程 | 拓展 | [DeepSeek-V3](https://xhongduo-tech.github.io/article/2412.19437/) · [v1](https://arxiv.org/abs/2412.19437v1) | 19 |
| 系统工程 | 拓展 | [DeepSeek-V3.2](https://xhongduo-tech.github.io/article/2512.02556/) · [v1](https://arxiv.org/abs/2512.02556v1) | 10 |
| 系统工程 | 拓展 | [DeepSeek-V4](https://xhongduo-tech.github.io/article/2606.19348/) · [v1](https://arxiv.org/abs/2606.19348v1) | 13 |
| 检索与应用 | 核心 | [DPR](https://xhongduo-tech.github.io/article/2004.04906/) · [v3](https://arxiv.org/abs/2004.04906v3) | 9 |
| 检索与应用 | 核心 | [RAG](https://xhongduo-tech.github.io/article/2005.11401/) · [v4](https://arxiv.org/abs/2005.11401v4) | 10 |
| 检索与应用 | 拓展 | [Self-RAG](https://xhongduo-tech.github.io/article/2310.11511/) · [v1](https://arxiv.org/abs/2310.11511v1) | 9 |
| 检索与应用 | 拓展 | [Toolformer](https://xhongduo-tech.github.io/article/2302.04761/) · [v1](https://arxiv.org/abs/2302.04761v1) | 9 |
| 检索与应用 | 拓展 | [LLMLingua](https://xhongduo-tech.github.io/article/2310.05736/) · [v1](https://arxiv.org/abs/2310.05736v1) | 9 |
| 检索与应用 | 核心 | [ReAct](https://xhongduo-tech.github.io/article/2210.03629/) · [v3](https://arxiv.org/abs/2210.03629v3) | 10 |
| 检索与应用 | 拓展 | [Reflexion](https://xhongduo-tech.github.io/article/2303.11366/) · [v1](https://arxiv.org/abs/2303.11366v1) | 10 |
| 评测与安全 | 拓展 | [τ-bench](https://xhongduo-tech.github.io/article/2406.12045/) · [v1](https://arxiv.org/abs/2406.12045v1) | 11 |
| 多模态 | 核心 | [ViT](https://xhongduo-tech.github.io/article/2010.11929/) · [v2](https://arxiv.org/abs/2010.11929v2) | 11 |
| 多模态 | 核心 | [CLIP](https://xhongduo-tech.github.io/article/2103.00020/) · [v1](https://arxiv.org/abs/2103.00020v1) | 9 |
| 多模态 | 拓展 | [BLIP-2](https://xhongduo-tech.github.io/article/2301.12597/) · [v1](https://arxiv.org/abs/2301.12597v1) | 9 |
| 多模态 | 拓展 | [LLaVA](https://xhongduo-tech.github.io/article/2304.08485/) · [v1](https://arxiv.org/abs/2304.08485v1) | 9 |
| 多模态 | 拓展 | [Qwen2-VL](https://xhongduo-tech.github.io/article/2409.12191/) · [v1](https://arxiv.org/abs/2409.12191v1) | 9 |
| 多模态 | 拓展 | [Gemini 1.0](https://xhongduo-tech.github.io/article/2312.11805/) · [v1](https://arxiv.org/abs/2312.11805v1) | 9 |
| 多模态 | 拓展 | [ColPali](https://xhongduo-tech.github.io/article/2407.01449/) · [v1](https://arxiv.org/abs/2407.01449v1) | 10 |
| 多模态 | 拓展 | [潜空间扩散 LDM](https://xhongduo-tech.github.io/article/2112.10752/) · [v1](https://arxiv.org/abs/2112.10752v1) | 10 |
| 多模态 | 拓展 | [Whisper](https://xhongduo-tech.github.io/article/2212.04356/) · [v1](https://arxiv.org/abs/2212.04356v1) | 9 |
| 评测与安全 | 核心 | [MMLU](https://xhongduo-tech.github.io/article/2009.03300/) · [v3](https://arxiv.org/abs/2009.03300v3) | 10 |
| 评测与安全 | 核心 | [TruthfulQA](https://xhongduo-tech.github.io/article/2109.07958/) · [v1](https://arxiv.org/abs/2109.07958v1) | 10 |
| 评测与安全 | 拓展 | [FActScore](https://xhongduo-tech.github.io/article/2305.14251/) · [v1](https://arxiv.org/abs/2305.14251v1) | 9 |
| 评测与安全 | 拓展 | [大模型做裁判](https://xhongduo-tech.github.io/article/2306.05685/) · [v4](https://arxiv.org/abs/2306.05685v4) | 9 |
| 评测与安全 | 核心 | [Codex 与 HumanEval](https://xhongduo-tech.github.io/article/2107.03374/) · [v1](https://arxiv.org/abs/2107.03374v1) | 10 |
| 评测与安全 | 核心 | [SWE-bench](https://xhongduo-tech.github.io/article/2310.06770/) · [v1](https://arxiv.org/abs/2310.06770v1) | 9 |
| 检索与应用 | 拓展 | [SWE-agent](https://xhongduo-tech.github.io/article/2405.15793/) · [v1](https://arxiv.org/abs/2405.15793v1) | 10 |
| 评测与安全 | 拓展 | [Lost in the Middle](https://xhongduo-tech.github.io/article/2307.03172/) · [v1](https://arxiv.org/abs/2307.03172v1) | 10 |
| 评测与安全 | 拓展 | [RULER](https://xhongduo-tech.github.io/article/2404.06654/) · [v1](https://arxiv.org/abs/2404.06654v1) | 10 |
| 模型架构 | 拓展 | [Mamba](https://xhongduo-tech.github.io/article/2312.00752/) · [v1](https://arxiv.org/abs/2312.00752v1) | 38 |
| 模型架构 | 拓展 | [Gated DeltaNet](https://xhongduo-tech.github.io/article/2412.06464/) · [v1](https://arxiv.org/abs/2412.06464v1) | 9 |
| 模型架构 | 拓展 | [LLaDA](https://xhongduo-tech.github.io/article/2502.09992/) · [v1](https://arxiv.org/abs/2502.09992v1) | 10 |
| 多模态 | 拓展 | [概率流与得分模型](https://xhongduo-tech.github.io/article/2011.13456/) · [v2](https://arxiv.org/abs/2011.13456v2) | 8 |
| 系统工程 | 拓展 | [大批量训练与预热](https://xhongduo-tech.github.io/article/1706.02677/) · [v2](https://arxiv.org/abs/1706.02677v2) | 8 |
| 基础方法 | 拓展 | [Muon矩阵更新](https://xhongduo-tech.github.io/article/2502.16982/) · [v1](https://arxiv.org/abs/2502.16982v1) | 8 |
| 预训练 | 拓展 | [WSD学习率](https://xhongduo-tech.github.io/article/2410.05192/) · [v3](https://arxiv.org/abs/2410.05192v3) | 8 |
| 基础方法 | 拓展 | [梯度噪声尺度](https://xhongduo-tech.github.io/article/1812.06162/) · [v1](https://arxiv.org/abs/1812.06162v1) | 7 |
| 系统工程 | 拓展 | [联邦平均](https://xhongduo-tech.github.io/article/1602.05629/) · [v4](https://arxiv.org/abs/1602.05629v4) | 7 |
| 模型架构 | 拓展 | [SVD-LLM](https://xhongduo-tech.github.io/article/2403.07378/) · [v5](https://arxiv.org/abs/2403.07378v5) | 8 |
| 模型架构 | 拓展 | [输入输出共享嵌入](https://xhongduo-tech.github.io/article/1608.05859/) · [v3](https://arxiv.org/abs/1608.05859v3) | 7 |
| 基础方法 | 拓展 | [模型汤与参数平均](https://xhongduo-tech.github.io/article/2203.05482/) · [v3](https://arxiv.org/abs/2203.05482v3) | 8 |
| 模型架构 | 拓展 | [Pre-LN与Post-LN](https://xhongduo-tech.github.io/article/2002.04745/) · [v2](https://arxiv.org/abs/2002.04745v2) | 8 |
| 模型架构 | 拓展 | [Mamba-2与状态空间对偶](https://xhongduo-tech.github.io/article/2405.21060/) · [v1](https://arxiv.org/abs/2405.21060v1) | 9 |
| 基础方法 | 拓展 | [弹性权重巩固 EWC](https://xhongduo-tech.github.io/article/1612.00796/) · [v2](https://arxiv.org/abs/1612.00796v2) | 8 |
| 多模态 | 核心 | [EnCodec 神经音频压缩](https://xhongduo-tech.github.io/article/2210.13438/) · [v1](https://arxiv.org/abs/2210.13438v1) | 8 |
| 基础方法 | 拓展 | [ROME 事实关联编辑](https://xhongduo-tech.github.io/article/2202.05262/) · [v5](https://arxiv.org/abs/2202.05262v5) | 8 |
| 模型架构 | 核心 | [DeltaNet 的差值更新](https://xhongduo-tech.github.io/article/2406.06484/) · [v6](https://arxiv.org/abs/2406.06484v6) | 8 |
| 预训练 | 核心 | [Qwen2.5 技术报告](https://xhongduo-tech.github.io/article/2412.15115/) · [v2](https://arxiv.org/abs/2412.15115v2) | 8 |
| 预训练 | 核心 | [OLMo 与可复现训练](https://xhongduo-tech.github.io/article/2402.00838/) · [v4](https://arxiv.org/abs/2402.00838v4) | 8 |
| 预训练 | 核心 | [重复语料的价值](https://xhongduo-tech.github.io/article/2610.05591/) · [v1](https://arxiv.org/abs/2610.05591v1) | 9 |
| 预训练 | 拓展 | [MoE 稀疏度与调参](https://xhongduo-tech.github.io/article/2609.08690/) · [v1](https://arxiv.org/abs/2609.08690v1) | 9 |
| 对齐与推理 | 核心 | [在策略蒸馏 GKD](https://xhongduo-tech.github.io/article/2306.13649/) · [v3](https://arxiv.org/abs/2306.13649v3) | 8 |
| 系统工程 | 核心 | [BitNet b1.58](https://xhongduo-tech.github.io/article/2402.17764/) · [v1](https://arxiv.org/abs/2402.17764v1) | 64 |
| 基础方法 | 拓展 | [任务算术](https://xhongduo-tech.github.io/article/2212.04089/) · [v3](https://arxiv.org/abs/2212.04089v3) | 8 |
| 对齐与推理 | 拓展 | [TIES 模型合并](https://xhongduo-tech.github.io/article/2306.01708/) · [v2](https://arxiv.org/abs/2306.01708v2) | 8 |
| 评测与安全 | 拓展 | [长度控制胜率](https://xhongduo-tech.github.io/article/2404.04475/) · [v2](https://arxiv.org/abs/2404.04475v2) | 8 |
| 对齐与推理 | 拓展 | [Dr. GRPO](https://xhongduo-tech.github.io/article/2503.20783/) · [v2](https://arxiv.org/abs/2503.20783v2) | 8 |
| 对齐与推理 | 拓展 | [MiniMax-M1 与 CISPO](https://xhongduo-tech.github.io/article/2506.13585/) · [v1](https://arxiv.org/abs/2506.13585v1) | 8 |
| 预训练 | 拓展 | [合成数据的替换与累积](https://xhongduo-tech.github.io/article/2404.01413/) · [v2](https://arxiv.org/abs/2404.01413v2) | 9 |
| 评测与安全 | 拓展 | [τ²-bench](https://xhongduo-tech.github.io/article/2506.07982/) · [v1](https://arxiv.org/abs/2506.07982v1) | 8 |
| 检索与应用 | 拓展 | [ALCE 引用评测](https://xhongduo-tech.github.io/article/2305.14627/) · [v2](https://arxiv.org/abs/2305.14627v2) | 7 |
| 检索与应用 | 拓展 | [WebArena](https://xhongduo-tech.github.io/article/2307.13854/) · [v4](https://arxiv.org/abs/2307.13854v4) | 8 |
| 多模态 | 拓展 | [Chameleon](https://xhongduo-tech.github.io/article/2405.09818/) · [v2](https://arxiv.org/abs/2405.09818v2) | 8 |
| 多模态 | 拓展 | [ChartQA](https://xhongduo-tech.github.io/article/2203.10244/) · [v1](https://arxiv.org/abs/2203.10244v1) | 8 |
| 多模态 | 拓展 | [DocVQA](https://xhongduo-tech.github.io/article/2007.00398/) · [v3](https://arxiv.org/abs/2007.00398v3) | 8 |
| 多模态 | 拓展 | [Video-MME](https://xhongduo-tech.github.io/article/2405.21075/) · [v3](https://arxiv.org/abs/2405.21075v3) | 9 |
| 多模态 | 拓展 | [VBench](https://xhongduo-tech.github.io/article/2311.17982/) · [v1](https://arxiv.org/abs/2311.17982v1) | 9 |
| 多模态 | 拓展 | [V-JEPA 2](https://xhongduo-tech.github.io/article/2506.09985/) · [v1](https://arxiv.org/abs/2506.09985v1) | 9 |
| 多模态 | 拓展 | [Qwen2.5-Omni](https://xhongduo-tech.github.io/article/2503.20215/) · [v1](https://arxiv.org/abs/2503.20215v1) | 8 |
| 多模态 | 拓展 | [Qwen3-Omni](https://xhongduo-tech.github.io/article/2509.17765/) · [v1](https://arxiv.org/abs/2509.17765v1) | 8 |
| 检索与应用 | 拓展 | [Voyager](https://xhongduo-tech.github.io/article/2305.16291/) · [v2](https://arxiv.org/abs/2305.16291v2) | 10 |
| 评测与安全 | 拓展 | [LongBench v2](https://xhongduo-tech.github.io/article/2412.15204/) · [v2](https://arxiv.org/abs/2412.15204v2) | 8 |
| 评测与安全 | 拓展 | [训练集成员判断的局限](https://xhongduo-tech.github.io/article/2402.07841/) · [v2](https://arxiv.org/abs/2402.07841v2) | 9 |
| 评测与安全 | 拓展 | [评测情境与模型表现](https://xhongduo-tech.github.io/article/2603.03824/) · [v2](https://arxiv.org/abs/2603.03824v2) | 9 |
| 基础方法 | 拓展 | [GELU](https://xhongduo-tech.github.io/article/1606.08415/) · [v5](https://arxiv.org/abs/1606.08415v5) | 8 |
| 基础方法 | 拓展 | [Swish](https://xhongduo-tech.github.io/article/1710.05941/) · [v2](https://arxiv.org/abs/1710.05941v2) | 8 |
| 模型架构 | 拓展 | [门控卷积与 GLU](https://xhongduo-tech.github.io/article/1612.08083/) · [v3](https://arxiv.org/abs/1612.08083v3) | 8 |
| 系统工程 | 拓展 | [在线 softmax](https://xhongduo-tech.github.io/article/1805.02867/) · [v2](https://arxiv.org/abs/1805.02867v2) | 8 |
| 评测与安全 | 拓展 | [注意力能否解释预测](https://xhongduo-tech.github.io/article/1902.10186/) · [v3](https://arxiv.org/abs/1902.10186v3) | 8 |
| 对齐与推理 | 拓展 | [广义优势估计 GAE](https://xhongduo-tech.github.io/article/1506.02438/) · [v6](https://arxiv.org/abs/1506.02438v6) | 9 |
| 对齐与推理 | 拓展 | [留一基线 RLOO](https://xhongduo-tech.github.io/article/2402.14740/) · [v2](https://arxiv.org/abs/2402.14740v2) | 9 |
| 对齐与推理 | 拓展 | [奖励模型过度优化](https://xhongduo-tech.github.io/article/2210.10760/) · [v1](https://arxiv.org/abs/2210.10760v1) | 9 |
| 模型架构 | 拓展 | [核采样](https://xhongduo-tech.github.io/article/1904.09751/) · [v2](https://arxiv.org/abs/1904.09751v2) | 7 |
| 多模态 | 拓展 | [SigLIP](https://xhongduo-tech.github.io/article/2303.15343/) · [v4](https://arxiv.org/abs/2303.15343v4) | 7 |
| 对齐与推理 | 拓展 | [信赖域策略优化 TRPO](https://xhongduo-tech.github.io/article/1502.05477/) · [v5](https://arxiv.org/abs/1502.05477v5) | 9 |
| 系统工程 | 拓展 | [FlashAttention-3](https://xhongduo-tech.github.io/article/2407.08608/) · [v2](https://arxiv.org/abs/2407.08608v2) | 8 |
| 对齐与推理 | 拓展 | [IPO 偏好优化](https://xhongduo-tech.github.io/article/2310.12036/) · [v2](https://arxiv.org/abs/2310.12036v2) | 8 |
| 检索与应用 | 拓展 | [GraphRAG 全局问答](https://xhongduo-tech.github.io/article/2404.16130/) · [v2](https://arxiv.org/abs/2404.16130v2) | 9 |
| 基础方法 | 拓展 | [SentencePiece](https://xhongduo-tech.github.io/article/1808.06226/) · [v1](https://arxiv.org/abs/1808.06226v1) | 8 |

## 跨章引用

资料区至少三章引用的索引条目均已有精读。其余条目可在[来源索引](https://xhongduo-tech.github.io/article/#sources)中筛选查看。
