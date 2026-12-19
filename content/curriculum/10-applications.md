---
part: 10
title: 应用层：Prompt、RAG、Agent 与上下文工程
subtitle: 把模型变成产品 —— 提示工程、结构化输出、检索增强、智能体、工具协议、记忆与评估
---
## 10.1 提示工程 {pace=10}
> goal: 在同一组目录快照上比较指令、角色、示例、逐步核对和多次采样。把能解析、答得对、证据充分和适合上线分别验证。
> verified: 2026-12-19
> src: [一项角色提示实验](https://arxiv.org/abs/2311.10054) · [所用接口的说明](https://developers.openai.com/api/docs/guides/prompt-engineering/) · [提示编排指引](https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/overview) · [Lost in the Middle](https://arxiv.org/abs/2307.03172) · [GPT-3 的研究](https://arxiv.org/abs/2005.14165) · [按相似度选例的研究](https://arxiv.org/abs/2101.06804) · [顺序敏感性](https://arxiv.org/abs/2104.08786) · [对某些标签的偏好](https://arxiv.org/abs/2102.09690) · [归纳头研究](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) · [线性注意力的一项构造](https://arxiv.org/abs/2212.07677) · [一组分类和选择实验](https://arxiv.org/abs/2202.12837) · [多样本上下文学习](https://arxiv.org/abs/2404.11018) · [思维链提示研究](https://arxiv.org/abs/2201.11903) · [零样本研究](https://arxiv.org/abs/2205.11916) · [自一致性方法](https://arxiv.org/abs/2203.11171) · [树式问题求解](https://arxiv.org/abs/2305.10601) · [图式方法](https://arxiv.org/abs/2308.09687) · [由简到繁的提示方法](https://arxiv.org/abs/2205.10625) · [Program of Thoughts](https://arxiv.org/abs/2211.12588) · [PAL](https://arxiv.org/abs/2211.10435) · [ReAct](https://arxiv.org/abs/2210.03629) · [Reflexion](https://arxiv.org/abs/2303.11366) · [Step-Back](https://arxiv.org/abs/2310.06117) · [验证链](https://arxiv.org/abs/2309.11495) · [OpenAI 的推理模型指南](https://developers.openai.com/api/docs/guides/reasoning-best-practices) · [逐题原始记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-1/qwen-05b-q4.json) · [APE](https://arxiv.org/abs/2211.01910) · [OPRO](https://arxiv.org/abs/2309.03409) · [DSPy](https://arxiv.org/abs/2310.03714) · [面向智能体应用的防护说明](https://developers.openai.com/api/docs/guides/agent-builder-safety/) · [对话模板文档](https://huggingface.co/docs/transformers/chat_templating) · [当前接口说明](https://developers.openai.com/api/docs/guides/prompt-caching/) · [实验脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_1.py)
> lab: 在十二张卡上比较六种提示与采样设置，包括两种示例顺序。复算 Qwen2.5-0.5B-Instruct 的九十六份答卷，找出总分相同却在不同题目上出错的版本，再改变评分规则复核。
### 两行换个顺序，助手还找得到再版吗
- 提示词的组成：指令、上下文、示例、输入、输出格式 ~12
- 清晰、具体、可验证的指令写法
- 角色设定与系统提示词的作用
- 分隔符与结构化提示（XML 标签、Markdown）
- 输出格式约束：JSON、表格、枚举
- 给出可执行的正向要求，说明禁止项和替代动作
- 缺记录时允许回答未知，分开检查错报和漏答
- 提示词的位置效应：开头、结尾、中间
- 提示的长度与成本
### 给三张带答案的卡示范
- 零样本、单样本、少样本 ~12
- 示例的选择：相似度检索 vs 随机
- 示例顺序与标签偏差
- ICL 的机制假说：隐式梯度下降、归纳头 ~20
- 标签错误对 ICL 影响的发现
- 多样本 ICL（many-shot）与长上下文 ~12
- 动态示例选择（kNN few-shot）
### 让助手拿出能核对的证据
- 思维链 CoT：「Let's think step by step」~15
- Few-shot CoT 与 Zero-shot CoT
- Self-Consistency：多路径多数投票 ~15
- Tree of Thoughts 与图式推理
- Least-to-Most、分解式提示
- Program-of-Thoughts / PAL：用代码计算 ~12
- ReAct：推理 + 行动 ~15
- Reflexion 与自我修正
- Step-Back、Chain-of-Verification ~12
- 推理模型时代：CoT 提示的边际效用变化 ~12
### 把提示修改变成可以重放的实验
- 提示词模板化与变量注入
- 提示词版本管理与 diff
- 提示词回归测试与评测集 ~12
- 自动提示优化：APE、OPRO、DSPy ~15
- 提示注入的基本风险（预览）
- 多模型兼容的提示词设计
- 提示词缓存（Prompt Caching）与结构设计 ~12
- 元提示：让模型帮你写提示

## 10.2 结构化输出与工具调用 {pace=11}
> goal: 从一份 JSON 快照查到订单 R7，分开验证格式、事实、工具选择和业务权限，收到重复请求也能判断库存究竟变过几次。
> verified: 2026-12-20
> src: [本次构建的接口说明](https://github.com/ggml-org/llama.cpp/blob/b13368/tools/server/README.md) · [Outlines](https://github.com/dottxt-ai/outlines) · [XGrammar](https://github.com/mlc-ai/xgrammar) · [llguidance](https://github.com/guidance-ai/llguidance) · [LM Format Enforcer](https://github.com/noamgat/lm-format-enforcer) · [对象规则说明](https://json-schema.org/understanding-json-schema/reference/object) · [Pydantic 的严格校验](https://docs.pydantic.dev/latest/concepts/strict_mode/) · [OpenAI 的结构化输出文档](https://developers.openai.com/api/docs/guides/structured-outputs/) · [Claude 的结构化输出说明](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) · [Gemini 的字段规则说明](https://aistudio.google.com/docs/structured-output) · [GBNF 文法](https://github.com/ggml-org/llama.cpp/blob/b13368/grammars/README.md) · [不同接口的函数调用协议](https://developers.openai.com/api/docs/guides/function-calling/) · [Claude 的客户端工具](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools) · [JSON Schema 注解说明](https://json-schema.org/understanding-json-schema/reference/annotations) · [Python 线程池](https://docs.python.org/3/library/concurrent.futures.html) · [ToolLLM](https://arxiv.org/abs/2307.16789) · [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html) · [实验脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_2.py) · [前一份](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_1.py) · [二十四份模型答卷](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-2/stock-json.json) · [OWASP 的授权检查建议](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html) · [幂等请求的一个接口实例](https://docs.stripe.com/api/idempotent_requests) · [间接提示注入](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) · [OWASP 日志建议](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html) · [JSON 规范第 4 节](https://www.rfc-editor.org/rfc/rfc8259.html#section-4)
> lab: 复算二十四份本地模型答卷，再重放三个只读工具的六个固定调用。并行读取备货与到货信息，分别检查参数错误、越权和超时重试，按不同分母统计成功率。
### 能读懂一份 JSON，就找对了库存吗
- 为什么 JSON 输出不稳定
- 提示式约束 vs 解码层约束 ~12
- 约束解码：基于 FSM / CFG 的 logits 掩码 ~20
- Outlines、XGrammar、llguidance、lm-format-enforcer ~15
- JSON Schema 与 Pydantic 模型
- 受限解码对质量的影响与「先思考后输出」~12
- 厂商的 Structured Outputs / JSON mode
- 正则、语法（GBNF）约束
- 流式结构化输出的解析
### 查一张订单，需要调几次工具
- Function calling 的协议：tools 定义、tool_calls、tool 结果回传 ~15
- 工具描述（description）对选择准确率的影响 ~12
- 参数 schema 设计：枚举、必填、默认值
- 并行工具调用与依赖工具调用
- 工具选择策略：auto / required / 指定工具
- 错误处理：参数非法、工具失败、超时
- 工具结果的截断与摘要
- 大工具集的检索与分层选择
- 模型如何被训练做函数调用（预览）
- 工具调用的评测：BFCL、ToolBench
### 一份留书请求发了两次
- 最小权限与工具沙箱
- 幂等性与副作用工具的二次确认
- 参数校验与注入防护
- 工具结果中的间接提示注入 ~12
- 审计日志

## 10.3 检索增强生成 RAG {pace=12}
> goal: 给需要核对门店规定的助手建库，从一份通知追踪到最终引用。能够逐步判明错在原件、版本、检索、重排还是回答。
> verified: 2026-12-19
> src: [早期的 RAG 论文](https://arxiv.org/abs/2005.11401) · [MinerU](https://github.com/opendatalab/MinerU) · [Docling 的输入格式表](https://docling-project.github.io/docling/usage/supported_formats/) · [Unstructured 的文档切分接口](https://docs.unstructured.io/open-source/core-functionality/partitioning) · [2026 年一项跨领域分块研究](https://arxiv.org/abs/2603.06976) · [Doc2Query](https://arxiv.org/abs/1904.08375) · [上下文检索](https://www.anthropic.com/research/contextual-retrieval) · [ColPali](https://arxiv.org/abs/2407.01449) · [Lucene 的 BM25 说明](https://lucene.apache.org/core/10_3_1/core/org/apache/lucene/search/similarities/BM25Similarity.html) · [双塔检索](https://arxiv.org/abs/2004.04906) · [BGE-small-zh-v1.5](https://huggingface.co/BAAI/bge-small-zh-v1.5) · [一份量化 ONNX 转换](https://huggingface.co/Xenova/bge-small-zh-v1.5/tree/75c43b069aac4d136ba6bc1122f995fedcfd2781) · [实际服务也允许设置它](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion) · [退一步提问](https://arxiv.org/abs/2310.06117) · [HyDE](https://arxiv.org/abs/2212.10496) · [交叉编码器](https://arxiv.org/abs/1901.04085) · [ColBERT](https://arxiv.org/abs/2004.12832) · [RankGPT 的研究](https://arxiv.org/abs/2304.09542) · [最大边际相关性（MMR）](https://www.cs.cmu.edu/afs/cs/Web/People/jgc/publication/MMR_DiversityBased_Reranking_SIGIR_1998.pdf) · [MMR 论文 DOI](https://doi.org/10.1145/290941.291025) · [GraphRAG](https://arxiv.org/abs/2404.16130) · [RAPTOR](https://arxiv.org/abs/2401.18059) · [IRCoT](https://arxiv.org/abs/2212.10509) · [2026 年对多跳证据遗漏的研究](https://arxiv.org/abs/2610.21184) · [实际交给本地模型的三份材料](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-3/cpu.json) · [长上下文中的位置研究](https://arxiv.org/abs/2307.03172) · [LLMLingua](https://arxiv.org/abs/2310.05736) · [带引用生成的评估研究](https://arxiv.org/abs/2305.14627) · [HopRefusalBench](https://arxiv.org/abs/2608.01358) · [Self-RAG](https://arxiv.org/abs/2310.11511) · [CRAG](https://arxiv.org/abs/2401.15884) · [ReAct](https://arxiv.org/abs/2210.03629) · [Ragas 的上下文精确度说明](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/context_precision/) · [Ragas 的忠实度说明](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/) · [TruLens](https://www.trulens.org/getting_started/core_concepts/rag_triad/) · [ARES](https://arxiv.org/abs/2311.09476) · [按租户组织向量资料的说明](https://qdrant.tech/documentation/guides/multiple-partitions/) · [脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_3.py)
> lab: 在一万份合成门店通知上重放两万段中文嵌入、BM25、混合检索与重排，复算 232 次本地生成。按问题分开统计召回、来源、小时数与拒答，和固定格式直接取数做对照。
### 同一家书店，为什么有两种保留时限
- RAG 解决的问题：知识时效、私域数据、可溯源、减少幻觉 ~12
- RAG vs 微调 vs 长上下文：选型 ~15
- 离线索引与在线检索的流水线 ~12
- 朴素 RAG 的局限
- 常见失败模式：检索不到、检索错、生成不忠实、上下文冗余
### 把原件整理成可以查证的片段
- 文档解析：PDF / HTML / Word / PPT / 表格 / 图片 ~15
- 版面分析与 OCR：MinerU、Docling、Unstructured
- 分块策略：固定长度、重叠、按结构、语义分块 ~15
- 块大小对召回与生成的影响
- 父子块 / small-to-big 检索
- 元数据设计与过滤
- 为块生成摘要 / 假设性问题（Doc2Query）
- Contextual Retrieval：给块补充上下文 ~12
- 增量更新与删除一致性
- 多模态文档索引
### 按字词和含义各找二十条
- 稀疏检索：BM25 原理 ~15
- 稠密检索：双塔与相似度（余弦、内积）
- 混合检索与 RRF 融合 ~12
- 查询改写：HyDE、多查询、Step-back ~12
- 查询路由与多索引
- 重排序：交叉编码器、ColBERT 晚交互 ~15
- LLM 重排（listwise）
- 检索结果的去重与多样性（MMR）
- 召回 top-k 与重排 top-n 的设置
- 图检索：GraphRAG、知识图谱增强 ~15
- 递归检索与 RAPTOR 树状摘要
- 多跳问答与迭代检索（IRCoT）
### 让答案里的数字能追到原文
- 上下文组装：排序、压缩、引用标注 ~12
- 位置偏置与「迷失在中间」~12
- 上下文压缩与摘要
- 引用与溯源：让模型给出处
- 忠实性约束：只基于上下文回答
- 拒答：检索不足时承认不知道
- Self-RAG、CRAG：自适应检索与自检 ~15
- Agentic RAG：把检索当工具 ~12
### 找到了正确规定，读者就能拿到正确答案吗
- 检索评估：Recall@k、MRR、nDCG
- 生成评估：忠实度、答案相关性、上下文精确度
- RAGAS、TruLens、ARES 等工具 ~12
- 构造评测集：人工 + 合成问题
- 端到端误差归因：分环节定位
- 延迟与成本优化：缓存、异步、小模型重排
- 在线反馈闭环
- 企业级：权限控制与多租户隔离 ~12

## 10.4 嵌入模型与向量数据库 {pace=11}
> goal: 从通知训练一份向量，分清表示和近似搜索各漏掉哪些近邻。核算更新、副本与存储费用。
> verified: 2026-12-19
> src: [InfoNCE](https://arxiv.org/abs/1807.03748) · [Sentence-BERT](https://arxiv.org/abs/1908.10084) · [ANCE](https://arxiv.org/abs/2007.00808) · [指令式嵌入](https://arxiv.org/abs/2212.09741) · [E5-Mistral](https://huggingface.co/intfloat/e5-mistral-7b-instruct) · [NV-Embed-v2](https://huggingface.co/nvidia/NV-Embed-v2) · [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) · [E5 的训练工作](https://arxiv.org/abs/2401.00368) · [NV-Embed](https://arxiv.org/abs/2405.17428) · [Qwen3 Embedding](https://arxiv.org/abs/2506.05176) · [2026 年的 Giga-Embeddings](https://arxiv.org/abs/2608.23806) · [Matryoshka 表示学习](https://arxiv.org/abs/2205.13147) · [BGE-M3](https://arxiv.org/abs/2402.03216) · [SPLADE](https://arxiv.org/abs/2107.05720) · [ColBERT](https://arxiv.org/abs/2004.12832) · [ColPali](https://arxiv.org/abs/2407.01449) · [MTEB](https://arxiv.org/abs/2210.07316) · [C-MTEB](https://arxiv.org/abs/2309.07597) · [MMTEB](https://arxiv.org/abs/2502.13595) · [四十题对照记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-4/embedding.txt) · [Faiss 的 Flat 索引](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes) · [HNSW 原论文](https://arxiv.org/abs/1603.09320) · [DiskANN 论文](https://proceedings.neurips.cc/paper/2019/hash/09853c7fb1d3f8ee67a61b6bf4a7f8e6-Abstract.html) · [ScaNN 的研究](https://research.google/pubs/accelerating-large-scale-inference-with-anisotropic-vector-quantization/) · [SPANN](https://arxiv.org/abs/2111.08566) · [Qdrant 的索引说明](https://qdrant.tech/documentation/concepts/indexing/) · [Faiss 选型说明](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index) · [Annoy](https://github.com/spotify/annoy) · [hnswlib](https://github.com/nmslib/hnswlib) · [pgvector](https://github.com/pgvector/pgvector) · [Milvus](https://milvus.io/docs/consistency.md) · [Weaviate](https://docs.weaviate.io/weaviate/search/hybrid) · [Pinecone](https://docs.pinecone.io/guides/data/check-data-freshness) · [Elasticsearch](https://www.elastic.co/docs/reference/query-languages/query-dsl/query-dsl-knn-query) · [OpenSearch](https://docs.opensearch.org/latest/vector-search/filter-search-knn/index/) · [原始记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-4/cpu.json) · [实验脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_4.py)
> lab: 对照 40 道书店问题的截短与量化，再用百万条合成向量实测 Flat、IVF、IVF-PQ、HNSW 的召回率、延迟与内存，按两套限制做选择。
### 嵌入模型怎样把课本和教材放到一起
- 句向量的训练：对比学习与 InfoNCE ~15
- Sentence-BERT 与双塔结构
- 难负例挖掘
- 指令式嵌入（instruction-tuned embedding）
- 基于 LLM 的嵌入：E5-Mistral、NV-Embed、Qwen-Embedding ~15
- Matryoshka 表示：可截断维度 ~12
- 多语言与跨语言检索
- 稀疏嵌入：SPLADE
- 多向量：ColBERT / ColPali ~12
- 评测：MTEB / C-MTEB ~12
- 领域微调嵌入模型
- 嵌入的量化：int8 / 二值化
### 向量检索少读一些资料，会漏掉谁
- 精确 kNN 的代价
- 近似最近邻（ANN）的权衡：召回—速度—内存
- IVF：倒排 + 聚类 ~12
- 乘积量化 PQ 与残差量化 ~15
- HNSW：分层小世界图 ~20
- DiskANN / Vamana：磁盘图索引
- ScaNN、SPANN
- 过滤检索与预过滤 / 后过滤 ~12
- 混合检索中的标量索引
- 索引构建与增量更新
### 向量数据库的选型、更新与实测
- Faiss、Annoy、hnswlib 等库
- Milvus、Qdrant、Weaviate、Pinecone、Elasticsearch / OpenSearch、pgvector
- 向量库选型维度：规模、过滤、混合检索、托管、成本 ~12
- 分片、副本与一致性
- 向量维度与存储成本估算
- 嵌入版本升级与重建索引
- 评估向量检索：recall@k vs QPS

## 10.5 智能体 Agent {pace=13}
> goal: 让助手在查单、查通知、计算和报告之间选择下一步，分开检验计划、工具、运行边界和回答依据。
> verified: 2026-12-19
> src: [Anthropic 对两种组织方式的说明](https://www.anthropic.com/engineering/building-effective-agents) · [ReAct 论文](https://arxiv.org/abs/2210.03629) · [Plan-and-Solve](https://arxiv.org/abs/2305.04091) · [思维树（ToT）](https://arxiv.org/abs/2305.10601) · [LATS](https://arxiv.org/abs/2310.04406) · [Reflexion](https://arxiv.org/abs/2303.11366) · [DeepSeek-R1 论文](https://arxiv.org/abs/2501.12948) · [Docker 资源限制说明](https://docs.docker.com/engine/containers/resource_constraints/) · [Playwright 的定位器](https://playwright.dev/docs/locators) · [无障碍快照](https://playwright.dev/docs/aria-snapshots) · [Computer Use 的交互方式](https://www.anthropic.com/news/3-5-models-and-computer-use) · [工具设计实践](https://www.anthropic.com/engineering/writing-tools-for-agents) · [SWE-agent 的研究](https://arxiv.org/abs/2405.15793) · [LangGraph 的中断示例](https://docs.langchain.com/oss/python/langgraph/interrupts) · [持久化文档](https://docs.langchain.com/oss/python/langgraph/persistence) · [课堂轨迹](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-5/cpu.json) · [完整脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_5.py) · [SWE-bench](https://www.swebench.com/) · [2026 年对 Verified 的复查](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) · [Mind2Web](https://arxiv.org/abs/2306.06070) · [WebArena](https://arxiv.org/abs/2307.13854) · [OSWorld](https://arxiv.org/abs/2404.07972) · [τ-bench](https://arxiv.org/abs/2406.12045) · [τ²-bench](https://arxiv.org/abs/2506.07982) · [GAIA](https://arxiv.org/abs/2311.12983) · [BrowseComp](https://arxiv.org/abs/2504.12516) · [AgentBench](https://arxiv.org/abs/2308.03688) · [Terminal-Bench](https://www.tbench.ai/) · [Cybench](https://arxiv.org/abs/2408.08926) · [智能体评测实践](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
> lab: 在 200 行以内实现只读的 ReAct 式循环，用固定快照查找资料、执行受限整数减法。重放十道题，比较固定流程与三种本地模型方案，找出失败在哪一步。
### 谁来决定下一步
- Agent 的定义：LLM + 工具 + 循环 + 目标 ~12
- 感知—思考—行动循环 ~12
- 工作流（workflow）与 Agent 的区别：预定义路径 vs 模型自主 ~15
- 何时需要 Agent，何时用简单工作流就够
- Agent 的组成：模型、指令、工具、记忆、护栏
- 单 Agent 与多 Agent
- 自主程度的光谱
### 计划碰上空白时怎么办
- ReAct：交替推理与行动 ~15
- Plan-and-Execute：先规划后执行
- 任务分解与子目标
- 重规划与错误恢复 ~12
- 搜索式规划：ToT、MCTS 在 Agent 中的使用
- Reflexion：从失败中反思
- 推理模型作为 Agent 的大脑 ~12
- 自我验证与终止条件
### 让助手看清工具的返回值
- 工具类型：搜索、代码执行、数据库、API、文件系统、浏览器 ~12
- 代码执行沙箱：安全隔离与资源限制 ~15
- 浏览器 Agent：DOM / 无障碍树 / 截图 ~15
- Computer Use：屏幕截图 + 键鼠操作 ~15
- Shell 与文件系统 Agent
- 工具设计原则：少而精、可组合、返回可读结果 ~12
- 工具错误信息的设计：让 Agent 能自我纠正
- 长耗时工具与异步回调
- Agent-Computer Interface（ACI）设计 ~12
### 给智能体设限，重放十次决定
- 复合错误：步骤增多成功率指数衰减 ~12
- 循环与死锁检测
- 预算控制：步数、token、时间、成本
- Human-in-the-loop：确认点与中断
- 输出校验与护栏
- 可恢复执行：状态持久化与断点续跑
- 可观测性：轨迹记录、回放与调试 ~12
- 评测：成功率、步数、成本、轨迹质量
### 怎样挑一张能考出问题的试卷
- SWE-bench / SWE-bench Verified
- WebArena、OSWorld、Mind2Web
- τ-bench：工具—Agent—用户 交互
- GAIA、BrowseComp、AgentBench
- Terminal-Bench、Cybench
- 评测的陷阱：环境不稳定、奖励漏洞、可复现性

## 10.6 工具协议与 Agent 生态 {pace=11}
> goal: 让两个本地进程通过 MCP 互通。分辨跨店委托、工具调用、项目说明和运行框架各负责什么，检查权限与返回值。
> verified: 2026-12-19
> src: [模型上下文协议（MCP）](https://modelcontextprotocol.io/specification/2026-07-28) · [2026-07-28 修订](https://modelcontextprotocol.io/specification/2026-07-28/changelog) · [标准输入输出（stdio）](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/stdio) · [Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http) · [JSON-RPC 消息](https://modelcontextprotocol.io/specification/2026-07-28/basic) · [2025-11-25](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle) · [2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28/basic/versioning) · [MCP 授权规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) · [配套单文件程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/mcp_book_10_6.py) · [官方 Python SDK 2.4.0](https://github.com/modelcontextprotocol/python-sdk/releases/tag/v2.4.0) · [官方 SDK 目录](https://modelcontextprotocol.io/docs/sdk) · [官方安全实践](https://modelcontextprotocol.io/specification/2026-07-28/basic/security_best_practices) · [按需发现工具的实例](https://www.anthropic.com/engineering/advanced-tool-use) · [A2A 的核心概念](https://a2a-protocol.org/latest/topics/key-concepts/) · [A2A 规范](https://a2a-protocol.org/latest/specification/) · [OpenAPI 规范](https://spec.openapis.org/oas/latest.html) · [AGENTS.md](https://agents.md/) · [Agent Skills 格式](https://agentskills.io/specification) · [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) · [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/) · [Claude Agent SDK](https://code.claude.com/docs/en/agent-sdk/overview) · [Google ADK](https://github.com/google/adk-docs/blob/main/docs/agents/workflow-agents/sequential-agents.md) · [Playwright](https://playwright.dev/docs/locators) · [Browser Use](https://docs.browser-use.com/introduction) · [E2B](https://e2b.dev/docs) · [Daytona](https://www.daytona.io/docs/en/) · [Modal Sandboxes](https://modal.com/docs/guide/sandboxes) · [AP2 规范](https://github.com/google-agentic-commerce/AP2/blob/main/docs/ap2/specification.md)
> lab: 用官方 Python SDK 开发 MCP 服务，公开三个只读工具与一份资源，接入客户端核对两张回执并拒收越界时刻。
### 让三个只读工具通过 MCP 接通
- MCP 要解决的问题：N×M 集成 → N+M ~12
- 架构：Host、Client、Server ~12
- 能力：Tools、Resources、Prompts、Sampling、Roots
- 传输：stdio 与 Streamable HTTP
- JSON-RPC 消息与版本协商（旧版 initialize、新版逐请求能力与 server/discover）~12
- 授权：OAuth 2.1 流程
- 开发 MCP Server：官方 SDK（Python / TypeScript）~15
- 安全：工具投毒、权限、沙箱、用户确认 ~15
- 工具过多时的上下文开销与按需加载
### 请另一家店办事，还缺哪些约定
- A2A：Agent 之间的协作协议 ~12
- OpenAPI 与工具描述标准
- AGENTS.md 与项目级指令约定
- Agent Skills：可复用的能力包 ~12
- LangGraph / OpenAI Agents SDK / Claude Agent SDK / Google ADK ~12
- 浏览器自动化：Playwright、Browser Use
- 沙箱服务：E2B、Daytona、Modal
- 支付与身份：Agent 的商业化基础设施（了解）

## 10.7 记忆与上下文工程 {pace=12}
> goal: 为连续八次来店的读者挑出能证明版本、地点与许可的材料，分辨当前可见、可找回与应该删除的记录。
> verified: 2026-12-20
> src: [上下文工程](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) · [本机 42 次调用的记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-7/window.json) · [Lost in the Middle](https://arxiv.org/abs/2307.03172) · [位置实验脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_7_window.py) · [下一章的选卡函数](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_8.py) · [工具结果清理的文档](https://platform.claude.com/docs/en/build-with-claude/context-editing) · [MemGPT](https://arxiv.org/abs/2310.08560) · [Letta 的记忆块说明](https://docs.letta.com/guides/agents/memory-blocks/) · [Mem0 论文](https://arxiv.org/abs/2504.19413) · [写入接口说明](https://docs.mem0.ai/core-concepts/memory-operations/add) · [实验脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_7.py) · [逐题分数](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-7/cpu.json) · [LoCoMo](https://arxiv.org/abs/2402.17753) · [LongMemEval](https://arxiv.org/abs/2410.10813) · [LongMemEval-V2](https://arxiv.org/abs/2605.12493) · [MemOps](https://arxiv.org/abs/2607.12893) · [压缩接口的文档](https://platform.claude.com/docs/en/build-with-claude/compaction) · [vLLM 对完整块的说明](https://docs.vllm.ai/en/latest/design/prefix_caching/) · [自动前缀复用的适用范围](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) · [MemoryArena](https://arxiv.org/abs/2602.16313) · [Beyond Recall](https://arxiv.org/abs/2612.18117)
> lab: 移动同一张配送卡完成 42 次位置对照，再在本地数据库实现工作记忆、滚动摘要和长期向量检索，重放 36 次提问，分别核算跨会话命中和无据拒答。
### 把哪几张卡放进上下文
- 从提示工程到上下文工程：更大的视角 ~12
- 上下文窗口是稀缺资源：注意力预算 ~12
- 上下文腐烂（context rot）：长度增加后性能下降 ~12
- 四类策略：写入、选择、压缩、隔离 ~15
- 就地更新 vs 追加：缓存友好的上下文设计 ~15
- 工具结果清理与按需加载
- 子 Agent 隔离上下文
- 渐进式披露（progressive disclosure）
### 八次会话后，哪些依据还找得到
- 短期记忆：对话历史与滑动窗口
- 摘要记忆：滚动摘要 ~12
- 长期记忆：向量库 / 知识图谱 / 键值事实 ~15
- 情景记忆、语义记忆、程序性记忆的划分
- MemGPT / Letta：操作系统式的分层记忆 ~15
- Mem0 等记忆层库
- 记忆的写入时机、去重与冲突解决
- 遗忘与时效管理
- 用户画像与偏好记忆
- 记忆的隐私与可删除性
- 记忆评测：LoCoMo、LongMemEval ~12
### 给下一位店员留一份能接着做的笔记
- 对话压缩（compaction）：保留关键决定与未解问题 ~12
- 结构化笔记：Agent 自己做外部记忆（NOTES.md）
- Token 预算与裁剪策略
- 提示缓存友好的前缀稳定设计 ~12
- 长任务的检查点与交接（handoff）
- 多会话上下文延续

## 10.8 多智能体与工作流编排 {pace=12}
> goal: 把一份调查拆成可以独立验收的栏目，学会分工、退回、合并和恢复，判断协作有没有改善完整交付。
> verified: 2026-12-19
> src: [本机调查记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-8/cpu.json) · [协调者与工作者的模式](https://www.anthropic.com/engineering/building-effective-agents) · [多智能体辩论研究](https://arxiv.org/abs/2305.14325) · [OpenAI Swarm](https://github.com/openai/swarm) · [CAMEL](https://arxiv.org/abs/2303.17760) · [MetaGPT](https://arxiv.org/abs/2308.00352) · [ChatDev](https://arxiv.org/abs/2307.07924) · [AutoGen 论文](https://arxiv.org/abs/2308.08155) · [微软的 AutoGen 仓库](https://github.com/microsoft/autogen) · [Microsoft Agent Framework 的现行说明](https://learn.microsoft.com/en-us/agent-framework/overview/) · [多智能体失败分析](https://arxiv.org/abs/2503.13657) · [LangGraph 的工作流示例](https://docs.langchain.com/oss/python/langgraph/workflows-agents) · [状态合并规则](https://docs.langchain.com/oss/python/langgraph/graph-api) · [Temporal 的工作流执行说明](https://docs.temporal.io/workflow-execution) · [活动（Activity）](https://docs.temporal.io/activities) · [多智能体研究系统的工程记录](https://www.anthropic.com/engineering/multi-agent-research-system) · [WebDancer](https://arxiv.org/abs/2505.22648) · [实验脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_8.py) · [多智能体规模研究](https://arxiv.org/abs/2512.08296)
> lab: 用一个协调者和三个专家完成 12 份封闭资料调查。重放 103 次本地调用，与单助手比较引用正确率、完整交付、退回后的变化和实际用量。
### 一份调查请几位助手
- 提示链（Prompt Chaining）~12
- 路由（Routing）
- 并行化：分段与投票 ~12
- 协调者–工作者（Orchestrator–Workers）~15
- 评估者–优化者（Evaluator–Optimizer）
- 辩论与互相评审
- 层级式与群体式（swarm）
- 共享黑板与消息传递
- 角色扮演：CAMEL、MetaGPT、ChatDev、AutoGen
### 怎样合并、退回并验收十二份调查
- 通信：何时传完整上下文、何时传摘要
- 并行子 Agent 与结果合并 ~12
- 多 Agent 的成本与 token 放大 ~12
- 失败模式：协作冗余、分歧、误差传播
- 状态机与图编排：LangGraph
- 持久化执行：Temporal 等工作流引擎
- 事件驱动与异步 Agent
- 研究型 Agent 的系统设计（Deep Research）~15
- 评估：多 Agent 与单 Agent 的对照实验

## 10.9 代码模型与编程 Agent {pace=12}
> goal: 从补全一行代码到检查完整改动，弄清模型、候选、可见测试和留出测试分别怎样影响结果。
> verified: 2026-12-19
> src: [Inflection 0.5.1](https://github.com/jpvanhal/inflection/tree/0.5.1) · [The Stack](https://arxiv.org/abs/2211.15533) · [The Stack v2 与 StarCoder2](https://arxiv.org/abs/2402.19173) · [FIM 研究](https://arxiv.org/abs/2207.14255) · [Codex 论文](https://arxiv.org/abs/2107.03374) · [StarCoder](https://arxiv.org/abs/2305.06161) · [Code Llama](https://arxiv.org/abs/2308.12950) · [DeepSeek-Coder](https://arxiv.org/abs/2401.14196) · [Qwen2.5-Coder](https://arxiv.org/abs/2409.12186) · [Qwen3-Coder-Next 技术报告](https://arxiv.org/abs/2603.00729) · [RepoCoder](https://arxiv.org/abs/2303.12570) · [CodexGraph](https://arxiv.org/abs/2408.03910) · [MBPP](https://arxiv.org/abs/2108.07732) · [LiveCodeBench](https://arxiv.org/abs/2403.07974) · [BigCodeBench](https://arxiv.org/abs/2406.15877) · [AlphaCode](https://arxiv.org/abs/2203.07814) · [关于 o1-ioi 的研究](https://arxiv.org/abs/2502.06807) · [同一论文的 Codeforces 模拟](https://arxiv.org/html/2502.06807v1) · [CodeRL](https://arxiv.org/abs/2207.01780) · [CodeT](https://arxiv.org/abs/2207.10397) · [SWE-agent](https://arxiv.org/abs/2405.15793) · [项目实现](https://github.com/jpvanhal/inflection/blob/0.5.1/inflection/__init__.py) · [语言服务器协议（LSP）](https://microsoft.github.io/language-server-protocol/) · [Aider 的做法](https://aider.chat/docs/repomap.html) · [原始测试](https://github.com/jpvanhal/inflection/blob/0.5.1/test_inflection.py) · [原项目与新检查的结果](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-9/suite.json) · [Qwen2.5-Coder-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/tree/ebb2015119c907b064c512bf053e945850b5875f) · [保存的四组答卷](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/10-9) · [SWE-bench](https://arxiv.org/abs/2310.06770) · [Verified 版](https://www.swebench.com/) · [复查说明](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) · [SWE-Lancer](https://arxiv.org/abs/2502.12115) · [Terminal-Bench](https://www.tbench.ai/) · [FeatureBench](https://arxiv.org/abs/2602.10975) · [实验脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_9.py) · [0.5.1 的源代码包](https://github.com/jpvanhal/inflection/archive/refs/tags/0.5.1.tar.gz)
> lab: 在 Inflection 0.5.1 的本地副本上设计 5 个功能任务，先跑 15 份固定候选的回归与新增测试，再比较通用模型、代码模型、反馈重选和选项轮换。
### 光标两边的代码怎样影响补全
- 代码数据与预训练：The Stack、过滤与许可 ~12
- FIM 训练与补全 ~12
- 代码模型代表：Codex、StarCoder、Code LLaMA、DeepSeek-Coder、Qwen-Coder
- 仓库级上下文：依赖图与跨文件检索
- 代码生成评测：HumanEval、MBPP、LiveCodeBench、BigCodeBench ~12
- 竞赛编程：AlphaCode、o1 在 IOI / CF 的表现
- 单测反馈与执行引导的训练 ~12
- 代码语言模型的安全：生成漏洞、许可污染
### 给五项功能做一次能复查的验收
- Agent 在代码任务中的循环：理解 → 修改 → 运行测试 → 迭代 ~12
- SWE-agent 与 ACI 设计 ~12
- 工具：读文件、搜索、编辑、终端、LSP、测试
- 代码库检索：grep / 语义检索 / 仓库地图
- 编辑格式：整文件、diff、search-replace 块 ~12
- 规划与任务拆解
- 测试驱动的自我验证
- 上下文管理：大仓库的探索策略
- 产品形态：IDE 补全、对话、后台 Agent、CLI
- 评估：SWE-bench Verified、SWE-Lancer、Terminal-Bench
- 风险：误删、泄漏密钥、依赖投毒
- 人机协作最佳实践：规则文件、小步提交、评审

## 10.10 应用开发栈与最佳实践 {pace=10}
> goal: 让读者看懂草稿、回答、出处与保存状态，分开核验模型、历史、显示和异常处理。
> verified: 2026-12-19
> src: [FastAPI](https://fastapi.tiangolo.com/tutorial/server-sent-events/) · [OpenAI Python SDK](https://github.com/openai/openai-python) · [本地 llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) · [LangChain](https://docs.langchain.com/oss/python/langchain/overview) · [LangGraph](https://docs.langchain.com/oss/python/langgraph/workflows-agents) · [LlamaIndex](https://docs.llamaindex.ai/en/stable/) · [Haystack](https://docs.haystack.deepset.ai/docs/pipelines) · [DSPy](https://dspy.ai/) · [Instructor](https://python.useinstructor.com/) · [Pydantic AI](https://ai.pydantic.dev/) · [Vercel AI SDK](https://ai-sdk.dev/docs/introduction) · [LiteLLM](https://docs.litellm.ai/) · [OpenRouter 的路由设置](https://openrouter.ai/docs/guides/routing/provider-selection) · [Portkey 的网关文档](https://portkey.ai/docs/introduction/what-is-portkey) · [LangSmith](https://docs.langchain.com/langsmith/home) · [Langfuse](https://langfuse.com/docs) · [Phoenix](https://arize.com/docs/phoenix) · [Braintrust](https://www.braintrust.dev/docs) · [本地页面源码](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/chat_book_10_10.html) · [textContent](https://developer.mozilla.org/en-US/docs/Web/API/Node/textContent) · [fetch 读取响应流](https://developer.mozilla.org/en-US/docs/Web/API/Fetch_API/Using_Fetch) · [聊天服务](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/chat_book_10_10.py) · [测试客户端](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_10.py) · [依赖清单](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-10/requirements.txt) · [课堂记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-10/cpu.json) · [离线记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-10/offline.json) · [SQLite](https://docs.python.org/3/library/sqlite3.html) · [《中华人民共和国个人信息保护法》](https://www.cac.gov.cn/2021-08/20/c_1631050028355286.htm)
> lab: 用 FastAPI、Python SDK、SQLite 和本地模型启动流式聊天页。交错运行八次请求，核对重启、续问、关闭历史、模型离线、事件时间与答案依据。
### 接通一个本地流式聊天页面
- 直接用厂商 SDK vs 使用框架：取舍 ~12
- LangChain / LangGraph / LlamaIndex / Haystack / DSPy
- Vercel AI SDK、Pydantic AI、Instructor
- 网关：LiteLLM、OpenRouter、Portkey ~12
- 评测与观测：LangSmith、Langfuse、Phoenix、Braintrust
- UI 组件：流式渲染、Markdown、工具调用展示
- 前端流式：SSE、fetch stream
### 八次回答都有出处，为什么只给四分
- LLM 应用的 UX 原则：透明、可控、可撤销
- 延迟感知：流式输出与骨架屏
- 不确定性的表达：置信度与引用
- 错误与降级体验
- 反馈收集：点赞 / 点踩 / 编辑
- 成本护栏与配额
- 合规：隐私政策、数据留存、用户同意

## 10.11 典型场景与行业应用 {pace=9}
> goal: 从同一条签收记录判断十三种场景各需哪些证据，区分答对、适当转交和越权操作。
> verified: 2026-12-19
> src: [SQLite 的计数规则](https://www.sqlite.org/lang_aggfunc.html) · [世界卫生组织多模态模型指南说明](https://www.who.int/news/item/18-01-2024-who-releases-ai-ethics-and-governance-guidance-for-large-multi-modal-models) · [美国律师协会第 512 号正式意见](https://www.americanbar.org/content/dam/aba/administrative/professional_responsibility/ethics-opinions/aba-formal-opinion-512.pdf) · [第 512 号正式意见的存档副本](https://aldia.microjuris.com/wp-content/uploads/2024/08/Opinion-512-ABA.pdf) · [美国金融业监管局通知 24-09](https://www.finra.org/sites/default/files/2024-06/regulatory-notice-24-09.pdf) · [《个人信息保护法》](https://www.cac.gov.cn/2021-08/20/c_1631050028355286.htm) · [ALCE 论文](https://arxiv.org/abs/2305.14627) · [PRISMA 2020 流程图](https://www.prisma-statement.org/prisma-2020-flow-diagram) · [美国国家公路交通安全管理局的分心驾驶报告](https://www.nhtsa.gov/sites/nhtsa.gov/files/documents/812407-distracteddrivingreport.pdf) · [本地程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_11.py) · [逐题结果](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-11/pilot.json) · [《Generative AI at Work》期刊版](https://academic.oup.com/qje/article/140/2/889/7990658) · [一页试点方案](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-11/plan.md)
> lab: 重放八轮对话和六道边界题，为一个具体场景写一页含处理路径、验收题、权限、成本与退出条件的方案。
### 同一句“已签收”，十三种用法要查什么
- 智能客服：RAG + 工单工具 + 转人工 ~12
- 企业知识库问答
- 数据分析助手：Text-to-SQL 与图表生成 ~12
- 文档处理：抽取、摘要、合同审阅
- 办公自动化与邮件助手
- 教育与个性化辅导
- 内容创作与营销
- 翻译与本地化
- 医疗、法律、金融的高风险场景与合规
- 搜索引擎：对话式搜索与引用
- 游戏与角色扮演
- 科研助手与文献综述
- 智能硬件与车载语音助手
### 把配送问答写成一页试点方案
- 先定义成功指标与评测集，再做原型 ~12
- 从工作流出发，逐步提升自主性
- 人机协作边界的划定
- ROI 估算：节省的人工成本 vs 调用与维护成本
- 数据飞轮：从线上反馈中迭代
- 常见落地失败原因复盘
