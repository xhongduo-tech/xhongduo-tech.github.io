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
> verified: 2026-12-19
> src: [本次构建的接口说明](https://github.com/ggml-org/llama.cpp/blob/b13368/tools/server/README.md) · [Outlines](https://github.com/dottxt-ai/outlines) · [XGrammar](https://github.com/mlc-ai/xgrammar) · [llguidance](https://github.com/guidance-ai/llguidance) · [LM Format Enforcer](https://github.com/noamgat/lm-format-enforcer) · [对象规则说明](https://json-schema.org/understanding-json-schema/reference/object) · [Pydantic 的严格校验](https://docs.pydantic.dev/latest/concepts/strict_mode/) · [OpenAI 的结构化输出文档](https://developers.openai.com/api/docs/guides/structured-outputs/) · [Claude 的结构化输出说明](https://platform.claude.com/docs/en/build-with-claude/structured-outputs) · [Gemini 的字段规则说明](https://aistudio.google.com/docs/structured-output) · [GBNF 文法](https://github.com/ggml-org/llama.cpp/blob/b13368/grammars/README.md) · [不同接口的函数调用协议](https://developers.openai.com/api/docs/guides/function-calling/) · [Claude 的客户端工具](https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools) · [JSON Schema 注解说明](https://json-schema.org/understanding-json-schema/reference/annotations) · [Python 线程池](https://docs.python.org/3/library/concurrent.futures.html) · [ToolLLM](https://arxiv.org/abs/2307.16789) · [BFCL](https://gorilla.cs.berkeley.edu/leaderboard.html) · [实验脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_2.py) · [前一份](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_1.py) · [二十四份模型答卷](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-2/stock-json.json) · [OWASP 的授权检查建议](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html) · [幂等请求的一个接口实例](https://docs.stripe.com/api/idempotent_requests) · [间接提示注入](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) · [OWASP 日志建议](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html)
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
> goal: 设计、实现并评估一个生产级 RAG 系统，理解每个环节的失败模式。
> lab: 在一个 1 万篇文档的语料上搭建 RAG：分块 → 嵌入 → 混合检索 → 重排 → 生成，并用 RAGAS 风格指标评估各环节的贡献。
### 基础架构
- RAG 解决的问题：知识时效、私域数据、可溯源、减少幻觉 ~12
- RAG vs 微调 vs 长上下文：选型 ~15
- 离线索引与在线检索的流水线 ~12
- 朴素 RAG 的局限
- 常见失败模式：检索不到、检索错、生成不忠实、上下文冗余
### 数据与索引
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
### 检索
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
### 生成
- 上下文组装：排序、压缩、引用标注 ~12
- 位置偏置与「迷失在中间」~12
- 上下文压缩与摘要
- 引用与溯源：让模型给出处
- 忠实性约束：只基于上下文回答
- 拒答：检索不足时承认不知道
- Self-RAG、CRAG：自适应检索与自检 ~15
- Agentic RAG：把检索当工具 ~12
### 评估与优化
- 检索评估：Recall@k、MRR、nDCG
- 生成评估：忠实度、答案相关性、上下文精确度
- RAGAS、TruLens、ARES 等工具 ~12
- 构造评测集：人工 + 合成问题
- 端到端误差归因：分环节定位
- 延迟与成本优化：缓存、异步、小模型重排
- 在线反馈闭环
- 企业级：权限控制与多租户隔离 ~12

## 10.4 嵌入模型与向量数据库 {pace=11}
> goal: 理解文本嵌入模型的训练方法与向量检索的索引原理，并能做选型与调优。
> lab: 在 100 万向量上对比 Flat、IVF-PQ、HNSW 的召回率—延迟—内存曲线，并选出适合的参数。
### 嵌入模型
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
### 向量检索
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
### 系统与选型
- Faiss、Annoy、hnswlib 等库
- Milvus、Qdrant、Weaviate、Pinecone、Elasticsearch / OpenSearch、pgvector
- 向量库选型维度：规模、过滤、混合检索、托管、成本 ~12
- 分片、副本与一致性
- 向量维度与存储成本估算
- 嵌入版本升级与重建索引
- 评估向量检索：recall@k vs QPS

## 10.5 智能体 Agent {pace=13}
> goal: 理解 Agent 的循环、规划、记忆与工具使用，能构建并评估一个可靠的单 Agent 系统。
> lab: 不依赖框架，用 200 行代码实现一个 ReAct 风格 Agent（搜索 + 代码执行工具），并设计 10 个任务评估其成功率与失败类型。
### 基本概念
- Agent 的定义：LLM + 工具 + 循环 + 目标 ~12
- 感知—思考—行动循环 ~12
- 工作流（workflow）与 Agent 的区别：预定义路径 vs 模型自主 ~15
- 何时需要 Agent，何时用简单工作流就够
- Agent 的组成：模型、指令、工具、记忆、护栏
- 单 Agent 与多 Agent
- 自主程度的光谱
### 规划与推理
- ReAct：交替推理与行动 ~15
- Plan-and-Execute：先规划后执行
- 任务分解与子目标
- 重规划与错误恢复 ~12
- 搜索式规划：ToT、MCTS 在 Agent 中的使用
- Reflexion：从失败中反思
- 推理模型作为 Agent 的大脑 ~12
- 自我验证与终止条件
### 工具与环境
- 工具类型：搜索、代码执行、数据库、API、文件系统、浏览器 ~12
- 代码执行沙箱：安全隔离与资源限制 ~15
- 浏览器 Agent：DOM / 无障碍树 / 截图 ~15
- Computer Use：屏幕截图 + 键鼠操作 ~15
- Shell 与文件系统 Agent
- 工具设计原则：少而精、可组合、返回可读结果 ~12
- 工具错误信息的设计：让 Agent 能自我纠正
- 长耗时工具与异步回调
- Agent-Computer Interface（ACI）设计 ~12
### 可靠性
- 复合错误：步骤增多成功率指数衰减 ~12
- 循环与死锁检测
- 预算控制：步数、token、时间、成本
- Human-in-the-loop：确认点与中断
- 输出校验与护栏
- 可恢复执行：状态持久化与断点续跑
- 可观测性：轨迹记录、回放与调试 ~12
- 评测：成功率、步数、成本、轨迹质量
### Agent 评测与基准
- SWE-bench / SWE-bench Verified
- WebArena、OSWorld、Mind2Web
- τ-bench：工具—Agent—用户 交互
- GAIA、BrowseComp、AgentBench
- Terminal-Bench、Cybench
- 评测的陷阱：环境不稳定、奖励漏洞、可复现性

## 10.6 工具协议与 Agent 生态 {pace=11}
> goal: 理解 MCP 等协议如何标准化工具接入，并能开发一个 MCP Server。
> lab: 开发一个 MCP Server（暴露 3 个工具与 1 个资源），接入支持 MCP 的客户端并完成一次端到端调用。
### MCP
- MCP 要解决的问题：N×M 集成 → N+M ~12
- 架构：Host、Client、Server ~12
- 能力：Tools、Resources、Prompts、Sampling、Roots
- 传输：stdio 与 Streamable HTTP
- JSON-RPC 消息与生命周期（initialize、capabilities）~12
- 授权：OAuth 2.1 流程
- 开发 MCP Server：官方 SDK（Python / TypeScript）~15
- 安全：工具投毒、权限、沙箱、用户确认 ~15
- 工具过多时的上下文开销与按需加载
### 其他协议与标准
- A2A：Agent 之间的协作协议 ~12
- OpenAPI 与工具描述标准
- AGENTS.md 与项目级指令约定
- Agent Skills：可复用的能力包 ~12
- LangGraph / OpenAI Agents SDK / Claude Agent SDK / Google ADK ~12
- 浏览器自动化：Playwright、Browser Use
- 沙箱服务：E2B、Daytona、Modal
- 支付与身份：Agent 的商业化基础设施（了解）

## 10.7 记忆与上下文工程 {pace=12}
> goal: 把「给模型什么信息」当作核心工程问题：选择、压缩、组织、持久化。
> lab: 为一个长期对话助手实现三层记忆（工作记忆、情景摘要、长期向量记忆），并设计评测其跨会话回忆准确率。
### 上下文工程
- 从提示工程到上下文工程：更大的视角 ~12
- 上下文窗口是稀缺资源：注意力预算 ~12
- 上下文腐烂（context rot）：长度增加后性能下降 ~12
- 四类策略：写入、选择、压缩、隔离 ~15
- 就地更新 vs 追加：缓存友好的上下文设计 ~15
- 工具结果清理与按需加载
- 子 Agent 隔离上下文
- 渐进式披露（progressive disclosure）
### 记忆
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
### 上下文压缩与管理
- 对话压缩（compaction）：保留关键决定与未解问题 ~12
- 结构化笔记：Agent 自己做外部记忆（NOTES.md）
- Token 预算与裁剪策略
- 提示缓存友好的前缀稳定设计 ~12
- 长任务的检查点与交接（handoff）
- 多会话上下文延续

## 10.8 多智能体与工作流编排 {pace=12}
> goal: 理解何时需要多 Agent，并掌握常见协作模式与编排框架。
> lab: 实现「协调者 + 3 个专家 Agent」的研究助手，比较其与单 Agent 在同一批问题上的质量与成本。
### 模式
- 提示链（Prompt Chaining）~12
- 路由（Routing）
- 并行化：分段与投票 ~12
- 协调者–工作者（Orchestrator–Workers）~15
- 评估者–优化者（Evaluator–Optimizer）
- 辩论与互相评审
- 层级式与群体式（swarm）
- 共享黑板与消息传递
- 角色扮演：CAMEL、MetaGPT、ChatDev、AutoGen
### 工程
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
> goal: 理解代码大模型的训练与评测，以及 Coding Agent 的架构与使用方法。
> lab: 在一个真实开源仓库上设计 5 个 issue 任务，评估不同模型 + 脚手架的修复成功率并分析失败原因。
### 代码模型
- 代码数据与预训练：The Stack、过滤与许可 ~12
- FIM 训练与补全 ~12
- 代码模型代表：Codex、StarCoder、Code LLaMA、DeepSeek-Coder、Qwen-Coder
- 仓库级上下文：依赖图与跨文件检索
- 代码生成评测：HumanEval、MBPP、LiveCodeBench、BigCodeBench ~12
- 竞赛编程：AlphaCode、o1 在 IOI / CF 的表现
- 单测反馈与执行引导的训练 ~12
- 代码语言模型的安全：生成漏洞、许可污染
### Coding Agent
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
> goal: 熟悉主流开发框架与工程实践，能把原型推进到可上线的产品。
> lab: 用 FastAPI + 一个 LLM SDK 做一个带流式输出、历史存储与简单评测的聊天服务。
### 框架与 SDK
- 直接用厂商 SDK vs 使用框架：取舍 ~12
- LangChain / LangGraph / LlamaIndex / Haystack / DSPy
- Vercel AI SDK、Pydantic AI、Instructor
- 网关：LiteLLM、OpenRouter、Portkey ~12
- 评测与观测：LangSmith、Langfuse、Phoenix、Braintrust
- UI 组件：流式渲染、Markdown、工具调用展示
- 前端流式：SSE、fetch stream
### 产品设计
- LLM 应用的 UX 原则：透明、可控、可撤销
- 延迟感知：流式输出与骨架屏
- 不确定性的表达：置信度与引用
- 错误与降级体验
- 反馈收集：点赞 / 点踩 / 编辑
- 成本护栏与配额
- 合规：隐私政策、数据留存、用户同意

## 10.11 典型场景与行业应用 {pace=9}
> goal: 了解常见落地场景的架构套路与风险点，培养场景化设计能力。
> lab: 选一个场景（客服 / 知识库问答 / 数据分析 / 文档处理）写出 1 页方案：架构、指标、风险、迭代计划。
### 场景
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
### 落地方法论
- 先定义成功指标与评测集，再做原型 ~12
- 从工作流出发，逐步提升自主性
- 人机协作边界的划定
- ROI 估算：节省的人工成本 vs 调用与维护成本
- 数据飞轮：从线上反馈中迭代
- 常见落地失败原因复盘
