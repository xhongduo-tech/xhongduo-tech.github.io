---
part: 10
title: 应用开发与 Agent
subtitle: Prompt、RAG、工具调用到多智能体 —— 把模型变成可靠的产品
---
## 10.12 Agent 标准与生态（2026） {pace=11}
> goal: 区分工作说明、工具操作、跨助手委托和项目约定，能判断同一次查询在不同授权范围下是否可以执行。
> verified: 2026-12-20
> src: [2026-07-28 修订记录](https://modelcontextprotocol.io/specification/2026-07-28/changelog) · [2025-11-25 版](https://modelcontextprotocol.io/specification/2025-11-25/basic/lifecycle) · [Streamable HTTP](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports) · [MCP 授权规范](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) · [结构化内容](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) · [Linux 基金会 2025 年 12 月的公告](https://aaif.io/news/linux-foundation-announces-formation-of-aaif) · [A2A 1.0 规范](https://a2a-protocol.org/latest/specification/) · [A2A 于 2025 年加入 Linux 基金会项目体系](https://www.linuxfoundation.org/press/linux-foundation-launches-the-agent2agent-protocol-project-to-enable-secure-intelligent-communication-between-ai-agents) · [AAIF 2026 年 10 月公告](https://aaif.io/news/agentic-ai-foundation-announces-four-new-projects) · [完整练习目录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/10-12/check-delivery) · [Agent Skills 格式](https://agentskills.io/specification) · [技能入口](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-12/check-delivery/SKILL.md) · [Claude Code 技能文档](https://code.claude.com/docs/en/skills) · [开放格式与客户端说明](https://agentskills.io/home) · [本地 MCP 服务](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/mcp_book_10_12.py) · [实验程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_12.py) · [逐次记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-12/cpu.json) · [AGENTS.md](https://agents.md/) · [GitHub Copilot 的仓库说明](https://docs.github.com/en/copilot/how-tos/copilot-on-github/customize-copilot/add-custom-instructions/add-repository-instructions) · [Claude Code 插件](https://code.claude.com/docs/en/plugins) · [把同一枚令牌原样转交](https://modelcontextprotocol.io/specification/2026-07-28/basic/security_best_practices) · [Claude Code 的钩子说明](https://code.claude.com/docs/en/hooks) · [全量回放](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/gate_book_10_12.py) · [官方 MCP Registry](https://modelcontextprotocol.io/registry/about)
> lab: 编写带脚本与资料的查卡技能，接通同领域 MCP 服务。用十六题对比三种入口的触发、误查、查对与用量，回放三种授权范围。
### 同一个读卡工具，为什么给出两种回答
- 四种职责：模型、工具（MCP）、技能（Skills）与其他 Agent（A2A）
- MCP 回顾：资源、提示、工具、采样的弃用与授权；客户端与服务器的角色
- MCP 的演进：传输（Streamable HTTP）、授权（OAuth）、结构化结果与长任务扩展
- MCP 的治理：并入开放基金会，成为行业共同维护的规范
- A2A 1.0：Agent 间发现（Agent Card）、任务生命周期、流式与推送、安全
- A2A 与 MCP 的分工：A2A 管"Agent 对 Agent"，MCP 管"Agent 对工具"
- 为什么协议会走向基金会治理：避免单厂商锁定与碎片化
### 写一份查卡技能，实测三种接法
- 技能是什么：一个目录——SKILL.md（元数据 + 指令）+ 脚本 + 参考资料
- 渐进式披露：先只加载名称与描述，命中后再加载正文与资源
- 技能与工具、提示词、子 agent 的边界
- 技能的触发：描述字段如何影响初次选择
- 技能的作用域与分发：个人、项目、组织、市场
- 开放标准化：多家 agent 产品共同支持同一技能格式
- Skills 与 MCP 的组合：技能描述"怎么做"，MCP 提供"能做什么"
- 技能的评测：触发率、完成率、上下文开销、回归测试
- 技能的安全：脚本执行权限、来源信任、供应链风险
### 怎样把评测办法交给下一个维护者
- AGENTS.md：给编码 agent 的仓库级说明（构建、测试、风格、禁区）
- 规则文件、记忆文件与技能的层次关系
- 跨工具的可移植性：一份约定被多个 agent 读取
- Agent 插件 / 扩展包：把技能、工具、钩子、规则打包分发
### 十三次查询提议，真正该放行几次
- 工具调用的授权模型：最小权限、范围令牌、人工确认点
- 钩子（hooks）：在 agent 事件前后插入确定性检查
- 审计日志：每次工具调用的输入输出可追溯
- 企业落地：技能与 MCP 服务器的注册表、审核与版本管理
## 10.13 Harness 工程与长程 Agent {pace=12}
> goal: 为一次跨班次的柜台维修保存可检查的状态。能区分测试和改动审查，遇到回执丢失、权限改变和重试耗尽时给出恢复办法。
> verified: 2026-12-26
> src: [长程助手的工程案例](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents) · [运行记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-13/runs.json) · [上下文工程实践](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents) · [Claude 的提示缓存说明](https://platform.claude.com/docs/en/build-with-claude/prompt-caching) · [按需发现工具的实例](https://www.anthropic.com/engineering/advanced-tool-use) · [本地程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_13.py) · [Temporal 的持久执行说明](https://docs.temporal.io/durable-execution) · [容器的安全说明](https://docs.docker.com/engine/security/) · [GitHub Apps 的说明](https://docs.github.com/en/apps/oauth-apps/building-oauth-apps/differences-between-github-apps-and-oauth-apps) · [OpenTelemetry 的跟踪模型](https://opentelemetry.io/docs/concepts/signals/traces/) · [长程助手的实验仓库](https://github.com/shubmittal/agent-horizon-degradation)
> lab: 在两份本地数据库里给修复并提交提案的程序做九组故障和对照试验，再用第 10.9 章的两款模型记录比较重试开销。
### 维修任务要给模型准备什么
- 三次迁移：写好一句话 → 管理整个上下文窗口 → 管理整个运行环境
- 用处理器、内存和操作系统类比三种职责与局限
- Harness 的职责：边界、证明、恢复、隔离
### 四千个位置留给哪些证据
- 上下文预算：系统提示、工具定义、历史、检索结果、草稿板的分配
- 压缩策略：摘要、裁剪旧工具输出、结构化笔记
- 外部记忆：文件系统、数据库、向量库，何时读写
- 上下文污染与上下文腐烂：长对话里错误信息的累积
- 子 agent 作为上下文隔离手段：只回传摘要与证据
- 缓存友好的上下文布局：稳定前缀放前，变化内容放后
- 工具定义的瘦身：按需加载工具说明
### 断线后怎样只留一份提案
- 把任务拆成可验证的里程碑，而不是一次性大目标
- 完成判据：由外部验证器给出（测试、检查脚本、人工审批），而非模型自述
- 中断与恢复：检查点、事件日志、幂等的副作用
- 持久执行（durable execution）：工作流引擎与 agent 循环结合
- 重试与回退：区分可重试错误、需人工介入的错误与致命错误
- 防止失控：步数 / 费用 / 时间上限与"熔断"
- 并行 agent：任务切分、冲突合并、资源隔离
### 给维修助手哪几项操作
- 工具设计原则：少而精、语义清晰、返回结构化且简短
- 终端 / 浏览器 / 桌面 / 代码执行沙箱的隔离级别
- 凭据管理：agent 永远拿不到长期密钥，只拿短期范围令牌
- 副作用分级：只读、可回滚写、不可逆写，对应不同审批
### 按整条轨迹验收，给重试算账
- Trace 作为一等公民：每步的输入、输出、延迟与成本
- 轨迹级评测：不仅看最终结果，也看过程是否违规
- 线上回放与回归集：把失败轨迹沉淀为测试
- 成本—质量曲线：不同模型 / 努力程度在同一 harness 中的表现
## 10.14 检索增强的 2026 实践 {pace=10}
> goal: 对同一份图表材料比较一次阅读、检索和补查，分开衡量选页、答题、引用与计算代价。
> verified: 2026-12-20
> src: [十二页练习报表](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-14/returns.pdf) · [LongRAG](https://arxiv.org/abs/2406.15319) · [一项文档位置复现实验](https://arxiv.org/abs/2605.27105) · [用工具做检索的开发示例](https://docs.langchain.com/oss/python/deepagents/rag) · [Search-R1](https://arxiv.org/html/2503.09516v1) · [R1-Searcher](https://arxiv.org/html/2503.05592v1) · [多助手研究系统的案例](https://www.anthropic.com/research/multi-agent-research-system) · [实测记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-14/cpu.json) · [Tesseract 英文识别模型](https://github.com/tesseract-ocr/tessdata_fast) · [MiniLM 的量化版](https://huggingface.co/Xenova/all-MiniLM-L6-v2) · [ColPali](https://arxiv.org/abs/2407.01449) · [ModernVBERT 论文](https://arxiv.org/abs/2510.01149) · [ColModernVBERT 的 ONNX 导出](https://huggingface.co/Qdrant/colmodernvbert) · [PULSAR 的生产案例](https://aclanthology.org/2026.emnlp-industry.39/) · [原文的两组对照](https://aclanthology.org/2026.emnlp-industry.39.pdf) · [《Evaluating Modern RAG》预印本](https://arxiv.org/pdf/2608.23176) · [按身份标识过滤可见文档的例子](https://learn.microsoft.com/azure/search/search-security-trimming-for-azure-search) · [基于对象事件的持续摄取示例](https://docs.aws.amazon.com/opensearch-service/latest/developerguide/intelligent-ingestion-s3.html) · [增量索引说明](https://learn.microsoft.com/en-us/azure/search/search-howto-run-reset-indexers) · [重跑办法](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-14/README.md) · [实验程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_10_14.py) · [生成这十二页报表的代码](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/make_book_10_14.py) · [间接提示注入](https://genai.owasp.org/llm2026/llm012026-prompt-injection/) · [按原页配对的脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/pairs_book_15_4.py)
> lab: 在同一组十二页 PDF、二十四题上实测 OCR 加文字向量、ColModernVBERT 多向量和智能体检索，再增加池化、分步决策与固定颜色过滤对照。
### 读得下整本，还需要检索吗
- 检索与长上下文协作：先选相关文档，再留足阅读空间
- 长上下文适合：单文档整体理解、小而固定的语料、查询量少
- RAG 适合：语料装不下、频繁更新、需要引用与权限过滤、查询量大、证据稀疏
- 检索单元变大：从 200 字的小块到整节 / 整文档（LongRAG 思想）
- 原文顺序与相关度顺序：何时需要恢复上下文，怎样对照
- 自适应路由：简单查询单次检索，复杂查询才进入 agent 循环
### 让助手决定是否再查一次
- 检索从"一个步骤"变成"模型在循环里调用的工具"
- 多工具检索接口：关键词、语义、读取邻近段落、按元数据过滤
- 搜索智能体的强化学习：Search-R1 的结果奖励与 R1-Searcher 的两阶段奖励
- Deep Research 范式：计划 → 搜索 → 阅读 → 反思 → 写作，并配草稿板
- 把 agentic RAG 看作序贯决策：状态、动作（检索 / 工具调用）、奖励（答案质量 − 成本）
- 如何实测工具改动对补查次数、答案与费用的影响
### 不把图拆成字，怎样找到正确页
- OCR + 文本化的损失：图表、表格、版式信息丢失
- ColPali 风格：直接对页面图像做多向量（late interaction）检索
- 池化两阶段索引：先用页面摘要向量召回，再用细粒度向量做 MaxSim 重排
- 生产案例 PULSAR：事实召回的变化与每页摄取成本约为原方案的二十分之一
- 在指定评测中比较视觉单向量与多向量的准确性、内存和延迟
- 纯文本先测稠密与关键词混合检索，再看晚交互的增益
### 哪一步该为错答负责
- 检索与生成分开评估：recall@k / nDCG 与答案正确性、引用准确性
- 权限与多租户：检索阶段过滤，避免越权泄露
- 新鲜度与增量索引：事件驱动的摄取流水线
- 成本模型：嵌入、索引、查询、重排、生成各自占比
- 提示注入进入 RAG：检索内容是不可信输入（见 13.8）
## 10.15 检索不确定性、共形预测与拒答 {pace=12}
> goal: 从一张标准公告的排名推导候选集，解释有限样本覆盖的条件，按读者用语、阅读预算和书类检查遗漏，判断何时需要澄清或拒答。
> verified: 2026-12-20
> src: [BGE 中文小模型](https://huggingface.co/BAAI/bge-small-zh-v1.5) · [ONNX 量化版](https://huggingface.co/Xenova/bge-small-zh-v1.5) · [检索程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/calibrate_book_10_15.py) · [逐题记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-15/calibration.json) · [拆分共形预测](https://arxiv.org/abs/2107.07511) · [条件覆盖的限制](https://arxiv.org/abs/1903.04684) · [分布发生变化时的共形预测](https://arxiv.org/abs/2202.13415) · [Mondrian 共形方法](https://proceedings.mlr.press/v152/bostrom21a.html) · [双向共形证据集预印本](https://arxiv.org/abs/2611.10335) · [TRAQ](https://arxiv.org/abs/2307.04642) · [分组程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/groups_book_10_15.py) · [剩余 752 题的记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-15/grouped.json) · [重新编码的步骤](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-15/README.md)
> lab: 在一万份模拟公告上运行固定的 BGE 检索器，成对改写五百问，用未参与前次比较的七百五十二个组合复核分组与查表规则。
### 正确公告排在第六，该多读几段
- 明确证据段号与覆盖事件，区分命中和生成正确
- 在可见且生效的公告里定义唯一标准段与有解题
- 实测向量相似度、第一名领先量和正确段名次
- 把固定名次与相对最高分的差距写成候选集合
- 从逐题记录算出纳入标准段所需的最小余量
### 用洗牌推导共形预测的阈值
- 从十张藏一张推导边界与全留规则
- 拆分共形预测的有限样本秩、可交换性和并列处理
- 在与检验题不重叠的校准题上按名次或分差确定上限
- 实跑五百道书面题，对照固定前三和按分差选择的阅读量
- 区分边际覆盖、单次验收和条件覆盖，冻结打分方法
### 问法变了，什么时候应该暂停回答
- 同题成对改写与分布变化，复查原阈值
- 用新问法重新校准，计算每多命中一道的代价
- 比较截短、转交与不限长度的覆盖和分母
- 唯一候选的选择偏差，缺失资料与权限不足的反例
- 核对实体与书类，按类别追查遗漏
### 整体过线，为什么套装还漏了一半
- 用可观察的条件分组校准，处理小组样本不足
- 在新组合里复核每组的命中、阅读量与最长请求
- 对照唯一键查表，判断是否需要向量检索
- 多段充分证据、反证和候选答案各自的保证
- 重放两轮实测，按每类最低覆盖与单问预算验收
