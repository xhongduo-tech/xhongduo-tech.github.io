---
part: 15
title: 工程化与毕业项目
subtitle: LLMOps、评估闭环、成本与组织 —— 并用六个递进的项目把整本书串起来
---
## 15.1 LLMOps 与生产化 {pace=10}
> goal: 发现日程助手为什么把新通知答成旧日期，做能拦下错误发布的回归测试，再从请求记录找回原因。
> verified: 2026-12-20
> src: [OpenTelemetry Python 插桩](https://opentelemetry.io/docs/languages/python/instrumentation/) · [OpenTelemetry 生成式模型约定](https://opentelemetry.io/docs/specs/semconv/gen-ai/gen-ai-spans/) · [内存导出器](https://github.com/open-telemetry/opentelemetry-python/blob/main/opentelemetry-sdk/src/opentelemetry/sdk/trace/export/in_memory_span_exporter.py) · [Langfuse 追踪](https://langfuse.com/docs/observability/overview) · [持续评测](https://developers.openai.com/api/docs/guides/evaluation-best-practices/) · [灰度发布](https://sre.google/workbook/canarying-releases/) · [多窗口告警](https://sre.google/workbook/alerting-on-slos/) · [事后复盘](https://sre.google/sre-book/postmortem-culture/) · [重试和抖动](https://aws.amazon.com/builders-library/timeouts-retries-and-backoff-with-jitter/) · [幂等请求](https://aws.amazon.com/builders-library/making-retries-safe-with-idempotent-APIs/) · [日志处理](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html) · [数据安全](https://opentelemetry.io/docs/security/handling-sensitive-data/) · [模型卡](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) · [风险管理](https://www.nist.gov/itl/ai-risk-management-framework) · [重试等待](https://www.rfc-editor.org/rfc/rfc9110.html#section-10.2.3) · [供应商状态码](https://www.rfc-editor.org/rfc/rfc6585.html#section-4) · [语义约定示例](https://opentelemetry.io/blog/2026/genai-observability/) · [采样](https://opentelemetry.io/docs/concepts/sampling/)
> lab: 在本机用 SQLite、SmolLM2 和 OpenTelemetry 运行读书会查期助手，检验两个版本，回放模拟流量，核对抽样和故障处理。
### 一次改期怎样进入发布检查
- LLMOps 与 MLOps 的区别：提示、评测与上下文成为一等公民 ~12
- 开发—评测—发布—监控—迭代 的循环 ~12
- 环境与配置：开发 / 预发 / 生产
- 提示词与模型版本管理、灰度发布 ~12
- 评测 CI：每次变更跑回归集 ~12
- 数据集治理：黄金集、线上采样集、对抗集
- 反馈闭环：用户反馈到评测集
### 从一次查询追到告警、降级和复盘
- 追踪（trace）：LLM 调用、检索、工具、Agent 步骤 ~12
- 关键指标：成功率、延迟、成本、幻觉率、拒答率、反馈 ~12
- 日志的隐私与采样
- 异常检测与告警：漂移、成本突增
- 供应商故障与多模型降级 ~12
- 速率限制、重试与退避、幂等
- 提示缓存、语义缓存与成本优化
- 安全监控：越狱、注入与滥用
- 事件复盘与 Runbook

## 15.2 成本、性能与规模化 {pace=10}
> goal: 从实际请求量、模型调用数和分位延迟出发，算清哪些改动能省成本，哪些只让一部分请求变快。
> verified: 2026-12-20
> src: [前缀缓存](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/) · [前缀隔离](https://docs.vllm.ai/en/latest/design/prefix_caching/) · [批处理](https://developers.openai.com/api/docs/guides/batch/) · [提示缓存](https://developers.openai.com/api/docs/guides/prompt-caching/) · [用量字段](https://developers.openai.com/api/docs/guides/reasoning/) · [延迟优化](https://developers.openai.com/api/docs/guides/latency-optimization/) · [路由](https://arxiv.org/abs/2406.18665) · [级联](https://arxiv.org/abs/2305.05176) · [上下文压缩](https://arxiv.org/abs/2310.05736) · [分批与调度](https://arxiv.org/abs/2309.06180) · [推测解码](https://arxiv.org/abs/2211.17192) · [长尾](https://research.google/pubs/the-tail-at-scale/) · [流式输出](https://developers.openai.com/api/docs/guides/streaming-responses/) · [HTTP 202](https://www.rfc-editor.org/rfc/rfc9110.html#section-15.3.3) · [队列分析](https://ocw.mit.edu/courses/2-854-introduction-to-manufacturing-systems-fall-2016/5d3e9532c2ff6e156d48e41f9bd9576f_MIT2_854F16_Queueing.pdf)
> lab: 用相同的一百次本地请求隔离上下文、缓存和路由的增量效果，再与完全不用模型的固定规则对照。
### 一百次请求，哪些钱值得花
- 单位经济：每次请求 / 每用户的成本模型 ~12
- Token 构成：输入、输出、缓存命中、推理 token ~12
- 路由与级联：小模型先行，必要时升级 ~12
- 提示压缩与精简上下文
- 缓存：提示缓存、语义缓存、结果缓存 ~12
- 批处理 API 与非实时任务
- 微调小模型替代大模型的盈亏点 ~12
- 自部署 vs API：规模与利用率 ~12
### 为什么第九十五次很快，后面五次却要等
- 延迟预算分解与优化：并行调用、流式、推测执行 ~12
- 减少往返：合并步骤、预取
- 长尾延迟与超时策略
- 并发与限流设计
- 异步与后台 Agent 的体验设计

## 15.3 团队、产品与职业发展 {pace=8}
> goal: 把技术能力转化成产品与职业优势，建立持续学习与输出的长期系统。
> lab: 写下自己的 12 个月成长路线：技术深度方向、作品集、输出计划与学习节奏。
### 产品与组织
- LLM 产品经理视角：能力边界、风险与期望管理 ~10
- 从 Demo 到产品的鸿沟：长尾质量 ~10
- 评测驱动开发（EDD）的团队实践
- 数据与标注团队协作
- 开源 vs 闭源 vs 混合的技术选型
- 技术债：提示词、评测集与模型依赖
### 职业路径
- 角色图谱：研究、训练工程、推理系统、应用、数据、评测、安全 ~10
- 作品集：项目选择与呈现
- 技术博客与开源贡献的复利
- 面试准备：系统设计与手撕代码（attention、BPE、采样）~12
- 持续学习系统：每周追踪、每月综述、每季度项目
- 社区与人脉

## 15.4 毕业项目 {pace=20}
> goal: 用 6 个递进项目把全书知识落地，每个都留下可展示的代码、实验报告与博客文章。
> lab: 完成并发布至少 3 个项目，其中至少 1 个包含完整的评测与失败分析。
### 项目 1：从零训练一个小 GPT
- 目标：在 TinyStories 或 FineWeb 子集上训练 20–100M 模型 ~30
- 实现：tokenizer、数据管线、Transformer、训练循环、采样 ~30
- 现代化：RMSNorm + RoPE + SwiGLU + GQA ~30
- 实验：Scaling 小网格、学习率扫描、数据质量消融 ~30
- 交付：训练曲线、生成样例、复盘博客
### 项目 2：微调一个指令模型
- 目标：用 LoRA / 全参数微调 7B 模型成为领域助手 ~30
- 数据：构造与清洗 5–20k 条指令数据 ~30
- 训练：SFT + DPO 两阶段 ~30
- 评测：自建评测集 + LLM-as-judge + 人工抽检 ~30
- 交付：对比报告：基座 vs SFT vs DPO，含失败案例
### 项目 3：复现一个小规模 RLVR
- 目标：用 GRPO 在数学 / 逻辑题上提升一个 1–3B 模型 ~30
- 环境：可验证奖励函数与数据集 ~30
- 训练：监控奖励、长度、熵与 KL ~30
- 分析：pass@k 变化、思维链行为演变 ~30
- 交付：训练日志与「RL 学到了什么」的分析
### 项目 4：生产级 RAG 系统
- 目标：面向 1 万+ 文档的问答系统，带引用 ~30
- 流水线：解析、分块、混合检索、重排、生成 ~30
- 评测：检索与生成分环节评测，构造 100+ 问题 ~30
- 工程：增量更新、权限过滤、监控 ~30
- 交付：系统架构图 + 评测报告 + 成本分析
### 项目 5：一个可靠的 Agent
- 目标：完成一个带多工具、可恢复、可观测的 Agent（如研究助手或编程助手）~30
- 实现：工具协议（含 MCP）、状态持久化、预算与护栏 ~30
- 评测：设计 30+ 任务，统计成功率、步数、成本与失败类型 ~30
- 安全：做一轮提示注入红队并修复 ~30
- 交付：开源仓库 + 轨迹回放 + 失败分析
### 项目 6：推理服务与优化
- 目标：自部署开源模型并优化到目标 SLO ~30
- 实现：vLLM / SGLang 部署、量化、前缀缓存、投机解码 ~30
- 压测：QPS、TTFT、TPOT、P99、显存 ~30
- 分析：容量规划与成本对比 API ~30
- 交付：基准报告与调优手册
### 毕业答辩
- 整理全书知识图谱：画出你自己的「LLM 全景图」~30
- 对每个 Part 写 1 页总结：核心结论、仍不确定的问题 ~30
- 复盘：学习曲线、方法有效性、下一步深耕方向 ~30
