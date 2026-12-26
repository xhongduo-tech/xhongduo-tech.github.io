---
part: 12
title: 评估与基准
subtitle: 怎么证明一个模型"更好" —— 指标、基准、人评、污染与统计
---
## 12.6 2026 评测：基准饱和与新一代 Agent 基准 {pace=11}
> goal: 把订单拆成可验收的结果和过程，解释两份同分答卷的差别，判断改动带来的收益和代价。
> lab: 让一个开放权重模型在 8 道受限文件题和自建的 20 道库存题上各跑三轮，按题号配对两种提示，复算通过率、方差、调用数和词元成本。
> verified: 2026-12-26
> src: [SWE-bench Verified 复查](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) · [基准区分力](https://arxiv.org/abs/2611.13541) · [SWE-Bench Pro V2](https://arxiv.org/abs/2610.24206) · [Terminal-Bench 4.0](https://www.tbench.ai/news/terminal-bench-4-0) · [τ-bench](https://arxiv.org/abs/2406.12045) · [WebArena](https://arxiv.org/abs/2307.13854) · [OSWorld 2.0](https://arxiv.org/abs/2606.29537) · [GDPval](https://openai.com/index/gdpval/) · [DeepResearch Bench](https://arxiv.org/abs/2506.11763) · [Humanity’s Last Exam](https://arxiv.org/abs/2501.14249) · [RULER](https://arxiv.org/abs/2404.06654) · [LongBench v2](https://arxiv.org/abs/2412.15204) · [METR 时间跨度](https://metr.org/time-horizons/) · [评审偏置](https://arxiv.org/abs/2306.05685) · [自动评审的长度偏置](https://arxiv.org/abs/2407.01085) · [多模型评审](https://arxiv.org/abs/2404.18796) · [成员推断的实证研究](https://arxiv.org/abs/2402.07841) · [评测意识](https://arxiv.org/abs/2603.03824) · [GPT-6.3 Astra 部署评估](https://deploymentsafety.openai.com/gpt-6-3-astra) · [Anthropic 扩展政策版本记录](https://www.anthropic.com/responsible-scaling-policy) · [运行记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/12-6) · [评测误差分析](https://arxiv.org/abs/2411.00640) · [多模型比较研究](https://arxiv.org/abs/2608.22659) · [LangSmith 的人工对齐流程](https://docs.langchain.com/langsmith/improve-judge-evaluator-feedback)
### 一张没考满的卷子，为什么也分不出高下
- 基准寿命与半衰期的定义、分数上限与题目区分力
- SWE-bench Verified 一类基准：接近饱和与污染风险，区分度下降
- 为什么"榜单排名在任务耗尽前就不再稳定"：噪声、选择性提交与评测设置差异
- 评测设置即变量：脚手架、工具、重试次数、思考预算都会改变分数
- 报告规范：同一 harness、同一预算下比较，并给出多次运行的置信区间
- 私有留出集 / 动态基准 / 持续刷新的任务池
### 从改代码到写报告，交卷时检查什么
- 软件工程：SWE-bench 系列的演进，面向真实仓库与更长任务的新基准
- 终端任务：Terminal-Bench，在命令行里完成复杂、真实的工作
- 工具使用：工具接口、用户模拟与多步操作的终态检查
- 浏览器与计算机使用：真实网页 / 桌面环境任务
- 办公与专业工作：面向经济价值任务的评测（如按职业划分的任务集）
- 深度研究类基准：开放式检索与报告质量
- 科学与数学前沿题库：HLE 等带工具与不带工具的两种设置
- 长上下文：RULER 的多跳聚合与真实文档问答
### 人的一小时与机器的三分钟
- 任务时间跨度（time horizon）：以人类完成任务所需时长度量模型自主能力
- 时间跨度的增长趋势与外推：倍增周期的估计及其不确定性
- 成本与 token 效率作为一等指标：同分数下谁更省
- 速度 / 延迟作为产品指标
- 综合指数：把多个基准合成单一"智能指数"的利弊
- 竞技场式人类偏好：风格偏置、长度偏置与可操控性
### 怎样发现评委和题目也会犯错
- LLM-as-judge 的偏置与校准：位置、长度、自我偏好
- 评审团与多评审模型：降低单评审偏置
- 轨迹级与过程级评测：检测作弊与奖励黑客
- 评测污染检测：成员推断、时间切分、金丝雀字符串
- 评测中的 eval awareness：模型察觉自己被测试时的行为变化
- 统计：多次采样的 pass@k / pass^k（可靠性）、显著性检验与效应量
- 安全与能力评估的合并：系统卡里的"能力阈值"评测
### 从一张错单到一套可重跑的检查
- 从线上失败案例反推评测集
- 小而硬的黄金集 + 大而广的回归集
- 评测即 CI：每次模型 / 提示 / harness 变更都自动回归
- 可复现性：固定种子、记录版本、保存完整轨迹

## 12.7 进阶评测，怎样决定何时停止实验 {pace=17}
> goal: 从逐题配对表推导误报率，区分换一道题与换一套模板，比较固定样本、边看边停和随时有效的序贯检验。
> lab: 用上一章的 120 份作答复核一次提示比较。枚举一百次观察中第一次越过阈值的概率，再设计允许自动回答的独立验收集。
> verified: 2026-12-20
> src: [共享评测的多模型比较研究](https://arxiv.org/abs/2608.22659) · [evalci 的配对、聚类与功效分析](https://arxiv.org/abs/2607.04429) · [精确二项检验](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.binomtest.html) · [非负超鞅与时间一致界](https://arxiv.org/abs/1808.03204) · [随时有效的置信序列](https://arxiv.org/abs/1810.08240) · [Learn then Test](https://arxiv.org/abs/2110.01052) · [库存试验原始记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/12-6) · [配对复核程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/paired_book_12_6.py) · [序贯边界复算程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/monitor_book_12_7.py)
### 提高了二十五个百分点，为什么还不敢换
- 从两份提示的逐题结果重构配对差
- 只在结论相反的题上做精确检验
- 改变独立单位后证据如何变化
### 该多跑几个种子，还是多写几套题
- 题内相关、设计效应与有效样本量
- 由配对差和最小有用提升反推预算
- 多方案筛选、留出集与重复使用的代价
### 第一次领先就停会错多少次
- 枚举固定时刻的拒绝域与首次越界概率
- 从条件期望构造非负检验过程
- 停止时刻、功效与时间一致保证
### 自动回复的错误率能否低于百分之一
- 区分回答覆盖、回答内风险与总体事故率
- 零错样本的一侧上界与同时检验
- 分组、分布变化与上线回退
