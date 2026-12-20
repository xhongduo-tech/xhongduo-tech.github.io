---
part: 12
title: 评测科学
subtitle: 如何知道模型到底好不好 —— 基准、LLM-as-judge、污染、统计与评测工程
---
## 12.1 评测基础 {pace=10}
> goal: 建立评测思维：目标、指标、数据、协议与统计可靠性。
> lab: 为一个自选任务设计评测方案：任务定义、数据集规模、指标、判分方式、置信区间，并写成 1 页文档。
> verified: 2026-12-19
> src: [HumanEval 与 pass@k](https://arxiv.org/html/2107.03374) · [MT-Bench 的评审偏差](https://arxiv.org/abs/2306.05685) · [Anthropic 的智能体评测实践](https://www.anthropic.com/research/demystifying-evals-for-ai-agents) · [代码评测中的噪声与污染](https://openai.com/index/separating-signal-from-noise-coding-evaluations/)
### 同一批题，为什么总分会误导我们
- 评测的目的：选型、迭代、回归、对外宣传 ~12
- 好评测的性质：有效性、可靠性、区分度、可复现 ~12
- 能力评测 vs 行为评测 vs 安全评测
- 内部评测与公开评测的角色
- 评测集的构造：覆盖、难度梯度、长尾
- 评测的生命周期：饱和、污染、淘汰
- Goodhart 定律与基准过拟合 ~12
- 评测协议的敏感性：提示格式、shot 数、解码参数 ~15
- 评测的不确定性：置信区间与显著性 ~15
### 五次回答里，哪一次算数
- 对数似然式评测（多选题的 logprob 比较）~15
- 生成式评测与答案抽取
- 精确匹配、归一化与等价性判断
- 执行式评测：代码单测、数学符号验证
- 人类评估：成对比较与 Elo
- 模型评审（LLM-as-judge）
- 红队与对抗评测
- 在线 A/B 与真实用户指标
- 评测的 pass@k、avg@k、maj@k ~12
- 温度与采样次数对评测稳定性的影响

## 12.2 基准全景 {pace=9}
> goal: 依照教学助手要完成的任务挑选公开基准，核对样本划分、版本、指标和局限，判断题目还能否区分候选系统。
> lab: 给书店做一张基准速查表，按任务记录名称、样本规模、指标、区分力、已知问题和适用范围。再为公开题遗漏的需求补一组验收题。
> verified: 2026-12-19
> src: [MMLU](https://arxiv.org/abs/2009.03300) · [MMLU 汇总测试集](https://huggingface.co/datasets/cais/mmlu) · [MMLU-Pro](https://arxiv.org/abs/2406.01574) · [MMLU-Pro 测试划分](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) · [MMLU-Redux 2.0](https://huggingface.co/datasets/edinburgh-dawg/mmlu-redux-2.0) · [Redux 的研究](https://arxiv.org/abs/2406.04127) · [GPQA 的原始划分](https://arxiv.org/html/2311.12022v1) · [AI2 ARC](https://arxiv.org/abs/1803.05457) · [Easy、Challenge 测试集](https://huggingface.co/datasets/allenai/ai2_arc) · [HellaSwag](https://arxiv.org/abs/1905.07830) · [HellaSwag 验证集](https://huggingface.co/datasets/Rowan/hellaswag) · [WinoGrande](https://arxiv.org/abs/1907.10641) · [WinoGrande 验证集](https://huggingface.co/datasets/allenai/winogrande) · [PIQA](https://arxiv.org/abs/1911.11641) · [PIQA 验证集](https://huggingface.co/datasets/ybisk/piqa) · [BoolQ](https://arxiv.org/abs/1905.10044) · [BoolQ 验证集](https://huggingface.co/datasets/google/boolq) · [BIG-Bench 原论文](https://arxiv.org/pdf/2206.04615) · [BBH](https://github.com/suzgunmirac/BIG-Bench-Hard) · [Humanity’s Last Exam 项目](https://lastexam.ai/) · [HLE-Diamond](https://lastexam.ai/blog/hle-diamond) · [SimpleQA](https://arxiv.org/html/2411.04368v1) · [SimpleQA Verified](https://arxiv.org/abs/2509.07968) · [C-Eval](https://github.com/hkust-nlp/ceval) · [CMMLU](https://github.com/haonan-li/CMMLU/tree/master/data/test) · [GAOKAO-Bench](https://github.com/OpenLMLab/GAOKAO-Bench) · [GAOKAO-Bench 论文](https://arxiv.org/pdf/2306.09212) · [MGSM](https://arxiv.org/abs/2210.03057) · [XNLI](https://github.com/facebookresearch/XNLI) · [XNLI 发布数据规模](https://huggingface.co/datasets/facebook/xnli/blob/main/README.md) · [Global-MMLU](https://arxiv.org/html/2412.03304v1) · [Global-MMLU 发布数据](https://huggingface.co/datasets/CohereLabs/Global-MMLU) · [GSM8K](https://arxiv.org/abs/2110.14168) · [主划分](https://huggingface.co/datasets/openai/gsm8k) · [MATH](https://arxiv.org/pdf/2103.03874) · [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) · [过程监督研究](https://arxiv.org/pdf/2305.20050) · [AIME 赛制](https://mathteam.stuy.edu/contests) · [AMC 10 与 AMC 12](https://www.calstatela.edu/nss/math/cal-state-la-math-circle) · [HMMT](https://www.hmmt.org/www/tournaments/testing) · [OlympiadBench](https://arxiv.org/abs/2402.14008) · [国际数学奥林匹克 IMO](https://www.imo-official.org/about/?language=en) · [FrontierMath 原论文](https://arxiv.org/abs/2411.04872) · [Epoch AI 修订版](https://epoch.ai/benchmarks/frontiermath-tiers-1-3-v2) · [miniF2F](https://arxiv.org/abs/2109.00110) · [原仓库划分](https://github.com/openai/miniF2F) · [ProofNet](https://arxiv.org/abs/2302.12433) · [SciBench 论文](https://arxiv.org/pdf/2307.10635) · [单列了多模态材料](https://github.com/mandyyyyii/scibench) · [Hugging Face 发布表](https://huggingface.co/datasets/xw27/scibench) · [SuperGPQA](https://arxiv.org/pdf/2502.14739) · [作者的数据卡](https://huggingface.co/datasets/m-a-p/SuperGPQA) · [HumanEval](https://arxiv.org/html/2107.03374) · [MBPP 原始数据](https://arxiv.org/abs/2108.07732) · [EvalPlus 的 MBPP 口径](https://evalplus.github.io/leaderboard.html) · [EvalPlus](https://arxiv.org/abs/2305.01210) · [LiveCodeBench](https://livecodebench.github.io/) · [LiveCodeBench 版本表](https://github.com/LiveCodeBench/LiveCodeBench) · [SWE-bench 的任务说明](https://www.swebench.com/SWE-bench/faq/) · [SWE-bench Verified](https://www.swebench.com/verified.html) · [SWE-bench Multimodal v2](https://www.swebench.com/multimodal.html) · [Verified 审查报告](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) · [BigCodeBench](https://arxiv.org/abs/2406.15877) · [CRUXEval](https://arxiv.org/abs/2401.03065) · [Aider Polyglot](https://aider.chat/2024/12/21/polyglot.html) · [IOI 2024 研究](https://arxiv.org/abs/2502.06807) · [Terminal-Bench 2.1](https://www.tbench.ai/news/terminal-bench-2-1) · [Terminal-Bench 3.0](https://www.tbench.ai/news/terminal-bench-3-0) · [IFEval](https://arxiv.org/pdf/2311.07911) · [MT-Bench](https://arxiv.org/pdf/2306.05685) · [AlpacaEval 2](https://arxiv.org/pdf/2404.04475) · [Arena-Hard-Auto 2.0](https://github.com/Arena-OSS/arena-hard-auto) · [Arena 的评分说明](https://arena.ai/faq) · [风格控制](https://arena.ai/blog/style-control) · [低字面重叠的 NoLiMa](https://arxiv.org/abs/2502.05167) · [RULER](https://arxiv.org/abs/2404.06654) · [LongBench](https://arxiv.org/abs/2308.14508) · [LongBench v2](https://arxiv.org/abs/2412.15204) · [∞Bench](https://arxiv.org/pdf/2402.13718) · [LongBench Pro](https://arxiv.org/abs/2601.02872) · [WritingBench 的发布记录](https://github.com/X-PLUG/WritingBench/blob/ae2d5176449b7b769815482641d35926f26793eb/README.md#L22-L31) · [HoWToBench](https://arxiv.org/abs/2604.19071) · [LitBench](https://arxiv.org/abs/2507.00769) · [CharacterEval](https://arxiv.org/abs/2401.01275) · [伯克利函数调用榜 BFCL](https://gorilla.cs.berkeley.edu/leaderboard) · [伯克利函数调用榜 BFCL V4 的说明](https://gorilla.cs.berkeley.edu/blogs/15_bfcl_v4_web_search.html) · [原版 τ-bench](https://arxiv.org/html/2406.12045v1) · [τ²-bench](https://arxiv.org/abs/2506.07982) · [τ²-bench 具体发布版](https://github.com/sierra-research/tau2-bench/releases) · [ToolBench](https://arxiv.org/html/2307.16789v2) · [StableToolBench](https://arxiv.org/abs/2403.07714) · [WebArena](https://arxiv.org/abs/2307.13854) · [OSWorld](https://arxiv.org/abs/2404.07972) · [GAIA](https://arxiv.org/abs/2311.12983) · [BrowseComp](https://arxiv.org/abs/2504.12516) · [WebArena-Verified](https://github.com/ServiceNow/webarena-verified) · [AgentBench](https://arxiv.org/abs/2308.03688) · [MLE-bench](https://arxiv.org/abs/2410.07095) · [PaperBench](https://arxiv.org/abs/2504.01848) · [RE-Bench 原论文](https://arxiv.org/abs/2411.15114) · [MMMU](https://arxiv.org/abs/2311.16502) · [MMBench](https://arxiv.org/abs/2307.06281) · [SEED-Bench](https://arxiv.org/abs/2307.16125) · [MathVista](https://arxiv.org/abs/2310.02255) · [DocVQA](https://arxiv.org/abs/2007.00398) · [OCRBench](https://arxiv.org/abs/2305.07895) · [OCRBench v2](https://arxiv.org/abs/2501.00321) · [ANLS 评分](https://github.com/shunk031/ANLS) · [ChartQA](https://arxiv.org/abs/2203.10244) · [ChartQAPro](https://arxiv.org/abs/2504.05506) · [2026 年的 LongChart 预印本](https://arxiv.org/abs/2608.01328) · [Video-MME](https://arxiv.org/abs/2405.21075) · [MVBench](https://arxiv.org/abs/2311.17005) · [GenEval](https://arxiv.org/abs/2310.11513) · [VBench](https://arxiv.org/abs/2311.17982)
### 通用知识与推理，先给教学助手挑一张考卷
- MMLU、MMLU-Pro、MMLU-Redux ~10
- GPQA / GPQA Diamond：研究生级问答
- ARC、HellaSwag、WinoGrande、PIQA、BoolQ
- BIG-Bench / BBH
- Humanity's Last Exam
- SimpleQA 与事实性评测
- C-Eval、CMMLU、GAOKAO 等中文基准
- 多语言：MGSM、XNLI、Global-MMLU
### 数学与科学，区分结果、推导和证明
- GSM8K、MATH、MATH-500
- AIME / AMC / HMMT 竞赛
- Olympiad：OlympiadBench、IMO 题
- FrontierMath 难题与 miniF2F、ProofNet 形式化任务
- 科学：SciBench、SuperGPQA
### 代码，从写对一个函数到交付整套练习
- HumanEval / MBPP 与 EvalPlus
- LiveCodeBench：按题目发布日期分组与污染风险
- SWE-bench / Verified / Multimodal
- BigCodeBench、CRUXEval、Aider Polyglot
- Codeforces / IOI 评级
- Terminal-Bench
### 指令与长对话，读完整本书还记得上一问吗
- IFEval：可验证指令跟随
- MT-Bench、AlpacaEval 2、Arena-Hard ~10
- Chatbot Arena / LMArena：众包偏好、Bradley–Terry 评分与偏差 ~12
- 长上下文：Needle-in-a-Haystack、RULER、LongBench、∞Bench ~12
- Writing / Creative 评测
- 角色扮演评测
### 工具与智能体，书真的预约成功了吗
- BFCL：函数调用
- τ-bench、ToolBench
- WebArena、OSWorld、GAIA、BrowseComp
- AgentBench、MLE-bench、PaperBench
- RE-Bench：研究工程任务
### 多模态，读懂图表再做决定
- MMMU、MMBench、SEED、MathVista
- DocVQA、ChartQA、OCRBench
- Video-MME、MVBench
- 生成：GenEval、VBench

## 12.3 LLM-as-Judge 与人类评估 {pace=11}
> goal: 理解用模型做评审的优势与偏差，并能设计可信的评判流程。
> lab: 用 LLMBar 的两组历史评审记录复算 200 对回答与人工标签的一致率，分析换序改判与长答偏好。另为书店设计独立双评和仲裁流程。
> verified: 2026-12-19
> src: [LLMBar](https://arxiv.org/abs/2310.07641) · [固定数据版本](https://github.com/princeton-nlp/LLMBar/tree/900616bff90b6c6c8e1681f7d079250637c55992/Dataset/LLMBar) · [重复评审可靠性](https://arxiv.org/abs/2606.13685) · [自我偏好](https://arxiv.org/abs/2410.21819) · [多模型评审团](https://arxiv.org/abs/2404.18796) · [Prometheus 2](https://arxiv.org/abs/2405.01535) · [JudgeLM](https://arxiv.org/abs/2310.17631) · [Skywork-Critic](https://huggingface.co/Skywork/Skywork-Critic-Llama-3.1-8B) · [评审注入](https://arxiv.org/abs/2505.13348) · [Cohen 的 κ](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html) · [标注一致性](https://arxiv.org/abs/2603.06865) · [Chatbot Arena](https://arxiv.org/abs/2403.04132) · [风格控制](https://arena.ai/blog/style-control) · [LiveBench](https://arxiv.org/abs/2406.19314)
### 模型评审，换一个位置就换了赢家吗
- 成对比较 / 单点打分 / 参考答案对照 ~12
- 评审提示词设计：评分细则（rubric）~12
- 位置偏差与交换位置重复评测 ~12
- 长度偏差与冗长偏好
- 自我偏好：模型偏爱自己的输出 ~12
- 评审模型的校准与一致性
- 思维链评审与多评审团（panel）
- 微调评审模型：Prometheus、JudgeLM、Skywork-Critic
- 评审的对抗攻击（对评审注入）
- 评审可信度的度量：与人类的 Cohen's κ ~12
### 人类评估，两位店员为何给出不同的票
- 标注指南与培训
- 标注员一致性与质量控制
- 成对比较的 Bradley–Terry / Elo 聚合 ~15
- Chatbot Arena 的方法：风格控制 ~12
- 众包 vs 专家标注
- 成本与规模
- 评测污染下的私有评测集与「活」基准
- 用户行为信号作为隐式评测

## 12.4 污染、可复现与评测工程 {pace=11}
> goal: 沿一道题的流转路径检查泄漏，区分训练暴露与评测时检索，能从题号、提示、判分和运行环境逐层解释分数变化。
> lab: 用 lm-evaluation-harness 实跑 SmolLM2-135M 的五项基准，保存逐题记录，对照模型卡复算 OpenBookQA，报告仍未复现的差距。
> verified: 2026-12-20
> src: [改写与漏检](https://arxiv.org/abs/2311.04850) · [如何测量污染](https://arxiv.org/abs/2411.03923) · [成员推断局限](https://arxiv.org/abs/2402.07841) · [LiveBench](https://arxiv.org/abs/2406.19314) · [LiveCodeBench](https://arxiv.org/abs/2403.07974) · [训练、检索与评测流程中的泄漏](https://arxiv.org/abs/2610.05830) · [排名与绝对分数](https://arxiv.org/abs/2609.02899) · [联合筛选](https://arxiv.org/abs/2605.21543) · [SmolLM2 模型卡](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/README.md) · [原作者评测说明](https://github.com/huggingface/smollm/tree/main/text/evaluation/smollm2) · [自定义任务](https://github.com/huggingface/smollm/blob/main/text/evaluation/smollm2/tasks.py) · [LightEval 默认切分](https://github.com/huggingface/lighteval/blob/ea46419a93fb390e8f694f7c6c64c1e684487c9d/src/lighteval/tasks/lighteval_task.py) · [评测框架](https://github.com/EleutherAI/lm-evaluation-harness) · [OpenCompass](https://opencompass.readthedocs.io/en/latest/) · [HELM](https://crfm.stanford.edu/helm/) · [LightEval](https://huggingface.co/docs/lighteval/index) · [Inspect](https://inspect.aisi.org.uk/) · [运行后端与复现](https://arxiv.org/abs/2605.19537) · [vLLM 复现条件](https://docs.vllm.ai/en/latest/usage/reproducibility/) · [2026 年 12 月提出的 TRACE](https://arxiv.org/abs/2612.13256)
### 这道题究竟在哪一步漏了答案
- 数据污染的类型：直接泄漏、改写、间接泄漏 ~12
- 检测方法：n-gram 重叠、困惑度异常、成员推断 ~15
- 时间切分：使用训练截止日期后的新题
- 动态基准：LiveBench、LiveCodeBench ~12
- 私有保留集与评测服务
- 污染对分数的影响：量化研究
- 训练时的去污染实践
### 实跑五套基准，查清两张成绩单的差异
- lm-evaluation-harness、OpenCompass、HELM、lighteval、Inspect ~15
- 评测的缓存与并行
- 提示格式与 chat template 对结果的影响 ~12
- 答案抽取的鲁棒性
- 评测结果的版本化与追溯
- 同一模型不同实现下的数字差异（vLLM vs HF）
- 评测集合的构成与权重
- 报告规范：配置、种子、采样次数、误差条
- 从评测到决策：看趋势而非单点

## 12.5 能力与风险评估 {pace=11}
> goal: 从系统卡核对能力、测试条件与防护范围。区分百分位、成功率和时间跨度，判断一项证据能否支持扩大权限。
> lab: 从 GPT-6.3 Astra 系统卡提取一页证据摘要，在模拟订单中计算 300 次零错误的置信上限，分别为草稿与提交权作决定。
> verified: 2026-12-19
> src: [GPT-6.3 Astra 系统卡](https://deploymentsafety.openai.com/gpt-6-3-astra) · [时间跨度定义](https://metr.org/time-horizons/) · [METR 时间跨度 1.1](https://metr.org/blog/2026-01-29-time-horizon-1-1/) · [RE-Bench](https://arxiv.org/abs/2411.15114) · [MLE-bench](https://arxiv.org/abs/2410.07095) · [PaperBench](https://arxiv.org/abs/2504.01848) · [AISI 人类影响研究](https://www.aisi.gov.uk/blog/what-have-we-learnt-about-how-ai-systems-can-influence-people) · [对齐伪装研究](https://arxiv.org/abs/2412.14093) · [评测意识](https://arxiv.org/abs/2603.03824) · [策略性低表现](https://arxiv.org/abs/2406.07358) · [Preparedness Framework](https://openai.com/index/updating-our-preparedness-framework/) · [RSP 及历史版本](https://www.anthropic.com/responsible-scaling-policy) · [GPT-5.5 系统卡](https://deploymentsafety.openai.com/gpt-5-5/preparedness) · [英国 AISI](https://www.aisi.gov.uk/) · [美国 NIST CAISSI](https://www.nist.gov/caissi) · [Apollo 的嵌入式评估](https://www.apolloresearch.ai/blog/scheming-assessments)
### 读懂能力评估，97.54 到底是谁的成绩
- 危险能力评估：CBRN、网络攻击、自我复制 ~12
- 自主性评估：长任务 time horizon（METR）~15
- AI 研发能力评估：RE-Bench、MLE-bench、PaperBench
- 说服力与操纵评估
- 欺骗与对齐伪装评估
- 沙袋（sandbagging）与评测意识 ~12
- 前沿安全框架：Preparedness Framework、RSP
### 写一页系统卡摘要，再决定要不要开放权限
- System Card 的典型结构
- 红队测试的组织方式
- 第三方评估机构：UK AISI、美国 CAISSI（原 CAISI）、METR、Apollo
- 评测的局限与不确定性披露
- 模型发布前的评估流程
