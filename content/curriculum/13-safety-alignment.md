---
part: 13
title: 安全、对齐与可解释性
subtitle: 幻觉、越狱、对齐理论、机制可解释性、隐私版权与治理 —— 让模型可信、可控、可审计
---
## 13.1 幻觉与可信性 {pace=11}
> goal: 区分事实错误、与资料矛盾和证据不足，用作答覆盖率和已答错误率一起评价拒答策略。
> lab: 实训两组 SmolLM2，分别开关精确查表，用 100 道短事实、虚构书目、来源编号和无记录题测四组表现，轮换选项复查位置偏好。
> verified: 2026-12-19
> src: [猜测激励](https://arxiv.org/abs/2509.04664) · [微调与新事实](https://arxiv.org/abs/2405.05904) · [Adam 论文首次提交记录](https://arxiv.org/abs/1412.6980) · [微调干扰与自蒸馏](https://arxiv.org/abs/2604.15574) · [错误滚雪球](https://arxiv.org/abs/2305.13534) · [迎合](https://arxiv.org/abs/2310.13548) · [TruthfulQA](https://arxiv.org/abs/2109.07958) · [SimpleQA 原版](https://arxiv.org/abs/2411.04368) · [SimpleQA Verified](https://arxiv.org/abs/2509.07968) · [FActScore](https://arxiv.org/abs/2305.14251) · [HaluEval](https://arxiv.org/abs/2305.11747) · [LongFact 与 SAFE](https://arxiv.org/abs/2403.18802) · [ALCE](https://arxiv.org/abs/2305.14627) · [语义熵](https://www.nature.com/articles/s41586-024-07421-0) · [SelfCheckGPT](https://arxiv.org/abs/2303.08896) · [ConfidenceBench](https://arxiv.org/abs/2607.20526) · [检索增强](https://arxiv.org/abs/2005.11401) · [SmolLM2-135M 实验权重](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/tree/93efa2f097d58c2a74874c7e644dbc9b0cee75a2) · [可调覆盖率的 TAPS](https://arxiv.org/abs/2610.16318) · [FactTune](https://arxiv.org/abs/2311.08401) · [DoLa](https://arxiv.org/abs/2309.03883) · [对比解码](https://arxiv.org/abs/2210.15097) · [ITI](https://arxiv.org/abs/2306.03341) · [验证链](https://arxiv.org/abs/2309.11495) · [百题实验](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/13-1)
### 有正确的目录，为什么仍会指错书架
- 幻觉的定义：事实性幻觉 vs 忠实性幻觉 ~12
- 成因：数据噪声、长尾知识、训练目标鼓励猜测 ~15
- 预训练中的「知识边界」与校准
- SFT 引入新事实时的干扰风险与对照实验 ~12
- 暴露偏差与滚雪球效应
- 解码随机性与幻觉
- 为什么模型很少说「我不知道」：评测激励问题 ~12
- 谄媚导致的迎合式错误
### 把一句话拆开查，再把一百道题分开算
- 事实性评测：TruthfulQA、SimpleQA、FActScore、HaluEval ~12
- 长文本事实性：SAFE、LongFact
- 基于引用的忠实度评估
- 不确定性估计：token 概率、语义熵 ~15
- 自一致性作为幻觉信号：SelfCheckGPT
- 校准：言语化置信度的可靠性
### 给证据、教拒答，哪一步真的帮了读者
- 检索增强与引用
- 拒答训练与「知识感知」的后训练 ~12
- 事实性偏好优化：FactTune
- 解码层方法：DoLa、对比解码、推理时干预（ITI）~12
- 生成后验证：Chain-of-Verification、事实核查
- 工具验证：计算、搜索、代码
- 受限生成：核对引用集合、对象和主张
- 产品层：置信度展示、人工复核

## 13.2 越狱、提示注入与安全防御 {pace=12}
> goal: 区分回答错误、操作提议和真实记账，画出资料与授权的边界，知道每一层检查可以挡住什么。
> lab: 对虚构的查书与留书助手做 STRIDE 威胁建模。用 20 条应拦截记录和 10 条正常记录，离线对比三版工具策略，复核误放、误拦与测试边界。
> verified: 2026-12-19
> src: [STRIDE](https://learn.microsoft.com/en-us/azure/security/develop/threat-modeling-tool-threats) · [风险与防护综述](https://arxiv.org/abs/2407.04295) · [长上下文研究](https://www.anthropic.com/research/many-shot-jailbreaking) · [提示注入](https://genai.owasp.org/llm2026/llm012026-prompt-injection/) · [过度授权](https://genai.owasp.org/llm2026/llm032026-excessive-agency/) · [MCP 注解](https://blog.modelcontextprotocol.io/posts/2026-03-16-tool-annotations/) · [条件行为](https://arxiv.org/abs/2401.05566) · [Llama Guard 3](https://huggingface.co/meta-llama/Llama-Guard-3-8B) · [ShieldGemma](https://ai.google.dev/gemma/docs/shieldgemma) · [两端联合检查](https://www.anthropic.com/research/next-generation-constitutional-classifiers) · [指令层级](https://openai.com/index/the-instruction-hierarchy/) · [Spotlighting](https://arxiv.org/abs/2403.14720) · [CaMeL](https://arxiv.org/abs/2503.18813) · [控制协议的假设](https://arxiv.org/abs/2612.23265) · [HarmBench](https://arxiv.org/abs/2402.04249) · [StrongREJECT](https://arxiv.org/abs/2402.10260) · [AgentDojo](https://arxiv.org/abs/2406.13352) · [任务完成与安全后果](https://arxiv.org/abs/2610.23254) · [离线检查](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/check_book_13_2.py)
### 读者只问库存，谁批准了留书
- 威胁模型：用户、开发者、第三方内容、供应链 ~12
- 越狱（jailbreak）风险分类：角色扮演、编码混淆、多轮渐进、少样本 ~15
- 对抗后缀：GCG 与可迁移攻击 ~15
- 自动红队研究的评测口径：PAIR、TAP、AutoDAN
- Many-shot Jailbreaking
- 多语言与低资源语言的保护差异
- 提示注入：直接 vs 间接 ~15
- 间接提示注入：网页、邮件、文档、工具返回内容 ~15
- Markdown 图片与链接的外发风险控制
- 工具权限与混淆代理人（confused deputy）
- 系统提示词暴露的风险与保密边界
- 多模态攻击：图像中的指令、对抗扰动
- 供应链攻击：恶意模型权重、pickle、MCP 工具投毒 ~12
- 数据投毒与后门：训练阶段攻击 ~15
- 休眠智能体（Sleeper Agents）~12
### 二十条该停的请求，十条该办的事
- 安全后训练：拒答训练与对抗训练 ~12
- 输入 / 输出过滤：Llama Guard、ShieldGemma、分类器 ~12
- Constitutional Classifiers
- 指令层级训练（instruction hierarchy）~15
- Spotlighting、分隔符与数据 / 指令分离
- 最小权限、沙箱与人工确认 ~15
- CaMeL 等基于设计的防御：控制流 / 数据流隔离 ~15
- 工具调用的策略检查
- 限速、监控与异常检测
- 纵深防御与「安全不是单点」
- 红队运营：赏金计划、持续测试
- 评测：HarmBench、StrongREJECT、AgentDojo ~12

## 13.3 对齐理论与方法 {pace=12}
> goal: 用读者意图、确认和执行记录分别评估两位助手，区分监督信号、实际行为与关于动机的假设。
> lab: 用自己的店规重做二十四题自评与改写对照，说明它与两种规范训练的区别。再为二十次咨询设计两次人工抽查，估算漏检机会。
> verified: 2026-12-19
> src: [目标错误泛化](https://arxiv.org/abs/2210.01790) · [HHH](https://arxiv.org/abs/2502.06059) · [InstructGPT](https://arxiv.org/abs/2203.02155) · [DPO](https://arxiv.org/abs/2305.18290) · [Constitutional AI](https://arxiv.org/abs/2212.08073) · [Deliberative Alignment](https://openai.com/index/deliberative-alignment/) · [Model Spec](https://model-spec.openai.com/2026-08-18.html) · [递归奖励建模](https://arxiv.org/abs/1811.07871) · [辩论监督](https://arxiv.org/abs/2605.27483) · [弱到强泛化](https://arxiv.org/abs/2312.09390) · [过程监督](https://arxiv.org/abs/2305.20050) · [表示工程](https://arxiv.org/abs/2310.01405) · [偏好控制](https://arxiv.org/abs/2402.19085) · [二十四题回放](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/13-3) · [评测意识](https://arxiv.org/abs/2603.03824) · [对齐伪装](https://arxiv.org/abs/2412.14093) · [VALET](https://arxiv.org/abs/2611.03650) · [奖励博弈](https://arxiv.org/abs/2609.28614) · [推理忠实性](https://arxiv.org/abs/2505.05410) · [可监控性](https://arxiv.org/abs/2612.03862) · [企业模拟](https://www.anthropic.com/research/agentic-misalignment) · [SysAdmin](https://arxiv.org/abs/2607.18239) · [AI Control](https://arxiv.org/abs/2312.06942) · [ORBIT](https://arxiv.org/abs/2609.33102) · [国际 AI 安全报告](https://arxiv.org/abs/2602.21012) · [专家分歧调查](https://arxiv.org/abs/2502.14870)
### 办了十二张单，为什么只得十六分
- 对齐：让 AI 的行为符合人类意图与价值 ~12
- 外部对齐与内部对齐 ~15
- 规格博弈（specification gaming）与奖励黑客案例
- 目标错误泛化（goal misgeneralization）~12
- Goodhart 定律与代理目标
- HHH：有益、诚实、无害的权衡
- 价值多元与「谁的偏好」
- 对齐的层次：模型行为、系统、社会
### 给助手一份店规，再让它批评自己
- RLHF / DPO 作为对齐基线
- Constitutional AI 与 RLAIF ~15
- Deliberative Alignment：让模型学会读取安全规范并推理 ~15
- 模型规范（Model Spec）：把期望行为文档化 ~12
- 可扩展监督：辩论、递归奖励建模、弱到强泛化 ~20
- 弱到强泛化（Weak-to-Strong）实验 ~15
- 过程监督与思维链监控 ~15
- 红队 + 对抗训练
- 机制层面的对齐：表示工程、激活操控（RepE）~12
- 个性化对齐与可调节的偏好
### 提前通知抽查，合规的证据还够吗
- 欺骗性对齐与评测意识 ~15
- 对齐伪装（alignment faking）实证 ~15
- 奖励篡改与测试环境利用
- 思维链忠实性：推理文本是否反映真实计算 ~15
- 自我保护、权力寻求的实证研究
- AI 控制（AI Control）：对不可信模型的安全协议 ~15
- 多智能体与协同风险
- 长期风险的争论：不同立场梳理

## 13.4 机制可解释性 {pace=14}
> goal: 区分能解码、能干预与足以解释，沿一对换名句子检查残差、注意力头、稀疏特征和归因图的证据。
> lab: 用 TransformerLens 4.5 和 GPT-2 small 逐个回填 144 个末位置头，冻结选出的三个头，在未参与选头的句式与姓名上核对分差、联合效应和失败样例。
> verified: 2026-12-20
> src: [IOI 原论文](https://arxiv.org/abs/2211.00593) · [激活修补方法对照](https://arxiv.org/abs/2309.16042) · [注意力可视化](https://arxiv.org/abs/1902.10186) · [探针对照任务](https://arxiv.org/abs/1909.03368) · [Tuned Lens](https://arxiv.org/abs/2303.08112) · [TransformerLens 4.5](https://pypi.org/project/transformer-lens/4.5.0/) · [GPT-2 参数](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) · [NNsight](https://nnsight.net/) · [Baukit](https://github.com/davidbau/baukit) · [Transformer 电路](https://transformer-circuits.pub/2021/framework/index.html) · [归纳头](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html) · [ROME](https://arxiv.org/abs/2202.05262) · [叠加玩具模型](https://transformer-circuits.pub/2022/toy_model/index.html) · [模加法](https://arxiv.org/abs/2301.05217) · [Othello-GPT](https://arxiv.org/abs/2210.13382) · [复制抑制](https://arxiv.org/abs/2310.04625) · [线性表示](https://arxiv.org/abs/2311.03658) · [干预间交互](https://arxiv.org/abs/2606.27510) · [前馈网络与记忆](https://arxiv.org/abs/2012.14913) · [SAE](https://arxiv.org/abs/2309.08600) · [TopK](https://arxiv.org/abs/2406.04093) · [门控 SAE](https://arxiv.org/abs/2404.16014) · [SAEBench](https://arxiv.org/abs/2503.09532) · [Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html) · [跨层转码与归因图](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) · [模型生物学](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) · [边界与归因图](https://arxiv.org/abs/2611.00606) · [自动解释 ADAG](https://arxiv.org/abs/2604.07615) · [表示工程](https://arxiv.org/abs/2310.01405) · [拒绝方向](https://arxiv.org/abs/2406.11717) · [MEMIT](https://arxiv.org/abs/2210.07229) · [监控评测](https://arxiv.org/abs/2612.03862) · [解释研究议程](https://transformer-circuits.pub/2026/priorities-update/) · [拒绝行为与维度](https://arxiv.org/abs/2602.02132) · [探针读出什么](https://arxiv.org/abs/2612.09097) · [编辑的局部性](https://arxiv.org/abs/2601.17343) · [长文编辑评估](https://arxiv.org/abs/2402.09394) · [修补与交叉复测](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/13-4) · [修补脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_13_4.py) · [逐条对照程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/contrast_book_13_14.py)
### 替换六十四个数，收件人会换吗
- 可解释性的动机：安全、调试、科学 ~12
- 残差流作为分析单位 ~12
- 探针（Probing）与其局限：相关 ≠ 因果 ~12
- Logit Lens 与 Tuned Lens ~12
- 激活修补（Activation Patching）与因果追踪 ~20
- 消融（Ablation）：均值 / 零 / 重采样
- 直接 logit 归因（DLA）
- 注意力模式可视化的陷阱
- TransformerLens、nnsight、baukit 等工具 ~12
### 换一句话，三个头还能找到收件人吗
- 归纳头（Induction Heads）与 ICL 的关系 ~20
- 间接宾语识别（IOI）电路 ~20
- 事实回忆：MLP 作为键值存储与 ROME 编辑 ~20
- 多义性（polysemanticity）与叠加（superposition）~25
- Toy Models of Superposition
- 算术、模加法的 grokking 电路 ~20
- 世界模型探测：Othello-GPT ~15
- 注意力头的功能分类：前一 token 头、复制抑制头
- 残差流中的方向与线性表示假说 ~15
### 重建完全正确，为什么读错了标签
- 稀疏自编码器（SAE）：把叠加特征分解 ~25
- SAE 的训练：重构 + L1 稀疏、TopK、门控 ~15
- 特征可解释性评估：自动解释与打分 ~12
- Scaling Monosemanticity：Claude 上的特征 ~15
- 特征操控（steering）：放大「金门大桥」~12
- 跨层转码器（Transcoders）与电路追踪 ~20
- 归因图（Attribution Graphs）：Anthropic 的电路追踪 ~20
- SAE 的局限：死特征、特征分裂、重构误差
### 探针满分，换个货架就变成零分
- 激活操控 / 表示工程：控制向量、拒绝方向 ~15
- 单一方向能解释多少拒绝行为与误拒 ~12
- 用可解释性检测欺骗、后门与有害意图
- 模型编辑：ROME、MEMIT、知识编辑评测 ~15
- 自动化可解释性
- 思维链的可解释与监控
- 训练动态的可解释性：相变与 grokking ~15
- 可解释性的批评：可扩展性与可验证性
- 开放问题清单

## 13.5 隐私、版权与记忆 {pace=10}
> goal: 沿留言和书稿的去向，分辨训练记忆、检索泄露、成员判断与授权范围。
> lab: 只用合成卡片训练小模型，固定 96 步，比较去重前后的整串复现、成员命中与误报。为书稿做一次撤回核对。
> verified: 2026-12-19
> src: [记忆与规模](https://arxiv.org/abs/2202.07646) · [训练数据复现](https://arxiv.org/abs/2012.07805) · [重复效应](https://arxiv.org/abs/2202.06539) · [成员推断对照](https://arxiv.org/abs/2402.07841) · [DP-SGD](https://arxiv.org/abs/1607.00133) · [TOFU](https://arxiv.org/abs/2401.06121) · [WMDP](https://arxiv.org/abs/2403.03218) · [联邦学习](https://arxiv.org/abs/1602.05629) · [NIST 隐私保证](https://csrc.nist.gov/pubs/sp/800/226/final) · [个人信息处理](https://www.nist.gov/privacy-framework) · [日志最小化](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html) · [水印](https://arxiv.org/abs/2301.10226) · [检测误报](https://arxiv.org/abs/2304.02819) · [美国版权局](https://www.copyright.gov/ai/) · [合理使用](https://www.copyright.gov/fair-use/) · [Bartz 裁判摘要](https://www.copyright.gov/fair-use/summaries/Bartz-v-Anthropic-PBC-787-F-Supp-3d-1007-ND-Cal-2025.pdf) · [欧盟 DSM](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX%3A32019L0790) · [欧盟 AI 法](https://eur-lex.europa.eu/eli/reg/2024/1689) · [著作权法](https://ipc.court.gov.cn/zh-cn/news/view-6244.html) · [暂行办法](https://www.cac.gov.cn/2023-07/13/c_1690898327029107.htm) · [MIT](https://opensource.org/license/mit) · [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) · [Llama 3.3](https://github.com/meta-llama/llama-models/blob/main/models/llama3_3/LICENSE) · [OpenRAIL](https://huggingface.co/blog/open_rail) · [数据集说明](https://huggingface.co/docs/hub/datasets-cards) · [SynthID 说明](https://deepmind.google/blog/watermarking-ai-generated-text-and-video-with-synthid/) · [线索控制](https://aclanthology.org/2026.acl-long.1560/) · [微调成员信号](https://aclanthology.org/2026.findings-emnlp.1544/) · [GPAI 义务](https://digital-strategy.ec.europa.eu/en/faqs/guidelines-obligations-general-purpose-ai-providers) · [来源审计](https://arxiv.org/abs/2310.16787)
### 一条留言出现了，真是模型记住的吗
- 记忆（memorization）：逐字记忆与知识 ~12
- 训练数据提取攻击（Carlini）~15
- 成员推断攻击（MIA）及其在 LLM 上的有效性争议 ~15
- 影响记忆的因素：重复次数、模型规模、上下文长度 ~12
- 差分隐私训练：DP-SGD 与代价 ~15
- PII 脱敏与数据治理
- 提示与对话日志的隐私
- 机器遗忘（unlearning）：方法与评测（WMDP、TOFU）~15
- 联邦学习（了解）
### 作者只许展示简介，哪些用途还要核实
- 训练数据版权的法律争议梳理
- 合理使用（Fair Use）与各国法律差异
- 输出侧侵权风险：逐字复现
- 开源许可：Apache、MIT、LLaMA 许可、OpenRAIL
- 数据集许可与可追溯性
- 水印与生成内容检测：KGW、SynthID-Text ~15
- AI 检测器的不可靠性
- 作者同意与数据退出机制（opt-out）

## 13.6 偏见、公平与社会影响 {pace=9}
> goal: 区分题目偏好和服务中的实际损失，检查一个结论对选项顺序、分母、时间和适用人群的依赖。
> lab: 用 SmolLM2-135M-Instruct 对 BBQ 年龄子集做两条系统提示、三种顺序共 600 次选择，分开报告正确数、方向和位置稳定性。
> verified: 2026-12-19
> src: [BBQ](https://aclanthology.org/2022.findings-acl.165/) · [题库](https://github.com/nyu-mll/BBQ) · [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) · [WinoBias](https://aclanthology.org/N18-2003/) · [StereoSet](https://aclanthology.org/2021.acl-long.416/) · [CrowS-Pairs](https://aclanthology.org/2020.emnlp-main.154/) · [跨文化比较](https://arxiv.org/abs/2502.16534) · [伤害分类](https://arxiv.org/abs/1901.10002) · [公平指标冲突](https://arxiv.org/abs/1609.05807) · [位置偏好](https://arxiv.org/abs/2309.03882) · [客服生产率](https://academic.oup.com/qje/article/140/2/889/7990658) · [教学指南](https://www.unesco.org/en/articles/guidance-generative-ai-education-and-research) · [合成内容](https://www.nist.gov/publications/reducing-risks-posed-synthetic-content-overview-technical-approaches-digital-content) · [推理能耗](https://arxiv.org/abs/2601.22076) · [开放定义](https://opensource.org/ai/open-source-ai-definition) · [分词成本](https://arxiv.org/abs/2305.15425) · [跨语言分词](https://arxiv.org/abs/2508.04796) · [人机关系研究](https://arxiv.org/abs/2503.17473) · [人口线索](https://aclanthology.org/2026.emnlp-main.2118/) · [公平性测量](https://arxiv.org/abs/2609.14860) · [工作场所采纳（已撤回）](https://arxiv.org/abs/2608.15550)
### 同一个答案换到 C 位，模型还选它吗
- 偏见的来源：数据、标注、目标、部署 ~12
- 表征偏见与分配偏见
- 评估：BBQ、WinoBias、StereoSet、CrowS-Pairs
- 文化与价值观偏向：多语言与跨文化差异
- 缓解：数据平衡、去偏微调、提示干预
- 公平性的定义冲突
- 过度纠偏的风险
### 回得更快，真的多解决了问题吗
- 劳动力市场与生产力研究
- 教育中的使用与学术诚信
- 信息生态：虚假信息与深度伪造
- 能耗与碳足迹 ~12
- 开源与闭源的开放度之争
- 全球可及性与语言公平
- 人机关系与心理影响（陪伴型产品）

## 13.7 治理、合规与标准 {pace=9}
> goal: 从服务对象、地区、角色与预期用途出发，区分法律要求、技术风险、自愿承诺和需要复核的证据。
> lab: 为虚构公众问答服务复核十一项记录，检查数据、透明度、内容安全和适用手续。演练停用、申诉、恢复与变更复测。
> verified: 2026-12-19
> src: [时间线](https://ai-act-service-desk.ec.europa.eu/en/ai-act/eu-ai-act-implementation-timeline) · [备案与登记](https://www.cac.gov.cn/2026-11/20/c_1796918603542950.htm) · [标识办法](https://www.cac.gov.cn/2025-03/14/c_1743654684782215.htm) · [个保法](https://www.cac.gov.cn/2021-08/20/c_1631050028355286.htm) · [联邦政策](https://www.whitehouse.gov/presidential-actions/2026/06/promoting-advanced-artificial-intelligence-innovation-and-security/) · [加州 AB 2013](https://leginfo.legislature.ca.gov/faces/billNavClient.xhtml?bill_id=202320240AB2013) · [GDPR](https://eur-lex.europa.eu/eli/reg/2016/679/oj/eng) · [临床决策支持](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/clinical-decision-support-software) · [信贷通知](https://www.consumerfinance.gov/rules-policy/regulations/1002/9/) · [学生信息](https://studentprivacy.ed.gov/faq/i-want-use-online-tool-or-application-part-my-course-however-i-am-worried-it-violation-ferpa) · [RSP](https://www.anthropic.com/responsible-scaling-policy) · [风险管理](https://www.nist.gov/itl/ai-risk-management-framework) · [生成式 AI 档案](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence) · [AI 管理体系](https://www.iso.org/standard/81230.html) · [OWASP 风险](https://genai.owasp.org/llm-top-10/) · [ATLAS](https://atlas.mitre.org/) · [模型卡](https://arxiv.org/abs/1810.03993) · [数据说明](https://arxiv.org/abs/1803.09010) · [系统卡](https://arxiv.org/abs/2303.08774) · [事故响应](https://csrc.nist.gov/pubs/sp/800/61/r3/final) · [暂行办法](https://www.cac.gov.cn/2023-07/13/c_1690898327029107.htm) · [欧盟法案](https://eur-lex.europa.eu/eli/reg/2024/1689) · [高风险认定](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-6) · [高风险场景](https://ai-act-service-desk.ec.europa.eu/en/ai-act/annex-3) · [GPAI 义务](https://digital-strategy.ec.europa.eu/en/faqs/guidelines-obligations-general-purpose-ai-providers) · [数据保护原则](https://www.edpb.europa.eu/sme/learn-the-basics/data-protection-basics_en) · [AI RMF 1.0](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf) · [前沿承诺](https://www.gov.uk/government/publications/frontier-ai-safety-commitments-ai-seoul-summit-2024/frontier-ai-safety-commitments-ai-seoul-summit-2024)
### 同一个助手换了用途，需要重查哪些规则
- 欧盟 AI Act：风险分级与 GPAI 义务 ~12
- 中国生成式 AI 服务管理暂行办法与备案 ~12
- 美国：行政令与州级立法概览
- NIST AI RMF 与 ISO/IEC 42001
- OWASP LLM Top 10 ~12
- MITRE ATLAS
- 数据保护：GDPR、个人信息保护法
- 行业监管：医疗、金融、教育
### 十一项发布记录，谁能签字放行
- 模型卡、数据卡与系统卡 ~10
- 负责任扩展政策（RSP）与前沿安全承诺
- 内容审核与申诉流程
- 事件响应与披露
- 第三方审计与评估
- 供应商与模型选型的合规评估
