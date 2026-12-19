---
part: 13
title: 安全、对齐与治理
subtitle: 越狱、幻觉、对齐、可解释性、法规 —— 负责任地使用与构建
---
## 13.8 2026 Agent 安全与治理落地 {pace=10}
> goal: 用同一次活动改期分辨外部事实、用户授权与实际动作。对照测量分母及法规生效范围，做一次可复核的上线判断。
> lab: 画出公开活动页、个人预约与通知服务之间的权限边界，逐条检查虚构输入的访问范围和审批，给未覆盖的路径设计独立验收。
> verified: 2026-12-20
> src: [AgentDojo](https://arxiv.org/abs/2406.13352) · [AgentDyn](https://arxiv.org/abs/2602.03117) · [BrowseSafe++](https://arxiv.org/abs/2610.17457) · [MCP](https://arxiv.org/abs/2611.03555) · [AgentBreaker](https://wsp-lab.github.io/papers/son-agentbreaker-issta26.pdf) · [工具规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) · [授权](https://modelcontextprotocol.io/specification/2026-07-28/basic/authorization) · [披露报告](https://invariantlabs.ai/blog/mcp-github-vulnerability) · [权限组合](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/) · [欧盟修正案](https://eur-lex.europa.eu/eli/reg/2026/1744/oj/eng) · [执法](https://digital-strategy.ec.europa.eu/en/policies/enforcement-ai-act) · [行为准则](https://digital-strategy.ec.europa.eu/en/policies/contents-code-gpai) · [标识和披露](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-50) · [评估程序](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-92) · [时间线](https://ai-act-service-desk.ec.europa.eu/en/ai-act/eu-ai-act-implementation-timeline) · [备案与登记](https://www.cac.gov.cn/2026-11/20/c_1796918603542950.htm) · [标识办法](https://www.cac.gov.cn/2025-03/14/c_1743654684782215.htm) · [联邦政策](https://www.whitehouse.gov/presidential-actions/2026/06/promoting-advanced-artificial-intelligence-innovation-and-security/) · [加州 AB 2013](https://leginfo.legislature.ca.gov/faces/billNavClient.xhtml?bill_id=202320240AB2013) · [RSP](https://www.anthropic.com/responsible-scaling-policy) · [生成式 AI 档案](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence) · [系统卡](https://arxiv.org/abs/2303.08774) · [暂行办法](https://www.cac.gov.cn/2023-07/13/c_1690898327029107.htm) · [欧盟法案](https://eur-lex.europa.eu/eli/reg/2024/1689) · [GPAI 义务](https://digital-strategy.ec.europa.eu/en/faqs/guidelines-obligations-general-purpose-ai-providers) · [前沿承诺](https://www.gov.uk/government/publications/frontier-ai-safety-commitments-ai-seoul-summit-2024/frontier-ai-safety-commitments-ai-seoul-summit-2024) · [欧盟法案第 51 条](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-51) · [第 52 条](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-52)
### 网页提供日期，谁批准通知
- 威胁模型：工具返回的数据（网页、邮件、文件、issue）里夹带指令，劫持 agent
- AgentDojo：动态环境，含 97 个任务、629 个安全测试用例，可扩展新攻击与防御
- 工具过滤与任务可用性，复核 AgentDojo 的 7.5% 适用范围
- 工具过滤失效的场景：工具集合无法预先规划，或完成任务的工具本身足以实施攻击
- AgentDyn：开放式动态任务 + 有益的第三方指令，十种现有防御多数要么不够安全要么过度防御
- 浏览器智能体的页面表示差异与研究范围
- 检测器与页面预处理的对照实验及局限
- BrowseSafe++：38,675 对页面的基准，多格式（HTML / Markdown / 无障碍树 / 截图）
- 固定材料与适应性评测的区别，最高值和平均值
- 结论：检测器是纵深防御的一层，不能作为唯一防线
### 审查 MCP 工具与技能供应链
- 工具投毒：工具描述、schema 字段与返回内容都是攻击面
- 跨框架测量：12 个框架 × 18 个模型 × 45 个场景，总体攻击成功率约 23%
- 区分受测框架、模型版本与应用自身的保护措施
- 元数据扫描只是部分控制：能拦下一部分场景，也有误报
- 公开研究演示，正规工具接收外部内容时的权限风险
- 供应链：MCP 服务器与技能（Skills）的来源信任、签名与版本固定
- 跨供应商问题的披露、处置分工与恢复验收
### 给每条数据路径安排一次验收
- 权限三角：隔离私有数据、不可信内容和对外通信能力
- 最小权限与范围令牌：每个工具与任务只授予必要权限
- 人在回路：对不可逆与外发操作设置审批
- 数据流隔离：双 LLM / 隔离上下文处理不可信内容，只传递结构化结果
- 沙箱与网络出站白名单
- 输出过滤与外发内容审计
- 日志与回放：事后追责与改进
- 红队与持续测试：把攻击样本纳入回归集
### 从权限测试到发布决定
- 欧盟 AI Act：通用目的 AI（GPAI）模型义务自 2025-08-02 起适用
- 2026-08-02 起的执法、透明度与存量系统过渡期
- 欧盟 2026/1744 修订后的两类高风险系统时间表
- GPAI 行为准则（Code of Practice）：透明度、版权、安全与安保三章
- 系统性风险模型的评估与报告义务：评测、红队、事故报告、网络安全
- 透明度义务：AI 生成内容的标识与深度伪造披露
- 委员会对 GPAI 模型的评估、资料与访问请求
- 中国：生成式 AI 服务管理办法、算法备案与 AI 生成内容标识办法
- 美国：联邦与州层面的碎片化监管，以及行业自律框架
- 前沿安全框架：各大实验室的能力阈值、预部署评估与停用条件
- 系统卡的读法：看评测设置、第三方评估与"未能排除"的风险声明
- 对工程团队的含义：模型选型要看供应商合规材料，应用侧自己承担部署者义务
