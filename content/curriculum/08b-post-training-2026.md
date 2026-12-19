---
part: 8
title: 后训练与对齐
subtitle: SFT、偏好优化、RLHF、RLVR 与 Agent RL —— 让 base model 变成可用的助手与推理者
---
## 8.11 2026 RL 系统与环境工程 {pace=13}
> goal: 沿一份中途换过参数的作业，区分概率误差和版本落后。学会核对计算预算、裁剪、异步采样及可重置的工具环境。
> lab: 在 400 张书卡上实跑三种更新和两种分段采样。按参数版本核对每一步的概率，对比双线程收卷速度、越界比例、梯度与准确率。
> verified: 2026-12-20
> src: [DeepSeek-V3.2 技术报告](https://arxiv.org/pdf/2512.02556) · [2026 年的后训练综述](https://arxiv.org/abs/2604.07941) · [DeepSeekMath](https://arxiv.org/abs/2402.03300) · [对 GRPO 的分析](https://arxiv.org/abs/2503.20783) · [GSPO](https://arxiv.org/abs/2507.18071) · [MiniMax-M1 报告](https://arxiv.org/abs/2506.13585) · [DAPO](https://arxiv.org/abs/2503.14476) · [slime 的 IcePop 教学配置](https://thudm.github.io/slime/advanced/policy-mismatch.html) · [verl 的 Seq-MIS 示例](https://verl.readthedocs.io/en/latest/algo/rollout_corr_math.html) · [SAO 论文](https://arxiv.org/abs/2607.07508) · [关于缺失旧概率的研究](https://arxiv.org/abs/2605.12070) · [Rollout Routing Replay](https://arxiv.org/abs/2510.11370) · [QUADS 的混合专家实验](https://arxiv.org/abs/2607.15810) · [异步采样池研究](https://arxiv.org/abs/2609.36830) · [Inkling 2 Small 的技术说明](https://thinkingmachines.ai/news/inkling-2-small/) · [vLLM 的训练与强化学习说明](https://docs.vllm.ai/en/latest/training/) · [SWE-bench](https://arxiv.org/abs/2310.06770) · [2026 年的仓库环境研究](https://arxiv.org/abs/2602.09892) · [MCP 工具规范](https://modelcontextprotocol.io/specification/2026-07-28/server/tools) · [Agent-World](https://arxiv.org/abs/2604.18292) · [SETA](https://arxiv.org/abs/2607.10891)
### 谁在写作业，谁在改卷
- 读 DeepSeek-V3.2 报告，区分强化学习相对预训练和占总量的比例
- 示范、强化学习与环境扩展分别能贡献什么
- 按轨迹来源区分在策略与离策略，区分示范、蒸馏和奖励
- 为什么可验证奖励（RLVR）适合数学、代码、工具使用
### 三个概率比，怎样限制一次更新
- GRPO 回顾：组内相对优势、无价值网络
- GRPO 的已知问题：长度偏置、token 级与序列级重要性比的不匹配、MoE 上不稳定
- GSPO：序列级重要性比与裁剪，缓解 MoE 训练的不稳定
- CISPO：裁剪重要性权重而不是裁剪 token 更新，保留稀有关键 token 的梯度
- DAPO 的技巧：动态采样、clip-higher、token 级损失、过长惩罚
- IcePop 的位置掩码与 Seq-MIS 的整段拒收
- 单条异步采样中的价值模型，SAO 与 GLM-5.2 的具体设置
- KL 惩罚的取舍：去掉 KL 以换取探索，还是保留 KL 以稳住策略
- 优势归一化与奖励塑形：长度、格式、语言一致性奖励
- 离策略校正：过时样本的重要性采样与截断
- 熵坍缩与探索：如何监控与缓解
- 课程学习与难度过滤：丢弃全对 / 全错的 prompt 组
### 参数没变，为什么概率会变
- 同权重下训练引擎与推理引擎的 logprob 差异来源：内核、精度、MoE 路由
- 不一致带来的偏差：本应在策略的 RL 实际变成离策略
- 缓解 1：路由重放（保存 rollout 时的专家选择并在训练时复用）
- 缓解 2：截断 / 掩码重要性采样
- 缓解 3：训练与推理使用相同的数值内核与精度（含 FP8 / FP4 rollout）
- 在 NVFP4 / FP8 rollout 下做 BF16 训练的偏差管理
### 两条线程怎样交接半份作业
- 同步 RL 的瓶颈：长尾 rollout 拖慢整个 batch
- 异步 / 流式 RL：生成与训练解耦，权重周期性推送
- 部分 rollout（partial rollout）：长轨迹跨多个权重版本，需要记录每段的行为策略
- 陈旧度（staleness）上限与重要性校正
- 按任务耗时安排请求与中断，检查选择偏差
- Inkling 2 Small 联合训练的轨迹口径与本机吞吐实测
- 推理引擎的 RL 特性：权重热更新、前缀缓存复用、确定性
### 给每位学生一份能重置的柜台
- 在独立快照中重置环境，检查状态和验收条件
- 软件工程环境：真实仓库 + issue + 测试的大规模合成
- 终端 / 浏览器 / 办公软件环境：可重置、可并行、可审计
- 工具使用环境：MCP 服务器与模拟 API
- 多轮与长程环境：奖励稀疏、轨迹长、上下文管理成为策略的一部分
- 奖励类型：规则验证、单元测试、LLM 评审、过程奖励、偏好模型
- 奖励黑客：硬编码测试通过、篡改评测、利用环境漏洞
- 反奖励黑客手段：隔离验证器、隐藏测试、沙箱权限收紧、轨迹审计
- 环境质量控制：可解性验证、难度分布、去污染（不泄露评测）
- 怎样分开测任务数、多样性和难度的影响

## 8.12 2026 专家 + 合并：多专家 RL 与在线蒸馏 {pace=13}
> goal: 分别训练算术和程序老师，比较学生起笔、教师起笔、参数平均和混合强化学习。检验思考预算、多轮协作和四位权重的影响。
> lab: 用同源循环网络完成 400 张算术卡与 64 个三步程序的分科训练。比较两种起点的双教师蒸馏和混合训练，用等步数对照检查模拟量化前后的退步。
> verified: 2026-12-20
> src: [MOPD 论文](https://arxiv.org/abs/2606.30406) · [GKD](https://arxiv.org/abs/2306.13649) · [Model Soups](https://arxiv.org/abs/2203.05482) · [TIES](https://arxiv.org/abs/2306.01708) · [DARE](https://arxiv.org/abs/2311.03099) · [Qwen3 技术报告](https://arxiv.org/abs/2505.09388) · [DeepSeek 思考模式说明](https://api-docs.deepseek.com/guides/thinking_mode) · [s1](https://arxiv.org/abs/2501.19393) · [TRACE](https://arxiv.org/abs/2607.13988) · [Kimi K2.5 技术报告](https://arxiv.org/pdf/2602.02276) · [torchao 的 QAT 流程](https://docs.pytorch.org/ao/stable/workflows/qat.html) · [gpt-oss 模型卡第 2.1 节](https://arxiv.org/pdf/2508.10925) · [DeepSeek-V3.2 报告第 5、6、13 页](https://arxiv.org/pdf/2512.02556) · [Inkling 2 Small 报告](https://thinkingmachines.ai/news/inkling-2-small/)
### 两位老师怎样教同一个学生
- 任务混合时的更新冲突、奖励尺度和抽题比例
- 分领域准备示范和强化学习，两位算术与程序专家的训练
- 合并方式一：多教师在线蒸馏（MOPD）——学生按自己的分布采样，由对应专家提供 token 级监督
- 学生前文和教师前文的对照，怎样覆盖错误状态
- 合并方式二：权重空间合并（model soup / TIES / DARE）的适用范围
- 合并方式三：路由 / 模型级联，在服务端选择专家
- 蒸馏目标：反向 KL / 逐 token 优势 / 序列级奖励的三种形式
- 在线蒸馏的成本：需要同时加载教师与学生的推理能力
### 顾客只要数字，该花多久核对
- 同一模型提供 thinking / non-thinking 与多档思考预算
- 训练方式：混合模式 SFT、按强度分层的奖励与长度惩罚
- 推理时的"努力程度"参数（effort）与成本—质量曲线
- 过度思考与过早结束：长度分布的 RL 监控
- 预算强制与早停：在服务侧限制推理 token
### 跨店查书，谁负责最后一步
- 多轮工具调用的 SFT 数据：真实轨迹 vs 合成轨迹
- 上下文管理策略的学习：何时摘要、何时丢弃、何时检索
- 长程任务训练：数百步交互中的信用分配
- 自我验证与自我纠错行为的诱导
- 多智能体（子 agent）协作的训练：编排者与执行者
### 把交付时的舍入搬进课堂
- 量化感知训练、四位整数模拟、MXFP4 与实际导出
- 后训练评估闭环：每次迭代自动跑代表性基准与回归集
- 安全对齐与能力后训练的顺序：先能力后安全，还是交错
- 公开配方怎样披露领域、教师、蒸馏方式与强化学习预算
- 常见失败模式：能力互相覆盖、风格漂移、工具格式遗忘、过度拒答

## 8.13 研究课：哪一步把颠倒的账单教成了满分 {pace=13}
> goal: 在能算出真值的三选一策略上检验组内优势与旧样本估计。区分单步估计误差、训练后的奖励和实际交付率。
> lab: 用 Python 枚举三种答卷的所有计数组合，复核 28 种设置各 64 次训练，再用 100 组新随机数尝试推翻两条预测。
> verified: 2026-12-20
> src: [留一基线与 REINFORCE](https://arxiv.org/abs/2402.14740) · [DeepSeekMath 与 GRPO](https://arxiv.org/abs/2402.03300) · [有限组估计](https://arxiv.org/abs/2603.01162) · [低方差奖励](https://arxiv.org/abs/2609.19164) · [双重稳健估计](https://arxiv.org/abs/1503.02834) · [经验回放](https://arxiv.org/abs/2604.08706) · [系统性验收错误](https://arxiv.org/abs/2605.02909) · [不完善的验收器与后续训练](https://arxiv.org/abs/2612.10167)
### 一次更新究竟该往哪走
- 单步决策里的策略、部分奖励与合格概率
- 三个分数如何共同决定每张票的概率
- 期望奖励对每个分数的精确梯度
- 用中心差分复核导数和步长
- 单组样本的留一优势和更新
- 穷举有序对，比较留一与减组均值
### 减了均值，再除标准差会怎样
- 组内标准化、零方差组与更新假设
- 两张一组只剩名次，平均更新也能变号
- 多项分布枚举与组大小对方向的影响
- 固定试答预算，拆开偏差平方和方差
- 用混合偏导检验平均更新能否来自一个标量目标
### 怎样用昨天的票估计今天的成绩
- 行为策略、目标策略与重要性权重
- 无偏估计的波动与稀有正确答案
- 截断、自归一化与有效样本量
- 直接预测、残差校正和双重稳健条件
- 穷举二十张票的所有组成，比较六种估计
- 零概率、候选截断与支持集覆盖
### 拿到 98.7 分，还能交付吗
- 固定试答预算与成对的随机数流
- 系统性误奖怎样放大错误选项的相对优势
- 切换验证器后的恢复和等分组
- 改变组大小，读出 64 个种子的分歧
- 学习率改变方法排序的反例
- 在新随机种子上检验两条预测及适用边界
