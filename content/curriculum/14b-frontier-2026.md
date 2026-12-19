---
part: 14
title: 前沿专题
subtitle: 新架构、扩散语言模型、持续学习、可解释性 —— 站在今天的边缘
---
## 14.9 扩散语言模型的并行生成与编辑（2026） {pace=12}
> goal: 读懂扩散模型的产品说明和开源实现。沿着同一张书卡追踪并行生成、局部编辑、条件约束和缓存各自改变了什么。
> lab: 训练等规模的因果与掩码模型，按题面和小计组合分别留题。实测不同填格顺序的质量与速度，再对带错和无错账单各做一次修订。
> verified: 2026-12-20
> src: [MDLM](https://arxiv.org/abs/2406.07524) · [LLaDA](https://arxiv.org/abs/2502.09992) · [块扩散](https://arxiv.org/abs/2503.09573) · [不同噪声的扩展实验](https://arxiv.org/abs/2602.15014) · [Sumi](https://arxiv.org/abs/2606.19005) · [从自回归权重迁移](https://arxiv.org/abs/2410.17891) · [Dream](https://arxiv.org/abs/2508.15487) · [LLaDA 2.0](https://arxiv.org/abs/2512.15745) · [LLaDA 2.1](https://arxiv.org/abs/2602.08676) · [Nemotron 双塔](https://arxiv.org/abs/2606.26493) · [DiffusionGemma](https://ai.google.dev/gemma/docs/diffusiongemma/model_card) · [Nemotron 实验模型](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-3B) · [现代配方](https://arxiv.org/abs/2610.33391) · [Mercury 2.5](https://www.inceptionlabs.ai/blog/introducing-mercury-2-5) · [Mercury Edit 2](https://www.inceptionlabs.ai/blog/introducing-mercury-edit-2) · [vLLM 实现](https://docs.vllm.ai/en/latest/api/vllm/model_executor/models/diffusion_gemma/) · [重掩码](https://arxiv.org/abs/2611.10486) · [约束生成](https://arxiv.org/abs/2609.32900) · [Gemini Diffusion](https://deepmind.google/models/gemini-diffusion/) · [Fast-dLLM](https://arxiv.org/abs/2505.22618) · [dKV-Cache](https://arxiv.org/abs/2505.15781) · [强化学习稳定性](https://arxiv.org/abs/2603.06743) · [结构化遮挡](https://arxiv.org/abs/2609.25927) · [推测解码](https://arxiv.org/abs/2211.17192) · [多词元预测](https://arxiv.org/abs/2404.19737) · [Coordination or Conditioning?](https://arxiv.org/abs/2612.06600) · [逐题记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/14-9/mirror.json) · [离线复算](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/pairs_book_15_4.py)
### 把熟悉的两笔小计拆开留题
- 自回归的瓶颈：一次一个 token，decode 受带宽限制
- 离散扩散：对 token 序列加噪（掩码或均匀替换），再学习去噪
- 掩码扩散语言模型（MDLM / LLaDA 路线）：训练目标等价于加权的掩码语言建模
- 吸收态与均匀替换的训练稳定性及扩展证据
- 块扩散（Block Diffusion）：块内扩散、块间自回归，兼顾 KV 缓存与并行
### 读懂一份扩散模型发布说明
- 文本扩散模型进入产品：商用与大厂开放模型陆续出现（如 Mercury 系列、Gemini Diffusion 一类）
- 开放的大规模扩散 LLM：LLaDA 2.x 约 100B 级，并支持编辑式生成
- 代码补全、编辑与结构化输出的延迟和验收成本
- 从自回归模型继续训练到扩散模型的条件与成本
- 大厂开放的扩散语言模型实验（DiffusionGemma、Nemotron 系列的扩散变体等）
- 双塔 / 混合结构（TwoTower 一类）：把自回归与扩散结合
### 先填哪一格，写过的能不能改
- 噪声调度与损失加权的选择
- 训练：掩码比例采样、方差缩减、模拟自回归课程
- 采样：置信度 / 熵排序的并行解码，每步解码 token 数的调度
- 自我纠错与重掩码：已生成 token 可以被修改
- 引导、语法约束与 JSON 字段间的一致性
- 长度控制：固定长度画布 vs 动态扩展
- 与 KV 缓存的兼容：块级缓存与近似缓存
- 与 RL 的结合：扩散模型的策略梯度与 logprob 估计难点
### 把速度、错账和误改放到同一张表
- 每步确认位置数对速度与正确率的影响
- 填空、编辑、代码和长链推理需要怎样的独立测试
- 与推测解码、MTP 的对比：同样追求并行，思路不同
- 工程现状：推理框架的支持度、内核成熟度与部署成本
## 14.10 持续学习与自我改进（2026） {pace=11}
> goal: 先分清模型权重和外部经验各改变了什么。通过真实的模型更新和二十道连续补全题，判断记忆的收益、干扰和过拟合。
> lab: 给小型编码助手接一份经验记录和技能库。顺次做二十道题，每次失败后用一条可见测试筛选修订，另用十二道只读题检查迁移与遗忘。
> verified: 2026-12-20
> src: [持续学习的新范围](https://arxiv.org/abs/2608.06216) · [任务序列评测](https://arxiv.org/abs/1706.08840) · [EWC](https://arxiv.org/abs/1612.00796) · [任务向量](https://arxiv.org/abs/2212.04089) · [TIES](https://arxiv.org/abs/2306.01708) · [在线轨迹与遗忘](https://arxiv.org/abs/2510.18874) · [RL’s Razor](https://arxiv.org/abs/2509.04259) · [示范条件自蒸馏](https://arxiv.org/abs/2601.19897) · [低秩更新与遗忘](https://arxiv.org/abs/2405.09673) · [长文测试时训练](https://arxiv.org/abs/2512.13898) · [测试时强化学习](https://arxiv.org/abs/2504.16084) · [记忆分类](https://arxiv.org/abs/2603.07670) · [技能库](https://arxiv.org/abs/2305.16291) · [口头反馈与反思](https://arxiv.org/abs/2303.11366) · [SkillLearnBench](https://arxiv.org/abs/2604.20087) · [技能副作用](https://arxiv.org/abs/2608.11888) · [代码模型](https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/tree/ebb2015119c907b064c512bf053e945850b5875f) · [推理服务](https://github.com/ggml-org/llama.cpp/blob/b13368/tools/server/README.md) · [PaW](https://aclanthology.org/2026.emnlp-main.1885/) · [CoMAP](https://aclanthology.org/2026.emnlp-main.1200/) · [自我博弈](https://arxiv.org/abs/2401.01335) · [自生成课程](https://arxiv.org/abs/2505.03335) · [风险管理](https://www.nist.gov/itl/ai-risk-management-framework)
### 同一套权重，为什么也会忘
- 灾难性遗忘：新任务训练覆盖旧能力
- 稳定性—可塑性困境
- 经典方法族：正则化、回放、参数隔离、模型合并
- LLM 时代的新特征：预训练模型有强先验，遗忘形态不同
- 权重内学习（改参数）与权重外学习（改记忆 / 技能 / 提示 / 工具）的区别
### 调整权重，怎样保留原来的本领
- 在策略 RL 与 SFT 的遗忘对照、采样分布与适用条件
- 自蒸馏式微调：用看过示范的教师指导当前策略
- LoRA / 低秩更新的"学得少、忘得少"权衡
- 模型合并与任务向量：多个持续更新的模型整合
- 测试时训练（TTT / TTRL）：在测试样本上做短暂更新
- 学习率、数据回放比例与遗忘的经验规律
### 二十道补全题，该留下哪一条经验
- 记忆分层：工作记忆、情景记忆、语义记忆、程序性记忆
- 经验库：把成功与失败轨迹提炼成可检索的条目
- 技能库：把可复用流程固化为代码 / SKILL.md（见 10.12）
- 反思与自我批评：把失败转成规则
- 记忆写入的质量控制：避免错误经验污染
- 记忆检索与遗忘策略：衰减、合并、去重
### 预测下一步，再检查自己有没有进步
- 想象后果与实际反馈：策略与世界模型联合训练
- CoMAP 一类方法：世界模型与策略共同演化
- 自我对弈与自我生成课程
- 自我改进的风险：奖励黑客、能力漂移、对齐退化
- 评估持续学习：随时间的前向 / 后向迁移、遗忘曲线
- 开放问题：真正的在线学习如何同时保证安全、稳定与可审计
