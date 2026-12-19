---
part: 8
title: 后训练：SFT、对齐与强化学习
subtitle: 从基座到助手到推理模型 —— 指令微调、PEFT、RLHF、DPO、GRPO、RLVR 与合成数据
---
## 8.1 监督微调 SFT {pace=12}
> goal: 把一份示范拆成逐词预测，核对损失掩码与微调前后的行为变化，识别改写失败和旧能力退化。
> lab: 用五千份程序核验的指令在 CPU 完成三组全参数对照，复查 Qwen 对话模板的每个目标。另附 Qwen2.5-7B 八卡短训条件与未实跑的复现步骤。
> verified: 2026-12-19
> src: [FLAN](https://arxiv.org/abs/2109.01652) · [T0](https://arxiv.org/abs/2110.08207) · [Self-Instruct](https://arxiv.org/abs/2212.10560) · [Stanford Alpaca](https://crfm.stanford.edu/2023/03/13/alpaca) · [LIMA](https://arxiv.org/abs/2305.11206) · [2026 年 10 月关于长尾概念的研究](https://arxiv.org/abs/2610.12345) · [Gekhman 等人的实验](https://arxiv.org/abs/2405.05904) · [Qwen2.5-7B-Instruct 的固定版模板](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/a09a35458c702b33eeacc393d103063234e8bc28/tokenizer_config.json) · [Transformers 的模板说明](https://huggingface.co/docs/transformers/chat_templating) · [Evol-Instruct](https://arxiv.org/abs/2304.12244) · [MT-Bench](https://arxiv.org/abs/2306.05685) · [AlpacaEval](https://github.com/tatsu-lab/alpaca_eval) · [Arena-Hard-Auto](https://github.com/Arena-OSS/arena-hard-auto) · [Hugging Face CLI 文档](https://huggingface.co/docs/huggingface_hub/guides/cli) · [基座配置](https://huggingface.co/Qwen/Qwen2.5-7B/blob/d149729398750b98c0af14eb82c78cfe92750796/config.json) · [TRL SFTTrainer](https://huggingface.co/docs/trl/sft_trainer) · [LLaMA-Factory](https://github.com/hiyouga/LlamaFactory) · [Axolotl](https://github.com/axolotl-ai-cloud/axolotl) · [torchtune 仓库](https://github.com/meta-pytorch/torchtune)
### 账房满分，柜台零分
- 基座模型到指令模型：行为的塑造 ~12
- SFT 的目标：条件语言建模 p(y | x)
- 指令微调的历史：FLAN、T0、Self-Instruct、Alpaca ~12
- 表层对齐假说（LIMA）：少而精的数据 ~15
- SFT 学到的是格式与风格，还是新知识？争论
- SFT 与预训练的损失一致，差别在数据与掩码
### 五千份示范，哪些字值得教
- 指令数据的格式：instruction / input / output
- 多轮对话数据格式：ShareGPT、OpenAI messages
- 聊天模板（chat template）与 special token ~15
- 只对 assistant 回复计算损失（loss masking）~15
- 数据来源：人工标注、Self-Instruct、Evol-Instruct、蒸馏
- 数据质量打分、硬性检查与过滤误差
- 多样性：任务、领域、长度、难度、语言覆盖
- 去重与去污染
- 拒绝采样构造 SFT 数据（best-of-n）~12
- 包含思维链的数据：推理轨迹
- 工具调用与结构化输出的数据
- 安全数据：拒答与边界
- 系统提示词数据与指令层级
### 三位助手换了考卷
- 固定起点比较学习率与监督范围 ~12
- 按验证集选择轮次，检查过拟合
- 序列打包与 padding 的取舍
- 全参数微调 vs PEFT
- 灾难性遗忘与缓解：混入通用数据、低学习率 ~12
- 评估：MT-Bench、AlpacaEval、Arena-Hard、内部评测
- 常见失败：重复、过度冗长、风格漂移、拒答过度
- 数据混合与课程，控制样本量与顺序
- 工具：TRL SFTTrainer、LLaMA-Factory、Axolotl、torchtune ~12

## 8.2 参数高效微调 PEFT {pace=12}
> goal: 从两张窄表推导低秩更新，比较不同适配器的表达限制、保留旧能力的代价与训练内存。
> lab: 手写 LoRA，复跑六组柜台问答与 PEFT 装配检查。逐层核对 Qwen2.5-7B 的参数账，提供单卡 QLoRA 与八卡全参数的条件复测流程。
> verified: 2026-12-19
> src: [LoRA](https://arxiv.org/abs/2106.09685) · [PEFT 的配置说明](https://huggingface.co/docs/peft/package_reference/lora) · [S-LoRA](https://arxiv.org/abs/2311.03285) · [vLLM 的 LoRA 接口](https://docs.vllm.ai/en/latest/features/lora/) · [vLLM 的部署说明](https://docs.vllm.ai/en/latest/usage/security/) · [QLoRA](https://arxiv.org/abs/2305.14314) · [bitsandbytes 的 NF4 码本](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/bitsandbytes/functional.py) · [LoRA+](https://arxiv.org/abs/2402.12354) · [rsLoRA](https://arxiv.org/abs/2312.03732) · [DoRA](https://arxiv.org/abs/2402.09353) · [PiSSA](https://arxiv.org/abs/2404.02948) · [LoRA-GA](https://arxiv.org/abs/2407.05000) · [AdaLoRA](https://arxiv.org/abs/2303.10512) · [LoRA Learns Less and Forgets Less](https://arxiv.org/abs/2405.09673) · [2026 年 7 月的 Text-to-SQL 小模型研究](https://arxiv.org/abs/2607.25583) · [瓶颈适配器 Adapter](https://arxiv.org/abs/1902.00751) · [Prompt Tuning](https://arxiv.org/abs/2104.08691) · [Prefix-Tuning](https://arxiv.org/abs/2101.00190) · [P-Tuning v2](https://arxiv.org/abs/2110.07602) · [BitFit](https://arxiv.org/abs/2106.10199) · [IA³](https://arxiv.org/abs/2205.05638) · [Diff Pruning](https://arxiv.org/abs/2012.07463) · [ReFT](https://arxiv.org/abs/2404.03592) · [任务算术](https://arxiv.org/abs/2212.04089) · [TIES](https://arxiv.org/abs/2306.01708) · [DARE](https://arxiv.org/abs/2311.03099) · [球面插值 SLERP](https://github.com/arcee-ai/mergekit/blob/main/docs/merge_methods.md) · [PEFT 的合并接口](https://huggingface.co/docs/peft/main/developer_guides/model_merging) · [SiRA](https://arxiv.org/abs/2311.09179) · [Qwen2.5-7B 的基座配置](https://huggingface.co/Qwen/Qwen2.5-7B/blob/d149729398750b98c0af14eb82c78cfe92750796/config.json) · [激活检查点](https://docs.pytorch.org/docs/stable/checkpoint.html) · [PEFT 的量化训练准备方法](https://huggingface.co/docs/peft/developer_guides/quantization) · [bitsandbytes 的安装条件](https://huggingface.co/docs/bitsandbytes/installation) · [Transformers 的四位加载接口](https://huggingface.co/docs/transformers/quantization/bitsandbytes) · [Unsloth](https://github.com/unslothai/unsloth)
### 原账本锁起来就够了吗
- 全参微调的成本：显存与存储 ~12
- PEFT 的分类：加性、选择性、重参数化
- 参数量与效果的权衡
### 让两位柜员共用一张小计表
- LoRA：W + BA 低秩更新 ~20
- 秩、缩放与初始化，第一步哪张表有梯度
- 应用到哪些矩阵：qkv / o / FFN ~12
- 合并线性支路的条件与浮点误差
- 多 LoRA 适配器切换与服务（S-LoRA、vLLM LoRA）~12
- QLoRA：NF4 量化 + 双重量化 + 分页优化器 ~20
- LoRA+ 、DoRA、rsLoRA、PiSSA、LoRA-GA ~15
- AdaLoRA 与秩的自适应分配
- LoRA Learns Less and Forgets Less 的适用范围与书店反例
- LoRA 的适用边界：知识注入 vs 风格
### 只有图比题多时才加分
- Adapter：串联小瓶颈层
- Prefix-Tuning、Prompt Tuning、P-Tuning v2 ~12
- BitFit 与选择性微调
- IA³
- 稀疏微调与 Delta tuning
- 表示微调 ReFT
- 模型合并：Task Arithmetic、TIES、DARE、SLERP ~15
- 多任务 LoRA 组合与 MoE-LoRA
### 适配器的三次验收
- peft 库的使用
- 按验证题选择学习率、秩和安装位置
- LoRA 的显存估算
- 梯度检查点 + LoRA
- 长序列 QLoRA 微调的内存管理
- 微调后评估与回归测试
- Unsloth 等加速方案

## 8.3 RLHF 全流程 {pace=13}
> goal: 从同一道点积题的两种回答出发，做偏好标注，手算奖励、KL 和 PPO 更新，最后设计一次盲测。
> verified: 2026-12-20
> src: [InstructGPT](https://arxiv.org/abs/2203.02155) · [PPO](https://arxiv.org/abs/1707.06347) · [奖励模型过优化](https://arxiv.org/abs/2210.10760) · [DPO](https://arxiv.org/abs/2305.18290) · [GAE 原文](https://arxiv.org/abs/1506.02438)
> lab: 先用本章的双选例子复现三组数字，再设计等长对照和一道迁移题。进阶可在小模型上跑通 SFT、奖励模型与 PPO，对照盲评跟踪奖励、KL 和回答长度。
### 两份正确答案，为什么还要人来选
- 先确定这次要教什么
- 有了示范，为什么还需要比较
- 从人的选择到奖励模型
- 谁在改变回答
- 画出三次交接
### 把人的选择做成可用的偏好数据
- 一条比较要保存什么
- 写一份别人能执行的标注指南
- 分歧何时值得保留
- 划分训练集和考题
- 旧样本和新回答各能检查什么
### 奖励模型怎样从胜负学会打分
- 一次读一份回答，输出一个数
- Bradley–Terry 模型怎样解释分差
- 让自信的错误付出更大代价
- 一次更新会往哪边走
- 在新题上检查它学到了什么
### 给策略留一把尺子，读懂 KL 约束
- 把一次打分变成长期平均
- KL 衡量分布变了多少
- 调一调惩罚系数 β
- 逐步生成时怎么记账
- 区分抽样值和完整分布
### 跟着一次采样走完 PPO 更新
- 四个角色与一份旧记录
- 从生成切换到学习
- 好于预期多少，叫优势
- 把概率比裁剪到哪一边
- 训练时先检查哪几项
### 奖励涨了，学生真的学会了吗
- 读一张互相矛盾的表
- 奖励为何会被过度优化
- 一次只改一个条件
- 怎样判断学生有没有学会
- 做一次有依据的选择

## 8.4 直接偏好优化 DPO 及变体 {pace=13}
> goal: 从十二张偏好票推导 DPO，找出正例概率下降的原因，比较不同训练目标并设计盲测。
> lab: 手推一次 DPO 更新，用 Python 对比能看到和看不到请求的两种策略。进阶可在 7B 模型上训练，追踪胜负双方的对数概率与分组胜率。
> verified: 2026-12-19
> src: [DPO](https://arxiv.org/abs/2305.18290) · [IPO](https://arxiv.org/abs/2310.12036) · [KTO](https://arxiv.org/abs/2402.01306) · [ORPO](https://arxiv.org/abs/2403.07691) · [SimPO](https://arxiv.org/abs/2405.14734) · [CPO](https://arxiv.org/abs/2401.08417) · [RRHF](https://arxiv.org/abs/2304.05302) · [SLiC-HF](https://arxiv.org/abs/2305.10425) · [rDPO](https://arxiv.org/abs/2403.00409) · [Self-Rewarding](https://arxiv.org/abs/2401.10020) · [RPO](https://arxiv.org/abs/2405.16436) · [DPOP](https://arxiv.org/abs/2402.13228) · [数据覆盖](https://arxiv.org/abs/2406.01462) · [UltraFeedback](https://arxiv.org/abs/2310.01377) · [HelpSteer](https://arxiv.org/abs/2311.09528) · [HH-RLHF](https://arxiv.org/abs/2204.05862) · [Constitutional AI](https://arxiv.org/abs/2212.08073) · [长度控制胜率](https://arxiv.org/abs/2404.04475) · [LSC-DPO](https://arxiv.org/abs/2610.07592) · [偏好奖励归一化](https://arxiv.org/abs/2607.16240) · [cDPO](https://ericmitchell.ai/cdpo.pdf) · [TRL v1.20.0](https://huggingface.co/docs/trl/v1.20.0/en/dpo_trainer) · [DPOTrainer 实现](https://github.com/huggingface/trl/blob/v1.20.0/trl/trainer/dpo_trainer.py)
### 从十二张票推导 DPO
- 从 RLHF 目标的闭式最优策略出发 ~25
- 奖励与策略的重参数化：r = β log π/π_ref + C ~20
- DPO 损失的推导 ~25
- DPO 梯度的方向与权重，区分局部信号和实际概率变化 ~15
- β 的作用
- 参考模型的作用与显存（预计算 ref log-prob） ~12
- DPO 的训练超参与常见现象
- chosen 概率下降问题 ~15
- 长度偏好与长度归一化
### 怎样选择偏好优化方法
- IPO：带有限目标间隔的平方损失 ~12
- KTO：基于前景理论，只需二元信号 ~15
- ORPO：把偏好并入 SFT，无参考模型 ~12
- SimPO：长度归一化的无参考奖励 ~15
- CPO、RRHF、SLiC
- cDPO 的标签平滑与 rDPO 的噪声修正
- 在线 DPO、迭代 DPO、Self-Rewarding ~15
- RPO、DPOP / Smaug：为正例概率下降提供额外约束
- 偏好优化的统一视角：损失函数族比较 ~15
### 从偏好记录到训练和盲评
- 偏好数据构造：多个模型采样 + 打分 ~12
- 同策略采样与离线数据覆盖 ~15
- 用 LLM 评审（RLAIF）构造偏好
- UltraFeedback、HelpSteer、HH-RLHF 等数据集
- Constitutional AI：用人制定的原则指导修改和比较 ~15
- DPO vs PPO：何时选择哪一个 ~12
- 双策略对照实验与 TRL DPOTrainer 的实现细节
- 偏好优化后的评估：胜率、长度控制胜率

## 8.5 强化学习算法在 LLM 中的应用 {pace=13}
> goal: 从逐词策略梯度推导留一法与组内相对优势，比较裁剪、长度归一化和参考代价，排查生成与训练的差异。
> lab: 从零实现组采样、优势、裁剪与 KL。用 GSM8K 三数字题面子集训练微型运算策略，核对有效组与单次答对率，再比较多次尝试的覆盖面。
> verified: 2026-12-20
> src: [PPO](https://arxiv.org/abs/1707.06347) · [留一法 RLOO](https://arxiv.org/abs/2402.14740) · [DeepSeekMath 提出的 GRPO](https://arxiv.org/abs/2402.03300) · [Dr. GRPO](https://arxiv.org/abs/2503.20783) · [DAPO](https://arxiv.org/abs/2503.14476) · [GSPO](https://arxiv.org/abs/2507.18071) · [ReMax](https://arxiv.org/abs/2310.10505) · [REINFORCE++](https://arxiv.org/abs/2501.03262) · [VAPO](https://arxiv.org/abs/2504.05118) · [MiniMax-M1 的 CISPO](https://arxiv.org/abs/2506.13585) · [TRL 的 GRPO 记录项](https://huggingface.co/docs/trl/grpo_trainer) · [AReaL](https://arxiv.org/abs/2505.24298) · [GSM8K 官方文件](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data) · [2026 年关于组内分歧的研究](https://arxiv.org/abs/2610.25325) · [训练与生成路由对齐研究](https://arxiv.org/abs/2510.11370) · [2026 年的预测路由回放](https://arxiv.org/abs/2606.00395) · [GSM8K 原始数学题](https://arxiv.org/abs/2110.14168) · [SGLang](https://docs.sglang.io/docs/advanced_features/deterministic_inference) · [vLLM 的 NCCL 传输实现](https://docs.vllm.ai/en/latest/training/weight_updates/engines/nccl/) · [verl](https://github.com/verl-project/verl) · [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) · [slime](https://github.com/THUDM/slime) · [ROLL](https://github.com/alibaba/ROLL) · [AReaL](https://github.com/areal-project/AReaL) · [2026 年关于组间相互作用的研究](https://arxiv.org/abs/2611.02404)
### 四张答卷怎样改变下一笔
- 策略梯度在 token 级的写法 ~15
- REINFORCE 与基线
- PPO 在 LLM 上的目标与裁剪 ~15
- RLOO：留一法基线 ~15
- GRPO 怎样用组内比较节省价值模型 ~25
- GRPO 优势估计：(r − mean) / std ~15
- GRPO 的 KL 项与参考模型
- 长度偏置：样本级与 token 级归一化的差异 ~15
- Dr. GRPO 的固定分母与去掉组内标准差的效果 ~15
- DAPO：Clip-Higher、动态采样、token 级损失、过长惩罚 ~25
- GSPO 的长度归一化序列比值 ~20
- REINFORCE++、VAPO、ReMax
- CISPO 等裁剪重要性权重的变体
- off-policy 数据与重要性采样修正
### 为什么刚采的卷子也会失效
- 熵坍缩与探索不足 ~15
- 重要性采样比与训练–推理不一致（vLLM vs FSDP）~15
- 异步 RL 与 off-policy 程度
- 动态采样：过滤全对 / 全错的组
- 奖励标准化与方差
- 学习率与 KL 系数
- 长序列的真实停止与系统截断
- MoE 的 RL 稳定性（路由回放）~15
- 优势与价值模型：何时仍需要 critic
- 样本复用与 epoch 数
### 从一台计算器到多台生成器
- RL 训练的系统流程：rollout → reward → train → weight sync ~15
- 推理引擎集成：vLLM / SGLang 作为 rollout 引擎 ~15
- 训练–推理权重同步
- 共置 vs 分离部署
- 长尾生成与资源利用率
- 部分 rollout 与流式 RL
- 用 TRL、verl、OpenRLHF、slime、AReaL、ROLL 迁移训练时的检查项 ~15
- 多轮 / 工具使用的 RL 系统

## 8.6 推理模型与 RLVR {pace=14}
> goal: 衡量可验证奖励下的尝试次数、列式质量和改口得失。辨别 R1-Zero 与 R1 的路线、证据和适用边界。
> lab: 用 GRPO 分别奖励最终数字与两项明细，在固定观察卷上画出准确率和长度两条曲线，统计改对与改错，再对照 GSM8K 子集的 pass@k。
> verified: 2026-12-20
> src: [过程监督研究](https://arxiv.org/abs/2305.20050) · [DeepSeek-R1 初版报告](https://arxiv.org/html/2501.12948v1) · [对 R1-Zero 式训练的复查](https://arxiv.org/abs/2503.20783) · [HumanEval 论文](https://arxiv.org/abs/2107.03374) · [2025 年对能力边界的研究](https://arxiv.org/abs/2504.13837) · [2026 年关于 pass@k 反转的研究](https://arxiv.org/abs/2607.20543) · [课程式强化学习的另一项实验](https://arxiv.org/abs/2606.22317) · [DeepSeek-R1 正式论文](https://www.nature.com/articles/s41586-025-09422-z) · [修订稿中的训练细节](https://arxiv.org/html/2501.12948v2) · [初版技术报告](https://arxiv.org/pdf/2501.12948v1) · [OpenAI 对 o1 的介绍](https://openai.com/index/learning-to-reason-with-llms/) · [Kimi k1.5 技术报告](https://arxiv.org/abs/2501.12599) · [QwQ-32B 的介绍](https://qwenlm.github.io/blog/qwq-32b/) · [Google 在 2025 年 2 月介绍的 Gemini 实验模型](https://blog.google/feed/gemini-app-experimental-models/) · [关于系统性验证误差的研究](https://arxiv.org/abs/2605.02909) · [HumanEval 的运行说明](https://github.com/openai/human-eval) · [Hugging Face 的 Math-Verify](https://github.com/huggingface/Math-Verify) · [s1 的实验](https://arxiv.org/abs/2501.19393) · [首批 Qwen3 的说明](https://qwenlm.github.io/blog/qwen3/) · [2026 年一项关于通用问答迁移的研究](https://arxiv.org/abs/2603.20799) · [关于不完美验证器的研究](https://arxiv.org/abs/2510.00915)
### 写得更久，就会多答对吗
- 可验证奖励 RLVR：数学、代码、逻辑 ~20
- 结果奖励（ORM）vs 过程奖励（PRM）~15
- 终局奖励如何影响可见的中间步骤 ~15
- 测试时计算扩展与选答案的限制 ~15
- 思维链（CoT）的长度与质量
- 自我验证、回溯、改对与改错的频率
- 「Aha moment」与 DeepSeek-R1-Zero ~20
- RL 到底是提升能力还是只是采样效率？争论（pass@k 分析）~20
### 从 R1-Zero 到 R1，哪一步用了示范
- R1-Zero 从预训练基座直接做强化学习 ~20
- 规则奖励：准确率奖励 + 格式奖励
- 冷启动数据与可读性问题
- 多阶段：冷启动 SFT → 推理 RL → 拒绝采样 SFT → 全场景 RL ~25
- 语言混杂问题与语言一致性奖励
- 蒸馏到小模型 vs 直接在小模型上 RL ~15
- 过程奖励与蒙特卡洛树搜索的尝试和困难 ~15
- 同期工作：Kimi k1.5、QwQ、o1、Gemini Thinking
### 先验收负责判卷的程序
- 数据：可验证、难度适中、去污染 ~15
- 题目难度筛选与课程
- 错误判分、过宽格式和测试样例硬编码
- 代码执行沙箱作为奖励环境 ~15
- 数学答案验证：符号等价判断
- 长思维链的上下文长度扩展
- 控制思考长度：预算强制、Length 惩罚 ~15
- 过度思考（overthinking）与自适应推理
- 混合思考模式（Thinking / Non-thinking）~12
- 推理能力的迁移：到非可验证任务
- 开放问题：可验证域之外如何给奖励

## 8.7 奖励模型与过程监督 {pace=12}
> goal: 在一份算式里分清总分正确、每步正确与续写后答对的概率，知道怎样验收一位评卷员。
> lab: 训练结果评卷员和两位过程评卷员，比较蒙特卡洛续写与逐笔标注。共用每题 32 份候选，分别统计挑对合计和全对的次数。
> verified: 2026-12-19
> src: [InstructGPT](https://arxiv.org/abs/2203.02155) · [ArmoRM](https://arxiv.org/abs/2406.12845) · [奖励模型集成研究](https://arxiv.org/abs/2312.09244) · [RewardBench](https://arxiv.org/abs/2403.13787) · [RewardBench 2](https://arxiv.org/abs/2506.01937) · [GenRM](https://arxiv.org/abs/2408.15240) · [长度控制评测](https://arxiv.org/abs/2404.04475) · [Let’s Verify Step by Step](https://arxiv.org/abs/2305.20050) · [PRM800K 数据说明](https://github.com/openai/prm800k) · [ProcessBench](https://arxiv.org/abs/2412.06559) · [Math-Shepherd](https://arxiv.org/abs/2312.08935) · [Free Process Rewards](https://arxiv.org/abs/2412.01981) · [GenPRM](https://arxiv.org/abs/2504.00891) · [ThinkPRM](https://arxiv.org/abs/2504.16828) · [过程模型开发研究](https://arxiv.org/abs/2501.07301) · [2026 年一项算术实验](https://arxiv.org/abs/2605.02909) · [Self-Refine](https://arxiv.org/abs/2303.17651) · [关于内在自纠的实验](https://arxiv.org/abs/2310.01798) · [自一致性](https://arxiv.org/abs/2203.11171) · [TTRL](https://arxiv.org/abs/2504.16084) · [2026 年的多奖励实验](https://arxiv.org/abs/2605.22620)
### 怎样教一位模型比较回答
- 标量奖励模型的结构与训练 ~12
- 奖励模型的缩放与数据质量
- 多维奖励：有用性、无害性、真实性
- 奖励模型集成与不确定性估计
- RewardBench 与 RM 评测 ~12
- 生成式奖励模型：用 LLM 做判官并生成理由 ~15
- 奖励模型的偏差：长度、格式、风格
- 规则奖励 vs 模型奖励
- 稀疏奖励与密集奖励
### 写到一半，能知道哪一步错了吗
- Let's Verify Step by Step：PRM800K ~15
- 过程 vs 结果监督的对比
- Math-Shepherd 的蒙特卡洛续写估计与逐步核算 ~20
- 隐式 PRM
- 步骤切分的粒度
- PRM 在 best-of-n 与树搜索中的使用
- 生成式 PRM 与「先思考再判分」
- PRM 的局限：标注成本与 reward hacking
### 没有标准答案，靠哪些证据复查
- 可验证性的分层：硬验证、软验证
- LLM-as-a-verifier
- 自我批评与自我修正（self-refine）的局限 ~12
- 单元测试 / 形式化证明器作为强验证器 ~15
- 一致性（多数投票）作为弱监督信号
- TTRL 的多数票奖励、熵和自我强化的风险

## 8.8 合成数据与蒸馏 {pace=12}
> goal: 从八句示范扩充问法，实测合成教材对不同任务的影响，再按能拿到的教师信号选择蒸馏方法。
> lab: 用本地模型生成改写，筛选后由程序配出一万道练习。四组微调查验 2500 道留出题，对比选择操作与交付答案两项成绩。
> verified: 2026-12-19
> src: [Self-Instruct](https://arxiv.org/abs/2212.10560) · [Qwen2.5-0.5B-Instruct 的 Q4_K_M 版本](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/9217f5db79a29953eb74d5343926648285ec7e67) · [Evol-Instruct](https://arxiv.org/abs/2304.12244) · [指令回译](https://arxiv.org/abs/2308.06259) · [PersonaHub](https://arxiv.org/abs/2406.20094) · [Textbooks Are All You Need](https://arxiv.org/abs/2306.11644) · [Phi-3 技术报告](https://arxiv.org/abs/2404.14219) · [Magicoder 的 OSS-Instruct](https://arxiv.org/abs/2312.02120) · [MetaMath](https://arxiv.org/abs/2309.12284) · [NuminaMath-CoT 数据卡](https://huggingface.co/datasets/project-numina/NuminaMath-CoT) · [DeepSeek-Prover](https://arxiv.org/abs/2405.14333) · [DeepSeek-R1 初版报告](https://arxiv.org/pdf/2501.12948v1) · [OpenAI 对 o1 的说明](https://openai.com/index/learning-to-reason-with-llms/) · [STaR](https://arxiv.org/abs/2203.14465) · [ReST](https://arxiv.org/abs/2308.08998) · [SPIN](https://arxiv.org/abs/2401.01335) · [llama.cpp b13368](https://github.com/ggml-org/llama.cpp/releases/tag/b13368) · [模型坍缩研究](https://www.nature.com/articles/s41586-024-07566-y) · [保留并积累数据的研究](https://arxiv.org/abs/2404.01413) · [OpenAI 商业服务协议](https://openai.com/policies/services-agreement/) · [经典蒸馏工作](https://arxiv.org/abs/1503.02531) · [GKD](https://arxiv.org/abs/2306.13649) · [2026 年一项受控研究](https://arxiv.org/abs/2610.09639) · [随机教师干预研究](https://arxiv.org/abs/2610.10878) · [Zephyr](https://arxiv.org/abs/2310.16944) · [2026 年的负例来源研究](https://arxiv.org/abs/2609.38987) · [s1](https://arxiv.org/abs/2501.19393) · [LIMO](https://arxiv.org/abs/2502.03387) · [OpenThoughts](https://arxiv.org/abs/2506.04178)
### 从八句种子到一万道练习
- Self-Instruct：从种子任务扩展 ~12
- Evol-Instruct：深度 / 广度演化 ~12
- 从文档反向生成问答（backtranslation）
- 角色驱动与 persona 多样性（PersonaHub）~12
- 教科书式数据：Phi 路线
- 代码合成：OSS-Instruct、Magicoder
- 数学合成：MetaMath、NuminaMath、DeepSeek-Prover
- 推理示范蒸馏与来源边界，比较 R1 报告和 o1 展示内容 ~15
- 拒绝筛选与 best-of-N 过滤 ~12
- 自我博弈与自我改进：STaR、ReST、Self-Play ~15
- 多智能体合成对话
- 工具使用 / Agent 轨迹合成
### 新教材让谁进步，又让谁退步
- 多样性与覆盖的度量
- 合成数据的去重与去污染
- 教师模型的偏见与错误传递
- 模型坍缩（model collapse）：递归训练的退化 ~15
- 混入原稿与真实数据的比例
- 许可证问题：用商业模型输出训练的条款
- 评估合成数据价值：消融
### 老师能把哪些信息教给学生
- 黑盒蒸馏：只用文本输出 SFT
- 白盒蒸馏：logits 与 KL
- 在线策略蒸馏（On-policy Distillation）~15
- 偏好蒸馏
- 推理蒸馏的数据规模与效果（s1、LIMO、OpenThoughts）~15
- 蒸馏的天花板：学生能否超越老师

## 8.9 能力定向后训练 {pace=12}
> goal: 从一句省略了书名的追问，到正确填写版次和数量，再到跨页核对来源。分别练习对话、调用与专项任务的验收。
> lab: 构造 144 条英文调用，微调 SmolLM2 的八行输出。用 BFCL V4 Simple Python 的 99 道数值参数题和自编换序卷对照按位置抄数的规则。
> verified: 2026-12-20
> src: [Transformers 的模板说明](https://huggingface.co/docs/transformers/chat_templating) · [指令层级研究](https://arxiv.org/abs/2404.13208) · [RoleLLM](https://arxiv.org/abs/2310.00746) · [XSTest](https://arxiv.org/abs/2308.01263) · [多语言指令微调研究](https://arxiv.org/abs/2401.01854) · [工具模板说明](https://huggingface.co/docs/transformers/chat_extras) · [Toolformer](https://arxiv.org/abs/2302.04761) · [ReAct](https://arxiv.org/abs/2210.03629) · [Search-R1](https://arxiv.org/abs/2503.09516) · [UI-TARS](https://arxiv.org/abs/2501.12326) · [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) · [BFCL V4](https://gorilla.cs.berkeley.edu/leaderboard) · [Simple Python 题集与候选答案](https://github.com/ShishirPatil/gorilla/tree/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/data) · [τ-bench](https://arxiv.org/abs/2406.12045) · [τ²-bench](https://arxiv.org/abs/2506.07982) · [TRACE](https://arxiv.org/abs/2607.13988) · [另一项工具调用研究](https://arxiv.org/abs/2604.27233) · [Lost in the Middle](https://arxiv.org/abs/2307.03172) · [LongBench](https://arxiv.org/abs/2308.14508) · [IFEval](https://arxiv.org/abs/2311.07911) · [SWE-bench](https://arxiv.org/abs/2310.06770) · [SWE-agent](https://arxiv.org/abs/2405.15793) · [NIST 生成式人工智能风险管理指南](https://www.nist.gov/publications/artificial-intelligence-risk-management-framework-generative-artificial-intelligence) · [从人工反馈学习摘要](https://arxiv.org/abs/2009.01325)
### 追问里省掉了哪些条件
- 系统提示词与指令层级 ~12
- 角色扮演与人设一致性
- 拒答策略与过度拒答（over-refusal）
- 多轮对话上下文管理
- 多语言后训练与跨语言迁移
- 简洁 vs 详尽：长度控制
- 诚实性：承认不知道 ~12
### 把数字填进正确的字段
- 函数调用数据格式与训练 ~15
- ReAct 轨迹数据
- 多步工具使用与错误恢复
- 代码解释器与执行反馈训练
- 浏览 / 搜索 Agent 的 RL ~15
- 计算机使用（Computer Use）与 GUI Agent 训练
- 工具使用的评测：BFCL、τ-bench
- 多轮 Agentic RL 与信用分配 ~15
### 从三份版本资料里找两笔数字
- 长上下文后训练数据：长文问答、多文档
- 指令跟随与格式约束（IFEval）训练 ~12
- 代码后训练：SWE-bench 风格轨迹、单测反馈
- 数学与科学后训练
- 医疗 / 法律 / 金融等领域适配与风险
- 翻译与摘要等经典任务的后训练

## 8.10 后训练工程与评估闭环 {pace=11}
> goal: 从每次命中的单号复原微调前后的变化，分别检查错误提交与无谓拦截，判断下一笔训练预算花在哪里。
> lab: 从真实微调记录重建四组试验台账，检查 60 张新单的五种写法。给一次失败写出可复现的诊断、修复假设和复核条件。
> verified: 2026-12-20
> src: [InstructGPT](https://arxiv.org/abs/2203.02155) · [奖励过度优化研究](https://arxiv.org/abs/2210.10760) · [2026 年的验证误差实验](https://arxiv.org/abs/2605.02909) · [对话模板文档](https://huggingface.co/docs/transformers/chat_templating_writing) · [Zephyr](https://arxiv.org/abs/2310.16944) · [Tülu 3](https://arxiv.org/abs/2411.15124) · [Open Instruct 仓库](https://github.com/allenai/open-instruct) · [OLMo 2 技术报告](https://arxiv.org/pdf/2501.00656) · [2026 年关于离策略与在策略学习的综述](https://arxiv.org/abs/2604.07941) · [推理时工具复核研究](https://arxiv.org/abs/2604.27233) · [多轮信用分配研究](https://arxiv.org/abs/2607.13988)
### 把改对与改错的单号找出来
- 后训练 pipeline 的标准阶段与产出物
- 数据版本管理与血缘
- 评测集的选择：能力、安全、回归 ~12
- 内部 vs 公开评测的权衡
- 迭代节奏：数据飞轮
- 人类反馈收集与标注平台
- 在线 A/B 与用户反馈信号
### 从失败的请求定位原因
- SFT 后能力下降：数据冲突 / 学习率 / 遗忘
- RL 后输出变长、变啰嗦
- 奖励上升但真实质量下降
- 格式崩坏与重复生成
- 安全回归与过度拒答
- 训练–推理模板不一致
### 下一笔预算花在哪里
- SFT / DPO / RL 的成本与收益矩阵 ~12
- 小团队如何在人工审查、示范和环境执行之间分配预算
- 开源后训练配方，Tülu 3、OLMo 2 Instruct 和 Zephyr ~15
- 后训练的研究前沿清单
