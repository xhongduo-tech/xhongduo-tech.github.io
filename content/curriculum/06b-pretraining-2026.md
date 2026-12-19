---
part: 6
title: 预训练
subtitle: 数据、目标、缩放、稳定性与评估 —— 把一个 base model 从零训到可用
---
## 6.10 2026 预训练与中期训练配方 {pace=13}
> goal: 拆开训练报告中的优化器、精度、数据和阶段，明确哪些数字可复算，哪些效果需要对照。
> lab: 实训 99,161,088 参数解码器，对照 AdamW 与 Muon，在末段分开改变标注质量和学习率，统计新旧减法题的表现。
> verified: 2026-12-19
> src: [PyTorch 的 Muon 实现](https://github.com/pytorch/pytorch/blob/v2.16.0/torch/optim/_muon.py) · [Moonlight 的论文式 4](https://arxiv.org/abs/2502.16982) · [DeepSeek-V4 报告](https://arxiv.org/abs/2606.19348) · [Kimi K2 报告第 2 节](https://arxiv.org/abs/2507.20534) · [Nemotron 3 Super 的预训练配置](https://docs.nvidia.com/nemotron/nightly/nemotron/super3/pretrain.html) · [2026 年的分头实验](https://arxiv.org/abs/2610.24938) · [另一项预印本](https://arxiv.org/abs/2612.08388) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [MXFP8 说明](https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training/) · [NVFP4 格式介绍](https://developer.nvidia.com/nvfp4) · [同一模型的 BF16 版本](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16) · [NVIDIA 的 JAX 训练实例](https://developer.nvidia.com/blog/train-models-faster-with-jax-and-maxtext-using-nvfp4-on-nvidia-blackwell) · [Kimi K2 Thinking 模型卡](https://huggingface.co/moonshotai/Kimi-K2-Thinking) · [2026 年的一组 NVFP4 对照](https://arxiv.org/abs/2610.24343) · [V4.1-Flash 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [公开介绍](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) · [Olmo 3 的中期数据表](https://arxiv.org/abs/2512.13961) · [RegMix](https://arxiv.org/abs/2407.01492) · [分布衔接研究](https://arxiv.org/abs/2510.14865) · [Llama 3 报告](https://arxiv.org/abs/2407.21783) · [DeepSeek-V3.2 的报告](https://arxiv.org/abs/2512.02556) · [2026 年的一项开放中期训练实验](https://arxiv.org/abs/2610.22019) · [Kimi K2.5 模型卡](https://huggingface.co/moonshotai/Kimi-K2.5) · [Qwen3.5-Omni 报告](https://arxiv.org/abs/2604.15804) · [Llama 4 官方模型卡](https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md) · [2026 年的 Tuna-2](https://arxiv.org/abs/2604.24763) · [训练仓库](https://github.com/allenai/OLMo-core)
### 同一个步长，换成 Muon 会怎样
- Muon 的近似正交化、Newton–Schulz 迭代和理想目标
- Moonlight 的权重衰减和按形状调整 RMS
- 更新量级对齐与学习率复验
- Moonlight 缩放实验中约两倍计算效率的适用范围
- 注意力原始分数增长与 MLA 推理中的归一化限制
- 按头监测峰值，更新权重后执行 QK-Clip
- QK-Clip 在 MLA 中的细节：只缩放各头独有的分量，共享的 RoPE 键分量保持不变
- Kimi K2 的参数规模、训练量和尖峰记录
- 2026 年报告中的 Muon 与 AdamW 使用范围
- 逐头正交化的区别和小块数值风险
- 隐藏矩阵与嵌入、输出头和归一化的优化器分组
- 分布式 Muon 的矩阵分片和通信取舍
- 批量、学习率调度和权重衰减怎样相互影响
### 用四位刻度，哪些小信号会消失
- BF16、FP8、MXFP8 的刻度粒度
- NVFP4：4 位浮点 + 16 元素块的 FP8 缩放 + 张量级二级缩放
- Nemotron 3 Super 约 25T 个片段的 NVFP4 训练实例
- 保留高精度的敏感运算
- 随机舍入与 Hadamard 变换的不同作用
- Kimi K2 Thinking 后训练阶段的 INT4 量化感知训练
- 核对训练与推理的数值规则
- 低精度与 BF16 基线的损失及任务对照
### 几十万亿个片段，究竟读了什么
- DeepSeek-V4 的 32T、33T 和 V4.1-Flash 的 45T
- 训练量与总参数、激活参数的不同分母
- 权重、训练资料与复现条件的披露范围
- 合成数据的改写、问答、核算过程与仓库任务
- 数据课程：质量分层，后期提高高质量与推理数据占比
- 多语言与低资源语言的配比
- 去重、去污染、PII 清洗的流水线在报告里被披露到什么程度
- 数据混合比例搜索：用小模型 + 回归预测最优配比
### 最后十步换教材，还是放慢速度
- 中期训练的位置和目标
- 与持续预训练、退火的区别与边界
- 训练份额的分母与 DeepSeek-V3 长文扩展实例
- 典型数据：推理链、代码与仓库级任务、工具调用轨迹、长文档
- 退火与教材质量的四组对照
- 检查点平均 / 模型汤：对退火阶段的多个检查点取平均
- 以退火实验做数据消融：廉价地测试一个数据源的价值
- 不同报告中的长度阶段、位置编码调整与复测
- 预热索引器再引入稀疏注意力
- 预先学习工具调用与智能体轨迹
- 从文本到图文、音频的持续训练
- 对比中期训练前后及后续强化学习的可塑性
### 把封面放进同一段提问
- 图像、视频、声音与文字的早期融合
- 直接图像块嵌入与独立视觉编码器
- 联合训练与适配器的表示瓶颈
- 多模态预训练的数据配比与模态间干扰
- 评测：多模态预训练是否损害纯文本能力
### 从公开配方到八张减法成绩单
- 读报告的五问：用了什么数据、什么架构、什么优化器、什么精度、花了多少算力
- Olmo 3 的公开训练材料与阶段检查点
- 并排核对 2025 至 2026 年的公开训练配方
- 区分"被披露"与"被验证"：自报指标不等于可复现
- 把报告变成可执行的清单：从报告提炼自己的实验计划

## 6.11 2026 模型图谱：谁在做什么 {pace=9}
> goal: 对 2025–2026 年主要模型家族建立一张"谁发布了什么、技术特点是什么、开放程度如何"的心智地图，并知道去哪里核对最新版本。
> lab: 做一张表：10 个模型家族 × （总参 / 激活参数 / 上下文 / 注意力路线 / 是否开放权重 / 一手资料链接），每格都注明来源与日期。
> verified: 2026-12-07
> src: AI Model Timeline（2019 起的发布时间线） · Reading Open-Weight Recipes: A Lab-by-Lab Atlas of 2025–26 Model Reports · 各厂商模型卡与技术报告
### 方法论：怎么读"模型图谱"
- 型号命名在变：同一家族常有 Pro / Flash / Mini 等多个尺寸与推理模式
- 闭源模型只能比较能力与价格，开放模型才能比较架构与配方
- 名称、日期、数字多源自第三方整理，使用前回到一手来源核对
- 发布节奏：主要实验室约每 2–4 个月一次大版本，小版本更频繁
### 闭源前沿家族（只能读系统卡）
- OpenAI：GPT-5 之后的 GPT-6 代际与多个尺寸 / 推理档位
- Anthropic：Claude 5 代际（Opus / Sonnet 与更大的预览档），强调 agent 与长程任务
- Google DeepMind：Gemini 4 代际（按尺寸分档），Genie 4 世界模型
- xAI、Meta（Muse 系列等）与 Microsoft（MAI 系列）的自研前沿模型
- 闭源模型的共同点：推理时可调"思考强度"，并提供长上下文与工具使用
- 价格与速度作为产品维度：每百万 token 价格、首 token 延迟、吞吐
### 开放权重家族
- DeepSeek：V3.2（引入 DSA）→ V4（CSA / HCA / mHC / Muon，百万上下文）→ V4.1
- Moonshot Kimi：K2 → K2.5 → K2.6 → K3（KDA 混合，约 2.8T 总参）
- 阿里 Qwen：Qwen3 → Qwen3.5（原生多模态）→ Qwen3.8（Gated DeltaNet 混合，约 2.4T 总参）
- 智谱 GLM：GLM-5 系列（采用 DSA，强调 agent 与长程工程任务）
- MiniMax：M2.x → M3（稀疏注意力，原生多模态）
- 小米 MiMo、阶跃 Step、蚂蚁 Ling / Ring 系列：各自的混合注意力与 RL 路线
- NVIDIA Nemotron 3 / 3.5：Mamba-Transformer 混合 MoE + NVFP4 预训练，开放数据与配方
- Mistral：Large / Medium / Ministral 系列，稠密与 MoE 并存
- Google Gemma 4：稠密与 MoE 并存的开放小中型模型
- Thinking Machines（Inkling）、AI2（Olmo 3）：不同风格的开放尝试
- 多家实验室共享的"配方"：MoE + 混合注意力 + Muon + 中期训练 + 大规模 RL
### 趋势性观察
- 开源与闭源的差距：主要集中在最长程的 agent 任务与最前沿的推理，而不是单轮问答
- 参数规模：总参进入万亿级，但激活参数仍在百亿级
- 评测与产品的脱节：基准分数相近的模型在真实工作流里体验可能差别很大
- 模型"停服"风险：产品级模型会下线（如 Sora），依赖单一闭源模型要有迁移预案
