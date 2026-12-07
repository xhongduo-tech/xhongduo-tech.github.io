---
part: 6
title: 预训练
subtitle: 数据、目标、缩放、稳定性与评估 —— 把一个 base model 从零训到可用
---
## 6.10 2026 预训练与中期训练配方 {pace=13}
> goal: 能复述 2026 年前沿开源预训练的"标准配方"（Muon、低精度、30T+ token、中期训练、原生多模态），并说明每一项相对 2024 年做法的变化与动机。
> lab: 在一个 100M 规模的小模型上，对比 AdamW 与 Muon（含权重衰减与 update-RMS 对齐），再加入"最后 10% 步数的 LR 退火 + 高质量数据"的中期训练阶段，记录 loss 与下游评测的差异。
> verified: 2026-12-07
> src: [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) · [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534) · Reading Open-Weight Recipes, Part 2: What 2025–26 Model Reports Disclose About Midtraining · Olmo 3 技术报告 · DeepSeek-V4 技术报告
### 优化器：Muon 接班 AdamW
- Muon 的核心：对动量矩阵做 Newton–Schulz 迭代，取最近的半正交矩阵作为更新方向
- Moonlight 的两个关键修正：加入权重衰减；按 0.2·√max(A,B) 对齐 update 的 RMS 与 AdamW
- 对齐 RMS 的收益：可以直接复用 AdamW 的超参，无需重新调
- 缩放定律结果：在计算最优设置下，Muon 约需 AdamW 一半的训练 FLOPs（Moonlight 报告约 2× 效率）
- Muon 的不稳定性：注意力 logit 爆炸，在 MLA 上无法使用 QK-Norm
- MuonClip 与 QK-Clip：每个头的 max-logit 超过阈值 τ 时，按头缩放 Wq / Wk，训练稳定后自动不再触发
- QK-Clip 在 MLA 中的细节：只缩放各头独有的分量，共享的 RoPE 键分量保持不变
- Kimi K2：1T 总参 / 32B 激活、15.5T token，使用 MuonClip 完成无 loss spike 训练
- 2026 年的采用面：被调研的 13 家实验室里已有 8 家采用 Muon 或其变体
- 逐头 Muon（per-head Muon）：对注意力投影按头做正交化，减少头间干扰
- Muon 只用于 2D 隐藏层矩阵，embedding / 输出头 / 归一化参数仍用 AdamW
- 分布式 Muon：需要对分片后的矩阵聚合再正交化，通信与内存的最优实现
- Muon 与学习率调度、批大小、权重衰减的交互：新的超参敏感面
### 低精度预训练
- 精度路线：BF16 → FP8（DeepSeek-V3）→ MXFP8 → NVFP4
- NVFP4：4 位浮点 + 16 元素块的 FP8 缩放 + 张量级二级缩放
- Nemotron 3 系列用 NVFP4 预训练到约 20–25T token，是公开的大规模 4 位预训练案例
- 低精度训练的保护层：少数敏感层（如首尾层、注意力输出）保留高精度
- 随机舍入与 Hadamard 变换：让梯度量化更无偏
- 量化感知训练（QAT）：Kimi K2 Thinking 起，专家权重以 INT4 / MXFP4 原生训练与发布
- 训练精度与推理精度对齐的好处：避免训练后量化的精度回退
- 低精度的评估方法：对照 BF16 基线看 loss 差，而不只看下游基准
### 数据规模与披露
- 2026 年前沿开源的预训练 token：多在 30T–50T（如 DeepSeek-V4 约 33T，V4.1-Flash 约 45T）
- 数据"过训练"比例：远超 Chinchilla 最优，为换取更小的推理成本
- 披露趋势：权重越开放，数据细节反而越少
- 合成数据占比上升：改写、问答化、推理链、代码仓库任务合成
- 数据课程：质量分层，后期提高高质量与推理数据占比
- 多语言与低资源语言的配比
- 去重、去污染、PII 清洗的流水线在报告里被披露到什么程度
- 数据混合比例搜索：用小模型 + 回归预测最优配比
### 中期训练（mid-training）
- 定义：在大规模预训练之后、后训练之前的"能力塑形阶段"
- 与持续预训练、退火的区别与边界
- 规模：从 DeepSeek-V3 约 0.8% 的 token 占比，到部分模型占总预算的三到四成
- 典型数据：推理链、代码与仓库级任务、工具调用轨迹、长文档
- 学习率衰减阶段（cooldown / anneal）：用高质量数据换取最大的单位 token 收益
- 检查点平均 / 模型汤：对退火阶段的多个检查点取平均
- 以退火实验做数据消融：廉价地测试一个数据源的价值
- 长上下文的分阶段扩展：4K → 32K → 128K → 1M，每阶段的 RoPE 基频与数据配比
- 把稀疏注意力等"架构改造"放进中期训练：先暖启动新模块，再继续训练
- 在 base 阶段注入 agent 数据：为后续 RL 提供可探索的行为先验
- 在中期训练加入视觉 / 音频：从文本模型扩展出多模态（约十万亿级 token 的案例）
- 中期训练的评估：看 RL 前后的"可塑性"，而不只看 base 的基准
### 原生多模态预训练
- 早期融合：文本、图像、视频、音频在同一 token 流里一起预训练
- 取消独立视觉编码器：以 patch 线性嵌入直接进入主干（部分 2026 模型）
- 原生多模态与"文本模型 + 适配器"的权衡：能力上限 vs 工程成本
- 多模态预训练的数据配比与模态间干扰
- 评测：多模态预训练是否损害纯文本能力
### 开放配方：如何读一份技术报告
- 读报告的五问：用了什么数据、什么架构、什么优化器、什么精度、花了多少算力
- Olmo 3：完整开放数据、代码、检查点与中期训练配方，适合复现学习
- 开放配方图谱：按实验室并排比较 2025–26 年的披露内容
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
