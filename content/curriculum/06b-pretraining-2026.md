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
> goal: 从型号、日期、服务说明和固定版本文件核对各家训练与部署声明，分清公开数字和仍需实测的能力。
> lab: 查验 13 个模型家族的规模、激活、注意力、许可与位置配置。再用同一批订单计算两条路径的交付成本。
> verified: 2026-12-19
> src: [DeepSeek 接口更新日志](https://api-docs.deepseek.com/updates/) · [V4 的两款权重](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) · [MAI Thinking 1 公告](https://microsoft.ai/news/introducing-mai-thinking-1/) · [Olmo 3 的 7B 基座](https://huggingface.co/allenai/Olmo-3-1025-7B) · [Qwen3.8 大版的模型卡](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) · [GPT‑6 系列公告](https://openai.com/index/gpt-6-astra/) · [GPT‑6.3 Astra](https://openai.com/index/introducing-gpt-6-3-astra/) · [GPT‑6.3 Astra 接口说明](https://developers.openai.com/api/docs/models/gpt-6.3-astra) · [Claude Sonnet 5](https://www.anthropic.com/news/claude-sonnet-5) · [Opus 5.5](https://www.anthropic.com/claude-opus-5-5) · [Fable 5.2 和 Mythos 5.2 说明](https://www.anthropic.com/claude-fable-and-mythos-5-2) · [Gemini 4 Neon](https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-4-neon/) · [Genie 4](https://deepmind.google/blog/genie-4-a-new-generation-of-world-simulation/) · [Grok 4.1 卡](https://data.x.ai/2025-11-17-grok-4-1-model-card.pdf) · [Grok 1.6T 训练材料摘要](https://media.x.ai/v1/website/public-summary-of-training-content-for-grok-1.6t-aeab7182.pdf) · [Muse 产品公告](https://about.fb.com/news/2026/09/introducing-muse-personal-ai-agent/) · [DeepSeek V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/README.md) · [DeepSeek-V4.1-Flash 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/raw/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json) · [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3/blob/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/README.md) · [Kimi-K3 配置](https://huggingface.co/moonshotai/Kimi-K3/raw/0352df43ab9ad7b90c37b473adbcdda2d4a7a66b/config.json) · [Qwen3.8 2.4T](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/blob/4f885e51d6bbfee5866446d56d3f96f336c39723/README.md) · [Qwen3.8-2.4T-A95B 配置](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B/raw/4f885e51d6bbfee5866446d56d3f96f336c39723/config.json) · [GLM-5](https://huggingface.co/zai-org/GLM-5/blob/c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2/README.md) · [GLM-5 配置](https://huggingface.co/zai-org/GLM-5/raw/c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2/config.json) · [MiniMax M3](https://huggingface.co/MiniMaxAI/MiniMax-M3/blob/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe/README.md) · [MiniMax-M3 配置](https://huggingface.co/MiniMaxAI/MiniMax-M3/raw/8f11016727d9e05be3ca12d45ce8ad88ccb2bafe/config.json) · [MiMo V2-Flash](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash/blob/7bcd25152243a37043045e8196144c8b65e11494/README.md) · [MiMo-V2-Flash 配置](https://huggingface.co/XiaomiMiMo/MiMo-V2-Flash/raw/7bcd25152243a37043045e8196144c8b65e11494/config.json) · [Step 3.5 Flash](https://huggingface.co/stepfun-ai/Step-3.5-Flash/blob/ab446a3de5e171ea341227e24bb1f090e1b771f7/README.md) · [Step-3.5-Flash 配置](https://huggingface.co/stepfun-ai/Step-3.5-Flash/raw/ab446a3de5e171ea341227e24bb1f090e1b771f7/config.json) · [Ling 3.0 Flash](https://huggingface.co/inclusionAI/Ling-3.0-flash/blob/fcc60a52b34c69c6271d0ac8a8cb0815020b6a43/README.md) · [Ling-3.0-flash 配置](https://huggingface.co/inclusionAI/Ling-3.0-flash/raw/fcc60a52b34c69c6271d0ac8a8cb0815020b6a43/config.json) · [Nemotron 3 Super](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/blob/2dc98e2afe4face0e4ce40972a915c45368bd34a/README.md) · [NVIDIA-Nemotron-3-Super-120B-A12B-BF16 配置](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16/raw/2dc98e2afe4face0e4ce40972a915c45368bd34a/config.json) · [Mistral Large 3](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512/blob/51330c9da67945183568346369a07be224e5e1b0/README.md) · [Mistral-Large-3-675B-Instruct-2512 配置](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512/raw/51330c9da67945183568346369a07be224e5e1b0/params.json) · [Gemma 4 26B A4B](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/README.md) · [gemma-4-26B-A4B-it 配置](https://huggingface.co/google/gemma-4-26B-A4B-it/raw/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json) · [Inkling](https://huggingface.co/thinkingmachines/Inkling/blob/828496eeae4c243ff1a22f7f28ff83694f2f7bc9/README.md) · [Inkling 配置](https://huggingface.co/thinkingmachines/Inkling/raw/828496eeae4c243ff1a22f7f28ff83694f2f7bc9/config.json) · [Olmo 3 7B](https://huggingface.co/allenai/Olmo-3-1025-7B/blob/a81bae42db3975be1671e27b9c9a56da1a9f980f/README.md) · [Olmo-3-1025-7B 配置](https://huggingface.co/allenai/Olmo-3-1025-7B/raw/a81bae42db3975be1671e27b9c9a56da1a9f980f/config.json) · [V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) · [V4](https://arxiv.org/abs/2606.19348) · [Kimi K2](https://arxiv.org/abs/2507.20534) · [K2.5](https://huggingface.co/moonshotai/Kimi-K2.5) · [K2.6](https://huggingface.co/moonshotai/Kimi-K2.6) · [月之暗面的研究日历](https://www.moonshot.ai/) · [2025-04-29 发布的 Qwen3](https://qwenlm.github.io/blog/qwen3/) · [Qwen3.5 的视觉语言权重](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) · [阿里云 2026-08-03 的 Max 公告](https://www.alibabacloud.com/en/press-room/alibaba-unveils-qwen3-8-max) · [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) · [智谱 2026-02-12 的 GLM-5 介绍](https://z.ai/blog/glm-5) · [后续 GLM-5.2 的试验设置](https://z.ai/blog/glm-5.2) · [MiniMax 于 2026-06-01 发布 M3](https://www.minimax.io/blog/minimax-m3) · [小米 2025-12-16 介绍的 MiMo-V2-Flash](https://mimo.xiaomi.com/mimo-v2-flash) · [阶跃 2026-02-12 更新的 Step 3.5 Flash 说明](https://static.stepfun.com/blog/step-3.5-flash/) · [Ring 2.6 的说明](https://huggingface.co/inclusionAI/Ring-2.6-1T) · [2026-10-15 的 Nemotron 3.5 Super VL](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16) · [2025-12-02 的发布记录](https://docs.mistral.ai/resources/release-notes/2025-12-02-mistral-large-3-and-ministral-3-release) · [系列介绍](https://mistral.ai/news/mistral-3/) · [2026-04-28 的 Medium 3.5](https://docs.mistral.ai/resources/release-notes/2026-04-28-mistral-medium-3-5-release) · [Google 在 2026-04-02 公布的 Gemma 4](https://blog.google/innovation-and-ai/technology/developers-tools/gemma-4/) · [Thinking Machines 在 2026-07-15 发布的 Inkling](https://thinkingmachines.ai/news/introducing-inkling/) · [Ai2 的 Olmo 3 报告，2025-12-15 首次提交、2026-04-14 修订](https://arxiv.org/abs/2512.13961) · [OpenAI 的接口退役表](https://developers.openai.com/api/docs/deprecations)
### 一个接口名能认出模型吗
- 型号、接口别名和推理档位的区别
- 调用权限、下载权重与复现训练各需要什么
- 固定仓库版本并读取真实文本配置
- 在更新日志里区分换代、后端更新与复测时机
### 读服务公告，算一张长单的费用
- OpenAI 的 GPT-6 系列与 6.3 Astra 的输入、输出、推理预算
- Claude Sonnet、Opus 和 Fable、Mythos 的产品差别
- Google Gemini 4 Neon 与 Genie 4 世界模型的不同任务
- Grok、Meta Muse 与 Microsoft MAI 的披露范围
- 在思考档位、工具、时限与费用约束下公平试用
- 每百万片段费用、长文门槛、首字等待和吞吐
### 十三份权重，哪份值得试装
- 十三份权重对照，DeepSeek 从 DSA、CSA 和 HCA 到 V4.1-Flash 的 CSA2
- Kimi K2、K2.5、K2.6 到 K3 的混合注意力与残差
- Qwen3、3.5 到 3.8 的多模态能力、门控 DeltaNet 和版本差异
- GLM-5 的稀疏注意力与多步工具评测条件
- MiniMax 从 M2 系列到 M3 的稀疏注意力和多模态训练
- MiMo、Step、Ling 与 Ring 的不同混合方式及异步强化学习
- Nemotron 3 与 3.5 的 Mamba 混合结构、NVFP4、开放数据与实际启动长度
- Mistral Large、Medium、Ministral 的稠密和混合专家版本
- Gemma 4 的稠密版、混合专家版与容量筛选
- Thinking Machines Inkling 与 Ai2 Olmo 3 公开的训练证据
- 怎样核实 MoE、混合注意力、Muon、中期训练与强化学习是否一起使用
### 答对八次，能交付几次
- 控制工具与材料再比较直接答题、长文查找和连续行动
- 总量、激活绝对量与激活比例
- 同分条件下按证据、时限和成本验收
- 从 Sora 接口的退役通知设计替代试验与回退
