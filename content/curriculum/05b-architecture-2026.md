---
part: 5
title: Transformer 架构精讲
subtitle: 每个张量的 shape、每个模块的动机、每个变体的取舍 —— 到能手写一个 GPT 为止
---
## 5.10 2026 架构全景：稀疏、线性与混合注意力 {pace=13}
> goal: 读懂不同模型逐层保留的记录，区分权重、历史缓存、临时计算和测试覆盖范围。
> verified: 2026-12-19
> src: [V4 报告](https://arxiv.org/abs/2606.19348) · [V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) · [V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) · [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3) · [Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) · [Gemma 4](https://huggingface.co/google/gemma-4-31B-it) · [Mistral Medium 3.5](https://docs.mistral.ai/resources/cookbooks/third_party-microsoft-mistral-medium-3-5) · [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) · [GLM-5](https://huggingface.co/docs/transformers/en/model_doc/glm_moe_dsa) · [MiniMax M3](https://huggingface.co/MiniMaxAI/MiniMax-M3) · [RULER](https://arxiv.org/abs/2404.06654) · [NoLiMa](https://arxiv.org/abs/2502.05167) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [Kimi Linear](https://arxiv.org/abs/2510.26692) · [Ling 3.1 Flash](https://huggingface.co/inclusionAI/Ling-3.1-flash-1019) · [Ling 2.6 Flash](https://huggingface.co/inclusionAI/Ling-2.6-flash-base) · [Nemotron 3 Super](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-Base-BF16) · [混合模型前缀复用](https://arxiv.org/abs/2609.33477) · [线性注意力对照](https://arxiv.org/abs/2607.07953) · [MiMo-V2.5](https://huggingface.co/XiaomiMiMo/MiMo-V2.5) · [Inkling](https://huggingface.co/blog/thinkingmachines-inkling) · [局部层与 NoPE](https://arxiv.org/abs/2609.38109) · [窗口与保留位](https://arxiv.org/abs/2608.28444) · [StreamingLLM](https://arxiv.org/abs/2309.17453) · [Engram](https://arxiv.org/abs/2601.07372) · [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) · [mHC](https://arxiv.org/abs/2512.24880) · [超连接实验](https://arxiv.org/abs/2611.05984) · [V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [MoE 均衡](https://arxiv.org/abs/2408.15664) · [分块缩放](https://docs.nvidia.com/cudnn/operations/BlockScaling/) · [Gemma 4 实现](https://github.com/huggingface/transformers/blob/v5.23.0/src/transformers/models/gemma4/modeling_gemma4.py) · [Gated DeltaNet 实现](https://github.com/huggingface/transformers/blob/v5.23.0/src/transformers/models/qwen3_5_moe/modeling_qwen3_5_moe.py)
> lab: 用三份固定版本配置计算 128K 和 1M 预算，标出超出配置的假设。再固定头宽和层数，比较解码时每步要读取多少历史。
### 从模型卡判断哪些数字能比较
- 稀疏 MoE 与稠密模型的分工，Gemma 4 的两条路线
- 三款大模型的激活比例如何计算，为什么不能推广到所有尺寸
- 规模刻度：Kimi K3 约 2.8T 总参 / 104B 激活，Qwen3.8 约 2.4T / 95B，DeepSeek-V4-Pro 约 1.6T / 49B
- 稠密模型并未消失：仍有稠密旗舰与小模型（如 Mistral Medium 3.5 的稠密路线）
- 从 128K 到 1M 的缓存、训练数据和验证条件
- 架构分化的四个轴：注意力（省 KV）、FFN（稀疏与记忆）、残差（连接方式）、训练目标（MTP 等）
- 如何读 config.json：从层数、头数、KV 头数、专家数、激活专家数推出缓存与算力
- 总参数与激活参数各能解释多少内存和计算开销
### 先选候选，再读少量旧记录
- 稀疏注意力的核心问题：如何以低成本找出该读哪些 token
- DeepSeek Sparse Attention（DSA）：lightning indexer 打分 + top-k 选择（V3.2 引入）
- Lightning indexer 的结构：少量小头、低精度（FP8）计算、O(L²) 但常数极小
- DSA 的"改造式落地"：从稠密注意力开始，单独训练索引器后再引入稀疏读取
- GLM-5 系列采用 DSA：相似方法下的参数差异
- DeepSeek-V4 的 CSA（压缩稀疏注意力）：先按块压缩 KV，再在压缩后的 KV 上做 top-k 选择
- DeepSeek-V4 的 HCA（重压缩注意力）：更大的压缩比，保留全局粗粒度视野
- CSA 与 HCA 交错堆叠、再叠加滑动窗口分支：局部精读 + 稀疏检索 + 全局粗读
- DeepSeek-V4 的缓存比例为什么有约 2%、7% 和 10% 三种说法
- V4 的 KV 存储精度：大部分 FP8，RoPE 维度保持 BF16；indexer 使用 FP4
- MiniMax M3 回到稀疏注意力路线（MSA）：线性混合并非唯一答案
- 稀疏注意力的评估陷阱：RULER / 大海捞针好看，多跳聚合与真实长任务才见真章
### 反复改写一张表，哪些层还要保留历史
- 为什么线性注意力会回潮：KV 缓存变成固定大小的状态，decode 成本与长度无关
- Gated DeltaNet 回顾：delta 规则的状态更新 + 门控衰减
- Qwen 系列的 3:1 混合：每 3 层 Gated DeltaNet 配 1 层带门控的全注意力
- Kimi Delta Attention（KDA）：更细粒度（按通道）的门控 delta 规则
- Kimi K3 的 KDA 与全注意力层，末层配置和 1M 上下文
- Ling 系列的更激进比例（约 7:1 的 KDA 与 MLA）
- Nemotron 系列：Mamba-2 为主、仅少量注意力层的混合 MoE
- 检验混合模型的长程召回，给全局层做消融
- 混合模型的工程代价：前缀缓存要保存"状态快照"而非 KV 块，推理引擎要重新设计
- 状态快照粒度的取舍：保存间隔越密越省重算、越耗显存
- 线性层的算子：chunkwise 并行训练与 recurrent 推理的双形态
- 训练时线性层的数值稳定性：门控范围、状态精度（通常需更高精度累加）
### 在最近一段和完整历史之间安排层数
- 滑动窗口注意力（SWA）与全局层按固定比例交错
- 比较 Gemma、MiMo、Inkling 的局部层安排，再试一次 3:1 配比
- NoPE 全局层如何保留顺序线索，和部分旋转有何区别
- 窗口大小的选择：512 / 1024 / 4096 的缓存与质量折中
- SWA 的缓存上界：只缓存最近 W 个 token，可预先估算每请求显存
- 滑窗 + 少量 sink token：为何要保留起始 token
- 三条路线的对比表：KV 随长度的增长率、召回能力、工程复杂度
- 根据召回、预算与后端支持设计选型试验
### 查表、混合残差和选择专家
- DeepSeek Engram：以哈希 n-gram 查表实现"条件记忆"，为稀疏性增加第二个轴（计算 vs 记忆）
- n-gram embedding 表放在主机内存：用便宜的内存换参数量，推理时异步预取
- Qwen3.8-Flash 系列的 n-gram embedding 设计（以官方配置为准）
- mHC（流形约束超连接）：把残差流拓宽为多路，并约束混合矩阵保持稳定
- 加宽残差通路和增加层数各要付什么代价
- mHC 的约束：双随机矩阵（Sinkhorn 投影），混合的稳定性与信息丢失
- 因果编码器–解码器（V4.1-Flash 一类的设计）：解码器的全局键值来自哪里
- 多 token 预测（MTP）的现状：既是训练信号，也是推测解码的草稿头
- 用路由偏置做负载均衡，核对还有哪些辅助目标
- 细粒度专家 + 共享专家：64、256、384 及更多专家的计数口径
- 专家并行与路由：为何 top-k 小、专家多会改变通信形态（见 7.10）
- 量化感知的架构设计：为 NVFP4 / MXFP4 预留的维度对齐与缩放块
### 给十几万格和一百万格各列一张预算表
- 公式回顾：MHA / GQA / MLA 每 token 每层 KV 字节数
- 线性混合模型的缓存公式：固定状态大小 + 少量全注意力层的 KV
- 稀疏注意力的算力公式：O(L·k) 与 indexer 的 O(L²) 小常数项
- 1M 上下文的显存账：单请求 KV 在 FP8 / FP4 下各占多少
- 固定四层单头，画出三条路线每步读取的历史字节数
