---
part: 5
title: Transformer 架构精讲
subtitle: 每个张量的 shape、每个模块的动机、每个变体的取舍 —— 到能手写一个 GPT 为止
---
## 5.1 整体架构 {pace=12}
> goal: 画出译文生成时允许读取的两条路径。标出 GPT-2 每一步的形状与参数量，解释位置增多时哪些开销会随之改变。
> verified: 2026-12-19
> src: [Attention Is All You Need 第 3、4 节](https://arxiv.org/html/1706.03762v7) · [Ettin 配对实验](https://arxiv.org/abs/2507.11412) · [现代解码器实现导读](https://arxiv.org/abs/2612.01682) · [GPT-2 原始实现](https://github.com/openai/gpt-2/blob/master/src/model.py) · [本章 GPT-2 检查点](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) · [GPT-2 文档](https://huggingface.co/docs/transformers/model_doc/gpt2) · [Safetensors](https://huggingface.co/docs/safetensors/index) · [层归一化](https://arxiv.org/abs/1607.06450) · [归一化的位置](https://arxiv.org/abs/2002.04745) · [RMSNorm](https://arxiv.org/abs/1910.07467) · [门控前馈](https://arxiv.org/abs/2002.05202) · [LLaMA](https://arxiv.org/abs/2302.13971) · [Llama 配置](https://huggingface.co/docs/transformers/model_doc/llama) · [分组查询](https://arxiv.org/abs/2305.13245) · [规模法则](https://arxiv.org/abs/2001.08361) · [Chinchilla 附录 F](https://arxiv.org/abs/2203.15556) · [FlashAttention](https://arxiv.org/abs/2205.14135)
> lab: 手算两张书卡经过的双头解码器。再打开 GPT-2 的权重，核对 124M 个参数，检查只改最后一个词元时，哪些位置的输出会变。
### 写译文时，能看哪几行
- 《Attention Is All You Need》的问题设定：机器翻译
- 为什么抛弃循环：并行性与长程依赖路径长度
- 编码器–解码器架构总览
- 编码器层：自注意力 + FFN
- 解码器层：掩码自注意力 + 交叉注意力 + FFN
- 三种使用方式：Encoder-only、Decoder-only、Encoder-Decoder
- 生成助手为什么常用 Decoder-only，哪些任务适合编码器 ~15
- 数据流：token → embedding → N × Block → 输出头 → logits
- 张量形状速记：[B, T, D]、[B, H, T, d_h]
### 跟着一张书卡走完一个解码器块
- 嵌入层与词表矩阵
- 位置信息的注入
- 多头自注意力
- 逐位置前馈网络
- 残差连接
- 层归一化
- 输出投影与 softmax
- 权重共享（tied embeddings） ~12
- 超参数一览：d_model、n_layers、n_heads、d_ff、vocab、ctx
### GPT-2 的 124M 怎么数，长度翻倍会多算多少
- 注意力层参数量：4·d² ~12
- FFN 参数量：2·d·d_ff（或 3·d·d_ff）
- 每层参数量 ≈ 12·d²（标准结构） ~12
- 嵌入层参数量 V·d
- 总参数量公式与对 GPT-2 / LLaMA 的核对 ~15
- 前向 FLOPs ≈ 2·N·tokens ~15
- 训练 FLOPs ≈ 6·N·D 的推导 ~15
- 激活值显存估算
- 注意力计算量 O(T²·d) 与序列长度的关系 ~12

## 5.2 自注意力机制 {pace=14}
> goal: 手算一个位置的注意力输出，画出追加两行时的可见范围，用多头程序和梯度检验核对结果。
> verified: 2026-12-20
> src: [Attention Is All You Need，第 3.2、4 节](https://arxiv.org/html/1706.03762v7) · [PyTorch 2.16 之 SDPA](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html) · [多头接口](https://docs.pytorch.org/docs/2.16/generated/torch.nn.MultiheadAttention.html) · [FlexAttention](https://docs.pytorch.org/docs/2.16/nn.attention.flex_attention.html) · [前缀与文档掩码](https://pytorch.org/blog/flexattention/) · [注意力头的专门化](https://arxiv.org/abs/1905.09418) · [多头剪枝](https://arxiv.org/abs/1905.10650) · [归纳头](https://arxiv.org/abs/2209.11895) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [QKNorm](https://arxiv.org/abs/2010.04245) · [Qwen3 的实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py) · [StreamingLLM](https://arxiv.org/abs/2309.17453) · [权重与解释](https://arxiv.org/abs/1902.10186) · [同一编号的结束和补位](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/tokenizer_config.json)
> lab: 用两批书卡验证手写的多头因果自注意力。改动最后一张卡，检查其他样本和较早位置是否不变，再用 PyTorch 的 scaled_dot_product_attention 核对完整与增量输出。
### 从四个点积到一张新卡
- 查询（Q）、键（K）、值（V）的检索类比
- 为什么要三套投影矩阵 W_Q / W_K / W_V ~12
- 注意力公式 softmax(QK^T / √d_k)V 逐项拆解 ~15
- 缩放因子 √d_k 的方差推导 ~20
- softmax 作为软寻址：行归一化的含义
- 注意力矩阵的形状与含义 [T, T]
- 无 dropout 时，单头加权结果是可见 V 的凸组合
- 自注意力与交叉注意力的区别
- 无位置编码、无掩码时自注意力的置换等变性
- 对比分数平移与缩放：softmax 不变性、温度与熵
- 用不同的 Q、K 构造一个不对称的注意力打分矩阵
### 让每个位置只读当时可见的资料
- 因果掩码（causal mask）：下三角
- 填充掩码（padding mask）
- 掩码加到 logits 上的做法：-inf
- 全 -inf 行的数学未定义性与显式回退策略
- KV 缓存下的非方形掩码：按绝对位置对齐查询与键 ~15
- 用完整前向作基准，逐步比对增量解码的输出 ~20
- 前缀 LM 掩码（prefix-LM）
- 块稀疏与自定义掩码
- 训练时的并行性与「teacher forcing」
- 文档边界掩码（packing 时防止跨文档注意）~12
### 多头注意力怎样分工与合并
- 多头的动机：多个子空间同时关注不同关系
- 头维度 d_h = d_model / n_heads
- 拼接与输出投影 W_O
- reshape / transpose 的实现细节 ~12
- 不同头学到的模式：位置头、语法头、归纳头 ~15
- 头的冗余与剪枝研究
- 头数的选择与效果
- 多头注意力的 einsum 实现
### 手写自注意力并验证前向与梯度
- 单头注意力的朴素实现
- 批量化多头因果注意力的完整实现 ~25
- F.scaled_dot_product_attention 与后端选择
- 注意力的数值稳定：softmax 在 fp16 / bf16 下的问题
- 注意力 logits 过大与 QK-Norm
- 注意力的反向传播推导 ~25
- 注意力熵与注意力 sink 现象 ~15
- 注意力可视化工具
- 与 RNN / CNN 的对比：路径长度、复杂度、并行性

## 5.3 位置编码 {pace=13}
> goal: 交换两张卡，查清哪一层能分出顺序。手算旋转角度，检查平移、增量续写和窗口扩展各要满足什么条件。
> verified: 2026-12-19
> src: [原版 Transformer](https://arxiv.org/html/1706.03762v7) · [BERT](https://arxiv.org/abs/1810.04805) · [GPT-2](https://github.com/openai/gpt-2/blob/master/src/model.py) · [相对位置表示](https://arxiv.org/abs/1803.02155) · [Transformer-XL](https://arxiv.org/abs/1901.02860) · [T5](https://arxiv.org/abs/1910.10683) · [ALiBi](https://arxiv.org/abs/2108.12409) · [NoPE](https://arxiv.org/abs/2305.19466) · [RoFormer](https://arxiv.org/abs/2104.09864) · [Llama 旋转实现](https://github.com/huggingface/transformers/blob/v5.23.0/src/transformers/models/llama/modeling_llama.py) · [位置插值](https://arxiv.org/abs/2306.15595) · [YaRN 与 NTK 缩放](https://arxiv.org/pdf/2309.00071) · [旋转配置](https://huggingface.co/docs/transformers/main/internal/rope_utils) · [频率计算源码](https://github.com/huggingface/transformers/blob/v5.23.0/src/transformers/modeling_rope_utils.py) · [LongRoPE](https://arxiv.org/abs/2402.13753) · [Qwen2.5 配置](https://huggingface.co/Qwen/Qwen2.5-1.5B/blob/main/config.json) · [长上下文继续预训练](https://arxiv.org/abs/2309.16039) · [慢频率分析](https://arxiv.org/abs/2609.34556) · [二维旋转](https://arxiv.org/abs/2403.13298) · [Qwen2-VL](https://arxiv.org/html/2409.12191v1) · [迷失在中间](https://arxiv.org/abs/2307.03172) · [RULER](https://arxiv.org/abs/2404.06654)
> lab: 实现 ALiBi 与 RoPE。保持内容和频率不变，检验旋转后的点积是否随整体平移改变。用整段分数找出缓存续写的位置错误。
### 交换 A 和 B，D 能看出来吗
- 无位置依赖、无掩码、关闭随机性时，自注意力对位置重排具有置换等变性
- 位置信息的必要性
- 绝对位置 vs 相对位置
- 位置编码的评价标准：外推性、相对性、可学习性
### 把位置写进输入，还是写进分数
- 正弦余弦位置编码的公式与直觉 ~15
- 正弦编码与相对位移的线性关系
- 可学习的绝对位置嵌入（BERT / GPT-2）
- 相对位置表示：Shaw et al.
- Transformer-XL 的相对位置与段循环
- T5 相对位置偏置（bucket）
- ALiBi：线性距离偏置 ~15
- NoPE：没有位置编码也能因果学习 ~12
### RoPE 怎样把位置差变成角度差
- 复数视角：把向量按二维切成对做旋转 ~20
- RoPE 的推导：固定内容与频率时，内积中的位置只通过位移进入 ~25
- 旋转矩阵的分块对角形式
- 频率设置 θ_i = base^(-2i/d) ~12
- 高频与低频的分辨能力、周期与适用边界
- RoPE 在 Q、K 上而非 V 上的原因
- 两种实现：交错对（interleaved）与前后半（half-split） ~12
- 预计算 cos / sin 缓存
- RoPE 与 KV cache 的配合
- 部分旋转（partial rotary）
### 从 64 格扩到 256 格，要过哪些测试
- 为什么训练长度之外会崩
- 位置插值 PI ~15
- NTK-aware 缩放 ~15
- YaRN ~15
- Dynamic NTK 与 LongRoPE
- 修改 base（如 θ=1e6）的长上下文持续训练 ~12
- 多模态 RoPE：2D RoPE、M-RoPE
- 位置编码的可视化与分析
- 长上下文中的「迷失在中间」与位置偏置（预览）

## 5.4 前馈网络与激活 {pace=12}
> goal: 手算每个前馈通道的贡献，区分匹配、门控和写回。用相同参数预算比较两种前馈层，判断量化和置零改变了什么。
> verified: 2026-12-19
> src: [原版 Transformer](https://arxiv.org/html/1706.03762v7) · [键值记忆](https://arxiv.org/abs/2012.14913) · [ROME](https://arxiv.org/abs/2202.05262) · [GELU](https://arxiv.org/abs/1606.08415) · [Swish](https://arxiv.org/abs/1710.05941) · [GLU](https://arxiv.org/abs/1612.08083) · [GLU 变体对照](https://arxiv.org/abs/2002.05202) · [LLaMA](https://arxiv.org/abs/2302.13971) · [Llama 前馈实现](https://github.com/huggingface/transformers/blob/v5.23.0/src/transformers/models/llama/modeling_llama.py) · [UD English-EWT](https://github.com/UniversalDependencies/UD_English-EWT/tree/r2.19) · [Primer](https://arxiv.org/abs/2109.08668) · [混合专家](https://arxiv.org/abs/1701.06538) · [大激活研究](https://arxiv.org/abs/2402.17762) · [SVD-LLM](https://arxiv.org/abs/2403.07378) · [Krony-PT](https://arxiv.org/abs/2412.12351) · [SmoothQuant](https://arxiv.org/abs/2211.10438) · [Deja Vu](https://proceedings.mlr.press/v202/liu23am.html) · [Prox](https://arxiv.org/abs/2607.27591)
> lab: 在同一份语料上配对训练 GELU 与 SwiGLU 解码器。比较末轮验证损失，测量逐行量化和截断小激活带来的误差。
### 一张卡的两格怎样变成四条规则
- 两层 MLP：升维—激活—降维
- d_ff = 4·d_model 的经验设定
- 标准块的前馈投影约占块内稠密投影参数的三分之二
- 逐位置（position-wise）独立计算
- FFN 作为键值记忆：Geva et al. ~15
- 事实回忆中的前馈层干预与单个神经元解释的边界
- 偏置项的有无：现代 LLM 常去除 bias
### 多了一张门控表，同样预算下谁的损失低
- ReLU → GELU → SiLU 的演变
- GLU：门控线性单元
- SwiGLU：Swish 门控 ~15
- GeGLU 与 ReGLU
- SwiGLU 下 d_ff 取 8/3·d 以保持参数量 ~12
- 门控的乘性交互、稀疏假说与等参数实测
- 激活稀疏性与 ReLU² 等
- 稀疏化 FFN 与 MoE 的联系（预览）
### 小数能丢掉吗，大数能压缩吗
- FFN 中的异常值维度与大激活（massive activations）
- FFN 的 Kronecker / 低秩压缩
- 激活函数对量化的影响
- 动态激活稀疏与推理加速（Deja Vu 等）

## 5.5 归一化与残差结构 {pace=12}
> goal: 追踪每层对残差行的读写，测量初始尺度与反向梯度。给出预热、初始化与宽度迁移建议的适用条件。
> verified: 2026-12-19
> src: [Transformer 架构](https://arxiv.org/html/1706.03762v7) · [残差流](https://transformer-circuits.pub/2021/framework/index.html) · [调谐透镜](https://arxiv.org/abs/2303.08112) · [归一化与预热](https://arxiv.org/abs/2002.04745) · [CogView](https://arxiv.org/abs/2105.13290) · [Peri-LN](https://arxiv.org/abs/2502.02732) · [DeepNet](https://arxiv.org/abs/2203.00555) · [RMSNorm](https://arxiv.org/abs/1910.07467) · [查询与键归一化](https://arxiv.org/abs/2010.04245) · [Gemma 4 实现](https://github.com/huggingface/transformers/blob/v5.23.0/src/transformers/models/gemma4/modeling_gemma4.py) · [nGPT](https://arxiv.org/abs/2410.01131) · [GPT-2 原实现](https://github.com/openai/gpt-2/blob/master/src/model.py) · [GPT-2 缩放初始化](https://github.com/huggingface/transformers/blob/v5.23.0/src/transformers/models/gpt2/modeling_gpt2.py) · [最大更新参数化](https://arxiv.org/abs/2203.03466) · [mup](https://github.com/microsoft/mup) · [MuAdam 分组](https://github.com/microsoft/mup/blob/main/mup/optim.py) · [MuReadout](https://github.com/microsoft/mup/blob/main/mup/layer.py) · [深宽比例](https://arxiv.org/abs/2601.20994) · [DepthBench](https://arxiv.org/abs/2609.32534)
> lab: 训练 24 层首卡回忆模型。在两档峰值学习率下分别比较 Pre-LN、Post-LN 与有无学习率预热，再单独改变写回投影的初始化。
### 最后一张卡留下了哪些写入
- 残差连接：x + f(x)
- 残差流（residual stream）怎样传递多层记录 ~15
- 每个子层读取并写入残差流
- 近似恒等映射与交换层序的条件
- 逐层 logit lens 与调谐透镜（预览）
- 残差范数随深度的实测与增长条件
### 相加之前还是之后，预热能省吗
- Post-LN：原始 Transformer 的设计
- Pre-LN：GPT-2 之后的主流 ~15
- Pre-LN 的梯度、预热对照与深层贡献变弱的风险~15
- Sandwich-LN / Peri-LN
- 最终层归一化（final norm）
- DeepNorm 与千层 Transformer
- RMSNorm：省去减均值与数值边界 ~12
- QK-Norm、V-Norm 的使用
- nGPT：超球面归一化（了解）
### 数清四十八次写入，再调初始尺度
- 残差分支输出投影的 1/√(2L) 缩放 ~12
- μP 下各部分的缩放规则 ~20
- 嵌入缩放（乘以 √d）与输出温度
- 初始化标准差 0.02 的由来
- 深度与宽度缩放的取舍
- 层数与宽度的比例如何按任务与预算验证~12

## 5.6 输入输出层与解码 {pace=11}
> goal: 从词表查行算到生成结束，判断哪些操作会改变概率、候选名单和实际输出。
> verified: 2026-12-20
> src: [GPT-2 检查点](https://huggingface.co/openai-community/gpt2/tree/607a30d783dfa663caf39e06633721c8d4cfcd7e) · [共享词表](https://arxiv.org/abs/1608.05859) · [Cut Cross-Entropy](https://arxiv.org/abs/2411.09009) · [Gemma 2](https://arxiv.org/abs/2408.00118) · [多词元预测](https://arxiv.org/abs/2404.19737) · [嵌入退化](https://arxiv.org/abs/1907.12009) · [核采样](https://arxiv.org/abs/1904.09751) · [Min-p](https://arxiv.org/abs/2407.01082) · [η 采样](https://arxiv.org/abs/2210.15191) · [典型采样](https://arxiv.org/abs/2202.00666) · [解码温度与截断](https://arxiv.org/abs/2604.11012) · [Transformers 分数处理](https://github.com/huggingface/transformers/blob/v5.23.0/src/transformers/generation/logits_process.py) · [对比解码](https://arxiv.org/abs/2210.15097) · [DoLa](https://arxiv.org/abs/2309.03883) · [自一致性](https://arxiv.org/abs/2203.11171) · [vLLM 采样参数](https://docs.vllm.ai/en/stable/api/vllm/sampling_params/) · [结构化输出](https://docs.vllm.ai/en/stable/features/structured_outputs/) · [批次不变性](https://docs.vllm.ai/en/stable/usage/reproducibility/) · [生成工具](https://huggingface.co/docs/transformers/main/internal/generation_utils) · [1214 版词表与权重共享](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/config.json)
> lab: 实现温度、Top-k、Top-p、Min-p 和重复惩罚。对同一段 GPT-2 前缀分别抽一万次，再核对六步缓存续写和跨片段停止。
### 从输入编号到五万多个候选
- Token Embedding 查表等价于 one-hot 乘矩阵
- 输入输出嵌入共享（weight tying） ~12
- 词表大小对 softmax 成本的影响
- 输出 logits 与 softmax：从分数到概率
- 大词表 softmax 的显存与分块计算（chunked cross-entropy） ~12
- logit 软上限（soft-capping）
- 多 token 预测头（MTP）预览
- Embedding 的各向异性与范数
### 改一条规则，下一词还能选到 book 吗
- 贪心解码
- 束搜索（Beam Search）的适用场景与开放生成的局限
- 温度采样的数学：logits / T ~12
- Top-k 采样
- Top-p（核采样） ~12
- Min-p 与 η 采样、典型采样
- 重复惩罚、频率惩罚、存在惩罚
- 长度归一化与 EOS 处理
- 对比解码与 DoLa
- 约束解码：正则 / 语法 / JSON schema ~15
- Logit bias 与 logit processor
- 自一致性（self-consistency）采样（预览）
- 采样的随机性与可复现：seed、batch 不变性
### 写六个词元，缓存为什么只多五格
- 自回归生成的循环：prefill 与 decode 两阶段 ~15
- 停止条件：EOS、最大长度、stop 序列
- 生成时的并行度：序列内串行、批间并行
- 流式输出的实现
- 解码策略对幻觉、多样性与质量的影响

## 5.7 注意力变体与高效注意力 {pace=13}
> goal: 判断一项改动省下的是缓存、访问的词对，还是中间读写，并检验答案是否改变。
> lab: 从同一份 MHA 权重转成 GQA 和 MQA，同样补训 200 步，比较缓存、回放速度与验证损失。
> verified: 2026-12-19
> src: [MQA](https://arxiv.org/abs/1911.02150) · [GQA](https://arxiv.org/abs/2305.13245) · [DeepSeek-V2](https://arxiv.org/abs/2405.04434) · [GQLA](https://arxiv.org/abs/2605.15250) · [CLA](https://arxiv.org/abs/2405.12981) · [Longformer](https://arxiv.org/abs/2004.05150) · [Mistral](https://arxiv.org/abs/2310.06825) · [BigBird](https://arxiv.org/abs/2007.14062) · [Sparse Transformer](https://arxiv.org/abs/1904.10509) · [StreamingLLM](https://arxiv.org/abs/2309.17453) · [Reformer](https://arxiv.org/abs/2001.04451) · [Routing Transformer](https://arxiv.org/abs/2003.05997) · [NSA](https://arxiv.org/abs/2502.11089) · [MoBA](https://arxiv.org/abs/2502.13189) · [线性注意力](https://arxiv.org/abs/2006.16236) · [Performer](https://arxiv.org/abs/2009.14794) · [Linformer](https://arxiv.org/abs/2006.04768) · [RetNet](https://arxiv.org/abs/2307.08621) · [GLA](https://arxiv.org/abs/2312.06635) · [DeltaNet](https://arxiv.org/abs/2406.06484) · [Gated DeltaNet](https://arxiv.org/abs/2412.06464) · [线性注意力对照](https://arxiv.org/abs/2607.07953) · [Mamba](https://arxiv.org/abs/2312.00752) · [Mamba-2](https://arxiv.org/abs/2405.21060) · [Qwen3.5 配置](https://huggingface.co/Qwen/Qwen3.5-2B/blob/main/config.json) · [在线归一化](https://arxiv.org/abs/1805.02867) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [FA2](https://arxiv.org/abs/2307.08691) · [FA3](https://arxiv.org/abs/2407.08608) · [FA4](https://arxiv.org/abs/2603.05451) · [Ring Attention](https://arxiv.org/abs/2310.01889) · [SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
### 四个查询头可以共用几份键和值
- MHA 的 KV cache 瓶颈：显存与带宽 ~12
- Multi-Query Attention（MQA）~15
- Grouped-Query Attention（GQA）~15
- 从 MHA 到 GQA 的 uptraining
- MLA：低秩压缩 KV（DeepSeek）~25
- MLA 的矩阵吸收技巧与解耦 RoPE ~20
- KV cache 大小对比公式
- 交叉层 KV 共享（CLA）
### 只读最近三格，开头的书号还能传到末尾吗
- 滑动窗口注意力（Longformer、Mistral）~12
- 全局 token 与扩展注意力
- 块稀疏：BigBird、Sparse Transformer
- 条带 / 空洞模式
- 注意力 sink 与 StreamingLLM ~15
- 动态稀疏：Reformer（LSH）、Routing Transformer
- 原生稀疏注意力：NSA、MoBA ~20
- 局部—全局混合层（如每 N 层一个全局层）~12
### 用固定大小的表记住借阅历史
- 线性注意力：核特征映射 ~15
- 因果线性注意力的 RNN 形式
- Performer、Linformer
- RetNet、GLA、DeltaNet ~20
- 为什么线性注意力在召回任务上较弱
- 与 SSM / Mamba 的关系（见前沿章节）
- 混合架构：线性层 + 少量全注意力层
### 分块读完整张表，保留原来的 softmax
- 标准注意力的 HBM 读写瓶颈
- FlashAttention：分块与在线 softmax ~25
- FlashAttention-2 / 3 的改进
- 在线 softmax 的数学推导 ~20
- Ring Attention 与分布式注意力（预览）
- 注意力后端选择：flash / mem-efficient / math

## 5.8 手写 Transformer：从零到 GPT {pace=14}
> goal: 手写一个能续写书店交接单的 GPT，检验它能否把学到的规律用在新组合上。
> lab: 沿用 nanoGPT 的训练思路，在 TinyShakespeare 与 OpenWebText 子集上做同口径字节预测，并逐层对照两份参考实现。
> verified: 2026-12-19
> src: [nanoGPT](https://github.com/karpathy/nanoGPT) · [剧本预处理](https://github.com/karpathy/nanoGPT/blob/master/data/shakespeare/prepare.py) · [OpenWebText 10k](https://huggingface.co/datasets/stas/openwebtext-10k/blob/main/README.md) · [内存映射](https://numpy.org/doc/stable/reference/generated/numpy.memmap.html) · [交叉熵](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) · [混合精度](https://docs.pytorch.org/docs/stable/notes/amp_examples.html) · [W&B](https://docs.wandb.ai/models/track/log) · [编译教程](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) · [DDP](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html) · [PaLM](https://arxiv.org/abs/2204.02311) · [LLaMA](https://arxiv.org/abs/2302.13971) · [Llama 3](https://arxiv.org/abs/2407.21783) · [minGPT](https://github.com/karpathy/minGPT) · [llm.c](https://github.com/karpathy/llm.c) · [LitGPT](https://github.com/Lightning-AI/litgpt) · [torchtitan](https://github.com/pytorch/torchtitan) · [GPT-2 实现](https://github.com/huggingface/transformers/blob/v5.23.0/src/transformers/models/gpt2/modeling_gpt2.py) · [Llama 实现](https://github.com/huggingface/transformers/blob/v5.23.0/src/transformers/models/llama/modeling_llama.py)
### 从一行交接单装出一个 GPT
- 数据准备：tokenize、划分、二进制化、memmap
- 构造 batch：随机切窗口与 (x, y) 错位
- 实现 Embedding + 位置编码
- 实现因果自注意力 ~15
- 实现 MLP 与 Block
- 组装 GPT 类与前向 ~15
- 实现 loss 与 ignore_index
- 实现 generate：循环、采样、KV cache 优化 ~20
- 权重初始化与权重共享
- 参数分组与 weight decay 的应用范围
### 训练两份语料，检查每一步的代价
- 训练循环：梯度累积、混合精度、梯度裁剪 ~15
- 学习率调度：warmup + cosine
- 评估循环与 checkpoint
- 日志与 W&B
- torch.compile 的收益
- 多 GPU：DDP 的最小改动
- 吞吐指标：tokens/s 与 MFU 的计算 ~15
- 扩大到 1B 的调参要点
### 换成旋转位置、门控前馈与分组注意力
- 把 LayerNorm 换成 RMSNorm
- 把学习位置嵌入换成 RoPE
- 把 GELU MLP 换成 SwiGLU
- 把 MHA 换成 GQA
- 去除 bias
- 加入 QK-Norm
- 与 LLaMA 架构逐项对齐 ~20
- 参考实现：nanoGPT、minGPT、llm.c、LitGPT、torchtitan
### 学会了交接，还是背下了训练单
- 先过拟合单 batch
- 初始 loss 应约等于 ln(V)
- 用小模型验证缩放行为
- 因果性测试：改变未来 token 不应影响过去输出 ~12
- 与 HF 官方实现的逐层数值对齐
- 常见 bug：掩码方向、位置错位、dropout 忘关、softmax 维度

## 5.9 经典架构变体速览 {pace=11}
> goal: 根据输出所需的证据选择双向编码、因果续写或编码器与解码器配合。
> verified: 2026-12-19
> src: [BERT](https://arxiv.org/abs/1810.04805) · [RoBERTa](https://arxiv.org/abs/1907.11692) · [ALBERT](https://arxiv.org/abs/1909.11942) · [DistilBERT](https://arxiv.org/abs/1910.01108) · [ELECTRA](https://arxiv.org/abs/2003.10555) · [DeBERTa](https://arxiv.org/abs/2006.03654) · [GPT-2](https://openai.com/index/better-language-models/) · [T5](https://arxiv.org/abs/1910.10683) · [BART](https://arxiv.org/abs/1910.13461) · [UL2](https://arxiv.org/abs/2205.05131) · [训练范式比较](https://arxiv.org/abs/2204.05832) · [LLaMA](https://arxiv.org/abs/2302.13971) · [Llama 2](https://arxiv.org/abs/2307.09288) · [Llama 3](https://arxiv.org/abs/2407.21783) · [Mistral](https://arxiv.org/abs/2310.06825) · [Qwen2](https://arxiv.org/abs/2407.10671) · [Qwen2.5](https://arxiv.org/abs/2412.15115) · [DeepSeek-V2](https://arxiv.org/abs/2405.04434) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [Gemma 2](https://arxiv.org/abs/2408.00118) · [Gemma 3](https://arxiv.org/abs/2503.19786) · [Phi-1](https://arxiv.org/abs/2306.11644) · [Phi-3](https://arxiv.org/abs/2404.14219) · [OLMo](https://arxiv.org/abs/2402.00838) · [Olmo 3](https://arxiv.org/abs/2512.13961) · [初版 Llama 3](https://huggingface.co/meta-llama/Meta-Llama-3-8B) · [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B) · [Gemma 4](https://huggingface.co/google/gemma-4-31B-it)
> lab: 改动同一格输入，实测三种模型的可见范围。再从六份结构资料中核对一张长单需要保留的记录。
### 同一张改订单，标记和续写要读哪些格
- BERT：双向编码器与掩码语言模型 ~12
- BERT 的 NSP 与 RoBERTa 的修正
- ALBERT、DistilBERT、ELECTRA
- DeBERTa：解耦注意力
- GPT 系列：因果语言模型
- T5：Text-to-Text 统一框架 ~12
- BART：去噪自编码
- UL2：混合去噪目标
- 因果解码器适合哪些任务，双向编码在何时有用
### 六份模型资料里的层数、头数与位置
- LLaMA 1 / 2 / 3 的架构选择 ~15
- Mistral：滑窗 + GQA
- Qwen 系列的架构特点
- DeepSeek-V2 / V3：MLA + MoE
- Gemma 的特点：局部—全局交替、soft-cap
- Phi 系列：数据驱动的小模型
- OLMo：全开放的训练配方
- 现代配方清单：Pre-RMSNorm + RoPE + SwiGLU + GQA + 无 bias ~12
- 词表与上下文长度的演进趋势
