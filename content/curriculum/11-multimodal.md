---
part: 11
title: 多模态与生成模型
subtitle: ViT、CLIP、视觉语言模型、扩散与视频生成、语音、全模态与具身智能
---
## 11.1 视觉编码与 ViT {pace=12}
> goal: 把退书报表切成图块，说明模型怎么认识位置，再从训练和留出测试分清图块大小、样本数量与分类方式的影响。
> verified: 2026-12-19
> src: [Vision Transformer（ViT）](https://arxiv.org/abs/2010.11929) · [二维 RoPE](https://arxiv.org/abs/2403.13298) · [原始 ViT 的规模对照](https://arxiv.org/pdf/2010.11929) · [DeiT](https://arxiv.org/abs/2012.12877) · [Swin Transformer](https://arxiv.org/abs/2103.14030) · [Torchvision 的实现](https://github.com/pytorch/vision/blob/main/torchvision/models/vision_transformer.py) · [NaViT](https://arxiv.org/abs/2307.06304) · [训练程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/train_book_11_1.py) · [CIFAR-10 官方二进制数据](https://www.cs.toronto.edu/~kriz/cifar.html) · [第二个脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/train_book_11_1_scale.py) · [复跑说明和记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/11-1) · [BEiT](https://arxiv.org/abs/2106.08254) · [掩码自编码器 MAE](https://arxiv.org/pdf/2111.06377) · [DINO](https://arxiv.org/abs/2104.14294) · [DINOv2](https://arxiv.org/abs/2304.07193) · [DINOv3](https://arxiv.org/abs/2508.10104) · [SigLIP](https://arxiv.org/abs/2303.15343) · [SAM](https://arxiv.org/abs/2304.02643) · [SAM 3](https://arxiv.org/abs/2511.16719) · [Depth Anything](https://arxiv.org/abs/2401.10891) · [第二代](https://arxiv.org/abs/2406.09414) · [第三代](https://arxiv.org/abs/2511.10647) · [VQGAN](https://arxiv.org/abs/2012.09841) · [MAGVIT](https://arxiv.org/abs/2212.05199) · [MAGVIT-v2](https://arxiv.org/abs/2310.05737) · [原始记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/11-1/metrics.json)
> lab: 从随机权重实现小型 ViT，在 CIFAR-10 上进行 4,000 和 49,000 张训练图的两轮对照，比较图块边长、二维位置编码、五近邻和线性探测。
### 视觉 Transformer 怎样读出图块的位置
- 图像切 patch 并线性投影 ~15
- [CLS] token 与全局表示
- 二维位置编码：绝对、相对、2D RoPE
- ViT 的数据需求：缺少卷积归纳偏置 ~12
- DeiT：蒸馏与数据增强
- Swin Transformer：窗口注意力与层级结构
- 分辨率变化与位置编码插值
- 动态分辨率与 NaViT：打包可变尺寸 ~12
- 视觉 token 数量与计算量的关系
### 从补图到找邻居，怎样训练和检验视觉编码器
- 监督预训练（ImageNet-21k、JFT）
- 掩码图像建模：BEiT、MAE ~15
- DINO / DINOv2 / DINOv3：自蒸馏表征 ~15
- SigLIP 与 Sigmoid 损失
- 视觉基础模型：SAM、Depth Anything
- 视觉 Tokenizer：VQGAN、MAGVIT、连续 vs 离散 ~15
- 视觉编码器的评估：线性探测、kNN

## 11.2 对比学习与图文对齐 {pace=12}
> goal: 从同一张表的两个检索方向推导图文对比损失，判断零样本分类、提示集成与局部定位能回答哪些问题。
> verified: 2026-12-19
> src: [CLIP](https://arxiv.org/pdf/2103.00020) · [实验脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_11_2.py) · [OpenAI CLIP](https://github.com/openai/CLIP) · [ViT-B/32 量化 ONNX 转换版](https://huggingface.co/Xenova/clip-vit-base-patch32/tree/main/onnx) · [完整分数表](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/11-2/metrics.json) · [CountBench](https://arxiv.org/abs/2302.12066) · [NegBench](https://arxiv.org/abs/2501.09425) · [ARO](https://arxiv.org/abs/2210.01936) · [OpenCLIP](https://github.com/mlfoundations/open_clip) · [EVA-CLIP](https://arxiv.org/abs/2303.15389) · [SigLIP](https://arxiv.org/abs/2303.15343) · [SigLIP 2](https://arxiv.org/abs/2502.14786) · [NaFlex 配置](https://github.com/google-research/big_vision/blob/main/big_vision/configs/proj/image_text/README_siglip2.md) · [AltCLIP](https://arxiv.org/abs/2211.06679) · [MultiInpaintCOCO](https://arxiv.org/abs/2611.03309) · [DataComp](https://arxiv.org/abs/2304.14108) · [CLAP](https://arxiv.org/abs/2206.04769) · [X-CLIP](https://arxiv.org/abs/2207.07285) · [ImageBind](https://arxiv.org/abs/2305.05665) · [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) · [GLIP](https://arxiv.org/abs/2112.03857) · [Grounding DINO](https://arxiv.org/abs/2303.05499) · [复现实验说明](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/11-2)
> lab: 用开源 CLIP 权重在 1,000 张照片和十二页练习册上做零样本分类、双向检索，训练两个投影层并绘制十类相似度矩阵。
### CLIP 怎样让图片和文字互相找到
- 图文双塔与对称 InfoNCE ~20
- 4 亿图文对与大批量的重要性 ~12
- 零样本分类：用文本提示构造分类器 ~12
- 提示模板工程（prompt ensembling）
- CLIP 的局限：计数、空间关系、否定、属性绑定 ~12
- OpenCLIP、EVA-CLIP、SigLIP / SigLIP 2 ~15
- 多语言 CLIP
- 数据质量与 DataComp：过滤即模型 ~12
- 视频 / 音频版对比模型：ImageBind、CLAP
- CLIP 在生成模型中的用途：文本条件编码
- 细粒度对齐：区域级、词级（GLIP、Grounding DINO）

## 11.3 视觉语言大模型 VLM {pace=13}
> goal: 掌握主流 VLM 的架构范式（投影器、交错数据、原生多模态）与训练流程。
> lab: 用 LLaVA 范式把 CLIP 编码器 + 小 LLM 通过 MLP 连接，在 LLaVA-Instruct 子集上训练并在 VQA 上评估。
### 架构范式
- 三件套：视觉编码器 + 连接器 + LLM ~15
- 连接器类型：MLP、Q-Former、Perceiver Resampler、cross-attn ~15
- Flamingo：门控交叉注意力与交错图文
- BLIP-2：冻结两端、训练 Q-Former
- LLaVA：简单 MLP 与视觉指令微调 ~20
- 高分辨率处理：AnyRes、切块、动态分辨率 ~15
- 视觉 token 压缩：池化、合并、Token pruning
- 原生多模态：从头训练统一模型（Chameleon、Gemini 路线）~15
- 图像输出的统一：自回归 + 扩散（Transfusion、Janus）
- 视频理解：帧采样、时序建模、长视频 ~12
### 训练流程
- 阶段一：投影器对齐（冻结两端）~12
- 阶段二：全参数多模态预训练
- 阶段三：视觉指令微调
- 数据：图文对、交错文档、OCR、图表、定位、视频
- 高质量图像描述数据与重标注（Recaption）~12
- 多模态 RLHF 与幻觉缓解
- 多模态推理：视觉思维链与 RL（Visual-RFT 等）~15
- 保持文本能力：混入纯文本数据
### 代表模型
- LLaVA 系列、InternVL、Qwen-VL / Qwen2.5-VL / Qwen3-VL ~15
- GPT-4V / GPT-4o、Gemini、Claude 的视觉能力
- MiniCPM-V、Phi-Vision、Pixtral、Molmo
- 文档 / OCR 专精：Donut、Nougat、GOT-OCR、olmOCR
- GUI 理解：UI-TARS、OS-Atlas、ShowUI
- 评测：MMMU、MMBench、MathVista、ChartQA、DocVQA、Video-MME ~12
- 视觉幻觉与评测：POPE、HallusionBench

## 11.4 扩散模型与图像生成 {pace=13}
> goal: 精通扩散模型的数学与工程，理解文生图系统的各个组件。
> lab: 从零实现带 classifier-free guidance 的条件 DDPM / Flow Matching，并实现 DDIM 加速采样对比质量。
### 理论
- DDPM 前向 / 反向与变分下界 ~25
- 噪声调度：linear / cosine / zero-terminal-SNR ~15
- ε / x0 / v 预测与损失加权 ~15
- Score-based 视角与 SDE ~20
- 概率流 ODE 与确定性采样
- DDIM、DPM-Solver、UniPC：少步采样 ~20
- Flow Matching 与 Rectified Flow ~25
- 一致性模型（Consistency Models）与蒸馏 ~20
- 对抗蒸馏与 SDXL-Turbo 等一步生成
- 蒸馏引导：Guidance distillation
### 架构与系统
- 潜在扩散（LDM）：VAE + 扩散 ~15
- U-Net 架构与交叉注意力条件注入 ~15
- DiT：扩散 Transformer ~20
- MMDiT（SD3 / FLUX）：双流联合注意力 ~20
- 文本编码器：CLIP、T5、LLM
- Classifier-free guidance 的原理与引导强度 ~15
- ControlNet、T2I-Adapter：结构控制
- LoRA 微调、DreamBooth、Textual Inversion 个性化 ~12
- 图像编辑：InstructPix2Pix、Prompt-to-Prompt、Inpainting
- 超分辨率与图像修复
- 代表系统：DALL·E 3、Stable Diffusion、Midjourney、FLUX、Imagen
- 自回归图像生成：Parti、VAR、LlamaGen、MAR ~15
### 评估与伦理
- FID、CLIP Score、HPS、人类偏好
- 文生图对齐评测：T2I-CompBench、GenEval
- 训练数据版权与风险
- Deepfake 与水印 / 溯源（C2PA、SynthID）
- 有害内容与安全过滤

## 11.5 视频与 3D 生成 {pace=12}
> goal: 理解视频生成模型的架构与数据挑战，以及世界模拟的方向。
> lab: 用开源视频扩散模型生成短视频，系统地测试运动一致性、物理合理性并做失败案例分类。
### 视频生成
- 视频的时空压缩：3D VAE ~15
- 时空 patch 与 token 化（Sora 的做法）~15
- 时空注意力：分解式与全注意力
- 视频 DiT 与长度扩展
- 数据：视频描述、镜头切分、质量与运动过滤
- 代表模型：Veo、Seedance、Kling、Runway、HunyuanVideo、Wan、LTX（Sora 已停止服务，仅作历史参照）
- 时序一致性与物理合理性
- 图生视频、视频编辑、可控生成（相机运动）
- 长视频：自回归扩展与 Self-Forcing
- 音视频联合生成
- 视频评估：VBench、FVD
### 3D 与世界模型
- NeRF 与 3D Gaussian Splatting 基础
- 文生 3D：DreamFusion、SDS 蒸馏
- 多视角扩散与前馈 3D 重建
- 世界模型：从视频预测到交互式环境（Genie、Cosmos）~15
- 视频模型作为通用视觉学习者
- 仿真与合成数据用于具身智能

## 11.6 语音与音频 {pace=12}
> goal: 理解语音识别 / 合成 / 对话模型的主流技术与端到端语音大模型。
> lab: 用 Whisper 做转写并评估 WER，再用开源 TTS 合成并做 MOS 风格主观对比。
### 基础
- 声音的表示：波形、频谱、Mel 谱、MFCC ~12
- 采样率、量化与编码
- 传统 ASR：GMM-HMM、CTC、RNN-T ~12
- 神经音频编解码器：SoundStream、EnCodec、DAC、Mimi ~15
- 残差向量量化（RVQ）与音频 token
### ASR 与 TTS
- Whisper：弱监督大规模训练与多任务格式 ~15
- 流式 ASR 与延迟
- WER / CER 评估
- TTS 流水线：文本 → 声学特征 → 声码器
- 神经声码器：WaveNet、HiFi-GAN
- 自回归 TTS：VALL-E 与音频 LM ~15
- 非自回归 / 扩散 / Flow-Matching TTS：F5-TTS、E2 ~12
- 零样本声音克隆与伦理（声纹伪造）
- 情感、韵律与多说话人
- 音乐生成：MusicLM、MusicGen、Suno
### 语音大模型
- 级联式（ASR → LLM → TTS）与端到端的对比 ~15
- 语音原生对话：GPT-4o Voice、Moshi、Qwen-Omni
- 全双工与打断处理 ~12
- 语音的 token 化与文本对齐
- 语音理解：情感、说话人、环境声
- 评测：语音问答与对话质量

## 11.7 全模态与统一模型 {pace=12}
> goal: 理解「任意到任意」模型的设计，以及理解与生成统一的几条技术路线。
> lab: 调研并对比 3 个统一多模态模型（如 Chameleon、Janus、Qwen-Omni）：输入输出模态、tokenizer、训练目标与能力边界。
### 统一路线
- 全部 token 化：离散 token 的自回归统一 ~15
- 连续表示 + 扩散头的混合（Transfusion、MAR）~15
- 编码器–LLM–解码器的模块化组合
- MoE 与模态专家
- 位置编码的跨模态统一：M-RoPE ~12
- 交错序列：文本、图像、音频、视频的统一建模
- 原生多模态预训练 vs 后接适配
### 模型与评测
- Gemini：原生多模态
- GPT-4o：端到端全模态
- Qwen2.5-Omni、Qwen3-Omni 的 Thinker–Talker
- Janus / Show-o / BAGEL
- 全模态评测：OmniBench、MMMU-Pro、Video-MME
- 能力冲突与模态间的互相促进
- 多模态幻觉与安全

## 11.8 具身智能与 VLA {pace=12}
> goal: 理解视觉—语言—动作模型如何把大模型接入机器人。
> lab: 阅读并复现一个最小 VLA 流程：用预训练 VLM 微调动作头，在仿真任务（如 LIBERO）上评估成功率。
### 机器人基础
- 机器人学基础：状态、动作空间、运动学、控制 ~12
- 模仿学习：行为克隆与 DAgger
- 强化学习在机器人上的挑战：样本效率、sim2real
- 机器人数据：遥操作、Open X-Embodiment、DROID ~12
### VLA
- RT-1 / RT-2：动作 token 化 ~15
- OpenVLA：开源 VLA 的设计 ~15
- 动作头：自回归 token、扩散头、Flow 头（π0）~20
- 动作分块（action chunking）
- 高频控制与低频推理的分层
- 世界模型与规划
- 导航与长程任务
- 评测：LIBERO、SimplerEnv、CALVIN
- 具身 Agent：Voyager 与 Minecraft
- 人形机器人与基础模型的结合

## 11.9 文档理解与 OCR {pace=10}
> goal: 理解文档智能的技术栈，并能设计高精度的文档解析流水线。
> lab: 对 20 份复杂 PDF（表格、公式、多栏）对比三种解析方案，并计算结构化抽取的字段级准确率。
### 技术栈
- 传统 OCR：检测 + 识别 ~12
- 版面分析：区域检测、阅读顺序 ~12
- 表格结构识别与还原 ~12
- 公式识别：LaTeX OCR
- OCR-free 端到端：Donut、Nougat、GOT
- 基于 VLM 的文档解析：Qwen-VL、InternVL、olmOCR、MinerU ~15
- 图表理解与数据抽取
- 手写体与多语言 OCR
- 文档问答：DocVQA、长文档多页
- 视觉检索文档：ColPali ~12
### 工程
- PDF 的类型：文本型、扫描型、混合
- 精度与成本：何时用传统管线，何时用 VLM
- 结构化输出：Markdown / JSON / HTML
- 评估：编辑距离、TEDS、字段准确率
- 隐私与合规：敏感文档处理
