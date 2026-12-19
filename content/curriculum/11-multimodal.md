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
> goal: 把报表图片接入语言模型，通过移走图片、交换图片和更换评分方式，判断助手有没有读到指定对象。
> verified: 2026-12-19
> src: [原始练习册](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/10-14/returns.pdf) · [Flamingo](https://arxiv.org/abs/2204.14198) · [BLIP-2](https://arxiv.org/abs/2301.12597) · [最初的 LLaVA](https://arxiv.org/abs/2304.08485) · [LLaVA-1.5](https://arxiv.org/abs/2310.03744) · [项目训练说明](https://github.com/haotian-liu/LLaVA) · [LLaVA-NeXT](https://llava-vl.github.io/blog/2024-01-30-llava-next/) · [Qwen2-VL](https://arxiv.org/abs/2409.12191) · [FastV](https://arxiv.org/abs/2403.06764) · [Chameleon](https://arxiv.org/abs/2405.09818) · [Gemini 技术报告](https://arxiv.org/abs/2312.11805) · [2026 年的视觉编码对照研究](https://arxiv.org/abs/2611.17334) · [Janus](https://arxiv.org/abs/2410.13848) · [Transfusion](https://arxiv.org/abs/2408.11039) · [Qwen2.5-VL](https://arxiv.org/abs/2502.13923) · [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) · [VILA](https://arxiv.org/abs/2312.07533) · [LLaVA-Instruct-150K 的多轮对话](https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K) · [COCO](https://cocodataset.org/) · [训练脚本和复跑说明](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/11-3) · [OBELICS](https://huggingface.co/datasets/HuggingFaceM4/OBELICS) · [VQAv2 验证集](https://huggingface.co/datasets/lmms-lab/VQAv2) · [VeCLIP](https://arxiv.org/abs/2310.07699) · [事实增强的多模态 RLHF](https://arxiv.org/abs/2309.14525) · [Visual-RFT](https://arxiv.org/abs/2503.01785) · [上节后置方案的记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/11-3/later.json) · [InternVL 系列](https://arxiv.org/abs/2412.05271) · [InternVL3](https://arxiv.org/abs/2504.10479) · [Qwen-VL](https://arxiv.org/abs/2308.12966) · [Qwen3-VL](https://arxiv.org/abs/2511.21631) · [GPT-4V 系统卡](https://openai.com/index/gpt-4v-system-card/) · [GPT-4o 发布说明](https://openai.com/index/hello-gpt-4o/) · [Gemini 图像理解说明](https://ai.google.dev/gemini-api/docs/image-understanding) · [Claude 视觉说明](https://platform.claude.com/docs/en/build-with-claude/vision) · [MiniCPM-V](https://arxiv.org/abs/2408.01800) · [Phi-3.5-Vision 的模型卡](https://huggingface.co/microsoft/Phi-3.5-vision-instruct) · [Pixtral 12B](https://mistral.ai/news/pixtral-12b) · [Molmo 与 PixMo](https://arxiv.org/abs/2409.17146) · [Donut](https://arxiv.org/abs/2111.15664) · [Nougat](https://arxiv.org/abs/2308.13418) · [GOT-OCR](https://arxiv.org/abs/2409.01704) · [olmOCR](https://arxiv.org/abs/2502.18443) · [OCRBench v2](https://arxiv.org/abs/2501.00321) · [OS-Atlas](https://arxiv.org/abs/2410.23218) · [ShowUI](https://arxiv.org/abs/2411.17465) · [UI-TARS](https://arxiv.org/abs/2501.12326) · [MMMU](https://arxiv.org/abs/2311.16502) · [MMBench](https://arxiv.org/abs/2307.06281) · [MathVista](https://arxiv.org/abs/2310.02255) · [ChartQA](https://arxiv.org/abs/2203.10244) · [DocVQA](https://arxiv.org/abs/2007.00398) · [Video-MME](https://arxiv.org/abs/2405.21075) · [VQA 的官方做法](https://visualqa.org/evaluation.html) · [POPE](https://arxiv.org/abs/2305.10355) · [HallusionBench](https://arxiv.org/abs/2310.14566)
> lab: 使用 LLaVA-Instruct 子集，训练 CLIP 与小语言模型之间的 MLP，在两批 VQAv2 颜色题上比较图片位置、错配和纯问题，并核对十人标注。
### 从两张报表到一句回答，视觉信息怎样送进语言模型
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
### 只训练两行视觉输入，助手会看图了吗
- 阶段一：投影器对齐（冻结两端）~12
- 阶段二：全参数多模态预训练
- 阶段三：视觉指令微调
- 数据：图文对、交错文档、OCR、图表、定位、视频
- 高质量图像描述数据与重标注（Recaption）~12
- 多模态 RLHF 与幻觉缓解
- 多模态推理：视觉思维链与 RL（Visual-RFT 等）~15
- 保持文本能力：混入纯文本数据
### 换一个模型，怎样查出它看错在哪一步
- LLaVA 系列、InternVL、Qwen-VL / Qwen2.5-VL / Qwen3-VL ~15
- GPT-4V / GPT-4o、Gemini、Claude 的视觉能力
- MiniCPM-V、Phi-Vision、Pixtral、Molmo
- 文档 / OCR 专精：Donut、Nougat、GOT-OCR、olmOCR
- GUI 理解：UI-TARS、OS-Atlas、ShowUI
- 评测：MMMU、MMBench、MathVista、ChartQA、DocVQA、Video-MME ~12
- 视觉幻觉与评测：POPE、HallusionBench

## 11.4 扩散模型与图像生成 {pace=13}
> goal: 从一个像素的加噪推到整图生成，用已知答案的练习图检验步数、条件强度、题型覆盖与发布风险。
> verified: 2026-12-19
> src: [DDPM](https://arxiv.org/abs/2006.11239) · [余弦日程](https://arxiv.org/abs/2102.09672) · [零终点信噪比](https://arxiv.org/abs/2305.08891) · [这种 v 参数化](https://arxiv.org/abs/2202.00512) · [基于分数的生成模型](https://arxiv.org/abs/2011.13456) · [DDIM](https://arxiv.org/abs/2010.02502) · [DPM-Solver](https://arxiv.org/abs/2206.00927) · [UniPC](https://arxiv.org/abs/2302.04867) · [流匹配](https://arxiv.org/abs/2210.02747) · [Rectified Flow](https://arxiv.org/abs/2209.03003) · [一致性模型](https://arxiv.org/abs/2303.01469) · [对抗蒸馏](https://arxiv.org/abs/2311.17042) · [引导蒸馏](https://arxiv.org/abs/2210.03142) · [手写训练与采样程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/train_book_11_4.py) · [潜在扩散模型](https://arxiv.org/abs/2112.10752) · [U-Net](https://arxiv.org/abs/1505.04597) · [DiT](https://arxiv.org/abs/2212.09748) · [Stable Diffusion 3 的 MMDiT](https://arxiv.org/abs/2403.03206) · [FLUX.1 的公开实现](https://github.com/black-forest-labs/flux) · [CLIP](https://arxiv.org/abs/2103.00020) · [Imagen](https://arxiv.org/abs/2205.11487) · [FLUX.2](https://github.com/black-forest-labs/flux2) · [无分类器引导](https://arxiv.org/abs/2207.12598) · [完整记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/11-4/metrics.json) · [ControlNet](https://arxiv.org/abs/2302.05543) · [T2I-Adapter](https://arxiv.org/abs/2302.08453) · [Textual Inversion](https://arxiv.org/abs/2208.01618) · [DreamBooth](https://arxiv.org/abs/2208.12242) · [LoRA](https://arxiv.org/abs/2106.09685) · [InstructPix2Pix](https://arxiv.org/abs/2211.09800) · [Prompt-to-Prompt](https://arxiv.org/abs/2208.01626) · [扩散超分辨率](https://arxiv.org/abs/2104.07636) · [DALL·E 3](https://openai.com/index/dall-e-3/) · [Midjourney](https://docs.midjourney.com/hc/en-us/articles/32199405667853-Version) · [FLUX.1-schnell 模型卡](https://huggingface.co/black-forest-labs/FLUX.1-schnell) · [Parti](https://arxiv.org/abs/2206.10789) · [LlamaGen](https://arxiv.org/abs/2406.06525) · [VAR](https://arxiv.org/abs/2404.02905) · [MAR](https://arxiv.org/abs/2406.11838) · [FID](https://arxiv.org/abs/1706.08500) · [CLIPScore](https://arxiv.org/abs/2104.08718) · [HPS v2](https://arxiv.org/abs/2306.09341) · [T2I-CompBench 系列](https://arxiv.org/abs/2307.06350) · [GenEval](https://arxiv.org/abs/2310.11513) · [美国版权局的人工智能专题材料](https://www.copyright.gov/ai/) · [C2PA 技术规范](https://spec.c2pa.org/specifications/specifications/2.3/specs/C2PA_Specification.html) · [SynthID](https://deepmind.google/models/synthid/) · [NIST 的合成内容透明度综述](https://www.nist.gov/publications/reducing-risks-posed-synthetic-content-overview-technical-approaches-digital-content)
> lab: 从零实现条件 DDPM、DDIM 与流匹配，实测无分类器引导、噪声和 v 预测的 32 组配置，逐格核对 13,440 张生成图及其分布。
### 从一格噪声到整张图，采样能跨过几步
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
### 怎样让生成网络按条件画对两根横条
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
### 单张合格之后，如何检查整套练习和交付风险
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
