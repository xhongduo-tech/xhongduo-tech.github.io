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
> goal: 从一辆沿轨道运动的小车出发，检验生成视频的时间顺序、几何一致性和动作响应。
> verified: 2026-12-20
> src: [视频潜在扩散](https://arxiv.org/abs/2304.08818) · [HunyuanVideo](https://arxiv.org/abs/2412.03603) · [早期 Sora 技术报告](https://openai.com/index/video-generation-models-as-world-simulators/) · [官方停用说明](https://help.openai.com/en/articles/20001152-what-to-know-about-the-sora-discontinuation) · [视频扩散模型](https://arxiv.org/abs/2204.03458) · [Veo 3.1](https://deepmind.google/models/veo/) · [Seedance 2.0](https://seed.bytedance.com/en/seedance2_0) · [可灵 3.0](https://www.globenewswire.com/news-release/2026/02/05/3232837/0/en/Kling-AI-Launches-3-0-Model-Ushering-in-an-Era-Where-Everyone-Can-Be-a-Director.html) · [Runway Gen-4.5](https://runwayml.com/research/introducing-runway-gen-4.5) · [Wan](https://arxiv.org/abs/2503.20314) · [LTX-Video](https://arxiv.org/abs/2501.00103) · [LTX-2](https://arxiv.org/abs/2601.03233) · [完整开源教学实现](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/train_book_11_5.py) · [完整反弹](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/11-5/video-16-pass.gif) · [逐帧跳跃](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/11-5/frame-16-speed.gif) · [车身破损](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/11-5/video-64-shape.gif) · [CameraCtrl](https://arxiv.org/abs/2404.02101) · [Self Forcing](https://arxiv.org/abs/2506.08009) · [LTX-2 的技术资料](https://github.com/Lightricks/LTX-2) · [原始序列与复算方法](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/11-5) · [VBench](https://arxiv.org/abs/2311.17982) · [FVD](https://arxiv.org/abs/1812.01717) · [2026 年的物理一致性测评](https://arxiv.org/abs/2610.08791) · [NeRF](https://arxiv.org/abs/2003.08934) · [三维高斯泼溅](https://arxiv.org/abs/2308.04079) · [DreamFusion](https://arxiv.org/abs/2209.14988) · [Zero-1-to-3](https://arxiv.org/abs/2303.11328) · [LRM](https://arxiv.org/abs/2311.04400) · [VGGT](https://arxiv.org/abs/2503.11651) · [Genie](https://arxiv.org/abs/2402.15391) · [Genie 3 的演示](https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/) · [Cosmos](https://arxiv.org/abs/2501.03575) · [后续公开模型](https://github.com/nvidia-cosmos/cosmos-predict2.5) · [VideoMAE](https://arxiv.org/abs/2203.12602) · [V-JEPA 2](https://arxiv.org/abs/2506.09985) · [域随机化](https://arxiv.org/abs/1703.06907) · [TimeCheck](https://arxiv.org/abs/2612.27970)
> lab: 从头训练公开源码的视频扩散模型，生成 12 帧短片。和逐帧生成作对照，按车身、速度与折返分类，再用两台相机算深度。
### 小车每帧都完整，为什么连起来会跳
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
### 换个角度看小车，再试着让它停下来
- NeRF 与 3D Gaussian Splatting 基础
- 文生 3D：DreamFusion、SDS 蒸馏
- 多视角扩散与前馈 3D 重建
- 世界模型：从视频预测到交互式环境（Genie、Cosmos）~15
- 视频模型作为通用视觉学习者
- 仿真与合成数据用于具身智能

## 11.6 语音与音频 {pace=12}
> goal: 从碰壁声的采样时刻到读者更正数量，区分声音重建、文字识别、语音合成与及时接话。
> verified: 2026-12-26
> src: [不同实现](https://docs.pytorch.org/audio/2.8/generated/torchaudio.transforms.MFCC.html) · [Kaldi](https://github.com/kaldi-asr/kaldi) · [连接时序分类 CTC](https://www.cs.toronto.edu/~graves/icml_2006.pdf) · [循环神经网络转导器 RNN-T](https://arxiv.org/abs/1211.3711) · [SoundStream](https://arxiv.org/abs/2107.03312) · [EnCodec](https://arxiv.org/abs/2210.13438) · [DAC](https://arxiv.org/abs/2306.06546) · [Moshi 的 Mimi 编解码器](https://arxiv.org/abs/2410.00037) · [Whisper](https://arxiv.org/abs/2212.04356) · [英语专用 tiny.en 的转换版](https://huggingface.co/Systran/faster-whisper-tiny.en) · [公开音频处理代码](https://raw.githubusercontent.com/openai/whisper/main/whisper/audio.py) · [faster-whisper](https://github.com/SYSTRAN/faster-whisper) · [LibriSpeech](https://www.openslr.org/12/) · [小型验证样本](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy) · [流式改造](https://arxiv.org/abs/2307.14743) · [逐条实测记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/11-6/metrics.json) · [Piper](https://github.com/OHF-Voice/piper1-gpl) · [单说话人英语模型](https://huggingface.co/rhasspy/piper-voices/blob/c6f97394e50f7b497d4c739188a49a0f1b532767/en/en_US/ljspeech/medium/MODEL_CARD) · [LJ Speech](https://keithito.com/LJ-Speech-Dataset/) · [WaveNet](https://arxiv.org/abs/1609.03499) · [HiFi-GAN](https://arxiv.org/abs/2010.05646) · [VALL-E](https://arxiv.org/abs/2301.02111) · [E2 TTS](https://arxiv.org/abs/2406.18009) · [F5-TTS](https://arxiv.org/abs/2410.06885) · [美国联邦贸易委员会的提醒](https://consumer.ftc.gov/articles/scammers-use-fake-emergencies-steal-your-money) · [本地复跑说明](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/11-6) · [ITU-T P.800](https://www.itu.int/rec/T-REC-P.800/en) · [P.800.1](https://www.itu.int/rec/T-REC-P.800.1/en) · [MusicLM](https://arxiv.org/abs/2301.11325) · [MusicGen](https://arxiv.org/abs/2306.05284) · [Suno](https://suno.com/blog) · [GPT-4o 的发布说明](https://openai.com/index/hello-gpt-4o/) · [实时语音接口说明](https://openai.com/index/introducing-gpt-realtime/) · [Moshi](https://github.com/kyutai-labs/moshi) · [Qwen2.5-Omni](https://arxiv.org/abs/2503.20215) · [Qwen3-Omni](https://arxiv.org/abs/2509.17765) · [2026 年的 Full-Duplex-Bench-v3](https://arxiv.org/abs/2604.04847) · [复算程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/pairs_book_15_4.py) · [OpenAI 实时对话指南](https://developers.openai.com/api/docs/guides/realtime-conversations)
> lab: 本地 Whisper 转写 73 段真实录音及加噪对照，按同一规则统计 WER。Piper 合成两种语速，完成回转写并生成离线五级盲听评分页。
### 从一次碰壁声到一串声音编号
- 声音的表示：波形、频谱、Mel 谱、MFCC ~12
- 采样率、量化与编码
- 传统 ASR：GMM-HMM、CTC、RNN-T ~12
- 神经音频编解码器：SoundStream、EnCodec、DAC、Mimi ~15
- 残差向量量化（RVQ）与音频 token
### 听清十三本，再把它读回来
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
### 读者打断时，谁先停，谁继续听
- 级联式（ASR → LLM → TTS）与端到端的对比 ~15
- 语音原生对话：GPT-4o Voice、Moshi、Qwen-Omni
- 全双工与打断处理 ~12
- 语音的 token 化与文本对齐
- 语音理解：情感、说话人、环境声
- 评测：语音问答与对话质量

## 11.7 全模态与统一模型 {pace=12}
> goal: 区分图像和声音的输入表示、共享主干与输出目标，识别时间错配、单模态猜题和证据冲突。
> verified: 2026-12-26
> src: [Chameleon 论文](https://arxiv.org/abs/2405.09818) · [公开的 7B 权重说明](https://huggingface.co/facebook/chameleon-7b) · [Transfusion](https://arxiv.org/abs/2408.11039) · [MAR](https://arxiv.org/abs/2406.11838) · [BAGEL](https://arxiv.org/abs/2505.14683) · [Qwen2-VL 的多模态旋转位置编码](https://arxiv.org/abs/2409.12191) · [Gemini 首份技术报告](https://arxiv.org/abs/2312.11805) · [Gemini 模型目录](https://ai.google.dev/gemini-api/docs/models) · [图像生成说明](https://ai.google.dev/gemini-api/docs/image-generation) · [GPT-4o 发布说明](https://openai.com/index/hello-gpt-4o/) · [ChatGPT 中旧模型的调整公告](https://openai.com/index/retiring-gpt-4o-and-older-models/) · [Qwen2.5-Omni](https://arxiv.org/abs/2503.20215) · [Qwen3-Omni](https://arxiv.org/abs/2509.17765) · [项目说明](https://github.com/QwenLM/Qwen3-Omni) · [2.5 的 3B 配置](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/f75b40e3da2003cdd6e1829b1f420ca70797c34e/config.json) · [3 的 30B-A3B-Instruct 配置](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/blob/26291f793822fb6be9555850f06dfe95f2d7e695/config.json) · [Janus-Pro](https://arxiv.org/abs/2501.17811) · [1B 配置](https://huggingface.co/deepseek-ai/Janus-Pro-1B/blob/960ab33191f61342a4c60ae74d8dc356a39fafcb/config.json) · [Show-o](https://arxiv.org/abs/2408.12528) · [7B-MoT 配置](https://huggingface.co/ByteDance-Seed/BAGEL-7B-MoT/blob/5019f57d168e5816e8f3f701b17cc816bb7cf24b/config.json) · [四份配置的检查脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/inspect_book_11_7.py) · [本章记录和复算方法](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/11-7) · [Dynin-Omni 研究](https://arxiv.org/abs/2604.00007) · [OmniBench](https://arxiv.org/abs/2409.15272) · [MMMU-Pro](https://arxiv.org/abs/2409.02813) · [Video-MME](https://arxiv.org/abs/2405.21075) · [Gemini Live 的能力说明](https://ai.google.dev/gemini-api/docs/live-guide)
> lab: 实读四份固定版本的模型配置，核对两种全模态语音与两种图文生成路线的输入输出、词元、目标和限制，复现五组时间偏差下的二十次手势配对。
### 读者说“这本”时，模型看的是哪一帧
- 全部 token 化：离散 token 的自回归统一 ~15
- 连续表示 + 扩散头的混合（Transfusion、MAR）~15
- 编码器–LLM–解码器的模块化组合
- MoE 与模态专家
- 位置编码的跨模态统一：M-RoPE ~12
- 交错序列：文本、图像、音频、视频的统一建模
- 原生多模态预训练 vs 后接适配
### 能看图、听话、开口和画图，怎样分别查证
- Gemini：原生多模态
- GPT-4o：端到端全模态
- Qwen2.5-Omni、Qwen3-Omni 的 Thinker–Talker
- Janus / Show-o / BAGEL
- 全模态评测：OmniBench、MMMU-Pro、Video-MME
- 能力冲突与模态间的互相促进
- 多模态幻觉与安全

## 11.8 具身智能与 VLA {pace=12}
> goal: 把观测、动作和反馈分开，学会给预训练视觉语言模型加动作头，区分首步正确和整条任务成功。
> verified: 2026-12-20
> src: [DAgger](https://arxiv.org/abs/1011.0686) · [Open X-Embodiment](https://arxiv.org/abs/2310.08864) · [DROID](https://arxiv.org/abs/2403.12945) · [RT-1](https://arxiv.org/abs/2212.06817) · [RT-2](https://arxiv.org/abs/2307.15818) · [OpenVLA](https://arxiv.org/abs/2406.09246) · [公开实现](https://openvla.github.io/) · [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) · [SmolVLA](https://huggingface.co/blog/smolvla) · [训练脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/train_book_11_8.py) · [动作记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/11-8/actions.json) · [Diffusion Policy](https://arxiv.org/abs/2303.04137) · [π0](https://arxiv.org/abs/2410.24164) · [ACT](https://arxiv.org/abs/2304.13705) · [配对重放实验](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/replay_book_11_8.py) · [实时动作分块研究](https://arxiv.org/abs/2506.07339) · [V-JEPA 2](https://arxiv.org/abs/2506.09985) · [π0.5](https://arxiv.org/abs/2504.16054) · [π0.7 研究介绍](https://www.pi.website/blog/pi07) · [原始记录与复现步骤](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/11-8) · [LIBERO](https://arxiv.org/abs/2306.03310) · [LIBERO-PRO](https://arxiv.org/abs/2510.03827) · [SimplerEnv](https://arxiv.org/abs/2405.05941) · [CALVIN](https://arxiv.org/abs/2112.03227) · [Voyager](https://arxiv.org/abs/2305.16291) · [GR00T N1](https://arxiv.org/abs/2503.14734) · [后续开源项目](https://github.com/NVIDIA/Isaac-GR00T)
> lab: 冻结预训练 SmolVLM，训练三个动作头，在四格书架模拟器上重放 112 张自制图对应的任务，比较新摆法、换颜色指令与一次移动落空。
### 夹爪走偏一步，怎样让它学会回来
- 机器人学基础：状态、动作空间、运动学、控制 ~12
- 模仿学习：行为克隆与 DAgger
- 强化学习在机器人上的挑战：样本效率、sim2real
- 机器人数据：遥操作、Open X-Embodiment、DROID ~12
### 给视觉语言模型装上动作头，它能取对书吗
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
> goal: 从字段的版面位置追到识别与结构恢复，学会保留证据、区分错字和错格，设计可复核的 PDF 解析流程。
> verified: 2026-12-20
> src: [第一组混合页原件](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/11-9/01-mixed.pdf) · [图像到数学标记的研究](https://github.com/harvardnlp/im2markup) · [Donut](https://arxiv.org/abs/2111.15664) · [Nougat](https://arxiv.org/abs/2308.13418) · [GOT](https://arxiv.org/abs/2409.01704) · [Qwen-VL](https://arxiv.org/abs/2308.12966) · [后续视觉模型](https://github.com/QwenLM/Qwen3-VL) · [InternVL](https://github.com/OpenGVLab/InternVL) · [olmOCR](https://arxiv.org/abs/2502.18443) · [MinerU2.5](https://arxiv.org/abs/2509.22186) · [olmOCR 项目](https://github.com/allenai/olmocr) · [MinerU 项目](https://github.com/opendatalab/MinerU) · [ChartQA](https://arxiv.org/abs/2203.10244) · [TrOCR](https://arxiv.org/abs/2109.10282) · [DocVQA](https://arxiv.org/abs/2007.00398) · [多页文档问答](https://arxiv.org/abs/2212.05935) · [ColPali](https://arxiv.org/abs/2407.01449) · [pdfplumber](https://github.com/jsvine/pdfplumber) · [RapidOCR 的固定版本](https://pypi.org/project/rapidocr-onnxruntime/1.4.4/) · [实验说明与失败记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/tree/main/docs/experiments/11-9) · [生成和评测脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/eval_book_11_9.py) · [TEDS](https://arxiv.org/abs/1911.10683) · [OmniDocBench 项目](https://github.com/opendatalab/OmniDocBench) · [《中华人民共和国个人信息保护法》](https://www.spp.gov.cn/spp/zdgz/202108/t20210820_527240.shtml) · [OpenCV 的归一化相关匹配](https://docs.opencv.org/4.x/df/dfb/group__imgproc__object.html) · [平移实验程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/perturb_book_11_9.py) · [逐字段记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/11-9/perturb.json) · [OCRmyPDF 的文档](https://ocrmypdf.readthedocs.io/en/stable/errors.html) · [识别错误与下游检索的研究](https://arxiv.org/abs/2605.00911) · [复跑说明](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/11-9/README.md)
> lab: 自制五组题，每组保存四种 PDF，共 20 份。两张表、两栏、柱图和分式共用一套模板。实跑三条路径，核对 160 个字段和全部漏读、误读。追加 70 个位移版本和 30 份同图异文对照。
### 右边表格的第三行，单位究竟在哪一格
- 传统 OCR：检测 + 识别 ~12
- 版面分析：区域检测、阅读顺序 ~12
- 表格结构识别与还原，进阶实验以页眉配准校正整页平移 ~12
- 公式识别：LaTeX OCR
- OCR-free 端到端：Donut、Nougat、GOT
- 基于 VLM 的文档解析：Qwen-VL、InternVL、olmOCR、MinerU ~15
- 图表理解与数据抽取
- 手写体与多语言 OCR
- 文档问答：DocVQA、长文档多页
- 视觉检索文档：ColPali ~12
### 整页认对七个字段，为什么二十份都没过关
- PDF 的类型：文本型、扫描型、混合
- 精度与成本：何时用传统管线，何时用 VLM
- 结构化输出：Markdown / JSON / HTML
- 评估：编辑距离、TEDS、字段准确率与同图不同文字层的核对误报
- 隐私与合规：敏感文档处理
