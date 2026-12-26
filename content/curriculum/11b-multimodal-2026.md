---
part: 11
title: 多模态
subtitle: 视觉、语音、视频与统一模型 —— 让语言模型看见、听见、生成
---
## 11.10 2026 多模态与世界模型 {pace=11}
> goal: 从一页练习册追到能交互的小车课，区分模型的输入路径、语音响应、视频生成和动作预测，判断哪些结果有证据支持。
> verified: 2026-12-26
> src: [LLaVA](https://arxiv.org/abs/2304.08485) · [它的 1.5 版](https://arxiv.org/abs/2310.03744) · [Chameleon](https://arxiv.org/abs/2405.09818) · [Gemma 4 技术报告](https://arxiv.org/abs/2607.02770) · [Gemini 的早期技术报告](https://arxiv.org/abs/2312.11805) · [Gemma 4 12B 指令版配置](https://huggingface.co/google/gemma-4-12B-it/blob/43c9d014b231474fa7212dbb48a762566c2b255d/config.json) · [统一模型实现说明](https://huggingface.co/docs/transformers/en/model_doc/gemma4_unified) · [LLaVA 1.5 7B 配置](https://huggingface.co/llava-hf/llava-1.5-7b-hf/blob/b234b804b114d9e37bb655e11cbbb5f5e971b7a9/config.json) · [本机测试脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/patches_book_11_10.py) · [实验记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/11-10/patches.json) · [Qwen3-Omni](https://arxiv.org/abs/2509.17765) · [BAGEL](https://arxiv.org/abs/2505.14683) · [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni) · [Moshi](https://arxiv.org/abs/2410.00037) · [Qwen2.5-Omni](https://arxiv.org/abs/2503.20215) · [EnCodec](https://arxiv.org/abs/2210.13438) · [LTX-2 论文](https://arxiv.org/abs/2601.03233) · [Veo 3.1](https://deepmind.google/models/veo/) · [Seedance 2.0](https://seed.bytedance.com/en/blog/seedance-2-0-official-launch) · [2.5](https://seed.bytedance.com/en/blog/one-take-creation-flexible-referencing-introducing-seedance-2-5) · [快手发布的可灵 3.0 说明](https://www.globenewswire.com/news-release/2026/02/05/3232837/0/en/Kling-AI-Launches-3-0-Model-Ushering-in-an-Era-Where-Everyone-Can-Be-a-Director.html) · [Wan 2.2 项目](https://github.com/Wan-Video/Wan2.2) · [LTX-2 项目](https://github.com/Lightricks/LTX-2) · [扩散 Transformer](https://arxiv.org/abs/2212.09748) · [视频生成综述](https://arxiv.org/abs/2604.06339) · [SkyReels-V2](https://arxiv.org/abs/2504.13074) · [OpenAI 的 Sora 停服公告](https://help.openai.com/en/articles/20001152-what-to-know-about-the-sora-discontinuation) · [VBench](https://arxiv.org/abs/2311.17982) · [Genie 4 的研究介绍](https://deepmind.google/blog/genie-4-a-new-generation-of-world-simulation/) · [模型卡](https://deepmind.google/models/model-cards/genie-4/) · [实验脚本](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/motion_book_11_10.py) · [DreamerV3](https://arxiv.org/abs/2301.04104) · [CoMAP](https://aclanthology.org/2026.emnlp-main.1200/) · [Policy and World Modeling Co-Training](https://arxiv.org/abs/2606.02388) · [V-JEPA 2](https://arxiv.org/abs/2506.09985) · [逐步记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/11-10/motion.json) · [C2PA 内容凭证规范](https://spec.c2pa.org/specifications/specifications/2.3/specs/C2PA_Specification.html) · [SynthID](https://deepmind.google/models/synthid/) · [《人工智能生成合成内容标识办法》](https://www.cac.gov.cn/2025-03/14/c_1743654684782215.htm) · [《人工智能法》第 50 条](https://ai-act-service-desk.ec.europa.eu/en/ai-act/article-50) · [欧委会的透明度实践守则说明](https://digital-strategy.ec.europa.eu/en/policies/code-practice-ai-generated-content) · [实际运行程序](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/tools/collisions_book_11_10.py) · [各图分组记录](https://github.com/xhongduo-tech/xhongduo-tech.github.io/blob/main/docs/experiments/11-10/collisions.json) · [WebRTC 统计规范](https://www.w3.org/TR/webrtc-stats/#dom-rtcinboundrtpstreamstats-jitterbufferdelay)
> lab: 对照 Gemma 4 12B Unified 技术报告和 LLaVA 1.5 配置，画出两条像素输入路径，实跑分辨率、64 个墨点位置与网格压缩对照。再拟合两个简化世界模型，比较 48 条路线的单步与六步误差。
### 同一处墨点，什么时候能影响整张图
- 三种可并存的选择：独立编码器与适配器、统一词元表示、原生多模态预训练
- 原生多模态：同一主干从预训练起就处理文本与图像 / 视频 / 音频 token
- 取消独立视觉塔：从像素块经投影、二维位置与归一化进入主干（Gemma 4 12B Unified）
- 多模态位置编码：图像二维位置、视频时间轴、音频时间戳的统一处理
- 视频理解的长序列问题：帧采样、token 压缩、与长上下文 / 稀疏注意力结合
- 视觉 token 的预算：分辨率、帧率与每图 token 数的折中，实测格内均值碰撞与位置判别上限
- 多模态 MoE：模态感知的路由与共享专家
### 助手开口以后，读者还能改问题吗
- 文本 + 图像 + 音频 + 视频输入，文本 + 语音输出的统一模型
- 流式语音对话：低延迟、可打断、全双工
- 思考者—说话者分离结构（Thinker–Talker）的设计思想
- 音频 token 化与神经编解码器的取舍
### 让小车碰壁时恰好响一声
- 2026 年的一条重要路线：原生音视频联合生成（画面、对白、音效、环境声同时生成）
- 代表系统：Veo 3.x、Seedance 2.x、Kling 3.0、Wan 2.x、LTX-2 等（以官方发布为准）
- 开放权重视频模型的进展：Wan、LTX 系列使本地与研究可用
- 扩散 Transformer（DiT）、流匹配训练与蒸馏加速
- 多镜头一致性、角色一致性与长视频：时长从几秒到分钟级
- 可控性：首尾帧、参考图、运动 / 相机控制、音频驱动
- Sora 应用与 API 的停服：产品级视频模型的商业风险与迁移预案
- 评测：人类偏好榜单 vs 自动指标，物理合理性与一致性的专项评测
### 按下减速键，还会撞到挡板吗
- 世界模型的定义：给定状态与动作，预测下一状态 / 观测
- Genie 4：可实时交互的生成式世界模拟
- 世界模型作为 agent 的训练环境：在想象中训练与规划
- 语言 agent 的世界模型：策略与世界模型联合训练、协同演化（CoMAP 与 PaW）
- 视频预训练与具身智能：VLA（视觉—语言—动作）模型
- 世界模型的评估难点：长程一致性、可控性与物理正确性
### 一份交互课件交给全班之前
- 生成内容的溯源：C2PA、水印与检测
- 深度伪造与合规：中国与欧盟的标识、披露要求（见 13.8）
- 多模态推理成本：视频理解的预填充开销与缓存策略
- 多模态提示注入：图像 / 音频中的隐藏指令
