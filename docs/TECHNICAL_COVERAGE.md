# 技术目录与补充方向

2026 年 12 月 26 日复核。全书可按章连续学习，论文按技术问题对读，工程专题按故障现象查找。下面分别说明现有目录的覆盖程度和仍缺少的证据。

| 栏目 | 已覆盖 | 仍需补充 |
| --- | --- | --- |
| [LLM 全书](https://xhongduo-tech.github.io/book/) | 5 卷、15 部分、145 章、472 节均有正文。3,655 个知识点均有图解和练习。详见[逐章记录](BOOK_CHAPTER_REVIEW.md)与本轮新增的 [11 个实验](BOOK_FRONTIERS.md)。 | 书内算例刻意控制了变量，涉及真实硬件、服务成本和长期行为的判断仍需用对应版本复测。 |
| [论文精读](https://xhongduo-tech.github.io/article/) | 逐段 305 篇，选段 184 篇，专题 759 篇。共 1,248 篇精读和 1,248 道自测。 | [来源索引](PAPER_PROGRESS.md)中另有 1 条已撤回。统计按来源记录，可能包含同一研究的不同版本。专题稿按页定位，原文自读页与精读页有交集。 |
| [项目实验](https://xhongduo-tech.github.io/project/) | 算力服务器 36 篇、推理算法 78 篇、部署实战 34 篇。另有 10 个动手实验、145 个章末实验和 11 个毕业环节。 | 新增 11 篇中算力服务器占 4 篇、部署实战占 5 篇。跨机网络、真实设备和长期线上表现尚需验证。 |

## 目录为什么这样排

全书先建立数学、编程和语言模型基础，再进入训练、对齐、推理、应用、评测与实践。同一问题在不同章节出现时，先弄清机制，再检验成立条件。以缓存为例，先在 [5.2.2](https://xhongduo-tech.github.io/book/5-2/s2/) 判断哪些位置可见，到 [9.10.2](https://xhongduo-tech.github.io/book/9-10/s2/) 逐层计算容量，最后在 [14.2.3](https://xhongduo-tech.github.io/book/14-2/s3/) 检查长程信息究竟由哪条路径保存。版本变化快的工程细节适合放入可独立替换的实验，保持基础章节和读者书签稳定。

论文目录保留 114 条原有路线和角标位置。新增的 [759 篇专题精读](https://xhongduo-tech.github.io/article/?depth=专题)按问题定位方法、证据和边界，共 2,277 处页码对照。合并后按主分类统计，评测与安全 213 篇，多模态 189 篇，对齐与推理 173 篇，模型架构 152 篇，基础方法 144 篇，预训练 142 篇，系统工程 139 篇，检索与应用 96 篇。

## 从新技术回到可验证的问题

| 要验证的判断 | 正文与对读 | 工程复算和一手资料 |
| --- | --- | --- |
| 异步存档何时可以覆盖旧参数，何时可以从磁盘恢复 | [7.9.3](https://xhongduo-tech.github.io/book/7-9/s3/) · [流水线里的权重版本](https://xhongduo-tech.github.io/article/#route-62) | [模拟缺片和提前覆盖](https://xhongduo-tech.github.io/project/ai-servers/async-checkpoint/) · [PyTorch 分布式检查点](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) |
| 不同层各自命中时，能否从同一位置继续解码 | [9.10.2](https://xhongduo-tech.github.io/book/9-10/s2/) · [混合层与状态缓存](https://xhongduo-tech.github.io/article/#route-75) | [求两个缓存组的共同恢复点](https://xhongduo-tech.github.io/project/llm-inference/hybrid-kv/) · [vLLM 混合缓存设计](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/) |
| 两个工具并行、一个步骤重试，如何对齐耗时、授权和费用 | [10.13.5](https://xhongduo-tech.github.io/book/10-13/s5/) · [工具委托的验收](https://xhongduo-tech.github.io/article/#route-90) | [重建一次任务的执行轨迹](https://xhongduo-tech.github.io/project/inference-deployment/agent-traces/) · [OpenTelemetry 智能体追踪](https://opentelemetry.io/blog/2026/agent-harness-genai-instrumentation/) |

## 第三轮实验与待验证问题

[前沿实验目录](https://xhongduo-tech.github.io/book/#frontiers)按三个问题组织，每行可进入书中实验、论文和工程案例。下表说明各项结果能支持的判断。

| 实验 | 已核对 | 仍需验证 |
| --- | --- | --- |
| [分布式训练恢复](https://xhongduo-tech.github.io/project/restart-drill/) | 本机双进程，CPU 与 Gloo，比较不中断运行和恢复后的样本顺序、权重与动量。 | 两台物理机上复测共享存储可见性、重新会合、跨节点通信与世界大小变化。 |
| [实时音视频](https://xhongduo-tech.github.io/project/voice-replay/) | 用合成事件复算首音、打断残余和断线后连续交付的帧。对照[音画时间线](https://xhongduo-tech.github.io/project/llm-inference/modality-clock/)检查帧是否已到达模型。 | 接入真实音频回环、视频编码器与网络，按并发和抖动分层测量。 |
| [智能体长期评测](https://xhongduo-tech.github.io/project/judge-panel/) | 固定八项合成任务，交叉比较评委与模型版本，按同源任务组计算覆盖率差值。 | 扩大独立任务组，保留跨月结果与人工复核，分开报告任务分布、模型与评委变化。 |
