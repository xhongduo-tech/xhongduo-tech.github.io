# 技术目录与补充方向

2026 年 12 月 26 日复核。全书可按章连续学习，论文按技术问题对读，工程专题按故障现象查找。下面分别说明现有目录的覆盖程度和仍缺少的证据。

| 栏目 | 已覆盖 | 仍需补充 |
| --- | --- | --- |
| [LLM 全书](https://xhongduo-tech.github.io/book/) | 5 卷、15 部分、145 章、472 节均有正文。3,655 个知识点均有图解和练习。每章本轮重点修订一处，见[逐章记录](BOOK_CHAPTER_REVIEW.md)。 | 知识点有正文只能回答是否缺稿。涉及版本行为、硬件成本和评测时效的段落需要随实测和上游版本更新。 |
| [论文精读](https://xhongduo-tech.github.io/article/) | 489 篇都有导读、原文角标及自测，均纳入 114 条问题路线。原有 61 篇，本轮补齐 428 篇。逐段稿 305 篇，选段稿 184 篇。 | [来源索引](PAPER_PROGRESS.md)中还有 759 条可读来源没有精读稿，另有 1 条已撤回。自读页与精读页有交集，不能相加计算覆盖率。 |
| [项目实验](https://xhongduo-tech.github.io/project/) | 算力服务器 32 篇、推理算法 76 篇、部署实战 29 篇。另有 7 个交互实验、145 个章末实验和 11 个毕业环节。 | 推理原理占专题文章的 55%。本轮新增 15 篇提供可重复计算的教学例子。实际设备的瓶颈、真实流量下的失败率和账单仍需现场验证。 |

## 目录为什么这样排

全书先建立数学、编程和语言模型基础，再进入训练、对齐、推理、应用、评测与实践。同一问题在不同章节出现时，先弄清机制，再检验成立条件。以缓存为例，先在 [5.2.2](https://xhongduo-tech.github.io/book/5-2/s2/) 判断哪些位置可见，到 [9.10.2](https://xhongduo-tech.github.io/book/9-10/s2/) 逐层计算容量，最后在 [14.2.3](https://xhongduo-tech.github.io/book/14-2/s3/) 检查长程信息究竟由哪条路径保存。版本变化快的工程细节适合放入可独立替换的实验，保持基础章节和读者书签稳定。

论文目录保留原来的路线编号。新增 41 条路线覆盖先前未入路线的 179 篇。按每篇主分类统计，对齐与推理 83 篇，基础方法和系统工程各 69 篇，模型架构 68 篇，评测与安全 66 篇，多模态 55 篇，预训练 51 篇，检索与应用 28 篇。检索与应用的下一轮选题可以优先考虑跨来源证据冲突、长任务状态失效和端到端验收。

## 从新技术回到可验证的问题

| 要验证的判断 | 正文与对读 | 工程复算和一手资料 |
| --- | --- | --- |
| 异步存档何时可以覆盖旧参数，何时可以从磁盘恢复 | [7.9.3](https://xhongduo-tech.github.io/book/7-9/s3/) · [流水线里的权重版本](https://xhongduo-tech.github.io/article/#route-62) | [模拟缺片和提前覆盖](https://xhongduo-tech.github.io/project/ai-servers/async-checkpoint/) · [PyTorch 分布式检查点](https://docs.pytorch.org/docs/stable/distributed.checkpoint.html) |
| 不同层各自命中时，能否从同一位置继续解码 | [9.10.2](https://xhongduo-tech.github.io/book/9-10/s2/) · [混合层与状态缓存](https://xhongduo-tech.github.io/article/#route-75) | [求两个缓存组的共同恢复点](https://xhongduo-tech.github.io/project/llm-inference/hybrid-kv/) · [vLLM 混合缓存设计](https://docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager/) |
| 两个工具并行、一个步骤重试，如何对齐耗时、授权和费用 | [10.13.5](https://xhongduo-tech.github.io/book/10-13/s5/) · [工具委托的验收](https://xhongduo-tech.github.io/article/#route-90) | [重建一次任务的执行轨迹](https://xhongduo-tech.github.io/project/inference-deployment/agent-traces/) · [OpenTelemetry 智能体追踪](https://opentelemetry.io/blog/2026/agent-harness-genai-instrumentation/) |

## 下一轮建议按证据缺口排序

1. **跨节点训练故障恢复**。将异步存档与通信热点联测，固定模型、设备拓扑和软件版本。记录正常吞吐、故障后的恢复时间、重放步数以及恢复前后样本顺序是否一致。
2. **多模态流式服务**。沿[实时语音路线](https://xhongduo-tech.github.io/article/#route-41)补一套含打断、静音和重连的请求回放。分列首音延迟、尾部丢失和用户打断后多播放的时长。
3. **长期评测漂移**。把[验证器误判](https://xhongduo-tech.github.io/article/#route-83)、[多次作答覆盖率](https://xhongduo-tech.github.io/article/#route-84)与[配对回放](https://xhongduo-tech.github.io/project/inference-deployment/paired-canary/)放在同一批固定样本上。保存人工复核结论、版本差异和置信区间，分开分析评测器变化和模型变化。

上述三项是后续选题。本站没有用推演数据代替实机基准。
