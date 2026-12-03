import { applicationEngineeringTrack, topicExtensions, trainingSystemsTrack } from './topic-extensions.mjs'
import { expertTopicExtensions } from './topic-expert-extensions.mjs'
import { foundationTrack } from './foundation-track.mjs'
import { paperTrack } from './paper-topics.mjs'

const coreTopicTracks = [
  {
    id: 'model-mechanics',
    title: '模型机制',
    description: '先理解目标函数和计算图，再讨论架构变体；不把数学名词单独当成专题。',
    topics: [
      {
        id: 'language-modeling',
        title: '语言建模：从概率分解到训练目标',
        question: '下一个 token 预测为什么能训练语言模型，又不能直接证明什么能力？',
        prerequisites: ['tokenization-and-representation'],
        mechanism: '推导联合概率的自回归分解、交叉熵与 KL 散度，区分分布拟合、记忆和任务能力。',
        implementation: '对应 tokenizer、logits、标签移位和损失归约，核对词表、掩码与批次维度的真实形状。',
        evidence: '用可控语料比较训练损失、独立样本和反例，避免把 loss 下降直接写成能力增强。',
      },
      {
        id: 'transformer-computation',
        title: 'Transformer：前向计算与梯度路径',
        question: '一个 token 的表示如何经过注意力、MLP 和残差路径，并在训练中被更新？',
        prerequisites: ['language-modeling'],
        mechanism: '推导注意力、归一化、残差和 MLP 的张量变换，追踪前向状态与反向梯度。',
        implementation: '用最小 PyTorch 实现对应真实模块，逐层核对参数、激活和梯度，而不是只画架构图。',
        evidence: '通过手算小例子、梯度检查和模块消融验证实现，说明数值误差与简化边界。',
      },
      {
        id: 'attention-position-context',
        title: '注意力、位置与上下文窗口',
        question: '注意力如何混合信息，位置编码如何影响顺序、相对距离和长上下文外推？',
        prerequisites: ['transformer-computation'],
        mechanism: '统一 QKV、因果掩码、RoPE 与注意力变体，分析上下文长度对计算和表示的影响。',
        implementation: '对照训练态与增量态的掩码、位置和缓存输入，解释 MQA、GQA、MLA 改变的状态。',
        evidence: '用位置扰动、长度泛化和注意力变体对照检查结论，不把注意力图当作因果解释。',
      },
      {
        id: 'architecture-efficiency',
        title: '架构变体：稀疏专家、状态空间与混合模型',
        question: '不同序列架构在质量、计算、状态和并行性之间交换了什么？',
        prerequisites: ['attention-position-context'],
        mechanism: '比较稀疏路由、递归状态和注意力混合的计算不变量，明确理论复杂度成立的条件。',
        implementation: '追踪专家路由、状态更新和并行扫描的真实入口，区分论文模型与工程实现。',
        evidence: '在同参数、同数据或同预算下比较质量和资源，拒绝脱离条件的“全面替代”结论。',
      },
    ],
  },
  {
    id: 'training-post-training',
    title: '训练与后训练',
    description: '沿数据、目标和参数更新解释行为变化，区分指令遵循、偏好、推理和能力迁移。',
    topics: [
      {
        id: 'data-gradient-update',
        title: '从训练样本到参数更新',
        question: '一条训练数据经过哪些变换，最终怎样改变模型参数？',
        prerequisites: ['language-modeling'],
        mechanism: '连接采样、批次化、损失掩码、反向传播和优化器状态，明确每个张量的责任。',
        implementation: '追踪 data collator、loss 和 optimizer step，核对有效 token 数与学习率调度。',
        evidence: '固定单批数据检查损失和更新方向，再通过小范围对照排除数据管线错误。',
      },
      {
        id: 'pretraining-scale',
        title: '预训练：数据质量、计算预算与缩放',
        question: '数据、参数和计算增加时，哪些规律可以外推，哪些必须重新验证？',
        prerequisites: ['data-gradient-update', 'transformer-computation'],
        mechanism: '分析数据去重、质量配比、计算最优和缩放定律的假设，区分拟合区间与外推。',
        implementation: '对应数据版本、token 预算、分布式并行和混合精度配置，记录实际训练条件。',
        evidence: '保留数据审计、训练曲线和独立评测，不把公开模型的论文结果写成个人训练结果。',
      },
      {
        id: 'instruction-tuning',
        title: '指令微调：模板、损失掩码与遗忘',
        question: '指令数据如何改变模型行为，为什么模板或掩码错误足以颠覆结论？',
        prerequisites: ['data-gradient-update'],
        mechanism: '推导监督微调的标签位置与损失范围，分析灾难性遗忘和参数高效微调的约束。',
        implementation: '对照 chat template、特殊 token、LoRA 注入点和有效标签，固定数据顺序与训练配置。',
        evidence: '同时评测目标任务和保留能力，加入未训练指令与反例，定位过拟合和遗忘。',
      },
      {
        id: 'preference-optimization',
        title: '偏好学习：奖励模型与直接偏好优化',
        question: '偏好标签如何变成优化信号，DPO 与训练奖励模型有什么本质差别？',
        prerequisites: ['reward-modeling-audit'],
        mechanism: '从 Bradley–Terry 模型推导奖励学习和 DPO，分析参考策略、隐式奖励与偏好假设。',
        implementation: '核对 chosen/rejected 模板、参考模型、log-prob 和损失项，避免数据路径错配。',
        evidence: '检查偏好准确率、长度偏差和分布外样本，用奖励作弊案例界定过度优化。',
      },
      {
        id: 'rlhf-policy-constraint',
        title: 'RLHF：PPO、KL 约束与训练稳定性',
        question: '奖励最大化为什么需要策略约束，PPO 的稳定性来自哪些近似？',
        prerequisites: ['preference-optimization'],
        mechanism: '从策略梯度推导优势、裁剪和 KL 惩罚，区分理论目标与实现中的方差控制。',
        implementation: '追踪 rollout、log-prob、价值估计、优势归一化和参考模型之间的数据流。',
        evidence: '记录奖励、KL、长度和有效样本，利用种子与消融识别不稳定和奖励投机。',
      },
      {
        id: 'rlvr-reasoning',
        title: 'RLVR 与推理训练：GRPO、验证器和过程信号',
        question: '可验证奖励如何训练推理，验证器错误和过程奖励会带来什么偏差？',
        prerequisites: ['rlhf-policy-constraint', 'post-training-systems'],
        mechanism: '推导组相对优势和 RLVR 目标，比较结果奖励、过程奖励与在线策略蒸馏。',
        implementation: '对应采样组、验证器、奖励归一化、权重同步及 off-policy 修正的真实路径。',
        evidence: '分别报告验证准确率、独立任务表现和推理成本，检查伪推理、奖励漏洞与退化。',
      },
      {
        id: 'distillation-transfer',
        title: '蒸馏与能力迁移：Logits、轨迹和在线数据',
        question: '教师模型的哪些信息能被学生继承，蒸馏失败时损失的是什么？',
        prerequisites: ['instruction-tuning'],
        mechanism: '比较软标签、推理轨迹、拒绝采样和在线策略蒸馏的目标及分布差异。',
        implementation: '对齐教师与学生的词表、模板、温度和样本来源，记录数据生成与筛选过程。',
        evidence: '用独立任务和难度分层衡量迁移，区分记忆教师答案、学习风格和获得能力。',
      },
    ],
  },
  {
    id: 'inference-systems',
    title: '推理系统',
    description: '从输出分布进入缓存、内核和调度，把每个优化同时连接到正确性与测量证据。',
    topics: [
      {
        id: 'decoding-output-distribution',
        title: '解码与采样：从 Logits 到输出分布',
        question: '温度、top-p、停止条件和采样随机性如何共同决定一次生成？',
        prerequisites: ['language-modeling'],
        mechanism: '推导 softmax、logits 处理和采样变换，区分分布改变、随机种子与实现差异。',
        implementation: '追踪 logits processor、sampler、停止条件和流式输出，保持前后端参数一致。',
        evidence: '固定种子与输入做逐 token 对照，同时用多种子实验避免由单次输出推断质量。',
      },
      {
        id: 'kv-cache-incremental-attention',
        title: 'KV Cache：增量注意力与状态正确性',
        question: '为什么缓存不改变输出，哪些布局、位置或掩码错误会悄悄破坏等价性？',
        prerequisites: ['attention-position-context', 'decoding-output-distribution'],
        mechanism: '推导有无缓存的增量注意力等价性，明确 K/V 形状、位置索引和因果边界。',
        implementation: '追踪缓存写入、读取、分页和批内布局，覆盖 prefill 与 decode 两条路径。',
        evidence: '逐 token 比较无缓存参考实现，并覆盖变长序列、换批、驱逐和长上下文边界。',
      },
      {
        id: 'inference-performance-model',
        title: 'Prefill、Decode 与性能模型',
        question: '延迟和吞吐分别被计算、带宽、启动开销还是排队支配？',
        prerequisites: ['kv-cache-incremental-attention'],
        mechanism: '建立 FLOPs、访存量、算术强度和 Roofline 模型，解释 TTFT、TPOT 与批量效应。',
        implementation: '将模型阶段对应到内核、内存和运行时事件，区分设备执行与端到端请求时间。',
        evidence: '固定模型、输入长度、批量和硬件测量，报告分布与原始数据而不是单个最优值。',
      },
      {
        id: 'memory-reuse-compression',
        title: '显存管理：分页、前缀复用与 KV 压缩',
        question: '提高显存利用率或复用历史状态时，正确性和收益边界在哪里？',
        prerequisites: ['kv-cache-incremental-attention', 'inference-performance-model'],
        mechanism: '分析分页、引用计数、前缀命中和 KV 驱逐对状态一致性与显存占用的影响。',
        implementation: '对应 block table、缓存生命周期、哈希键和压缩策略，覆盖并发请求与释放路径。',
        evidence: '用碎片化、共享前缀和缓存失效场景同时验证输出、显存和延迟。',
      },
      {
        id: 'quantization-accuracy',
        title: '量化：权重、激活、KV 与精度边界',
        question: '低比特表示何时节省真实资源，何时只改变格式却没有端到端收益？',
        prerequisites: ['inference-performance-model'],
        mechanism: '推导舍入、缩放、分组与校准误差，区分权重、激活和 KV 量化的敏感性。',
        implementation: '核对量化格式、内核支持、反量化位置和混合精度回退，避免名义比特数误导。',
        evidence: '在同硬件同批量下测量显存、速度和逐例质量，保留离群值与失败任务。',
      },
      {
        id: 'attention-kernels-execution',
        title: '注意力内核：FlashAttention、融合与执行图',
        question: '算法等价的分块计算为什么能减少显存流量，运行时又增加了哪些约束？',
        prerequisites: ['attention-position-context', 'inference-performance-model'],
        mechanism: '推导在线 softmax 和分块注意力，分析共享内存、寄存器、融合及 CUDA Graph 条件。',
        implementation: '对照参考注意力与真实内核入口，记录数据类型、形状和动态图限制。',
        evidence: '先验证数值误差，再用 profiler 分解内核时间与启动开销，避免只比较墙钟时间。',
      },
      {
        id: 'speculative-decoding-correctness',
        title: '推测解码：分布不变性与收益模型',
        question: '草稿模型如何加速目标模型而不改变输出分布，什么负载下反而更慢？',
        prerequisites: ['decoding-output-distribution', 'inference-performance-model'],
        mechanism: '推导接受—拒绝规则和目标分布不变性，建立接受率、草稿成本与验证成本模型。',
        implementation: '追踪草稿、验证、回滚和采样参数，覆盖树状草稿与多 token 变体。',
        evidence: '分别验证分布等价和端到端收益，报告输入领域、批量与接受率对结果的影响。',
      },
      {
        id: 'serving-scheduling',
        title: '服务调度：连续批处理、分块 Prefill 与抢占',
        question: '调度器如何在吞吐、公平性和单请求延迟之间做取舍？',
        prerequisites: ['inference-performance-model'],
        mechanism: '建立排队与连续批处理模型，分析分块 prefill、准入、抢占和优先级的不变量。',
        implementation: '追踪请求状态机、调度周期和显存准入，关联实际 serving 引擎的执行路径。',
        evidence: '用可重放的混合负载测量尾延迟、吞吐和饥饿，不能只用单请求基准代替服务评测。',
      },
      {
        id: 'distributed-serving-slo',
        title: '分布式服务：模型并行、PD 解耦与 SLO',
        question: '跨设备并行和 Prefill–Decode 解耦何时改善服务，何时被通信开销吞没？',
        prerequisites: ['serving-scheduling', 'memory-reuse-compression'],
        mechanism: '分析张量、流水线和专家并行的通信，以及 PD 解耦的传输、容量与故障边界。',
        implementation: '对应通信组、缓存传输、路由和副本状态，记录网络、拓扑与故障处理。',
        evidence: '在同模型同 SLO 下比较资源效率和尾延迟，纳入扩容、抖动与故障场景。',
      },
    ],
  },
  {
    id: 'reasoning-agents',
    title: '推理时计算与 Agent',
    description: '把更长的思考、搜索和工具执行视为有成本的计算过程，并保留完整状态与风险边界。',
    topics: [
      {
        id: 'test-time-search',
        title: '推理时计算：采样、搜索与自适应预算',
        question: '增加采样、搜索或修订何时提升质量，何时只是增加成本或放大偏差？',
        prerequisites: ['decoding-output-distribution', 'rlvr-reasoning'],
        mechanism: '比较并行采样、验证器搜索、序列修订和预算控制，建立质量—成本关系。',
        implementation: '追踪样本生成、评分、搜索状态和早停条件，防止训练与评测验证器混用。',
        evidence: '在相同模型和计算预算下比较方法，报告多样性、失败搜索和成本分布。',
      },
      {
        id: 'tool-integrated-reasoning',
        title: '工具集成推理：参数、结果与环境反馈',
        question: '模型怎样把自然语言推理转化为可执行调用，并从环境反馈中修正？',
        prerequisites: ['decoding-output-distribution'],
        mechanism: '分析工具 schema、参数生成、结果观察和环境状态转移，区分模型计划与真实执行。',
        implementation: '保留请求、参数、返回和重试的完整协议轨迹，核对超时与幂等处理。',
        evidence: '分别评测参数正确性、工具结果和最终答案，注入错误反馈检查恢复能力。',
      },
      {
        id: 'agent-state-memory',
        title: 'Agent 状态：规划、记忆与多步执行',
        question: '一个 Agent 在多步执行中真正保留了什么状态，失败能否被定位？',
        prerequisites: ['tool-integrated-reasoning'],
        mechanism: '区分上下文、外部记忆、规划状态和检查点，分析误差在多步轨迹中的传播。',
        implementation: '建立可检查的事件日志和状态快照，避免只记录最终回答或隐藏重试。',
        evidence: '用长程任务、中途故障和记忆污染测试成功率、恢复率与额外成本。',
      },
      {
        id: 'agent-security',
        title: 'Agent 安全：沙箱、权限与提示注入',
        question: '当外部内容能够影响工具调用时，怎样约束真实执行风险？',
        prerequisites: ['agent-state-memory'],
        mechanism: '建模不可信内容、指令层级、工具权限和数据外泄路径，区分模型判断与系统隔离。',
        implementation: '对应沙箱、资源限制、审批和审计日志，检查权限是否贯穿每个执行入口。',
        evidence: '用直接和间接提示注入、越权工具及副作用测试防御，不将拒答等同于安全。',
      },
    ],
  },
  {
    id: 'evaluation-evidence',
    title: '评测与实验',
    description: '评测不是专题之外的附属环节，而是所有机制、训练和系统主张共同的证据基础。',
    topics: [
      {
        id: 'evaluation-statistics',
        title: '评测设计：任务、指标与统计不确定性',
        question: '一个分数在什么条件下能支持能力或系统结论？',
        prerequisites: ['language-modeling'],
        mechanism: '分析样本构造、指标、评审一致性和置信区间，区分测量误差与真实差异。',
        implementation: '固定数据版本、评分代码和评审配置，保存逐例输入、输出与判定。',
        evidence: '通过人工抽查、评审对照和重采样检查效度，公开失败样例与不适用场景。',
      },
      {
        id: 'capability-cost-evaluation',
        title: '能力与成本联合评测',
        question: '模型或方法的优势在计入推理长度、搜索和工具成本后是否仍成立？',
        prerequisites: ['evaluation-statistics', 'test-time-search'],
        mechanism: '联合建模正确率、过程质量、token、延迟和工具成本，防止只优化单一指标。',
        implementation: '统一预算、停止条件和成本统计口径，关联每次调用的原始轨迹。',
        evidence: '按难度和预算分层报告结果，检验结论对验证器、提示和种子的敏感性。',
      },
      {
        id: 'contamination-validity',
        title: '数据污染、过拟合与排行榜效度',
        question: '测试集进入训练或反复调参后，榜单分数还剩多少解释力？',
        prerequisites: ['evaluation-statistics', 'pretraining-scale'],
        mechanism: '区分精确重叠、近重复、任务适应和排行榜过拟合，分析污染对结论的影响。',
        implementation: '保留训练语料版本、去重与匹配流程，记录评测集被用于选择的次数。',
        evidence: '使用新构数据、时间切分和近重复审计交叉验证，不凭单一检测规则排除污染。',
      },
      {
        id: 'controlled-reproduction',
        title: '基线、消融与可复现实验',
        question: '怎样让一个改动的收益能够归因，并被另一个环境复核？',
        prerequisites: ['evaluation-statistics'],
        mechanism: '明确控制变量、随机性、消融和反例，区分必要条件和伴随变化。',
        implementation: '固定依赖、源码 commit、配置和运行入口，保留失败命令及排错修改。',
        evidence: '提供原始结果和重复运行分布，说明硬件或版本变化造成的不可比条件。',
      },
      {
        id: 'system-benchmarking',
        title: '系统测量：延迟、吞吐与尾部分布',
        question: '一次 benchmark 怎样避免把预热、排队或客户端噪声误算成系统收益？',
        prerequisites: ['inference-performance-model', 'controlled-reproduction'],
        mechanism: '分解客户端、队列、设备和网络时间，分析预热、稳态、并发与尾延迟。',
        implementation: '固定请求轨迹和采样窗口，保留 profiler、服务指标与原始事件时间。',
        evidence: '同条件重复对照并报告分布，检查缓存命中和负载差异是否污染结论。',
      },
    ],
  },
  {
    id: 'reliability-understanding',
    title: '可靠性与理解',
    description: '面对可解释性、安全和多模态问题，优先区分相关性、因果证据、行为倾向与真实风险。',
    topics: [
      {
        id: 'interpretability-intervention',
        title: '可解释性：特征、电路与因果干预',
        question: '怎样的证据才能说明某个表示或电路影响了模型行为？',
        prerequisites: ['transformer-computation'],
        mechanism: '区分激活相关、稀疏特征、电路假设和干预因果，明确解释范围。',
        implementation: '对应激活采集、特征学习、消融和激活替换路径，防止观测过程改变原行为。',
        evidence: '用跨提示、跨层和干预对照检验解释，保留反例与无法解释的方差。',
      },
      {
        id: 'cot-faithfulness',
        title: '思维链忠实性与可监督性',
        question: '可读推理是否代表真实计算过程，评估者又能从中监督什么？',
        prerequisites: ['interpretability-intervention', 'capability-cost-evaluation'],
        mechanism: '区分答案正确、推理可读、过程忠实和可监督性，分析隐藏计算与事后合理化。',
        implementation: '保留原始推理、扰动和干预轨迹，明确哪些内容被展示或截断。',
        evidence: '通过因果扰动和反事实检查忠实性，不用文字风格或人工偏好代替验证。',
      },
      {
        id: 'alignment-refusal',
        title: '安全对齐：偏好、拒答与失效模式',
        question: '安全训练如何改变帮助性和拒答行为，为什么拒答率不是完整安全指标？',
        prerequisites: ['preference-optimization', 'evaluation-statistics'],
        mechanism: '分析偏好约束、过度优化、指令层级和过度拒绝之间的作用与冲突。',
        implementation: '追踪安全数据、奖励、系统提示和拒答判定，区分策略行为与外部护栏。',
        evidence: '联合评测危险请求、良性请求和边界案例，报告过度拒绝及绕过条件。',
      },
      {
        id: 'multimodal-reasoning',
        title: '多模态模型：表示对齐、工具与推理',
        question: '视觉或音频信息进入语言模型后，能力来自表示、对齐、工具还是语言先验？',
        prerequisites: ['multimodal-representation', 'evaluation-statistics'],
        mechanism: '分析模态编码、投影、统一词元和跨模态对齐，区分感知错误与推理错误。',
        implementation: '追踪预处理、特征形状、位置与生成配置，记录工具调用和图像分辨率。',
        evidence: '设计无图、扰动图和跨模态反例，分离语言捷径、感知失败与组合推理。',
      },
    ],
  },
]

function withExtensions(track) {
  const combined = [...track.topics, ...(topicExtensions[track.id] || []), ...(expertTopicExtensions[track.id] || [])]
  const localTopics = new Map(combined.map(topic => [topic.id, topic]))
  const ordered = []
  const visiting = new Set()
  const visited = new Set()
  function append(topic) {
    if (visited.has(topic.id)) return
    if (visiting.has(topic.id)) throw new Error(`Topic cycle: ${topic.id}`)
    visiting.add(topic.id)
    for (const id of topic.prerequisites) {
      if (localTopics.has(id)) append(localTopics.get(id))
    }
    visiting.delete(topic.id)
    visited.add(topic.id)
    ordered.push(topic)
  }
  combined.forEach(append)
  return { ...track, topics: ordered }
}

export const topicTracks = [
  foundationTrack,
  withExtensions(coreTopicTracks[0]),
  withExtensions(trainingSystemsTrack),
  ...coreTopicTracks.slice(1, 4).map(withExtensions),
  withExtensions(applicationEngineeringTrack),
  ...coreTopicTracks.slice(4).map(withExtensions),
  paperTrack,
]

export const topics = topicTracks.flatMap(track => track.topics.map(topic => ({ ...topic, track: track.id })))
