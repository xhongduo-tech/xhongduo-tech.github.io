import catalog from './paper-catalog.json' with { type: 'json' }

const prerequisitesByTrack = {
  'model-mechanics': ['transformer-computation'],
  'training-systems': ['data-gradient-update'],
  'training-post-training': ['instruction-tuning'],
  'inference-systems': ['inference-performance-model'],
  'reasoning-agents': ['test-time-search'],
  'reliability-understanding': ['evaluation-statistics'],
  'multimodal-understanding': ['multimodal-representation'],
}
export const paperTrack = {
  id: 'paper-reading',
  title: '论文研读',
  description: '逐篇拆解重要论文的问题、方法、证据和复现边界，不把论文成绩写成个人实测。',
  topics: catalog.map(paper => ({
    id: `paper-${paper.id}`,
    title: paper.title,
    titleEn: paper.title,
    question: `这篇论文提出了什么机制，证据如何支持主张，哪些内容能够复算或复现？`,
    prerequisites: prerequisitesByTrack[paper.track],
    mechanism: `梳理论文的问题、方法、关键假设、实验设计和结论边界，区分论文声称、可复算事实与后续改进。`,
    implementation: `优先定位官方代码、模型和数据入口，选择一个最小可复算组件，固定版本并记录与论文描述的差异。`,
    evidence: `优先复算小图、指标或样例，保留环境和原始输出；不把论文结果写成个人复现，未复现部分明确标注。`,
    year: paper.year,
    url: paper.url,
    track: paper.track,
    collection: 'papers',
  })),
}
