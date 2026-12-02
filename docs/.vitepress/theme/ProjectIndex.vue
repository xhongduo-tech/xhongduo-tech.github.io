<script setup lang="ts">
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'
import { data as projects } from '../data/projects.data'

const { lang } = useData()
const english = computed(() => lang.value === 'en-US')
const localizedProjects = computed(() => projects.filter(project => english.value ? project.url.startsWith('/en/') : !project.url.startsWith('/en/')))
const areaLabels = computed(() => english.value ? {
  foundations: 'Model fundamentals',
  training: 'Training & post-training',
  inference: 'Inference systems',
  evaluation: 'Evaluation',
  applications: 'Applications',
} : {
  foundations: '模型基础',
  training: '训练与后训练',
  inference: '推理系统',
  evaluation: '评测与复现',
  applications: '应用与多模态',
})
const evidenceLabels = computed(() => english.value
  ? ['Implementation & environment', 'Baseline & controls', 'Reproduction', 'Raw observations']
  : ['实现与环境', '基线与对照', '复现步骤', '原始观察'])
</script>

<template>
  <div v-if="localizedProjects.length" class="article-index project-index">
    <a v-for="project in localizedProjects" :key="project.url" :href="withBase(project.url)" class="article-entry project-entry">
      <div class="article-entry-heading">
        <h3>{{ project.title }}</h3>
        <time v-if="project.date" :datetime="project.date">{{ project.date }}</time>
      </div>
      <p>{{ project.description }}</p>
      <p v-if="project.resultSummary" class="project-entry-result">
        <strong>{{ english ? 'Observed result' : '观察摘要' }}</strong>{{ project.resultSummary }}
      </p>
      <div class="article-entry-meta">
        <span>{{ english ? 'Project report' : '项目报告' }}</span>
        <span v-if="areaLabels[project.area]">{{ areaLabels[project.area] }}</span>
      </div>
      <ul class="project-entry-evidence" :aria-label="english ? 'Evidence included in this report' : '报告包含的证据'">
        <li v-for="label in evidenceLabels" :key="label">{{ label }}</li>
      </ul>
    </a>
  </div>
  <div v-else class="publication-empty projects-empty">
    <h3>{{ english ? 'No public project reports yet' : '还没有公开项目报告' }}</h3>
    <p>{{ english ? 'A project appears here only after it has a reproducible setup, baseline, raw observations and a record of limitations.' : '只有形成可复现环境、基线、原始观察和边界记录后，项目才会发布在这里。' }}</p>
  </div>
</template>
