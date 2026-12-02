<script setup lang="ts">
import { computed } from 'vue'
import { useData } from 'vitepress'
import ProjectIndex from './ProjectIndex.vue'

const { lang } = useData()
const english = computed(() => lang.value === 'en-US')
const copy = computed(() => english.value ? {
  title: 'Projects',
  description: 'A project is published as an inspectable body of evidence: a real implementation, controlled comparisons, reproduction steps and recorded limitations.',
  reports: 'Project reports',
  criteria: 'Publication standard',
  criteriaItems: [
    ['Implementation & environment', 'Pinned versions, source entry points, model, data and hardware where relevant.'],
    ['Baseline & raw observations', 'Reasonable controls, original measurements and failure examples.'],
    ['Reproduction & troubleshooting', 'Commands, configuration, expected outputs and changes made during debugging.'],
    ['Conclusion boundaries', 'What the evidence supports, and where the result cannot be generalized.'],
  ],
} : {
  title: '项目',
  description: '项目以一组可检查的证据公开：真实实现、对照比较、复现步骤和经过记录的结论边界。',
  reports: '项目报告',
  criteria: '公开标准',
  criteriaItems: [
    ['实现与环境', '固定版本、源码入口，以及相关的模型、数据与硬件条件。'],
    ['基线与原始观察', '合理对照、原始测量和失败样例。'],
    ['复现与排错', '命令、配置、预期输出，以及本人修改和排错记录。'],
    ['结论边界', '证据能够支持什么，以及不能外推到什么条件。'],
  ],
})
</script>

<template>
  <div class="projects-page">
    <header class="articles-header">
      <div class="articles-header-copy">
        <h1>{{ copy.title }}</h1>
        <p>{{ copy.description }}</p>
      </div>
    </header>

    <main>
      <section class="projects-list" aria-labelledby="project-list-heading">
        <div class="content-section-heading">
          <h2 id="project-list-heading">{{ copy.reports }}</h2>
        </div>
        <ProjectIndex />
      </section>

      <section class="project-criteria" aria-labelledby="project-criteria-heading">
        <div class="content-section-heading">
          <h2 id="project-criteria-heading">{{ copy.criteria }}</h2>
        </div>
        <ol class="project-criteria-list">
          <li v-for="(item, index) in copy.criteriaItems" :key="item[0]">
            <span>0{{ index + 1 }}</span>
            <div><h3>{{ item[0] }}</h3><p>{{ item[1] }}</p></div>
          </li>
        </ol>
      </section>
    </main>
  </div>
</template>
