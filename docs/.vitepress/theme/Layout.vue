<script setup lang="ts">
import { computed } from 'vue'
import { Content, useData, withBase } from 'vitepress'
import { topics } from '../data/topics.mjs'

const { page, frontmatter } = useData()
const home = computed(() => page.value.relativePath === 'index.md')
const article = computed(() => frontmatter.value.kind === 'article')
const linkedTopic = computed(() => topics.find(topic => topic.id === frontmatter.value.topicId))
const date = computed(() => {
  const value = frontmatter.value.updated || frontmatter.value.date
  return value instanceof Date ? value.toISOString().slice(0, 10) : value ? String(value).slice(0, 10) : ''
})
</script>

<template>
  <div class="site-shell">
    <header class="site-header">
      <a class="site-wordmark" :href="withBase('/')">大模型研习录</a>
      <address class="site-contact" aria-label="联系方式">
        <a href="https://github.com/xhongduo-tech" target="_blank" rel="noopener noreferrer">GitHub</a>
        <a href="mailto:xuhongduo_1999@qq.com">xuhongduo_1999@qq.com</a>
        <a href="tel:+8615510602710">+86 15510602710</a>
      </address>
    </header>

    <main v-if="home" class="home-layout"><Content /></main>
    <main v-else-if="article" class="article-layout">
      <div class="article-meta">
        <a :href="withBase('/')">← 全部文章</a>
        <time v-if="date" :datetime="date">{{ date }}</time>
        <a v-if="linkedTopic" :href="withBase(`/#${linkedTopic.id}`)">{{ linkedTopic.title }}</a>
      </div>
      <article class="vp-doc"><Content /></article>
    </main>
    <main v-else class="not-found">
      <h1>页面未找到</h1>
      <a :href="withBase('/')">返回首页</a>
    </main>
  </div>
</template>
