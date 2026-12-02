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
      <a class="site-wordmark" :href="withBase('/')">xuhongduo's blog</a>
      <address class="site-contact" aria-label="联系方式">
        <a href="https://github.com/xhongduo-tech" target="_blank" rel="noopener noreferrer">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path fill="currentColor" d="M12 2a10 10 0 0 0-3.16 19.49c.5.09.68-.22.68-.48v-1.87c-2.78.6-3.37-1.18-3.37-1.18-.45-1.16-1.11-1.47-1.11-1.47-.91-.62.07-.61.07-.61 1 .07 1.53 1.03 1.53 1.03.9 1.53 2.34 1.09 2.91.83.09-.65.35-1.09.64-1.34-2.22-.25-4.56-1.11-4.56-4.94 0-1.09.39-1.98 1.03-2.68-.1-.25-.45-1.27.1-2.64 0 0 .84-.27 2.75 1.02A9.56 9.56 0 0 1 12 6.82c.85 0 1.71.12 2.51.34 1.91-1.29 2.75-1.02 2.75-1.02.55 1.37.2 2.39.1 2.64.64.7 1.03 1.59 1.03 2.68 0 3.84-2.34 4.68-4.57 4.93.36.31.68.92.68 1.85v2.73c0 .27.18.58.69.48A10 10 0 0 0 12 2Z" /></svg>
          <span>GitHub</span>
        </a>
        <a href="mailto:xuhongduo_1999@qq.com">
          <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="3" y="5" width="18" height="14" rx="2" /><path d="m4 7 8 6 8-6" /></svg>
          <span>xuhongduo_1999@qq.com</span>
        </a>
        <a href="tel:+8615510602710">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M8.4 3.5 5.8 4.6c-1 .5-1.4 1.6-1 2.6 2.3 6.1 5.9 9.8 12 12.1 1 .4 2.1 0 2.6-1l1.1-2.6-4.5-2-1.5 1.8c-2.9-1.5-4.8-3.4-6.3-6.3l1.8-1.5-1.6-4.2Z" /></svg>
          <span>+86 15510602710</span>
        </a>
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
