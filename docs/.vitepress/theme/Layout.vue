<script setup lang="ts">
import { computed } from 'vue'
import { Content, useData, withBase } from 'vitepress'
import { topics } from '../data/topics.mjs'
import ContactGate from './ContactGate.vue'
import ThemeToggle from './ThemeToggle.vue'

const { page, frontmatter } = useData()
const home = computed(() => page.value.relativePath === 'index.md')
const article = computed(() => frontmatter.value.kind === 'article')
const linkedTopic = computed(() => topics.find(topic => topic.id === frontmatter.value.topicId))
const notes = computed(() => Array.isArray(frontmatter.value.notes)
  ? frontmatter.value.notes.filter(note => note?.title && note?.text)
  : [])
const date = computed(() => {
  const value = frontmatter.value.updated || frontmatter.value.date
  return value instanceof Date ? value.toISOString().slice(0, 10) : value ? String(value).slice(0, 10) : ''
})
</script>

<template>
  <div class="site-shell">
    <header class="site-header">
      <div class="site-brand">
        <a class="site-wordmark" :href="withBase('/')">xuhongduo's blog</a>
        <ThemeToggle />
      </div>
      <ContactGate />
    </header>

    <main v-if="home" class="home-layout"><Content /></main>
    <main v-else-if="article" class="article-layout" :class="{ 'with-notes': notes.length }">
      <div class="article-meta">
        <a :href="withBase('/')">← 全部文章</a>
        <time v-if="date" :datetime="date">{{ date }}</time>
        <span v-if="frontmatter.status === 'reviewed'" class="initial-badge">初稿</span>
        <a v-if="linkedTopic" :href="withBase(`/#${linkedTopic.id}`)">{{ linkedTopic.title }}</a>
      </div>
      <article class="vp-doc"><Content /></article>
      <aside v-if="notes.length" class="article-notes" aria-label="文章备注">
        <p class="article-notes-heading">备注</p>
        <section v-for="note in notes" :key="note.title" class="article-note">
          <h2>{{ note.title }}</h2>
          <p>{{ note.text }}</p>
        </section>
      </aside>
    </main>
    <main v-else class="not-found">
      <h1>页面未找到</h1>
      <a :href="withBase('/')">返回首页</a>
    </main>
  </div>
</template>
