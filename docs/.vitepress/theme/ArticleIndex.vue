<script setup lang="ts">
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'
import { data as articles } from '../data/articles.data'

const { lang } = useData()
const english = computed(() => lang.value === 'en-US')
const localizedArticles = computed(() => articles.filter(article => english.value ? article.url.startsWith('/en/') : !article.url.startsWith('/en/')))

withDefaults(defineProps<{ limit?: number }>(), { limit: 0 })
</script>

<template>
  <div v-if="localizedArticles.length" class="article-index">
    <a
      v-for="article in limit ? localizedArticles.slice(0, limit) : localizedArticles"
      :key="article.url"
      :href="withBase(article.url)"
      class="article-entry"
    >
      <div class="article-entry-heading">
        <h3>{{ article.title }}</h3>
        <time v-if="article.date" :datetime="article.date">{{ article.date }}</time>
      </div>
      <p v-if="article.description">{{ article.description }}</p>
      <div class="article-entry-meta">
        <span>{{ english ? 'Article' : '文章' }}</span>
        <span v-if="article.topic">{{ article.topic }}</span>
      </div>
    </a>
  </div>
  <div v-else class="publication-empty articles-empty">
    <h3>{{ english ? 'No published articles yet' : '还没有正式文章' }}</h3>
    <p>{{ english ? 'Reviewed learning, source-reading and experimental notes will appear here.' : '经过核对的学习、源码与实验记录会发布在这里。' }}</p>
  </div>
</template>
