<script setup lang="ts">
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'

const { lang, theme } = useData()
const english = computed(() => lang.value === 'en-US')
const copy = computed(() => ({
  code: theme.value.notFound?.code ?? '404',
  title: theme.value.notFound?.title ?? (english.value ? 'Page not found' : '页面未找到'),
  quote: theme.value.notFound?.quote ?? '',
  linkLabel: theme.value.notFound?.linkLabel ?? (english.value ? 'Go home' : '返回首页'),
  linkText: theme.value.notFound?.linkText ?? (english.value ? 'Go home' : '返回首页'),
}))
</script>

<template>
  <div class="not-found-page">
    <p class="code">{{ copy.code }}</p>
    <h1 class="title">{{ copy.title }}</h1>
    <div class="divider" />
    <blockquote class="quote">{{ copy.quote }}</blockquote>
    <div class="action">
      <a class="link" :href="withBase(english ? '/en/' : '/')" :aria-label="copy.linkLabel">{{ copy.linkText }}</a>
    </div>
  </div>
</template>
