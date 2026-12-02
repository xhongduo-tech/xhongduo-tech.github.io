<script setup lang="ts">
import { onMounted, ref } from 'vue'

const dark = ref(false)
const label = () => dark.value ? '切换到浅色模式' : '切换到深色模式'

function applyTheme(value: 'light' | 'dark') {
  dark.value = value === 'dark'
  document.documentElement.classList.toggle('dark', dark.value)
  try { localStorage.setItem('vitepress-theme-appearance', value) } catch { /* Storage is optional. */ }
}

onMounted(() => {
  try {
    const stored = localStorage.getItem('vitepress-theme-appearance')
    dark.value = stored ? stored === 'dark' : window.matchMedia('(prefers-color-scheme: dark)').matches
  } catch {
    dark.value = window.matchMedia('(prefers-color-scheme: dark)').matches
  }
})
</script>

<template>
  <button type="button" class="theme-toggle" :aria-label="label()" :title="label()" :aria-pressed="dark" @click="applyTheme(dark ? 'light' : 'dark')">
    <svg v-if="dark" viewBox="0 0 24 24" aria-hidden="true">
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" />
    </svg>
    <svg v-else viewBox="0 0 24 24" aria-hidden="true">
      <path d="M20.4 15.3A8.5 8.5 0 0 1 8.7 3.6 8.5 8.5 0 1 0 20.4 15.3Z" />
    </svg>
  </button>
</template>
