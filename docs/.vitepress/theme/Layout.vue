<script setup lang="ts">
import { computed } from 'vue'
import { useData } from 'vitepress'
import DefaultTheme from 'vitepress/theme-without-fonts'
import ResearchHome from './ResearchHome.vue'
import PageContext from './PageContext.vue'
import InterfaceLanguage from './InterfaceLanguage.vue'
import NotFound from './NotFound.vue'

const { frontmatter } = useData()
const isHome = computed(() => frontmatter.value.layout === 'home')
</script>

<template>
  <DefaultTheme.Layout>
    <template #not-found>
      <NotFound />
    </template>
    <template #home-hero-before>
      <ResearchHome v-if="isHome" />
    </template>
    <template #doc-before>
      <PageContext />
    </template>
    <template #nav-bar-content-after>
      <InterfaceLanguage class="nav-language-desktop" />
    </template>
    <template #nav-screen-content-after>
      <InterfaceLanguage class="nav-language-screen" />
    </template>
  </DefaultTheme.Layout>
</template>
