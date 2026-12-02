<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useData } from 'vitepress'
import ArticleIndex from './ArticleIndex.vue'
import ArticleViewSwitch from './ArticleViewSwitch.vue'
import DomainTopology from './DomainTopology.vue'

const { lang } = useData()
const english = computed(() => lang.value === 'en-US')
const view = ref<'articles' | 'topology'>('articles')

function syncViewFromHash() {
  view.value = window.location.hash === '#topology-heading' ? 'topology' : 'articles'
}

function setView(nextView: 'articles' | 'topology') {
  view.value = nextView
  const url = new URL(window.location.href)
  url.hash = nextView === 'topology' ? 'topology-heading' : ''
  window.history.replaceState(window.history.state, '', url)
}

onMounted(() => {
  syncViewFromHash()
  window.addEventListener('hashchange', syncViewFromHash)
})

onBeforeUnmount(() => window.removeEventListener('hashchange', syncViewFromHash))
</script>

<template>
  <div class="articles-page">
    <header class="articles-header">
      <div class="articles-header-copy">
        <h1>{{ english ? 'Articles' : '文章' }}</h1>
        <p>{{ english ? 'Read reviewed articles or explore the public LLM topic graph. Unfinished research notes remain private.' : '阅读经过核对的正式文章，或探索公开的大模型主题依赖。未完成的研究提纲仍留在私有工作区。' }}</p>
      </div>
      <ArticleViewSwitch :value="view" :english="english" @change="setView" />
    </header>
    <main class="articles-main">
      <div id="article-view-panel" class="article-view-panel" :aria-label="view === 'articles' ? (english ? 'Published articles' : '已发布博文') : (english ? 'Detailed topic topology' : '详细主题拓扑')">
        <section v-show="view === 'topology'" class="article-topology-section" :aria-label="english ? 'Detailed topic topology' : '详细主题拓扑'">
          <DomainTopology />
        </section>
        <section v-show="view === 'articles'" class="article-list-section" :aria-labelledby="english ? 'reading-by-date' : 'article-list-heading'">
          <div class="content-section-heading">
            <h2 :id="english ? 'reading-by-date' : 'article-list-heading'">{{ english ? 'Reading by date' : '按时间阅读' }}</h2>
          </div>
          <ArticleIndex />
        </section>
      </div>
    </main>
  </div>
</template>
