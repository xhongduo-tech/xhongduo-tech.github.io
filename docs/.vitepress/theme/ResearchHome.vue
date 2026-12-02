<script setup lang="ts">
import { computed } from 'vue'
import { useData, withBase } from 'vitepress'
import { domains } from '../data/domain-progress.mjs'
import { topicNodes } from '../data/topic-topology.mjs'
import { data as articles } from '../data/articles.data'
import { data as projects } from '../data/projects.data'

const { lang, frontmatter } = useData()
const english = computed(() => lang.value === 'en-US')
const copy = computed(() => english.value ? {
  latest: 'Latest publications',
  research: 'Research areas',
  index: 'Topic index',
  article: 'Article',
  project: 'Project report',
  topics: 'topics',
} : {
  latest: '最新发布',
  research: '研究领域',
  index: '主题索引',
  article: '文章',
  project: '项目报告',
  topics: '个主题',
})

const domainIndex = computed(() => domains.map(domain => ({
  ...domain,
  topicCount: topicNodes.filter(node => node.domain === domain.id).length,
})))

function localized<T extends { url: string }>(items: T[]): T[] {
  return items.filter(item => english.value ? item.url.startsWith('/en/') : !item.url.startsWith('/en/'))
}

const latest = computed(() => [
  ...localized(articles).map(article => ({
    ...article,
    kindLabel: copy.value.article,
    meta: article.topic,
  })),
  ...localized(projects).map(project => ({
    ...project,
    kindLabel: copy.value.project,
    meta: '',
  })),
].sort((left, right) => right.date.localeCompare(left.date) || left.url.localeCompare(right.url)).slice(0, 4))

function domainUrl(domain: string): string {
  return `${english.value ? '/en/articles/' : '/articles/'}?domain=${domain}#topology-heading`
}
</script>

<template>
  <div class="learning-home">
    <header class="learning-header">
      <h1>大模型研习录</h1>
      <p class="learning-description">{{ frontmatter.description }}</p>
    </header>

    <main>
      <section v-if="latest.length" class="home-publications" aria-labelledby="home-latest-heading">
        <div class="content-section-heading">
          <h2 id="home-latest-heading">{{ copy.latest }}</h2>
        </div>
        <div class="publication-list">
          <a v-for="item in latest" :key="item.url" class="article-entry" :href="withBase(item.url)">
            <div class="article-entry-heading">
              <h3>{{ item.title }}</h3>
              <time v-if="item.date" :datetime="item.date">{{ item.date }}</time>
            </div>
            <p v-if="item.description">{{ item.description }}</p>
            <div class="article-entry-meta"><span>{{ item.kindLabel }}</span><span v-if="item.meta">{{ item.meta }}</span></div>
          </a>
        </div>
      </section>

      <section class="research-index" aria-labelledby="research-index-heading">
        <div class="content-section-heading research-index-heading">
          <h2 id="research-index-heading">{{ copy.research }}</h2>
          <a :href="withBase(`${english ? '/en/articles/' : '/articles/'}#topology-heading`)">{{ copy.index }}</a>
        </div>
        <div class="research-domain-list">
          <a
            v-for="domain in domainIndex"
            :key="domain.id"
            class="research-domain"
            :href="withBase(domainUrl(domain.id))"
          >
            <h3>{{ english ? domain.titleEn : domain.title }}</h3>
            <span>{{ domain.topicCount }} {{ copy.topics }}</span>
          </a>
        </div>
      </section>
    </main>
  </div>
</template>
