<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref } from 'vue'
import { withBase } from 'vitepress'
import { topicTracks, topics } from '../data/topics.mjs'
import { contentCollections } from '../data/content-collections.mjs'
import { topicTags } from '../data/topic-tags.mjs'
import { data as articles } from '../data/articles.data'
import TrackIcon from './TrackIcon.vue'

const sortMode = ref<'latest' | 'topic'>('latest')
const byId = new Map(topics.map(topic => [topic.id, topic]))
const trackEnglish: Record<string, string> = {
  'model-mechanics': 'model mechanics',
  'training-systems': 'training systems',
  'training-post-training': 'training & post-training',
  'inference-systems': 'inference systems',
  'reasoning-agents': 'reasoning & agents',
  'application-engineering': 'applications & retrieval',
  'evaluation-evidence': 'evaluation & evidence',
  'reliability-understanding': 'reliability & understanding',
  'foundation-training': 'foundation training',
  'paper-reading': 'paper reading',
}
const collections = contentCollections.map(collection => ({
  ...collection,
  tracks: topicTracks.filter(track => collection.trackIds.includes(track.id)),
}))
const topicOrder = new Map(topics.map((topic, index) => [topic.id, index]))
function keywords(topicId: string): string[] {
  return topicTags[topicId] || []
}
const displayedArticles = computed(() => sortMode.value === 'latest'
  ? articles
  : [...articles].sort((left, right) => (topicOrder.get(left.topicId) ?? 0) - (topicOrder.get(right.topicId) ?? 0) || right.date.localeCompare(left.date)))
const visibleCount = ref(12)
const visibleArticles = computed(() => displayedArticles.value.slice(0, visibleCount.value))
const hasMore = computed(() => visibleCount.value < displayedArticles.value.length)
const articlesByTopic = computed(() => {
  const grouped = new Map<string, typeof articles>()
  for (const article of articles) grouped.set(article.topicId, [...(grouped.get(article.topicId) || []), article])
  return grouped
})
const dependentsById = new Map<string, typeof topics>()
for (const topic of topics) {
  for (const id of topic.prerequisites) {
    dependentsById.set(id, [...(dependentsById.get(id) || []), topic])
  }
}
const expandedTopics = ref(new Set<string>())
function setExpanded(id: string, open: boolean) {
  const next = new Set(expandedTopics.value)
  if (open) next.add(id)
  else next.delete(id)
  expandedTopics.value = next
}
function toggleTopic(id: string, event: Event) {
  setExpanded(id, (event.target as HTMLDetailsElement).open)
}
function openFromHash() {
  const id = decodeURIComponent(window.location.hash.slice(1))
  if (!byId.has(id)) return
  setExpanded(id, true)
  nextTick(() => document.getElementById(id)?.scrollIntoView({ block: 'start' }))
}
onMounted(() => {
  openFromHash()
  window.addEventListener('hashchange', openFromHash)
})
onBeforeUnmount(() => window.removeEventListener('hashchange', openFromHash))
</script>

<template>
  <h1 class="sr-only">xuhongduo's blog</h1>
  <section v-if="articles.length" class="articles-section" aria-label="文章">
    <div v-if="articles.length > 1" class="content-sort" role="group" aria-label="文章排序">
      <button type="button" :aria-pressed="sortMode === 'latest'" @click="sortMode = 'latest'">最新</button>
      <button type="button" :aria-pressed="sortMode === 'topic'" @click="sortMode = 'topic'">专题顺序</button>
    </div>
    <div class="article-list">
      <a v-for="article in visibleArticles" :key="article.url" :href="withBase(article.url)" class="article-entry">
        <time :datetime="article.date">{{ article.date }}</time>
        <div>
          <h2>{{ article.title }}</h2>
          <p>{{ article.description }}</p>
          <span>{{ byId.get(article.topicId)?.title }}<span v-if="article.initial" class="initial-badge">初稿</span></span>
        </div>
      </a>
    </div>
    <button v-if="hasMore" type="button" class="load-more" @click="visibleCount += 12">加载更多 <span aria-hidden="true">↓</span></button>
  </section>

  <section class="topics-section" :class="{ 'without-articles': !articles.length }" aria-label="专题体系">
    <section v-for="collection in collections" :key="collection.id" class="content-collection" :aria-labelledby="`${collection.id}-collection-heading`">
      <header class="collection-header">
        <TrackIcon :name="collection.id" />
        <h2 :id="`${collection.id}-collection-heading`">{{ collection.title }}</h2>
        <p class="track-subtitle" lang="en">{{ collection.titleEn }}</p>
      </header>
      <section v-for="track in collection.tracks" :key="track.id" class="topic-track" :aria-labelledby="`${track.id}-heading`">
        <header v-if="!['foundation-training', 'paper-reading'].includes(track.id)" class="track-header">
        <TrackIcon :name="track.id" />
        <h2 :id="`${track.id}-heading`">{{ track.title }}</h2>
        <p class="track-subtitle" lang="en">{{ trackEnglish[track.id] }}</p>
      </header>
      <div class="track-topics">
        <details v-for="topic in track.topics" :id="topic.id" :key="topic.id" class="topic-item" :open="expandedTopics.has(topic.id)" @toggle="toggleTopic(topic.id, $event)">
          <summary>
            <span class="topic-summary-copy">
              <span class="topic-title">{{ topic.title }}</span>
              <span class="topic-tags" aria-label="技术关键词">
                <span v-for="keyword in keywords(topic.id)" :key="keyword">{{ keyword }}</span>
              </span>
            </span>
          </summary>
          <div v-if="expandedTopics.has(topic.id)" class="topic-body">
            <p class="topic-question">{{ topic.question }}</p>
            <dl class="topic-depth">
              <div><dt>机制</dt><dd>{{ topic.mechanism }}</dd></div>
              <div><dt>实现</dt><dd>{{ topic.implementation }}</dd></div>
              <div><dt>验证</dt><dd>{{ topic.evidence }}</dd></div>
            </dl>
            <div class="topic-relations">
              <div v-if="topic.prerequisites.length">
                <h3>前置专题</h3>
                <a v-for="id in topic.prerequisites" :key="id" :href="`#${id}`">{{ byId.get(id)?.title }}</a>
              </div>
              <div v-if="dependentsById.get(topic.id)?.length">
                <h3>后续关联</h3>
                <a v-for="dependent in dependentsById.get(topic.id)" :key="dependent.id" :href="`#${dependent.id}`">{{ dependent.title }}</a>
              </div>
            </div>
            <div class="topic-publications">
              <a v-if="topic.url" :href="topic.url" target="_blank" rel="noopener noreferrer">阅读原论文 <span aria-hidden="true">↗</span></a>
              <template v-if="articlesByTopic.get(topic.id)?.length">
                <a v-for="article in articlesByTopic.get(topic.id)" :key="article.url" :href="withBase(article.url)">{{ article.title }} <span aria-hidden="true">→</span></a>
              </template>
              <span v-else-if="!topic.url">尚无公开文章</span>
            </div>
          </div>
        </details>
      </div>
      </section>
    </section>
  </section>
</template>
