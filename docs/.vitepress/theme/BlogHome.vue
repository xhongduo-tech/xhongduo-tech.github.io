<script setup lang="ts">
import { computed } from 'vue'
import { withBase } from 'vitepress'
import { topicTracks, topics } from '../data/topics.mjs'
import { data as articles } from '../data/articles.data'

const byId = new Map(topics.map(topic => [topic.id, topic]))
const articlesByTopic = computed(() => {
  const grouped = new Map<string, typeof articles>()
  for (const article of articles) grouped.set(article.topicId, [...(grouped.get(article.topicId) || []), article])
  return grouped
})
function dependents(topicId: string) {
  return topics.filter(topic => topic.prerequisites.includes(topicId))
}
</script>

<template>
  <header class="home-intro">
    <h1>大模型研习录</h1>
    <p>围绕大模型机制、训练、推理系统与评测，发布经过源码和实验核对的文章。</p>
  </header>

  <section class="articles-section" aria-labelledby="articles-heading">
    <div class="section-heading">
      <h2 id="articles-heading">文章</h2>
      <span v-if="articles.length">{{ articles.length }} 篇</span>
    </div>
    <div v-if="articles.length" class="article-list">
      <a v-for="article in articles" :key="article.url" :href="withBase(article.url)" class="article-entry">
        <div class="article-entry-heading">
          <h3>{{ article.title }}</h3>
          <time :datetime="article.date">{{ article.date }}</time>
        </div>
        <p>{{ article.description }}</p>
        <span>{{ byId.get(article.topicId)?.title }}</span>
      </a>
    </div>
    <p v-else class="articles-empty">文章将在机制、源码与实验核对后发布。</p>
  </section>

  <section class="topics-section" aria-labelledby="topics-heading">
    <div class="section-heading">
      <h2 id="topics-heading">专题体系</h2>
      <span>{{ topics.length }} 个专题</span>
    </div>
    <p class="topics-intro">专题按研究问题组织。展开后可以查看应深入的机制、实现和验证要求，以及它与其他专题的关系。</p>

    <section v-for="track in topicTracks" :key="track.id" class="topic-track" :aria-labelledby="`${track.id}-heading`">
      <header class="track-header">
        <h3 :id="`${track.id}-heading`">{{ track.title }}</h3>
        <p>{{ track.description }}</p>
      </header>
      <div class="track-topics">
        <details v-for="topic in track.topics" :id="topic.id" :key="topic.id" class="topic-item">
          <summary>{{ topic.title }}</summary>
          <div class="topic-body">
            <p class="topic-question">{{ topic.question }}</p>
            <dl class="topic-depth">
              <div><dt>机制</dt><dd>{{ topic.mechanism }}</dd></div>
              <div><dt>实现</dt><dd>{{ topic.implementation }}</dd></div>
              <div><dt>验证</dt><dd>{{ topic.evidence }}</dd></div>
            </dl>
            <div class="topic-relations">
              <div v-if="topic.prerequisites.length">
                <h4>前置专题</h4>
                <a v-for="id in topic.prerequisites" :key="id" :href="`#${id}`">{{ byId.get(id)?.title }}</a>
              </div>
              <div v-if="dependents(topic.id).length">
                <h4>后续关联</h4>
                <a v-for="dependent in dependents(topic.id)" :key="dependent.id" :href="`#${dependent.id}`">{{ dependent.title }}</a>
              </div>
            </div>
            <div class="topic-publications">
              <template v-if="articlesByTopic.get(topic.id)?.length">
                <a v-for="article in articlesByTopic.get(topic.id)" :key="article.url" :href="withBase(article.url)">{{ article.title }} <span aria-hidden="true">→</span></a>
              </template>
              <span v-else>尚无公开文章</span>
            </div>
          </div>
        </details>
      </div>
    </section>
  </section>
</template>
