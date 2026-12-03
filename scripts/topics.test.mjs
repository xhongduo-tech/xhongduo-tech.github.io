import test from 'node:test'
import assert from 'node:assert/strict'
import { topicTracks, topics } from '../docs/.vitepress/data/topics.mjs'
import { topicTags } from '../docs/.vitepress/data/topic-tags.mjs'

test('three content collections contain 221 substantial topics', () => {
  assert.equal(topicTracks.length, 10)
  assert.equal(topics.length, 221)
  for (const track of topicTracks) {
    assert.ok(track.title && track.description)
    assert.ok(track.topics.length >= 4)
    assert.ok(topics.filter(topic => topic.track === track.id).length === track.topics.length)
  }
})

test('every topic defines mechanism, implementation and verification depth', () => {
  const ids = new Set()
  for (const topic of topics) {
    assert.ok(!ids.has(topic.id), `Duplicate topic: ${topic.id}`)
    ids.add(topic.id)
    assert.match(topic.id, /^(?:paper-\d{4}\.\d{4,5}|[a-z0-9]+(?:-[a-z0-9]+)*$)/)
    assert.ok(topic.title && topic.question.length >= 18)
    for (const field of ['mechanism', 'implementation', 'evidence']) {
      assert.ok(topic[field].length >= 24, `${topic.id} lacks ${field} depth`)
    }
  }
})

test('topic prerequisites form a connected acyclic knowledge structure', () => {
  const byId = new Map(topics.map(topic => [topic.id, topic]))
  const dependents = new Set()
  for (const topic of topics) {
    for (const id of topic.prerequisites) {
      assert.ok(byId.has(id), `Unknown prerequisite: ${topic.id} -> ${id}`)
      assert.notEqual(id, topic.id)
      dependents.add(id)
    }
  }
  for (const topic of topics) {
    assert.ok(topic.prerequisites.length || dependents.has(topic.id), `Isolated topic: ${topic.id}`)
  }
  const visiting = new Set()
  const visited = new Set()
  function visit(topic) {
    if (visited.has(topic.id)) return
    if (visiting.has(topic.id)) throw new Error(`Topic cycle: ${topic.id}`)
    visiting.add(topic.id)
    for (const id of topic.prerequisites) visit(byId.get(id))
    visiting.delete(topic.id)
    visited.add(topic.id)
  }
  topics.forEach(visit)
  assert.equal(visited.size, topics.length)
})

test('topics within each track appear after their local prerequisites', () => {
  for (const track of topicTracks) {
    const positions = new Map(track.topics.map((topic, index) => [topic.id, index]))
    for (const topic of track.topics) {
      for (const id of topic.prerequisites) {
        if (positions.has(id)) assert.ok(positions.get(id) < positions.get(topic.id), `${topic.id} appears before ${id}`)
      }
    }
  }
})

test('every topic has specific technical keywords instead of level tags', () => {
  for (const topic of topics) {
    const keywords = topicTags[topic.id]
    assert.ok(Array.isArray(keywords) && keywords.length >= 3, `Missing keywords: ${topic.id}`)
    assert.equal(new Set(keywords).size, keywords.length, `Duplicate keywords: ${topic.id}`)
    assert.ok(keywords.every(keyword => keyword && !['基础', '进阶', '深入'].includes(keyword)))
  }
  assert.equal(Object.keys(topicTags).length, topics.length)
})

test('cross-track links preserve technical reasoning', () => {
  const byId = new Map(topics.map(topic => [topic.id, topic]))
  assert.ok(byId.get('test-time-search').prerequisites.includes('rlvr-reasoning'))
  assert.ok(byId.get('system-benchmarking').prerequisites.includes('inference-performance-model'))
  assert.ok(byId.get('alignment-refusal').prerequisites.includes('evaluation-statistics'))
  assert.ok(byId.get('cot-faithfulness').prerequisites.includes('interpretability-intervention'))
})
