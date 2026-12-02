import test from 'node:test'
import assert from 'node:assert/strict'
import { validateArticleDependencies } from '../docs/.vitepress/data/article-dependencies.mjs'

test('article dependencies accept an empty index and a valid chain', () => {
  validateArticleDependencies([])
  validateArticleDependencies([
    { url: '/articles/a', prerequisites: [] },
    { url: '/articles/b', prerequisites: ['/articles/a'] },
  ])
})

test('article dependencies reject missing, duplicate, self and cyclic links', () => {
  assert.throws(() => validateArticleDependencies([{ url: '/a', prerequisites: ['/missing'] }]), /前置文章未发布/)
  assert.throws(() => validateArticleDependencies([{ url: '/a', prerequisites: ['/a'] }]), /依赖自身|前置文章未发布/)
  assert.throws(() => validateArticleDependencies([{ url: '/a', prerequisites: ['/b', '/b'] }, { url: '/b', prerequisites: [] }]), /前置重复/)
  assert.throws(() => validateArticleDependencies([
    { url: '/a', prerequisites: ['/b'] }, { url: '/b', prerequisites: ['/a'] },
  ]), /循环/)
})
