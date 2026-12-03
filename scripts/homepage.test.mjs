import test from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { spawnSync } from 'node:child_process'

test('the article homepage and topic index pass content checks', () => {
  const result = spawnSync(process.execPath, ['scripts/check-content.mjs'], { encoding: 'utf8' })
  assert.equal(result.status, 0, result.stderr)
  assert.match(result.stdout, /221个有依赖关系的专题/)
})

test('the page header exposes all three contact methods', async () => {
  const source = await readFile('docs/.vitepress/theme/ContactGate.vue', 'utf8')
  assert.match(source, /href="https:\/\/github\.com\/xhongduo-tech"/)
  assert.match(source, /href="mailto:xuhongduo_1999@qq\.com"/)
  assert.match(source, /href="tel:\+8615510602710"/)
  assert.match(source, /class="site-contact"/)
})

test('article frontmatter notes render in a complementary aside', async () => {
  const source = await readFile('docs/.vitepress/theme/Layout.vue', 'utf8')
  assert.match(source, /frontmatter\.value\.notes/)
  assert.match(source, /class="article-notes" aria-label="文章备注"/)
  assert.match(source, /v-for="note in notes"/)
})

test('the homepage retains articles without unrelated public sections', async () => {
  const source = await readFile('docs/.vitepress/theme/BlogHome.vue', 'utf8')
  assert.match(source, /aria-label="文章"/)
  assert.match(source, /aria-label="专题体系"/)
  assert.match(source, /sortMode = 'latest'/)
  assert.doesNotMatch(source, /home-intro|articles-heading|topics-heading|项目|关于我|学习进度|GitHub 活动/)
})
