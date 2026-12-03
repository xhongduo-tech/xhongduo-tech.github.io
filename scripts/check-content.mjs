import { readdir, readFile } from 'node:fs/promises'
import path from 'node:path'
import matter from 'gray-matter'
import { topics } from '../docs/.vitepress/data/topics.mjs'
import { validateArticleDependencies } from '../docs/.vitepress/data/article-dependencies.mjs'

const root = path.resolve('docs')
const pages = []
async function walk(dir) {
  for (const item of await readdir(dir, { withFileTypes: true })) {
    if (item.name.startsWith('.') || item.name === 'public') continue
    const target = path.join(dir, item.name)
    if (item.isDirectory()) await walk(target)
    else if (item.name.endsWith('.md')) {
      const rel = path.relative(root, target).replaceAll(path.sep, '/')
      const source = await readFile(target, 'utf8')
      const { data, content } = matter(source)
      const route = '/' + rel.replace(/(^|\/)index\.md$/, '$1').replace(/\.md$/, '')
      pages.push({ rel, route, data, content })
    }
  }
}
await walk(root)
const errors = []
const normalize = value => value.replace(/\.html$/, '').replace(/\/$/, '') || '/'
const routes = new Set(pages.map(page => normalize(page.route)))
const topicIds = new Set(topics.map(topic => topic.id))
const home = pages.find(page => page.rel === 'index.md')
const layout = await readFile(path.join(root, '.vitepress/theme/Layout.vue'), 'utf8')
const contactGate = await readFile(path.join(root, '.vitepress/theme/ContactGate.vue'), 'utf8')
const contactSource = layout + contactGate
if (!home || home.data.layout !== 'home') errors.push('缺少独立文章首页')
for (const page of pages) {
  if (page.rel !== 'index.md' && !page.rel.startsWith('articles/')) errors.push(`${page.rel}: 只允许首页和正式文章`)
}
if (home) {
  for (const [label, link] of Object.entries({
    GitHub: 'https://github.com/xhongduo-tech',
    邮箱: 'mailto:xuhongduo_1999@qq.com',
    电话: 'tel:+8615510602710',
  })) {
    if (!contactSource.includes(`href="${link}"`)) errors.push(`页首缺少${label}链接`)
  }
}
for (const page of pages.filter(page => page.rel.startsWith('articles/'))) {
  const { rel, data, content } = page
  const fail = message => errors.push(`${rel}: ${message}`)
  if (data.kind !== 'article' || !['published', 'reviewed'].includes(data.status)) fail('公开文章必须使用kind: article，并标记published或reviewed状态')
  if (data.status === 'reviewed' && data.reviewStatus !== 'initial') fail('初稿必须标记reviewStatus: initial')
  const date = data.date instanceof Date ? data.date.toISOString().slice(0, 10) : String(data.date)
  if (!/^\d{4}-\d{2}-\d{2}$/.test(date)) fail('文章需有YYYY-MM-DD日期')
  if (!data.title || !data.description) fail('文章缺少title或description')
  if (!topicIds.has(data.topicId)) fail(`文章关联了未知专题: ${data.topicId}`)
  if (!['mechanism', 'source', 'simulation', 'hardware'].includes(data.evidence)) fail('文章需声明证据类型')
  if (!Array.isArray(data.prerequisites)) fail('文章前置必须是数组')
  for (const section of ['问题', '机制', '实现', '验证', '结论', '参考']) {
    if (!new RegExp(`^## .*${section}`, 'm').test(content)) fail(`缺少${section}段落`)
  }
  if (/\bTODO\b|待补充|TBD/.test(content)) fail('文章仍含写作占位')
  if (!/https:\/\//.test(content)) fail('文章需有直接支持主张的资料链接')
  if (data.evidence === 'source' && !/\/(blob|tree)\/[a-f0-9]{40}\//.test(content)) fail('源码文章需固定commit入口')
  if (data.evidence === 'hardware' && (!data.model || !data.hardware || !data.results)) fail('硬件实测需有model、hardware和results')
  for (const match of content.replace(/```[\s\S]*?```/g, '').matchAll(/\[[^\]]*\]\(([^)]+)\)/g)) {
    const rawTarget = match[1]
    if (rawTarget.startsWith('#')) continue
    const target = rawTarget.split('#')[0]
    if (!target || /^(https?:|mailto:|tel:)/.test(target)) continue
    const resolved = target.startsWith('/') ? normalize(target) : normalize(path.posix.join(path.posix.dirname('/' + page.rel), target).replace(/\.md$/, ''))
    if (!routes.has(resolved)) fail(`内部链接不存在: ${target}`)
  }
}
try {
  validateArticleDependencies(pages.filter(page => page.rel.startsWith('articles/')).map(page => ({
    url: normalize(page.route),
    prerequisites: Array.isArray(page.data.prerequisites) ? page.data.prerequisites.map(normalize) : page.data.prerequisites,
  })))
} catch (error) {
  errors.push(error.message)
}
if (errors.length) {
  process.stderr.write(errors.join('\n') + '\n')
  process.exitCode = 1
} else {
  const published = pages.filter(page => page.rel.startsWith('articles/') && page.data.status === 'published').length
  const reviewed = pages.filter(page => page.rel.startsWith('articles/') && page.data.status === 'reviewed').length
  process.stdout.write(`内容检查通过：${published}篇正式文章，${reviewed}篇初稿，${topics.length}个有依赖关系的专题。\n`)
}
