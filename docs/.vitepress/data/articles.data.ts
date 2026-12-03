import { createContentLoader } from 'vitepress'

export interface Article {
  title: string
  description: string
  url: string
  date: string
  topicId: string
  prerequisites: string[]
  initial: boolean
}

declare const data: Article[]
export { data }

function normalizeDate(value: unknown): string {
  const date = value instanceof Date ? value : new Date(String(value || ''))
  return Number.isNaN(date.valueOf()) ? '' : date.toISOString().slice(0, 10)
}
function normalizeRoute(value: unknown): string {
  return String(value ?? '').split('#')[0].split('?')[0].replace(/\.(?:md|html)$/, '').replace(/\/$/, '') || '/'
}

export default createContentLoader('articles/**/*.md', {
  transform(pages) {
    return pages
      .filter(({ frontmatter }) => frontmatter.kind === 'article' && ['published', 'reviewed'].includes(frontmatter.status))
      .map(({ url, frontmatter }) => ({
        title: String(frontmatter.title),
        description: String(frontmatter.description || ''),
        url: normalizeRoute(url),
        date: normalizeDate(frontmatter.date),
        topicId: String(frontmatter.topicId || ''),
        initial: frontmatter.status === 'reviewed',
        prerequisites: Array.isArray(frontmatter.prerequisites) ? frontmatter.prerequisites.map(normalizeRoute) : [],
      }))
      .sort((left, right) => right.date.localeCompare(left.date) || left.url.localeCompare(right.url))
  },
})
