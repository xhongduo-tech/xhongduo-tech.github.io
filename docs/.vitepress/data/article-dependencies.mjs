export function validateArticleDependencies(articles) {
  const byUrl = new Map()
  for (const article of articles) {
    if (!article?.url || byUrl.has(article.url)) throw new Error(`文章地址重复或缺失: ${article?.url}`)
    if (!Array.isArray(article.prerequisites)) throw new Error(`文章前置必须是数组: ${article.url}`)
    byUrl.set(article.url, article)
  }
  for (const article of articles) {
    if (new Set(article.prerequisites).size !== article.prerequisites.length) throw new Error(`文章前置重复: ${article.url}`)
    for (const prerequisite of article.prerequisites) {
      if (prerequisite === article.url) throw new Error(`文章不能依赖自身: ${article.url}`)
      if (!byUrl.has(prerequisite)) throw new Error(`前置文章未发布: ${article.url} -> ${prerequisite}`)
    }
  }
  const visiting = new Set()
  const visited = new Set()
  function visit(article) {
    if (visited.has(article.url)) return
    if (visiting.has(article.url)) throw new Error(`文章前置存在循环: ${article.url}`)
    visiting.add(article.url)
    for (const prerequisite of article.prerequisites) visit(byUrl.get(prerequisite))
    visiting.delete(article.url)
    visited.add(article.url)
  }
  for (const article of articles) visit(article)
}
