import { readdir, readFile } from 'node:fs/promises'
import path from 'node:path'
import matter from 'gray-matter'

const root = path.resolve('docs')
const pages = []
async function walk(dir) {
  for (const item of await readdir(dir, { withFileTypes: true })) {
    if (item.name.startsWith('.') || item.name === 'public') continue
    const target = path.join(dir, item.name)
    if (item.isDirectory()) await walk(target)
    else if (item.name.endsWith('.md')) pages.push(path.relative(root, target).replaceAll(path.sep, '/'))
  }
}
await walk(root)
const errors = []
if (pages.length !== 1 || pages[0] !== 'index.md') errors.push(`公开站点只能保留首页，当前页面: ${pages.join(', ')}`)
const source = await readFile(path.join(root, 'index.md'), 'utf8')
const { data, content } = matter(source)
if (data.layout !== false) fail('首页必须使用独立layout')
if (!data.title || !data.description) fail('首页缺少title或description')
for (const [label, link] of Object.entries({
  GitHub: 'https://github.com/xhongduo-tech',
  邮箱: 'mailto:xuhongduo_1999@qq.com',
  电话: 'tel:+8615510602710',
})) {
  if (!content.includes(`href="${link}"`)) fail(`首页缺少${label}链接`)
}
function fail(message) { errors.push(message) }
if (errors.length) {
  process.stderr.write(errors.join('\n') + '\n')
  process.exitCode = 1
} else {
  process.stdout.write('内容检查通过：仅保留单页联系方式。\n')
}
