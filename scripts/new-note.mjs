import { mkdir, writeFile, access } from 'node:fs/promises'
import path from 'node:path'
import { topics } from '../docs/.vitepress/data/topics.mjs'

const [slug, ...args] = process.argv.slice(2)
function option(name) {
  const index = args.indexOf(name)
  return index === -1 ? '' : args[index + 1]
}
const topicId = option('--topic')
const title = option('--title')
if (!slug || !/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(slug) || !topics.some(topic => topic.id === topicId) || !title) {
  process.stderr.write('用法：npm run note:new -- slug --topic kv-cache-incremental-attention --title "文章问题"\n')
  process.exit(1)
}
const target = path.resolve('drafts/articles', slug + '.md')
await mkdir(path.dirname(target), { recursive: true })
try {
  await access(target)
  process.stderr.write('草稿已存在，不覆盖。\n')
  process.exit(1)
} catch (error) {
  if (error.code !== 'ENOENT') throw error
}
const date = new Intl.DateTimeFormat('en-CA', { timeZone: 'Asia/Shanghai' }).format(new Date())
const body = `---
title: ${JSON.stringify(title)}
description: 待补充文章范围
kind: article
status: draft
topicId: ${topicId}
evidence: mechanism
date: ${date}
prerequisites: []
---

# ${title}

## 问题与前置

待补充具体问题、范围和前置。

## 机制与推导

待补充关键机制、推导、不变量与反例。

## 实现与源码

待补充最小实现、固定 commit 和真实源码对应关系。

## 验证与反例

待补充基线、控制变量、原始观察与失败样例。

## 结论与边界

待补充证据支持的范围、失效条件和排错记录。

## 参考资料

待补充直接支持主张的第一方资料。
`
await writeFile(target, body, { encoding: 'utf8', flag: 'wx' })
process.stdout.write(`已创建私有草稿：${target}\n`)
