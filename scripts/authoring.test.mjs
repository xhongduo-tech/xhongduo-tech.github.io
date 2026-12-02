import test from 'node:test'
import assert from 'node:assert/strict'
import { mkdtemp, mkdir, writeFile, readFile, rm } from 'node:fs/promises'
import { execFileSync, spawnSync } from 'node:child_process'
import { tmpdir } from 'node:os'
import path from 'node:path'

const repo = process.cwd()
const checker = path.join(repo, 'scripts/check-content.mjs')
const creator = path.join(repo, 'scripts/new-note.mjs')
const article = (extra = '') => `---
title: 缓存等价性检查
description: 核对增量注意力的状态
kind: article
status: published
topicId: kv-cache-incremental-attention
evidence: mechanism
date: 2026-12-02
prerequisites: []
${extra}---
# 缓存等价性检查
## 问题
明确问题。
## 机制
说明机制。
## 实现
说明实现。
## 验证
说明验证。
## 结论
说明边界。
## 参考
[原始资料](https://arxiv.org/abs/1706.03762)
`
async function fixture(run) {
  const dir = await mkdtemp(path.join(tmpdir(), 'article-site-'))
  try {
    await mkdir(path.join(dir, 'docs/articles'), { recursive: true })
    await mkdir(path.join(dir, 'docs/.vitepress/theme'), { recursive: true })
    await writeFile(path.join(dir, 'docs/index.md'), '---\nlayout: home\n---\n')
    await writeFile(path.join(dir, 'docs/.vitepress/theme/Layout.vue'), '<template />')
    await writeFile(path.join(dir, 'docs/.vitepress/theme/ContactGate.vue'), '<a href="https://github.com/xhongduo-tech">GitHub</a><a href="mailto:xuhongduo_1999@qq.com">Email</a><a href="tel:+8615510602710">Phone</a>')
    await run(dir)
  } finally {
    await rm(dir, { recursive: true, force: true })
  }
}

test('a reviewed article with a real topic passes', async () => {
  await fixture(async dir => {
    await writeFile(path.join(dir, 'docs/articles/cache.md'), article())
    const result = spawnSync(process.execPath, [checker], { cwd: dir, encoding: 'utf8' })
    assert.equal(result.status, 0, result.stderr)
    assert.match(result.stdout, /1篇正式文章/)
  })
})

test('unknown topics, drafts and unfinished writing are rejected', async () => {
  await fixture(async dir => {
    await writeFile(path.join(dir, 'docs/articles/cache.md'), article().replace('kv-cache-incremental-attention', 'unknown-topic').replace('说明机制。', '待补充'))
    const result = spawnSync(process.execPath, [checker], { cwd: dir, encoding: 'utf8' })
    assert.equal(result.status, 1)
    assert.match(result.stderr, /未知专题: unknown-topic/)
    assert.match(result.stderr, /写作占位/)
  })
})

test('new-note creates a private topic-linked draft without overwriting', async () => {
  await fixture(async dir => {
    execFileSync(process.execPath, [creator, 'cache-equivalence', '--topic', 'kv-cache-incremental-attention', '--title', '缓存是否等价'], { cwd: dir })
    const content = await readFile(path.join(dir, 'drafts/articles/cache-equivalence.md'), 'utf8')
    assert.match(content, /status: draft/)
    assert.match(content, /topicId: kv-cache-incremental-attention/)
    assert.notEqual(spawnSync(process.execPath, [creator, 'cache-equivalence', '--topic', 'kv-cache-incremental-attention', '--title', '重复'], { cwd: dir }).status, 0)
    assert.notEqual(spawnSync(process.execPath, [creator, '../escape', '--topic', 'kv-cache-incremental-attention', '--title', '越界'], { cwd: dir }).status, 0)
  })
})
