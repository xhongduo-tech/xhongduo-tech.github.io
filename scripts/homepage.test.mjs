import test from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { spawnSync } from 'node:child_process'

test('the public homepage passes the single-page content check', () => {
  const result = spawnSync(process.execPath, ['scripts/check-content.mjs'], { encoding: 'utf8' })
  assert.equal(result.status, 0, result.stderr)
  assert.match(result.stdout, /单页联系方式/)
})

test('all three contact methods use actionable links', async () => {
  const source = await readFile('docs/index.md', 'utf8')
  assert.match(source, /href="https:\/\/github\.com\/xhongduo-tech"/)
  assert.match(source, /href="mailto:xuhongduo_1999@qq\.com"/)
  assert.match(source, /href="tel:\+8615510602710"/)
  assert.match(source, /<main class="contact-page">/)
})
