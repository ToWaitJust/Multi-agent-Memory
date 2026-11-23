/**
 * 离线自测：不依赖 DSH 运行时，用桩 ctx.tools 验证两个工具的行为。
 * 运行：node tools/dsh-plugin-srtp-lab/selftest.mjs
 */
import { mkdtempSync, mkdirSync, readFileSync, writeFileSync, existsSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

const registry = new Map()
const fakeCtx = {
  tools: {
    register(definition) {
      if (registry.has(definition.name)) throw new Error(`duplicate tool ${definition.name}`)
      registry.set(definition.name, definition)
      return () => registry.delete(definition.name)
    },
  },
}

// 直接 import 被测插件：它不依赖任何 @deepseek-ai 包，因此可在普通 Node 下加载。
const { apply } = await import(new URL('./index.js', import.meta.url).href)

// 造一个假项目根
const root = mkdtempSync(join(tmpdir(), 'srtp-lab-'))
for (const dir of ['srtp_memory', 'analysis', 'config', 'tests', 'data/embed_cache', 'data/metrics']) {
  mkdirSync(join(root, dir), { recursive: true })
}
writeFileSync(join(root, '.env'), 'DASHSCOPE_API_KEY=sk-test\nDEEPSEEK_API_KEY=sk-test\n')
writeFileSync(join(root, 'data/embed_cache/cache.jsonl'), '{"k":1}\n'.repeat(10))
const metricsPath = join(root, 'data/metrics/graph_schedule.jsonl')
writeFileSync(metricsPath, [
  JSON.stringify({ group: 'g1', scene: 'fact', recall_kept: 0.5, mrr: 1, ndcg_at_k: 0.8, source_hit_rate: 1, embed_calls_miss: 0 }),
  JSON.stringify({ group: 'g1', scene: 'SA_time', recall_kept: 1, mrr: 0.5, ndcg_at_k: 0.6, source_hit_rate: 0.5, embed_calls_miss: 0 }),
].join('\n'))

apply(fakeCtx, { defaultRoot: root, metricsDir: 'data/metrics', embedCacheDir: 'data/embed_cache' })
if (registry.size !== 2) throw new Error(`expected 2 tools, got ${registry.size}`)

const check = registry.get('srtp_lab_check')
const archive = registry.get('srtp_lab_archive')
const signal = { throwIfAborted() {} }

const health = await check.execute({}, { signal })
if (health.verdict !== 'ready') throw new Error(`expected ready, got ${health.verdict}: ${health.advice.join(' | ')}`)
if (health.env.keys.DASHSCOPE_API_KEY !== true) throw new Error('env key not detected')
if (health.metrics.liveFilePresent !== true) throw new Error('live metrics not detected')

const wrongRoot = await check.execute({ root: tmpdir() }, { signal })
if (wrongRoot.verdict !== 'wrong-root') throw new Error(`expected wrong-root, got ${wrongRoot.verdict}`)

const archived = await archive.execute({ name: 'd084_selftest' }, { signal })
if (!archived.archived) throw new Error(`archive failed: ${archived.reason}`)
if (archived.episodes !== 2) throw new Error(`expected 2 episodes, got ${archived.episodes}`)
if (!existsSync(archived.metaPath)) throw new Error('meta file missing')
const meta = JSON.parse(readFileSync(archived.metaPath, 'utf8'))
if (meta.episodes !== 2 || meta.schema !== 'srtp-lab-archive/1.0') throw new Error('meta content wrong')

const again = await archive.execute({ name: 'd084_selftest' }, { signal })
if (again.archived) throw new Error('expected refusal on existing archive')

const overwritten = await archive.execute({ name: 'd084_selftest', overwrite: true }, { signal })
if (!overwritten.archived) throw new Error('expected overwrite to succeed')

console.log('selftest ok: 2 tools, health verdict, wrong-root detection, archive + meta, overwrite guard')
