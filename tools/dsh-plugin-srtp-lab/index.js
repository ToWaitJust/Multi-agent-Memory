/**
 * SRTP 实验室台账插件（Host 半）。
 *
 * 解决本项目两个最贵的工程坑：
 *   1. `analysis/run_graph_ablation.py` 每次运行都覆盖 `data/metrics/graph_schedule.jsonl`，
 *      跑完忘记 copy 就丢一组结果（交接手册 §5 反复强调）。
 *   2. 在 `archive/` 或缺少 `.env` 的目录里跑实验 → embedding 静默降级为占位向量 → 全场景崩盘
 *      且看起来"跑成功了"（D-082）。
 *
 * 提供两个工具：
 *   - `srtp_lab_check`   开跑前体检：根目录判定、.env 键、embed 缓存量级、metrics 留档数。
 *   - `srtp_lab_archive` 把当前 graph_schedule.jsonl 归档成带指纹的留档 + 同名的 .meta.json。
 *
 * 刻意**不 import 任何 `@deepseek-ai/dsh-*` 包**：profile 的 node_modules 里没有这些包
 * （它们只存在于 app.asar 的安装目录），从工作区目录 import 会 ERR_MODULE_NOT_FOUND。
 * 工具定义按注册表接受的普通 JSON Schema 手写，行为等价于 defineTool 的输出。
 *
 * @module @local/dsh-plugin-srtp-lab
 */
import { createHash } from 'node:crypto'
import { existsSync, readFileSync, readdirSync, statSync, writeFileSync } from 'node:fs'
import { basename, join, resolve } from 'node:path'

/** Loader identity。 */
export const name = 'srtp-lab'

/** 依赖的工具注册表；缺服务时插件保持未激活而不是抛错。 */
export const inject = ['tools']

/** runner 固定写入的调度记录文件名。 */
const LIVE_METRICS = 'graph_schedule.jsonl'

/** `.env` 里必须存在的两个键。 */
const REQUIRED_ENV_KEYS = ['DASHSCOPE_API_KEY', 'DEEPSEEK_API_KEY']

/**
 * 解析项目根：显式参数 > 配置默认值 > 当前工作目录。
 * @param configured 配置里的 defaultRoot
 * @param explicit 工具调用传入的 root
 * @returns 绝对路径
 */
function resolveRoot(configured, explicit) {
  const candidate = (explicit ?? '').trim() || (configured ?? '').trim() || process.cwd()
  return resolve(candidate)
}

/**
 * 读 `.env`，只判断键是否"有非空值"，绝不回显值。
 * @param root 项目根
 * @returns 每个必需键的布尔存在性，以及文件是否可读
 */
function inspectEnv(root) {
  const path = join(root, '.env')
  const present = {}
  for (const key of REQUIRED_ENV_KEYS) present[key] = false
  if (!existsSync(path)) return { envPath: path, exists: false, present }
  let text = ''
  try {
    text = readFileSync(path, 'utf8')
  } catch {
    return { envPath: path, exists: true, present, unreadable: true }
  }
  for (const line of text.split(/\r?\n/)) {
    const match = /^\s*([A-Z_][A-Z0-9_]*)\s*=\s*(.*)$/.exec(line)
    if (!match) continue
    const [, key, rawValue] = match
    if (!(key in present)) continue
    const value = rawValue.trim().replace(/^['"]|['"]$/g, '')
    if (value !== '') present[key] = true
  }
  return { envPath: path, exists: true, present }
}

/**
 * 统计一个目录的文件数与字节数；目录不存在时返回 null。
 * @param dir 绝对路径
 * @returns 文件数与字节数
 */
function dirStats(dir) {
  if (!existsSync(dir)) return null
  let files = 0
  let bytes = 0
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    if (!entry.isFile()) continue
    files += 1
    try {
      bytes += statSync(join(dir, entry.name)).size
    } catch {
      // 单个文件读不到不该让整体体检失败
    }
  }
  return { files, bytes }
}

/**
 * 计算文件 sha256、字节数与有效行数。
 * @param buffer 文件内容
 * @returns 指纹三元组
 */
function digestOf(buffer) {
  return {
    sha256: createHash('sha256').update(buffer).digest('hex'),
    bytes: buffer.length,
    lines: buffer.toString('utf8').split(/\r?\n/).filter((line) => line.trim() !== '').length,
  }
}

/**
 * 从调度记录行里取场景分布与关键指标均值，用于留档时给出能直接看的摘要。
 * 注意：这是**全部 episode 的简单算术平均**，不是分层加权指标；写论文请用
 * `analysis/stat_significance.py` 的口径。
 * @param lines JSONL 文本行数组
 * @returns 摘要对象
 */
function summarize(lines) {
  const totals = { recall_kept: 0, mrr: 0, ndcg_at_k: 0, source_hit_rate: 0 }
  const scenes = {}
  let counted = 0
  let missingEmbedding = 0
  let group = ''
  for (const line of lines) {
    let row
    try {
      row = JSON.parse(line)
    } catch {
      continue
    }
    if (typeof row !== 'object' || row === null) continue
    counted += 1
    if (!group && row.group) group = String(row.group)
    const scene = String(row.scene ?? 'unknown')
    scenes[scene] = (scenes[scene] ?? 0) + 1
    for (const key of Object.keys(totals)) {
      const value = row[key]
      if (typeof value === 'number' && Number.isFinite(value)) totals[key] += value
    }
    if (Number(row.embed_calls_miss ?? 0) > 0) missingEmbedding += 1
  }
  const mean = {}
  for (const [key, sum] of Object.entries(totals)) {
    mean[key] = counted === 0 ? 0 : Number((sum / counted).toFixed(4))
  }
  return { group, episodes: counted, scenes, mean, rowsWithEmbeddingMiss: missingEmbedding }
}

/** 体检工具的输出 schema。 */
const CHECK_OUTPUT_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['root', 'looksLikeProjectRoot', 'missingMarkers', 'env', 'embedCache', 'metrics', 'verdict', 'advice'],
  properties: {
    root: { type: 'string' },
    looksLikeProjectRoot: { type: 'boolean' },
    missingMarkers: { type: 'array', items: { type: 'string' } },
    env: {
      type: 'object',
      additionalProperties: false,
      required: ['exists', 'keys'],
      properties: {
        exists: { type: 'boolean' },
        keys: {
          type: 'object',
          additionalProperties: false,
          required: REQUIRED_ENV_KEYS,
          properties: {
            DASHSCOPE_API_KEY: { type: 'boolean' },
            DEEPSEEK_API_KEY: { type: 'boolean' },
          },
        },
      },
    },
    embedCache: {
      type: 'object',
      additionalProperties: false,
      required: ['exists', 'files', 'megabytes'],
      properties: {
        exists: { type: 'boolean' },
        files: { type: 'integer' },
        megabytes: { type: 'number' },
      },
    },
    metrics: {
      type: 'object',
      additionalProperties: false,
      required: ['archivedFiles', 'liveFilePresent'],
      properties: {
        archivedFiles: { type: 'integer' },
        liveFilePresent: { type: 'boolean' },
      },
    },
    verdict: { type: 'string', enum: ['ready', 'degraded', 'wrong-root'] },
    advice: { type: 'array', items: { type: 'string' } },
  },
}

/** 归档工具的输出 schema。 */
const ARCHIVE_OUTPUT_SCHEMA = {
  type: 'object',
  additionalProperties: false,
  required: ['archived', 'sourcePath', 'warnings'],
  properties: {
    archived: { type: 'boolean' },
    reason: { type: 'string' },
    sourcePath: { type: 'string' },
    targetPath: { type: 'string' },
    metaPath: { type: 'string' },
    sha256: { type: 'string' },
    bytes: { type: 'integer' },
    episodes: { type: 'integer' },
    group: { type: 'string' },
    scenes: { type: 'object', additionalProperties: true },
    mean: { type: 'object', additionalProperties: true },
    warnings: { type: 'array', items: { type: 'string' } },
  },
}

/**
 * 注册体检与归档两个工具。
 * @param ctx Cordis 上下文（需含 tools 服务）
 * @param config 插件配置（可省略，字段缺失时用默认值）
 */
export function apply(ctx, config) {
  const configured = config ?? {}
  const metricsDirName = configured.metricsDir || 'data/metrics'
  const embedCacheDirName = configured.embedCacheDir || 'data/embed_cache'
  const defaultRoot = configured.defaultRoot || ''

  ctx.tools.register({
    name: 'srtp_lab_check',
    description:
      'SRTP 项目开跑前体检：确认项目根正确、.env 两个键非空、embedding 缓存量级、metrics 留档数。'
      + '在 archive/ 或缺失 .env 的目录跑实验会让 embedding 静默降级为占位向量、指标全崩（D-082），先跑这个再跑 runner。',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        root: {
          type: 'string',
          description: '项目根绝对路径；省略则用插件配置 defaultRoot，再退回当前工作目录。',
        },
      },
    },
    output: {
      schema: CHECK_OUTPUT_SCHEMA,
      render(_args, value) {
        return [{
          type: 'text',
          text: [
            `root=${value.root}`,
            `verdict=${value.verdict}`,
            `env exists=${value.env.exists} dashscope=${value.env.keys.DASHSCOPE_API_KEY} deepseek=${value.env.keys.DEEPSEEK_API_KEY}`,
            `embed_cache ${value.embedCache.files} files / ${value.embedCache.megabytes} MB`,
            `metrics: ${value.metrics.archivedFiles} archived, live file ${value.metrics.liveFilePresent ? 'present' : 'absent'}`,
            ...value.advice.map((line) => `- ${line}`),
          ].join('\n'),
        }]
      },
    },
    execute(args) {
      const root = resolveRoot(defaultRoot, args.root)
      const missingMarkers = ['srtp_memory', 'analysis', 'config', 'tests'].filter(
        (marker) => !existsSync(join(root, marker)),
      )
      const env = inspectEnv(root)
      const embed = dirStats(resolve(root, embedCacheDirName))
      const metricsDir = resolve(root, metricsDirName)
      const metricsFiles = existsSync(metricsDir)
        ? readdirSync(metricsDir, { withFileTypes: true })
          .filter((entry) => entry.isFile() && entry.name.endsWith('.jsonl'))
        : []
      const liveFilePresent = metricsFiles.some((entry) => entry.name === LIVE_METRICS)

      const advice = []
      let verdict = 'ready'
      if (missingMarkers.length > 0) {
        verdict = 'wrong-root'
        advice.push(`这不是项目根：缺 ${missingMarkers.join(' / ')}。实验必须在项目根启动，archive/ 下没有 .env。`)
      }
      if (!env.exists) {
        if (verdict === 'ready') verdict = 'degraded'
        advice.push('根目录没有 .env：copy .env.example 后填 DASHSCOPE_API_KEY 与 DEEPSEEK_API_KEY。')
      } else {
        const missingKeys = REQUIRED_ENV_KEYS.filter((key) => !env.present[key])
        if (missingKeys.length > 0) {
          if (verdict === 'ready') verdict = 'degraded'
          advice.push(`.env 缺非空值：${missingKeys.join(', ')}。缺 key 时 embedding 会降级为占位向量。`)
        }
      }
      if (!embed || embed.files === 0) {
        if (verdict === 'ready') verdict = 'degraded'
        advice.push('embedding 缓存为空：跑完实验日志里必须出现 `real embedding`，否则向量是现算的占位。')
      }
      if (liveFilePresent) {
        advice.push(`data/metrics/${LIVE_METRICS} 存在——下一次 runner 会覆盖它，跑完立刻用 srtp_lab_archive 归档。`)
      }
      if (advice.length === 0) advice.push('体检通过，可以开跑。跑完记得归档 metrics。')

      return Promise.resolve({
        root,
        looksLikeProjectRoot: missingMarkers.length === 0,
        missingMarkers,
        env: { exists: env.exists, keys: { ...env.present } },
        embedCache: {
          exists: embed !== null,
          files: embed?.files ?? 0,
          megabytes: Number((((embed?.bytes ?? 0) / 1024 / 1024)).toFixed(1)),
        },
        metrics: { archivedFiles: metricsFiles.length, liveFilePresent },
        verdict,
        advice,
      })
    },
  })

  ctx.tools.register({
    name: 'srtp_lab_archive',
    description:
      '把 data/metrics/graph_schedule.jsonl 归档成 data/metrics/<name>.jsonl 并写同名 .meta.json（sha256、行数、场景分布、均值和警告）。'
      + 'runner 每次运行都会覆盖活文件，所以每组实验跑完必须立刻归档，否则上一组结果丢失。',
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['name'],
      properties: {
        name: {
          type: 'string',
          description: '留档名（不含扩展名），建议带决策编号与关键参数，例如 d084_mu10ckpt_76ep。',
        },
        root: {
          type: 'string',
          description: '项目根绝对路径；省略则用插件配置 defaultRoot，再退回当前工作目录。',
        },
        overwrite: {
          type: 'boolean',
          description: '同名留档已存在时是否覆盖，默认 false（防止误覆盖旧结果）。',
        },
      },
    },
    output: {
      schema: ARCHIVE_OUTPUT_SCHEMA,
      render(_args, value) {
        return [{
          type: 'text',
          text: value.archived
            ? [
                `archived -> ${value.targetPath}`,
                `meta -> ${value.metaPath}`,
                `group=${value.group || '(unknown)'} episodes=${value.episodes} sha256=${String(value.sha256 ?? '').slice(0, 12)}`,
                `mean=${JSON.stringify(value.mean)} scenes=${JSON.stringify(value.scenes)}`,
                ...value.warnings.map((line) => `! ${line}`),
              ].join('\n')
            : `未归档：${value.reason}`,
        }]
      },
    },
    execute(args) {
      const root = resolveRoot(defaultRoot, args.root)
      const metricsDir = resolve(root, metricsDirName)
      const sourcePath = join(metricsDir, LIVE_METRICS)
      const warnings = []
      if (!existsSync(sourcePath)) {
        return Promise.resolve({
          archived: false,
          reason: `没有找到 ${sourcePath}——runner 还没跑，或已在别处归档。`,
          sourcePath,
          warnings,
        })
      }

      const safeName = basename(String(args.name)).replace(/[^\w.\-]/g, '_')
      if (safeName === '' || safeName === '.' || safeName === '..') {
        return Promise.resolve({
          archived: false,
          reason: `留档名不合法：${JSON.stringify(args.name)}`,
          sourcePath,
          warnings,
        })
      }
      const targetPath = join(metricsDir, `${safeName}.jsonl`)
      if (existsSync(targetPath) && args.overwrite !== true) {
        return Promise.resolve({
          archived: false,
          reason: `${targetPath} 已存在；确需覆盖请传 overwrite=true。`,
          sourcePath,
          warnings,
        })
      }

      const buffer = readFileSync(sourcePath)
      const digest = digestOf(buffer)
      const summary = summarize(buffer.toString('utf8').split(/\r?\n/).filter((line) => line.trim() !== ''))
      writeFileSync(targetPath, buffer)

      if (summary.rowsWithEmbeddingMiss > 0) {
        warnings.push(
          `${summary.rowsWithEmbeddingMiss} 行的 embed_calls_miss>0：这批结果可能用了占位向量，先确认日志里的 real embedding 再引用。`,
        )
      }
      if (summary.episodes === 0) warnings.push('活文件没有可解析的 episode 行，归档可能是空结果。')

      const meta = {
        schema: 'srtp-lab-archive/1.0',
        archivedName: safeName,
        archivedAt: new Date().toISOString(),
        sourcePath,
        sha256: digest.sha256,
        bytes: digest.bytes,
        lines: digest.lines,
        group: summary.group,
        episodes: summary.episodes,
        scenes: summary.scenes,
        mean: summary.mean,
        rowsWithEmbeddingMiss: summary.rowsWithEmbeddingMiss,
        projectRoot: root,
        warnings,
      }
      const metaPath = join(metricsDir, `${safeName}.meta.json`)
      writeFileSync(metaPath, `${JSON.stringify(meta, null, 2)}\n`, 'utf8')

      return Promise.resolve({
        archived: true,
        sourcePath,
        targetPath,
        metaPath,
        sha256: digest.sha256,
        bytes: digest.bytes,
        episodes: summary.episodes,
        group: summary.group,
        scenes: summary.scenes,
        mean: summary.mean,
        warnings,
      })
    },
  })
}
