/**
 * 会话工坊（Host 半）。
 *
 * 解决一个具体的缺口：DSH 没有把「新建会话」和「给别的会话发消息」暴露成模型工具
 * （`ctx.sessionController.create/prompt` 只是 Host Remote；`tool-session-control` 默认 disabled
 * 且它只有 `session_send_message`，不能创建）。
 *
 * 本插件把两件事变成工具：
 *   - `session_spawn`  新建一个会话（可指定 workspace / cwd / preset），可选地立刻发第一条消息
 *   - `session_brief`  给已有会话投递一条消息（不等待回复）
 *
 * 为什么需要它：本项目按 `agents/sessions/` 的设计要开 5 个专属会话（数据/学习/论文/方法论/主线），
 * 每次手动点 GUI 建会话 + 粘贴启动卡既慢又容易选错 workspace（选错会导致 `session_search` 搜不到）。
 *
 * 刻意**不 import 任何 `@deepseek-ai/dsh-*` 包**：profile 的 node_modules 里没有这些包
 * （只存在于 app.asar 安装目录），从工作区目录 import 会 ERR_MODULE_NOT_FOUND（W-001 踩过）。
 *
 * @module @local/dsh-plugin-session-spawn
 */
import { randomUUID } from 'node:crypto'

/** Loader identity。 */
export const name = 'session-spawn'

/** 只硬依赖工具注册表；sessionController 运行时用 ctx.get 取，缺失时工具会明确报错。 */
export const inject = ['tools']

/** 创建会话工具的输出 schema。 */
const SPAWN_OUTPUT = {
  type: 'object',
  additionalProperties: false,
  required: ['sessionId', 'promptDelivered', 'warnings'],
  properties: {
    sessionId: { type: 'string' },
    workspaceId: { type: 'string' },
    preset: { type: 'string' },
    promptDelivered: { type: 'boolean' },
    warnings: { type: 'array', items: { type: 'string' } },
  },
}

/** 投递工具的输出 schema。 */
const BRIEF_OUTPUT = {
  type: 'object',
  additionalProperties: false,
  required: ['delivered', 'warnings'],
  properties: {
    delivered: { type: 'boolean' },
    messageId: { type: 'string' },
    reason: { type: 'string' },
    warnings: { type: 'array', items: { type: 'string' } },
  },
}

/**
 * 把纯文本包装成 prompt content。
 * @param text 消息正文
 * @returns PromptContentPart 数组
 */
function textContent(text) {
  return [{ type: 'text', text }]
}

/**
 * `sessionController.prompt(request, signal)` 的第二个参数是**必填** AbortSignal
 * （它内部第一行就 `signal.throwIfAborted()`）。
 * 投递是短操作（只是入队），这里给一个 30 秒上限的信号：既满足契约，
 * 又不至于在极端情况下永久挂住。
 * @returns AbortSignal
 */
function admissionSignal() {
  return AbortSignal.timeout(30_000)
}

/**
 * 注册两个会话工具。
 * @param ctx Cordis 上下文
 */
export function apply(ctx) {
  /**
   * 取会话控制器；缺失时返回 undefined（不 throw，让工具自己给出可读错误）。
   */
  const controller = () => {
    const svc = ctx.get?.('sessionController')
    return svc ?? undefined
  }

  ctx.tools.register({
    name: 'session_spawn',
    description:
      '新建一个 DSH 会话（可指定 workspace / cwd / agent preset），并可选地立刻投递第一条消息。'
      + '本项目按 agents/sessions/ 要开多个专属会话时用它，避免手点 GUI 选错 workspace'
      + '（选错会导致 session_search 搜不到其他会话）。'
      + '新会话是空白的；传 firstPrompt 可以让它立刻开始干活。',
    parameters: {
      type: 'object',
      additionalProperties: false,
      properties: {
        firstPrompt: {
          type: 'string',
          description: '新会话的第一条用户消息（建议直接贴 agents/sessions/<名字>.md 的启动卡路径与要求）。省略则建一个空白会话。',
        },
        cwd: {
          type: 'string',
          description: '会话工作目录（绝对路径）。与 workspaceId 互斥；都省略时用当前默认目录。本项目应传项目根。',
        },
        workspaceId: {
          type: 'string',
          description: '挂到已有 Workspace 的 id。与 cwd 互斥。本项目 SRTP 的 id 是 ea5ddbf5-a1ca-4cf3-922b-b9cb2ab4e678。',
        },
        agentPreset: {
          type: 'string',
          description: 'Agent preset id，例如 standard。省略则用部署默认。',
        },
      },
    },
    output: {
      schema: SPAWN_OUTPUT,
      render(_args, value) {
        return [{
          type: 'text',
          text: [
            `sessionId=${value.sessionId}`,
            value.workspaceId ? `workspaceId=${value.workspaceId}` : '',
            value.preset ? `preset=${value.preset}` : '',
            `firstPrompt delivered=${value.promptDelivered}`,
            ...value.warnings.map((line) => `! ${line}`),
          ].filter(Boolean).join('\n'),
        }]
      },
    },
    async execute(args) {
      const svc = controller()
      if (!svc) {
        throw new Error('sessionController 不可用：这个 profile 没有挂 Web 会话控制器，无法创建会话。')
      }
      if (args.cwd !== undefined && args.workspaceId !== undefined) {
        throw new Error('cwd 与 workspaceId 互斥，只能给一个。')
      }

      const created = await svc.create({
        ...(args.workspaceId === undefined ? {} : { workspaceId: args.workspaceId }),
        ...(args.cwd === undefined ? {} : { cwd: args.cwd }),
        ...(args.agentPreset === undefined ? {} : { agentPreset: args.agentPreset }),
      })

      const warnings = []
      let promptDelivered = false
      if (typeof args.firstPrompt === 'string' && args.firstPrompt.trim() !== '') {
        try {
          await svc.prompt({
            requestId: randomUUID(),
            sessionId: created.sessionId,
            mode: 'queue',
            content: textContent(args.firstPrompt),
          }, admissionSignal())
          promptDelivered = true
        } catch (error) {
          warnings.push(`会话已建好，但第一条消息投递失败：${String(error?.message ?? error)}`)
        }
      }

      return {
        sessionId: created.sessionId,
        ...(created.workspaceId === undefined && args.workspaceId === undefined
          ? {}
          : { workspaceId: created.workspaceId ?? args.workspaceId }),
        ...(created.agentPreset === undefined && args.agentPreset === undefined
          ? {}
          : { preset: created.agentPreset ?? args.agentPreset }),
        promptDelivered,
        warnings,
      }
    },
  })

  ctx.tools.register({
    name: 'session_brief',
    description:
      '给一个已有 DSH 会话投递一条消息（不等待回复）。收件方下一轮才读到。'
      + '适合主链路给 [数据]/[学习]/[论文] 会话派活或同步口径。'
      + '注意：它只回执，不返回对方的回答——结论仍应落文件（docs/ 或 data/），不靠聊天记录传递。',
    parameters: {
      type: 'object',
      additionalProperties: false,
      required: ['sessionId', 'message'],
      properties: {
        sessionId: { type: 'string', description: '目标会话 id（session-... 或 uuid）。' },
        message: { type: 'string', description: '要投递的消息正文。' },
      },
    },
    output: {
      schema: BRIEF_OUTPUT,
      render(_args, value) {
        return [{
          type: 'text',
          text: value.delivered
            ? `delivered (messageId=${value.messageId})`
            : `未投递：${value.reason ?? 'unknown'}`,
        }]
      },
    },
    async execute(args) {
      const svc = controller()
      if (!svc) {
        return { delivered: false, reason: 'sessionController 不可用', warnings: [] }
      }
      if (typeof args.message !== 'string' || args.message.trim() === '') {
        throw new Error('message 不能为空。')
      }
      try {
        const res = await svc.prompt({
          requestId: randomUUID(),
          sessionId: args.sessionId,
          mode: 'queue',
          content: textContent(args.message),
        }, admissionSignal())
        return { delivered: true, messageId: String(res?.messageId ?? ''), warnings: [] }
      } catch (error) {
        return {
          delivered: false,
          reason: String(error?.message ?? error),
          warnings: ['投递失败不影响文件通道：把要点写进 docs/，对方下轮自己读。'],
        }
      }
    },
  })
}
