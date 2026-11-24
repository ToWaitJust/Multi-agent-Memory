# 会话工坊（session-spawn）

> 给主链路补上「**开新会话**」和「**给别的会话派活**」两个动作。

## 它补的是什么缺口

DSH 把会话创建放在 Host Remote（`ctx.sessionController.create`），**没有暴露成模型工具**。
自带的 `tool-session-control` 只有 `session_send_message`，而且默认 `disabled: true`。所以：

- 想按 `agents/sessions/` 的矩阵开 5 个专属会话 → 只能手点 GUI，**每开一个都要重新选 workspace**；
- workspace 选错 → `session_search` 就搜不到其他会话（跨会话检索要求 `cwd` 完全相同）；
- 想给别的会话派活 → 要么手打字，要么等它自己轮询。

本插件把这两件事变成工具。

## 两个工具

### `session_spawn`

新建会话，可选立刻投第一条消息。

| 参数 | 说明 |
|---|---|
| `cwd` | 会话工作目录（绝对路径）。**与 `workspaceId` 互斥** |
| `workspaceId` | 挂到已有 Workspace。本项目 SRTP 的 id 是 `ea5ddbf5-a1ca-4cf3-922b-b9cb2ab4e678` |
| `agentPreset` | Agent preset id，例如 `standard` |
| `firstPrompt` | 首条消息。建议直接贴启动卡路径与要求 |

返回 `sessionId` / `workspaceId` / `preset` / `promptDelivered` / `warnings`。

### `session_brief`

给已有会话投递一条消息，**不等待回复**（收件方下一轮才读到）。
返回 `delivered` 与 `messageId`；失败时返回 `reason` 而不是抛错。

> ⚠️ 它只回执、不返回对方的回答。**结论仍应落文件**（`docs/` / `data/`），不靠聊天记录传递 ——
> 这是 `agents/sessions/README.md` 的第一原则。

## 典型用法

```text
# 开数据集工坊会话，并把启动卡塞进去
session_spawn(
  cwd: "E:\\Projects\\SRTP_Multi_Agent_Memory",
  agentPreset: "standard",
  firstPrompt: "你是本项目的 data-lab。先读 AGENTS.md、docs/项目长期记忆.md、agents/sessions/README.md、agents/roles/01-source-router.md 和 agents/sessions/01-data-lab.md，然后向我汇报你的理解。"
)

# 之后给它派具体活
session_brief(sessionId: "session-...", message: "T1：做考场饱和诊断，判据先写死再跑。")
```

## 实现要点

- **零 `@deepseek-ai` 依赖**（除了 `node:crypto`）。profile 的 `node_modules` 里没有那些包，
  从工作区目录 import 会 `ERR_MODULE_NOT_FOUND`（W-001 踩过）。
- `sessionController` 用 `ctx.get('sessionController')` **运行时取**，缺失时给可读错误而不是崩。
- `cwd` 与 `workspaceId` 由 `sessionController.create` 自己校验互斥，插件层提前拦一次以给出中文提示。
- `requestId` 用 `randomUUID()`，保证投递幂等键唯一。

## 限制（如实写）

- 只能**建会话 + 投第一条消息**，不能读对方回答、不能等它跑完（要等结果就落文件 + 自己读）。
- 不能指定会话标题（DSH 用首条 prompt 自动生成标题）。
- 不能跨 workspace 建会话时自动建 workspace（要先有）。
- 目标会话若被归档，投递会失败并返回 `reason`。
- 本插件不注册任何 Client 半，**没有 UI**；它的唯一入口是模型工具。

## 安装

由 `plugin_manager` 以本地目录安装（`target` = 本目录绝对路径）。装完 `set_plugin` 目标填 **`include:session-spawn`**。
装完新会话才带新工具。
