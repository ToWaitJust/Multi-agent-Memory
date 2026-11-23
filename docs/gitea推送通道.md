# 静默推送通道（gitea.com）

> **定位**：2026-11-24 起，本项目**不再推 GitHub**，改为推 **gitea.com**（作者的私有/公开镜像仓）。
> **最后更新**：2026-11-24
> **状态**：通道已就绪，**本轮未执行任何推送**（作者要求明天手动操作）。

---

## 1. 结论先行：你说的「gitee」实际是「gitea」

我在本机查到的事实（不是猜的）：

| 检查项 | 结果 |
|---|---|
| Windows 凭据管理器 `git:https://gitea.com` | ✅ **存在**（用户名 `OAUTH_USER`，凭证为 OAuth token，非明文密码） |
| Windows 凭据管理器 `git:https://gitee.com` | ❌ **不存在** |
| gitea.com 可达性 | ✅ `/api/v1/version` = 200（注意：根路径 `https://gitea.com` 会 **303 跳到 about.gitea.com**，那是官网重定向，属正常，不是故障） |
| `gitea.com/api/v1/users/TuWeijian` | ✅ 200（账号存在） |
| `gitea.com/api/v1/users/TuWeijian/repos` | 只有 1 个仓：`TuWeijian/yudao-practice`（public，2026-11-22 更新） |
| 历史会话中实际推送成功的地址 | `https://gitea.com/TuWeijian/yudao-practice.git`（LT-student-growth-OPC 项目，57 轮） |

**所以**：
- 你记忆里的那套凭据是 **gitea.com / TuWeijian**（不是 gitee.com），已在本机凭据管理器里，**git 能直接用，无需再输密码**。
- 如果确实要推 **gitee.com**（国内码云），**本机没有任何凭据**，需要你补一次（见 §5）。

## 2. 仓库命名约定

| 项 | 值 |
|---|---|
| 远端名 | `gitea` |
| 地址模板 | `https://gitea.com/TuWeijian/<repo>.git` |
| 本项目建议仓名 | `Multi-agent-Memory`（与 GitHub 旧仓同名，便于对照） |
| 首次建仓 | 需要你在 gitea.com 手动建**空仓**（不勾 README），或让我用 API 建（需要带 `write:repository` 的 token） |

> ⚠️ **尚未建仓**。`gitea.com/api/v1/repos/TuWeijian/Multi-agent-Memory` 当前返回 **404**（未创建，或私有）。
> 私有仓对未登录者也返回 404，所以 404 不能证明"没建"——但本机推 `TuWeijian/yudao-practice` 成功过，
> 说明凭据本身是好的，**只差这一个仓库存在**。

## 3. 一键静默推送（明天你手动跑这个）

> ⚠️ 本机**没有 PowerShell 7（`pwsh`）**，只有 `powershell.exe` 5.1；下面的命令用后者。脚本已存成
> UTF-8 with BOM（5.1 才能正确读中文，否则会报一堆莫名其妙的位置错误）。

```powershell
# 在项目根执行
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/push_gitea.ps1

# 首次推（顺带加远端 gitea）
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/push_gitea.ps1 -Repo Multi-agent-Memory

# 只探测不推送
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/push_gitea.ps1 -DryRun
```

脚本行为（**只读探测 → 推送 → 校验**，任何一步失败就停下并打印原因）：

1. 探测 `gitea.com` 是否可达（不可达 → 提示代理，不重试）；
2. 确认当前分支与工作区状态（**有未提交改动就拒绝推送**，避免把半成品推上去）；
3. 确认远端 `gitea` 是否存在，不存在则用 `repo` 参数自动 `git remote add`；
4. 用它自己的凭据（本机凭据管理器）执行 `git push gitea <branch>`；
5. 用 `git ls-remote` 核对远端 HEAD 与本地 HEAD 是否一致，打印结果。

**不做**的事：不 force push、不删远端分支、不改历史、不把 token 写进任何文件。

常用变体：

```powershell
# 指定新仓名（首次推）
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/push_gitea.ps1 -Repo Multi-agent-Memory

# 只探测不推送（先看通道通不通）
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/push_gitea.ps1 -DryRun

# 推别的分支
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/push_gitea.ps1 -Branch main
```

## 4. 为什么"静默"能成立

- git 的 HTTPS 凭据由 `git-credential-manager` 提供，`git:https://gitea.com` 这条记录已存在；
- 因此 `git push` **不会弹窗**，也不需要把密码写进任何命令行参数；
- 前提是：**Windows 凭据管理器里那条记录别删**。删了就要重新登录一次（`git push` 会弹窗，你输一次即可，之后又是静默的）。

**验证凭据是否还在**（只读，不推送）：

```powershell
cmdkey /list | Select-String 'gitea'
```

## 5. 如果确实要推 gitee.com（国内码云）

本机**没有** gitee.com 凭据。补的方式（手工一次，之后同样静默）：

```powershell
# 手推一次让它弹窗登录，成功后 GCM 会保存
cd <仓库>
git remote add gitee https://gitee.com/<你的用户名>/<仓库名>.git
git push -u gitee main
```

或者把 gitee 的**私人令牌**写进本机凭据（不写进任何文件）：

```powershell
cmdkey /generic:git:https://gitee.com /user:<用户名> /pass:<令牌>
```

> 提醒：gitee 与 gitea 是两套系统（gitee.com 是码云，gitea.com 是开源 Gitea 的官方托管），账号不通用。

## 6. 与「本地 commit 即可」的关系

2026-10-24 的定调是「本地 commit 即可，不再推 GitHub」——**没有取消**。
gitea 通道是**加了一条可选的异地备份路径**，不是恢复"每批必推"。

因此默认纪律仍是：

- 正常开发：`git add -A` + `git commit`，**不推送**；
- 需要异地备份时：跑一次 `scripts/push_gitea.ps1`；
- **未经作者明确许可，AI 不执行推送**（`AGENTS.md` §8 已写入这条）。

## 7. 排障

| 现象 | 原因 | 处理 |
|---|---|---|
| `could not read Username for 'https://gitea.com'` | 凭据管理器里那条没了 | 手动 `git push` 一次弹窗登录 |
| `fatal: Cannot prompt because user interactivity has been disabled` | 脚本设了 `GIT_TERMINAL_PROMPT=0` 且无凭据 | 同上；这是**预期行为**，不是脚本 bug |
| `error: src refspec main does not match any` | 分支名不对 | 用 `-Branch <实际分支>` |
| 推送超时 / 连接重置 | 网络（gitea.com 在境外） | 确认代理；脚本会先探测再决定 |
| 404 建仓失败 | 仓库不存在且 token 无建仓权限 | 手动在网页建空仓 |
