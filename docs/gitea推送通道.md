# 静默推送通道（gitea.com · SSH）

> **定位**：2026-11-24 起，本项目**不再推 GitHub**，改为推 **gitea.com**。
> **最后更新**：2026-11-24
> **状态**：✅ **已打通并首推成功**（`main` 与 `dsh-16791af5-3a76` 两个分支都已在远端，HEAD `4ee5195`）。

---

## 0. 现状（已完成，不用再做）

| 项 | 状态 |
|---|---|
| 专用 SSH 密钥 `E:\DevKeys\.ssh\srtp_gitea` | ✅ 已生成（ed25519，无口令） |
| 公钥加到 gitea.com | ✅ **作者 2026-11-24 已配置** |
| ssh config `Host gitea.com` 段 | ✅ 已配（`IdentitiesOnly yes`） |
| 远端名与地址 | ✅ `gitea → git@gitea.com:TuWeijian/SRTP-multiagent-memory.git` |
| 首推 | ✅ `main` + `dsh-16791af5-3a76`，HEAD `4ee5195`，713 个文件，**0 个敏感文件** |
| 之后推送 | `git push`（已设 upstream）或 `scripts/push_gitea.ps1` |

**日常推送**（已绑定 upstream，直接推即可）：

```powershell
cd E:\Projects\SRTP_Multi_Agent_Memory\.agents\worktrees\dsh-16791af5-3a76
git push
```

⚠️ 但**默认纪律仍是「本地 commit 即可」**，需要异地备份时才推。

---

## 1. 仓库地址与分支

| 项 | 值 |
|---|---|
| HTTPS（浏览用） | <https://gitea.com/TuWeijian/SRTP-multiagent-memory> |
| SSH（推送用） | `git@gitea.com:TuWeijian/SRTP-multiagent-memory.git` |
| 远端名 | `gitea` |
| 远端分支 | `main`（=当前开发线）、`dsh-16791af5-3a76`（同 HEAD） |
| 可见性 | 按建仓时设置（SSH 推送不受影响） |

---

## 2. 本机配置（已就位，供核对/重建）

| 项 | 值 |
|---|---|
| 专用私钥 | `E:\DevKeys\.ssh\srtp_gitea`（ed25519，**无口令**，所以不弹窗） |
| 公钥 | `E:\DevKeys\.ssh\srtp_gitea.pub` |
| 公钥指纹 | `SHA256:x411mMcjEySeOaIXQIf5uDN2+3luvknldqfKA/qRgFs` |
| ssh config | `E:\DevKeys\.ssh\config` 里的 `Host gitea.com` 段 |

`Host gitea.com` 段内容：

```
Host gitea.com
  HostName gitea.com
  User git
  IdentityFile E:/DevKeys/.ssh/srtp_gitea
  IdentitiesOnly yes
```

> `E:\DevKeys\.ssh\config` **不是默认路径**（默认 `~/.ssh/config`），所以命令里要显式 `-F E:/DevKeys/.ssh/config`。
> 脚本已内置；手动 `git push` 时 git 会用默认 config —— 但因为你已把同一把钥匙的**公钥**配到账号，
> 且 `~/.ssh` 下也有密钥，实际推送走的是 SSH 默认查找链。若要严格锁定这把钥匙：
> `git -c core.sshCommand="ssh -F E:/DevKeys/.ssh/config" push`。

### 重建步骤（换机器时）

```powershell
# 1) 生成
ssh-keygen -t ed25519 -f E:\DevKeys\.ssh\srtp_gitea -N '""' -C "srtp-gitea@dsh"

# 2) 把 .pub 内容贴到 https://gitea.com/user/settings/keys （Add Key）

# 3) 配 ssh config（见上）

# 4) 验证
ssh -F E:/DevKeys/.ssh/config -T git@gitea.com
# 期望：Hi there, TuWeijian! You've successfully authenticated with the SSH key named srtp-gitea@dsh.

# 5) 远端与首推
git remote add gitea git@gitea.com:TuWeijian/SRTP-multiagent-memory.git
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/push_gitea.ps1
```

---

## 3. 推送脚本

```powershell
# 只探测不推送
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/push_gitea.ps1 -DryRun

# 真推
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/push_gitea.ps1
```

脚本行为：工作区必须干净（脏就拒绝）→ SSH 认证探测 → 远端检查 → 推送 → 校验远端 HEAD 与本地一致。
不做 force push、不删远端分支、不改历史、不把任何密钥写进文件。

---

## 4. 为什么用 SSH 而不是 HTTPS

2026-11-24 实测：本机凭据管理器里那条 `git:https://gitea.com` 是 **1 小时有效期的 OAuth token**
（解码 JWT：`iat 11-22 16:18 → exp 11-22 17:18`），到当天已过期 41 小时，HTTPS 每次都要重新弹窗登录。
SSH 密钥长期有效，配一次一直静默。

## 5. 为什么没用已有的两把钥匙

| 已有钥匙 | 用途 | 为什么不用 |
|---|---|---|
| `E:\DevKeys\.ssh\id_ed25519` | 通用/个人 | 可能已绑 GitHub 或别的服务，混用会让权限边界糊掉 |
| `E:\DevKeys\.ssh\workbuddy_deploy_club` | 腾讯云部署 | 服务器部署专用钥匙拿去绑代码托管 = 扩大暴露面 |

按最小权限原则：**一个用途一把钥匙**。`srtp_gitea` 只用于推这个仓库，将来要吊销不影响别的。

## 6. 排障

| 现象 | 原因 | 处理 |
|---|---|---|
| `Permission denied (publickey)` | 公钥没贴 / 贴错账号 / 换行了 | 核对公钥与网页内容逐字符一致 |
| `Repository not found` | 仓库没建或名字不对 | 建 `TuWeijian/SRTP-multiagent-memory`（`multiagent` 连写） |
| `Host key verification failed` | 首次连接未确认主机指纹 | 脚本带 `accept-new`；手动加 `-o StrictHostKeyChecking=accept-new` |
| 脚本报 `stderr: Hi there...` 却失败 | **PowerShell 5.1 把原生命令 stderr 当终止错误**（已修） | 脚本里对 ssh/git 调用局部放宽 `$ErrorActionPreference`，见 v3 |
| 推送超时 | 境外网络 | 挂代理重试，不是配置问题 |
| 想撤销这把钥匙 | 泄露 | gitea 删 Key + 本机删 `srtp_gitea*` + 重新生成 |

## 7. 与「本地 commit 即可」的关系

2026-10-24 的定调「本地 commit 即可，不再推 GitHub」——**没有取消**。
gitea 只是**加了一条异地备份路径**，不是恢复"每批必推"。

默认纪律：正常开发 `git add -A` + `git commit`，**不推送**；
需要异地备份时才推。**未经作者明确许可，AI 不执行推送**（`AGENTS.md` §8）。

## 8. 首次推送记录（2026-11-24）

```
远端: git@gitea.com:TuWeijian/SRTP-multiagent-memory.git
推送: 5c0b41d..4ee5195  dsh-16791af5-3a76 -> dsh-16791af5-3a76
      * [new branch]      HEAD -> main
校验: 远端 HEAD 4ee5195 与本地一致
文件: 713 个（0 个敏感文件：.env / data/ / logs/ / .scratch/ 全部未入库）
```

