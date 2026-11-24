# 静默推送通道（gitea.com · SSH）

> **定位**：2026-11-24 起，本项目**不再推 GitHub**，改为推 **gitea.com**。
> **最后更新**：2026-11-24
> **状态**：SSH 密钥已生成、ssh config 已配、远端已指向 ssh。**还差你一步：把公钥贴到 gitea.com**。

---

## 0. 一分钟看懂：你需要做什么

| 步骤 | 谁做 | 耗时 |
|---|---|---|
| ① 生成专用密钥 + 配 ssh config | ✅ **我已经做完了** | — |
| ② **把公钥贴到 gitea.com** | 👉 **你**（只需要复制粘贴一次） | 1 分钟 |
| ③ 在 gitea 建空仓 `SRTP-multiagent-memory` | 👉 **你**（或我推的时候它自动建不了，得你建） | 30 秒 |
| ④ 之后所有推送 | 我 / 脚本，**全静默** | — |

---

## 1. 你的公钥（复制这一整行）

```
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIDnzv0Uuk66G8ahR0PYPSRAsn226rntIGAkvNIh7Rpf6 srtp-gitea@dsh
```

也可以在文件里打开复制（内容完全一样）：
`E:\DevKeys\.ssh\srtp_gitea.pub`

## 2. 贴到哪里（图文步骤）

1. 浏览器打开 <https://gitea.com/user/settings/keys>
   （或：登录 gitea.com → 右上头像 → **Settings** → 左侧 **SSH / GPG Keys**）
2. 点 **Add Key**（或 **Manage SSH Keys** → **Add Key**）
3. **Key Name** 随便填，建议写 `dsh-srtp-laptop`（方便以后区分是哪台机器）
4. **Content** 把上面那一整行粘进去（从 `ssh-ed25519` 开始到 `srtp-gitea@dsh` 结束，**不要换行**）
5. **Add Key** 保存

> ⚠️ 千万别把 `.pub` **以外的**文件内容贴出去。
> `srtp_gitea`（没有 `.pub` 后缀）是**私钥**，只留在本机，绝不能贴到任何网站或聊天里。

## 3. 建仓库（如果还没建）

1. 打开 <https://gitea.com/repo/create>
2. **Owner** 选 `TuWeijian`
3. **Repository Name** 填 **`SRTP-multiagent-memory`**（注意：按你给的 URL，是 `multiagent` 连写，没有中间的连字符）
4. 可见性按你喜好（私有也行，SSH 推送不受影响）
5. **不要**勾 "Initialize Repository"（README / .gitignore / LICENSE 全不勾），否则首推会冲突
6. 创建

## 4. 验证 + 推送（贴完公钥后）

```powershell
cd E:\Projects\SRTP_Multi_Agent_Memory\.agents\worktrees\dsh-16791af5-3a76

# 1) 先验 SSH 通不通（应该看到 "Hi there, TuWeijian!"）
ssh -F E:/DevKeys/.ssh/config -T git@gitea.com

# 2) 只探测不推送
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/push_gitea.ps1 -DryRun

# 3) 真推
powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/push_gitea.ps1
```

第 1 步若还是 `Permission denied (publickey)`，说明公钥没贴成功或贴错了账号——
重新核对 §1 那一行与网页里保存的内容是否**逐字符一致**。

---

## 5. 为什么改用 SSH（而不是之前的 HTTPS token）

2026-11-24 实测发现：本机凭据管理器里那条 `git:https://gitea.com` 是 **1 小时有效期的 OAuth token**
（解码 JWT：`iat 11-22 16:18 → exp 11-22 17:18`），到今天已过期 41 小时。
HTTPS 路线每次都要重新弹窗登录，**做不到"静默"**。

SSH 密钥长期有效，配一次一直能用——这才是静默推送应该有的形态。

## 6. 本机实际配置（已就位，供核对）

| 项 | 值 |
|---|---|
| 专用私钥 | `E:\DevKeys\.ssh\srtp_gitea`（ed25519，**无口令**，所以不会弹窗） |
| 公钥 | `E:\DevKeys\.ssh\srtp_gitea.pub` |
| 公钥指纹 | `SHA256:x411mMcjEySeOaIXQIf5uDN2+3luvknldqfKA/qRgFs` |
| ssh config | `E:\DevKeys\.ssh\config` 里已加 `Host gitea.com` 段（`IdentitiesOnly yes`，只用这把钥匙） |
| 远端名 | `gitea` |
| 远端地址 | `git@gitea.com:TuWeijian/SRTP-multiagent-memory.git` |
| 仓库名 | **`SRTP-multiagent-memory`**（你给的 URL 是连写，已按此配置） |

`E:\DevKeys\.ssh\config` 里新增的段落：

```
Host gitea.com
  HostName gitea.com
  User git
  IdentityFile E:/DevKeys/.ssh/srtp_gitea
  IdentitiesOnly yes
```

> `E:\DevKeys\.ssh\config` **不是默认路径**（默认是 `~/.ssh/config`），
> 所以脚本里显式传了 `-F E:/DevKeys/.ssh/config`。手动用 `git push` 时，
> 要么也带 `-c core.sshCommand="ssh -F E:/DevKeys/.ssh/config"`，要么跑脚本。

## 7. 为什么没用你已有的那两把钥匙

本机已有两把 ed25519，但**都不该拿来推这个项目**：

| 已有钥匙 | 用途 | 为什么不用 |
|---|---|---|
| `E:\DevKeys\.ssh\id_ed25519` | 通用/个人 | 用途不明，可能已绑在 GitHub 或别的服务上；混用会让权限边界糊掉 |
| `E:\DevKeys\.ssh\workbuddy_deploy_club` | 腾讯云部署（`workbuddy-deploy@club`） | 这是**服务器部署专用**钥匙，拿去绑代码托管 = 扩大暴露面 |

按最小权限原则：**一个用途一把钥匙**。新生成的 `srtp_gitea` 只用于推这个仓库，将来要吊销也不影响别的。

## 8. 常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| `Permission denied (publickey)` | 公钥没贴 / 贴错账号 / 贴的时候换了行 | 核对 §1 那一行，重贴一次 |
| `Repository not found` | 仓库还没建，或名字不对 | 按 §3 建 `SRTP-multiagent-memory` |
| `Host key verification failed` | 首次连接未确认主机指纹 | 脚本已带 `StrictHostKeyChecking=accept-new`，手动跑时加这个参数 |
| 推送很慢/超时 | 境外网络 | 这是网络问题不是配置问题；可挂代理后重试 |
| 想换回 HTTPS | — | `git remote set-url gitea https://gitea.com/TuWeijian/SRTP-multiagent-memory.git`，但需要重新登录 |
| 想彻底撤销这把钥匙 | 密钥泄露 | gitea 网页删掉该 Key + 本机删 `srtp_gitea*` + 重生成 |

## 9. 与「本地 commit 即可」的关系

2026-10-24 的定调是「本地 commit 即可，不再推 GitHub」——**没有取消**。
gitea 只是**加了一条异地备份路径**，不是恢复"每批必推"。

默认纪律仍然是：正常开发 `git add -A` + `git commit`，**不推送**；
需要异地备份时才跑一次 `scripts/push_gitea.ps1`。
**未经作者明确许可，AI 不执行推送**（`AGENTS.md` §8）。
