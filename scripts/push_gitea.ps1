#!/usr/bin/env pwsh
<#
.SYNOPSIS
    通过 SSH 把当前仓库推送到 gitea.com（本项目已弃用 GitHub 推送）。

.DESCRIPTION
    为什么用 SSH 而不是 HTTPS：
      HTTPS 走 Windows 凭据管理器里那条 token，它是**1 小时有效期的 OAuth token**，
      过期后每次都要重新登录（2026-11-24 实测：11-22 签发的 token 到 11-24 已过期 41 小时）。
      SSH 密钥长期有效，配一次就一直静默——这才是"以后走那里静默推送"该有的形态。

    前置（只需做一次，见 docs/gitea推送通道.md §2）：
      1. 本机已有专用密钥 E:\DevKeys\.ssh\srtp_gitea（无私钥口令）
      2. 该密钥的公钥已加到 gitea.com 账号的 SSH Keys 里

    脚本只做：探测 → 检查工作区 → 推送 → 校验远端 HEAD。
    不做：force push、删远端分支、改历史、把任何密钥写进文件。

.PARAMETER Branch
    要推的本地分支，默认当前分支。

.PARAMETER Remote
    远端名，默认 gitea。

.PARAMETER DryRun
    只探测与前置检查，不推送。

.EXAMPLE
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/push_gitea.ps1 -DryRun
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/push_gitea.ps1
#>
[CmdletBinding()]
param(
    [string]$Branch,
    [string]$Remote = 'gitea',
    [string]$SshConfig = 'E:/DevKeys/.ssh/config',
    [string]$IdentityFile = 'E:/DevKeys/.ssh/srtp_gitea',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'

function Write-Step([string]$text) { Write-Host "== $text" -ForegroundColor Cyan }
function Write-Ok([string]$text) { Write-Host "   OK  $text" -ForegroundColor Green }
function Write-Warn2([string]$text) { Write-Host "   !   $text" -ForegroundColor Yellow }
function Write-Bad([string]$text) { Write-Host "   X   $text" -ForegroundColor Red }

# 0. 仓库根
$root = (& git rev-parse --show-toplevel 2>$null)
if (-not $root) { Write-Bad '当前目录不是 git 仓库'; exit 1 }
Set-Location $root
Write-Step "仓库根: $root"

# 1. 分支与工作区
if (-not $Branch) { $Branch = (& git rev-parse --abbrev-ref HEAD).Trim() }
Write-Step "分支: $Branch"
$dirty = (& git status --porcelain)
if ($dirty) {
    Write-Bad '工作区有未提交改动，拒绝推送（避免把半成品推上去）'
    $dirty | Select-Object -First 8 | ForEach-Object { Write-Host "      $_" }
    Write-Warn2 '先 git add -A 并 commit，再跑本脚本。'
    exit 1
}
Write-Ok '工作区干净'
$localHead = (& git rev-parse HEAD).Trim()
Write-Ok "本地 HEAD: $($localHead.Substring(0,8))"

# 2. SSH 密钥前置检查
Write-Step '检查 SSH 密钥'
if (-not (Test-Path $IdentityFile)) {
    Write-Bad "找不到私钥 $IdentityFile"
    Write-Warn2 '生成：ssh-keygen -t ed25519 -f <路径> -N "" -C "srtp-gitea@dsh"'
    exit 1
}
Write-Ok "私钥存在: $IdentityFile"

Write-Step '探测 gitea.com（SSH）'
# PowerShell 5.1 在 $ErrorActionPreference='Stop' 下会把原生命令的 **stderr** 当成终止性错误。
# `ssh -T` 的 "Hi there ..." 正是写到 stderr 的（正常输出），所以这里必须局部放宽。
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$probe = & ssh -F $SshConfig -T -o BatchMode=yes -o ConnectTimeout=15 -o StrictHostKeyChecking=accept-new git@gitea.com 2>&1
$ErrorActionPreference = $prevEAP
$probeText = ($probe | Out-String)
if ($probeText -match 'successfully authenticated|Hi there') {
    Write-Ok 'SSH 认证通过'
} elseif ($probeText -match 'Permission denied') {
    Write-Bad 'SSH 认证失败：本机密钥未被 gitea.com 接受'
    Write-Warn2 '处理：把下面这行的公钥加到 gitea.com → Settings → SSH / GPG Keys'
    $pub = "$IdentityFile.pub"
    if (Test-Path $pub) { Get-Content $pub | ForEach-Object { Write-Host "      $_" } }
    Write-Warn2 '详见 docs/gitea推送通道.md §2'
    exit 1
} else {
    Write-Warn2 "SSH 返回（非致命，继续尝试推送）: $($probeText.Split("`n")[0])"
}

# 3. 远端
Write-Step '远端配置'
if ((& git remote) -contains $Remote) {
    Write-Ok "$Remote -> $((& git remote get-url $Remote).Trim())"
} else {
    $url = 'git@gitea.com:TuWeijian/SRTP-multiagent-memory.git'
    if ($DryRun) {
        Write-Warn2 "远端 $Remote 不存在，正式运行会执行: git remote add $Remote $url"
    } else {
        & git remote add $Remote $url
        Write-Ok "已添加 $Remote -> $url"
    }
}

if ($DryRun) { Write-Step 'DryRun：到此为止，未推送'; exit 0 }

# 4. 推送
Write-Step "推送 $Branch -> $Remote"
$env:GIT_TERMINAL_PROMPT = '0'
# 同上：git push 的进度信息也走 stderr，必须局部放宽 EAP，否则会被当成终止性错误
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$pushOut = & git -c core.sshCommand="ssh -F $SshConfig" push -u $Remote $Branch 2>&1
$pushExit = $LASTEXITCODE
$ErrorActionPreference = $prevEAP
$pushText = ($pushOut | Out-String)
$pushOut | Select-Object -Last 8 | ForEach-Object { Write-Host "      $_" }
if ($pushExit -ne 0) {
    Write-Bad "推送失败 (exit=$pushExit)"
    if ($pushText -match 'Permission denied|publickey') {
        Write-Warn2 'SSH 公钥未被接受，见 docs/gitea推送通道.md §2。'
    }
    if ($pushText -match 'does not appear to be a git repository|not found') {
        Write-Warn2 '远端仓库不存在：先在 gitea.com 建空仓 TuWeijian/SRTP-multiagent-memory。'
    }
    exit $pushExit
}
Write-Ok '推送完成'

# 5. 校验
Write-Step '校验远端 HEAD'
$prevEAP = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
$heads = & git -c core.sshCommand="ssh -F $SshConfig" ls-remote --heads $Remote $Branch 2>&1
$ErrorActionPreference = $prevEAP
$line = $heads | Where-Object { $_ -match "refs/heads/$([regex]::Escape($Branch))$" } | Select-Object -First 1
if (-not $line) { Write-Bad '远端没有该分支'; exit 1 }
$remoteHead = ($line -split "`t")[0].Trim()
if ($remoteHead -eq $localHead) {
    Write-Ok "远端 HEAD 与本地一致: $($remoteHead.Substring(0,8))"
} else {
    Write-Bad "不一致：local=$($localHead.Substring(0,8)) remote=$($remoteHead.Substring(0,8))"
    exit 1
}
Write-Step '完成'
