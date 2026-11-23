<#
.SYNOPSIS
    把当前仓库静默推送到 gitea.com（本项目已弃用 GitHub 推送）。

.DESCRIPTION
    只做三件事：探测通道 → 推送 → 校验远端 HEAD。
    不做：force push、删除远端分支、改写历史、把 token 写进任何文件。

    凭据来自 Windows 凭据管理器里的 `git:https://gitea.com` 记录，
    因此正常情况下不会弹窗（详见 docs/gitea推送通道.md）。

.PARAMETER Repo
    gitea.com 上 TuWeijian 名下的仓库名。远端已存在时忽略。

.PARAMETER Branch
    要推送的本地分支，默认取当前分支。

.PARAMETER Remote
    远端名，默认 `gitea`。

.PARAMETER DryRun
    只做探测与前置检查，不推送。

.EXAMPLE
    pwsh -NoProfile -File scripts/push_gitea.ps1 -DryRun
    pwsh -NoProfile -File scripts/push_gitea.ps1 -Repo Multi-agent-Memory
#>
[CmdletBinding()]
param(
    [string]$Repo = 'Multi-agent-Memory',
    [string]$Branch,
    [string]$Remote = 'gitea',
    [string]$Owner = 'TuWeijian',
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$script:Failed = $false

function Write-Step([string]$text) { Write-Host "== $text" -ForegroundColor Cyan }
function Write-Ok([string]$text) { Write-Host "   OK  $text" -ForegroundColor Green }
function Write-Warn2([string]$text) { Write-Host "   !   $text" -ForegroundColor Yellow }
function Write-Bad([string]$text) { Write-Host "   X   $text" -ForegroundColor Red }

# 0. 必须在仓库根
$root = (& git rev-parse --show-toplevel 2>$null)
if (-not $root) { Write-Bad '当前目录不是 git 仓库'; exit 1 }
Set-Location $root
Write-Step "仓库根: $root"

# 1. 分支与工作区状态
if (-not $Branch) { $Branch = (& git rev-parse --abbrev-ref HEAD).Trim() }
Write-Step "分支: $Branch"
$dirty = (& git status --porcelain)
if ($dirty) {
    Write-Bad '工作区有未提交改动，拒绝推送（避免把半成品推上去）：'
    $dirty | Select-Object -First 10 | ForEach-Object { Write-Host "      $_" }
    Write-Warn2 '先 git add -A && git commit，再跑本脚本。'
    exit 1
}
Write-Ok '工作区干净'

$localHead = (& git rev-parse HEAD).Trim()
Write-Ok "本地 HEAD: $($localHead.Substring(0,8))"

# 2. 探测 gitea.com 可达性（3 次，间隔 2s，不无限重试）
#    注意：https://gitea.com 根路径会 303 跳到 about.gitea.com（官网），那是正常的；
#    真正的健康判据是 /api/v1/version 返回 200。
Write-Step '探测 gitea.com 可达性'
$reachable = $false
for ($i = 1; $i -le 3; $i++) {
    $code = & curl.exe -s -o NUL -w '%{http_code}' --max-time 10 'https://gitea.com/api/v1/version' 2>$null
    if ($code -eq '200') { $reachable = $true; break }
    Write-Warn2 "第 $i 次探测 /api/v1/version 返回 $code"
    if ($i -lt 3) { Start-Sleep -Seconds 2 }
}
if (-not $reachable) {
    Write-Bad 'gitea.com API 不可达。检查网络/代理后重试；本脚本不会自动改代理设置。'
    exit 1
}
Write-Ok 'gitea.com 可达（/api/v1/version = 200）'

# 3. 远端配置
Write-Step '远端配置'
$existing = (& git remote)
if ($existing -contains $Remote) {
    $url = (& git remote get-url $Remote).Trim()
    Write-Ok "$Remote -> $url"
} else {
    $url = "https://gitea.com/$Owner/$Repo.git"
    if ($DryRun) {
        Write-Warn2 "远端 $Remote 不存在，正式运行会执行: git remote add $Remote $url"
    } else {
        & git remote add $Remote $url
        Write-Ok "已添加 $Remote -> $url"
    }
}

# 4. 仓库存在性（未登录时私有仓也报 404，故只作提示）
$repoCode = & curl.exe -s -o NUL -w '%{http_code}' --max-time 10 "https://gitea.com/api/v1/repos/$Owner/$Repo" 2>$null
if ($repoCode -eq '200') {
    Write-Ok "远端仓库可匿名读取: $Owner/$Repo"
} elseif ($repoCode -eq '404') {
    Write-Warn2 "仓库 API 返回 404（未创建或私有）。若推送失败，先在 gitea.com 建一个空仓。"
} else {
    Write-Warn2 "仓库 API 返回 $repoCode"
}

if ($DryRun) {
    Write-Step 'DryRun：到此为止，未推送'
    exit 0
}

# 5. 推送
Write-Step "推送 $Branch -> $Remote"
$env:GIT_TERMINAL_PROMPT = '0'   # 无凭据时立刻失败，而不是挂起等弹窗
$pushOut = & git -c http.version=HTTP/1.1 push $Remote $Branch 2>&1
$pushExit = $LASTEXITCODE
$pushOut | Select-Object -Last 8 | ForEach-Object { Write-Host "      $_" }
if ($pushExit -ne 0) {
    Write-Bad "推送失败 (exit=$pushExit)"
    if (($pushOut -join "`n") -match 'could not read Username|Cannot prompt') {
        Write-Warn2 '本机凭据管理器里没有 git:https://gitea.com 记录。'
        Write-Warn2 '处理：手动在仓库里跑一次 git push 让它弹窗登录，之后即可静默。'
    }
    exit $pushExit
}
Write-Ok '推送完成'

# 6. 校验远端 HEAD
Write-Step '校验远端 HEAD'
$remoteHeads = & git ls-remote --heads $Remote $Branch 2>&1
$remoteLine = $remoteHeads | Where-Object { $_ -match "refs/heads/$([regex]::Escape($Branch))$" } | Select-Object -First 1
if (-not $remoteLine) {
    Write-Bad '远端没有找到该分支'
    exit 1
}
$remoteHead = ($remoteLine -split "`t")[0].Trim()
if ($remoteHead -eq $localHead) {
    Write-Ok "远端 HEAD 与本地一致: $($remoteHead.Substring(0,8))"
} else {
    Write-Bad "远端 HEAD 不一致：local=$($localHead.Substring(0,8)) remote=$($remoteHead.Substring(0,8))"
    exit 1
}

Write-Step '完成'
