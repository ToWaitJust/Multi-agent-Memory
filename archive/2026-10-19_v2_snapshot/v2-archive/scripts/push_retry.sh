#!/usr/bin/env bash
# D-063/D-064 收尾：代理端口漂移+断流环境下的自动重试推送。
# 循环探测本地 socks5h 端口 → 通了就 push → 成功即退出（最多 40 轮 ≈ 30 分钟）。
set -u
cd "$(dirname "$0")/.."
LOG=data/runs/_push_retry.log
PORTS="3057 3065 3066 3067 18488 39099 4399 52268 57752 59975 59977 62650 62672 65363 65376 65397"

echo "=== push retry start $(date '+%F %T') ===" >> "$LOG"
for i in $(seq 1 40); do
  PORT=""
  for p in $PORTS; do
    c=$(curl -s -x "socks5h://127.0.0.1:$p" -m 4 -o /dev/null -w "%{http_code}" https://github.com 2>/dev/null)
    if [ "$c" = "200" ]; then PORT=$p; break; fi
  done
  if [ -z "$PORT" ]; then
    echo "[$(date '+%T')] round $i: no alive proxy" >> "$LOG"
    sleep 25
    continue
  fi
  echo "[$(date '+%T')] round $i: proxy=socks5h://127.0.0.1:$PORT, pushing..." >> "$LOG"
  TOKEN=$(cat data/runs/_gh_token.txt 2>/dev/null)
  git -c "http.proxy=socks5h://127.0.0.1:$PORT" -c "https.proxy=socks5h://127.0.0.1:$PORT" \
      -c http.version=HTTP/1.1 -c http.postBuffer=524288000 \
      push "https://x-access-token:${TOKEN}@github.com/ToWaitJust/Multi-agent-Memory.git" HEAD:refs/heads/main >> "$LOG" 2>&1
  rc=$?
  echo "[$(date '+%T')] push exit=$rc" >> "$LOG"
  if [ $rc -eq 0 ]; then
    # 用 fetch 复核远程 ref 真的到位
    git -c "http.proxy=socks5h://127.0.0.1:$PORT" -c "https.proxy=socks5h://127.0.0.1:$PORT" \
        fetch origin main >> "$LOG" 2>&1
    echo "[$(date '+%T')] SUCCESS, remote now: $(git log --oneline -1 origin/main)" >> "$LOG"
    break
  fi
  sleep 20
done
rm -f data/runs/_gh_token.txt
echo "=== retry end $(date '+%F %T') ===" >> "$LOG"
