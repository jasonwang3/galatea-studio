#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="/opt/homebrew/bin:/usr/local/bin:/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS:$PATH"
export GALATEA_PORT="${GALATEA_PORT:-8749}"
unset OPENAI_API_KEY CODEX_API_KEY

for cmd in npm uv; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "缺少依赖命令: $cmd。请先安装 Node.js (npm) 与 uv 后重试。"
    exit 1
  fi
done

if curl -fsS --max-time 2 "http://127.0.0.1:$GALATEA_PORT/api/health" 2>/dev/null | grep -q '"ok":true'; then
  open "http://127.0.0.1:$GALATEA_PORT/"
  exit 0
fi

if [ ! -x node_modules/.bin/codex-acp ] || [ package-lock.json -nt node_modules/.bin/codex-acp ]; then
  npm ci --ignore-scripts --no-audit --no-fund
fi
uv sync --frozen --quiet
echo "Galatea Studio · 伽拉忒亚角色工坊 · http://127.0.0.1:$GALATEA_PORT/  按 Control+C 停止"
exec .venv/bin/python server.py --open
