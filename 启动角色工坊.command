#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:/Applications/ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS:$PATH"
unset OPENAI_API_KEY CODEX_API_KEY

if ! command -v npm >/dev/null && [ -s "$HOME/.nvm/nvm.sh" ]; then
  source "$HOME/.nvm/nvm.sh"
fi
for cmd in npm uv cargo python3; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "缺少 $cmd。请先安装 Node.js、uv、Rust 和 Xcode 命令行工具。"
    exit 1
  fi
done
if [ ! -x node_modules/node-bin-darwin-arm64/bin/node ] || [ ! -x node_modules/.bin/codex-acp ] || [ ! -x node_modules/.bin/tauri ] || [ package-lock.json -nt node_modules/.package-lock.json ]; then
  npm ci --ignore-scripts --no-audit --no-fund
fi
app="${CARGO_TARGET_DIR:-src-tauri/target}/release/bundle/macos/Galatea Studio.app"
if [ ! -d "$app" ] || [ -n "$(find ui scripts knowledge licenses references preset_art ./*.py stages.json presets.json styles.json pyproject.toml uv.lock package*.json src-tauri/src src-tauri/icons src-tauri/Cargo.* src-tauri/tauri.conf.json src-tauri/build.rs -newer "$app" -print -quit)" ]; then
  echo "正在构建 Galatea Studio 客户端，首次编译可能需要几分钟…"
  npm run build
fi
exec open "$app"
