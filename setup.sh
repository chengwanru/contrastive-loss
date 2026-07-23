#!/usr/bin/env bash
# 装 Node + Claude（同学脚本，只改路径）

set -euo pipefail

INSTALL_DIR="/home/ma-user/work/algorithm/cwr_wulan1/tools/claude/Node"
mkdir -p "$INSTALL_DIR"
cd "$INSTALL_DIR"

if [[ ! -x "$INSTALL_DIR/nodejs22/bin/node" ]]; then
  if [[ ! -f node-v22.11.0-linux-x64.tar.xz ]]; then
    if command -v curl >/dev/null 2>&1; then
      curl -L --fail --progress-bar -o node-v22.11.0-linux-x64.tar.xz \
        https://nodejs.org/dist/v22.11.0/node-v22.11.0-linux-x64.tar.xz
    else
      wget -q https://nodejs.org/dist/v22.11.0/node-v22.11.0-linux-x64.tar.xz
    fi
  fi
  tar -xf node-v22.11.0-linux-x64.tar.xz
  rm -rf nodejs22
  mv node-v22.11.0-linux-x64 nodejs22
fi

NODE_BIN="$INSTALL_DIR/nodejs22/bin"
NPM_GLOBAL="$INSTALL_DIR/npm-global"
mkdir -p "$NPM_GLOBAL"

MARKER_BEGIN="# >>> claude-node path >>>"
MARKER_END="# <<< claude-node path <<<"
if [[ -f "$HOME/.bashrc" ]]; then
  tmp="$(mktemp)"
  awk -v b="$MARKER_BEGIN" -v e="$MARKER_END" '($0==b){s=1;next}($0==e){s=0;next}!s{print}' "$HOME/.bashrc" >"$tmp"
  mv "$tmp" "$HOME/.bashrc"
fi
{
  echo "$MARKER_BEGIN"
  echo "export PATH=\"$NODE_BIN:\$PATH\""
  echo "export PATH=\"$NPM_GLOBAL/bin:\$PATH\""
  echo "$MARKER_END"
} >> "$HOME/.bashrc"

export PATH="$NODE_BIN:$NPM_GLOBAL/bin:$PATH"
npm config set prefix "$NPM_GLOBAL"
npm install -g @anthropic-ai/claude-code@2.1.121

echo "OK. 然后执行:"
echo "  source ~/.bashrc"
echo "  bash kimi.sh"
