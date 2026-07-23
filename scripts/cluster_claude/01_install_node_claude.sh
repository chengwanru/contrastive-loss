#!/usr/bin/env bash
# 与同学同一套：Node v22.11.0 + Claude Code v2.1.121 + Kimi Coding API
# 唯一区别：INSTALL_DIR 路径（你的在 algorithm/tools，同学的在 dataset/.../claude）
#
# 用法：
#   bash scripts/cluster_claude/01_install_node_claude.sh

set -euo pipefail

# 你的持久化路径（同学是 .../dataset/VideoX_Fun/claude/Node，工具相同，路径按集群规范改到 algorithm）
INSTALL_DIR="${INSTALL_DIR:-/home/ma-user/work/algorithm/cwr_wulan1/tools/claude/Node}"

# ---- 与同学锁定同一版本（不要随意改）----
NODE_VER="v22.11.0"
NODE_ARCH="${NODE_ARCH:-linux-x64}"          # 同学：linux-x64
CLAUDE_CODE_VERSION="2.1.121"               # 同学界面：Claude Code v2.1.121
# ------------------------------------------

NODE_TGZ="node-${NODE_VER}-${NODE_ARCH}.tar.xz"
NODE_URL="https://nodejs.org/dist/${NODE_VER}/${NODE_TGZ}"

echo "HOME=$HOME"
echo "INSTALL_DIR=$INSTALL_DIR"
echo "NODE=$NODE_VER  CLAUDE_CODE=@anthropic-ai/claude-code@$CLAUDE_CODE_VERSION"
mkdir -p "$INSTALL_DIR"
cd "$INSTALL_DIR"

if [[ ! -x "$INSTALL_DIR/nodejs22/bin/node" ]]; then
  echo "[1/4] download Node ${NODE_VER} (${NODE_ARCH})..."
  if [[ ! -f "$NODE_TGZ" ]]; then
    if command -v curl >/dev/null 2>&1; then
      curl -L --fail --progress-bar "$NODE_URL" -o "$NODE_TGZ"
    elif command -v wget >/dev/null 2>&1; then
      wget -q --show-progress "$NODE_URL" -O "$NODE_TGZ"
    else
      echo "Neither curl nor wget found. Manually download:"
      echo "  $NODE_URL"
      echo "into: $INSTALL_DIR/$NODE_TGZ"
      exit 1
    fi
  fi
  echo "[2/4] extract..."
  rm -rf "node-${NODE_VER}-${NODE_ARCH}" nodejs22
  tar -xf "$NODE_TGZ"
  mv "node-${NODE_VER}-${NODE_ARCH}" nodejs22
else
  echo "[1-2/4] nodejs22 already present, skip download"
fi

NODE_BIN="$INSTALL_DIR/nodejs22/bin"
NPM_GLOBAL="$INSTALL_DIR/npm-global"
mkdir -p "$NPM_GLOBAL"

# 与同学相同：npm global prefix + PATH
MARKER_BEGIN="# >>> claude-node path (managed) >>>"
MARKER_END="# <<< claude-node path (managed) <<<"
if [[ -f "$HOME/.bashrc" ]]; then
  tmp="$(mktemp)"
  awk -v b="$MARKER_BEGIN" -v e="$MARKER_END" '
    $0==b {skip=1; next}
    $0==e {skip=0; next}
    !skip {print}
  ' "$HOME/.bashrc" > "$tmp" && mv "$tmp" "$HOME/.bashrc"
fi

{
  echo "$MARKER_BEGIN"
  echo "export PATH=\"$NODE_BIN:\$PATH\""
  echo "export PATH=\"$NPM_GLOBAL/bin:\$PATH\""
  echo "$MARKER_END"
} >> "$HOME/.bashrc"

export PATH="$NODE_BIN:$NPM_GLOBAL/bin:$PATH"
npm config set prefix "$NPM_GLOBAL"

echo "[3/4] node=$(node -v)  npm=$(npm -v)"

echo "[4/4] install Claude Code @$CLAUDE_CODE_VERSION (same as classmate)..."
npm install -g "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}"

echo
echo "OK. Run: source ~/.bashrc"
echo "Check: node -v && claude --version"
echo "  expect node v22.11.0 ; claude ~ 2.1.121"
echo
echo "Next (same as classmate kimi.sh flow):"
echo "  cp scripts/cluster_claude/kimi.env.example scripts/cluster_claude/kimi.env"
echo "  # put YOUR token"
echo "  bash scripts/cluster_claude/kimi.sh"
