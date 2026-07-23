#!/usr/bin/env bash
# 在 GPU / 华为云 notebook 登录节点上跑一次：安装 Node.js 22 + Claude Code CLI
#
# 集群路径规范：
#   /home/ma-user/work/algorithm/...  代码 / 工具（本脚本默认装这里）
#   /home/ma-user/work/dataset/...    训练数据（不要把 Node 装这里）
#   /home/ma-user/work/model/...      模型权重
#
# 用法：
#   bash scripts/cluster_claude/01_install_node_claude.sh

set -euo pipefail

############################
# 默认：跟 repo 同级的工具目录（持久化，且不占用 dataset/model）
############################
# repo: /home/ma-user/work/algorithm/cwr_wulan1/contrastive-loss
INSTALL_DIR="${INSTALL_DIR:-/home/ma-user/work/algorithm/cwr_wulan1/tools/claude/Node}"

NODE_VER="v22.11.0"
# x86_64 用 linux-x64；ARM 改成 linux-arm64
NODE_ARCH="${NODE_ARCH:-linux-x64}"
NODE_TGZ="node-${NODE_VER}-${NODE_ARCH}.tar.xz"
NODE_URL="https://nodejs.org/dist/${NODE_VER}/${NODE_TGZ}"

echo "HOME=$HOME"
echo "INSTALL_DIR=$INSTALL_DIR"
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
      echo "Neither curl nor wget found. Install one, or manually download:"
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

echo "[4/4] install Claude Code CLI globally into npm-global..."
npm install -g @anthropic-ai/claude-code

echo
echo "OK. Open a new shell or: source ~/.bashrc"
echo "Then:  which node && which claude && node -v && claude --version"
echo
echo "Next:"
echo "  cp scripts/cluster_claude/kimi.env.example scripts/cluster_claude/kimi.env"
echo "  # edit Token, then:"
echo "  bash scripts/cluster_claude/02_run_kimi_claude.sh"
