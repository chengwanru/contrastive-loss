#!/usr/bin/env bash
# 启动 Claude Code（Kimi）
# Token 优先读同目录 kimi.env（gitignore，pull 不会覆盖）
# 用法：
#   bash /home/ma-user/work/algorithm/cwr_wulan1/contrastive-loss/scripts/cluster_claude/kimi.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
export PATH="/home/ma-user/work/algorithm/cwr_wulan1/tools/claude/Node/nodejs22/bin:/home/ma-user/work/algorithm/cwr_wulan1/tools/claude/Node/npm-global/bin:${PATH:-}"

TOKEN=""
# 1) 已 export 的
if [[ -n "${ANTHROPIC_AUTH_TOKEN:-}" ]]; then
  TOKEN="$ANTHROPIC_AUTH_TOKEN"
fi
# 2) 同目录 kimi.env（你改过的那个，pull 不会丢）
if [[ -z "$TOKEN" && -f "$ROOT/kimi.env" ]]; then
  # 只抽 Token 行，避免 source 时空格模型名出问题
  TOKEN="$(grep -E '^[[:space:]]*ANTHROPIC_AUTH_TOKEN=' "$ROOT/kimi.env" | tail -n1 | cut -d= -f2- | tr -d '\r' | sed 's/^["'\'']//;s/["'\'']$//')"
fi

if [[ -z "$TOKEN" || "$TOKEN" == "sk-kimi-REPLACE_ME" ]]; then
  echo "No valid token found."
  echo "Edit: $ROOT/kimi.env"
  echo "Set line: ANTHROPIC_AUTH_TOKEN=sk-kimi-你的key"
  echo "Then: bash $ROOT/kimi.sh"
  exit 1
fi

unset ANTHROPIC_API_KEY
export ANTHROPIC_API_KEY=""
export ANTHROPIC_BASE_URL=https://api.kimi.com/coding/
export ANTHROPIC_AUTH_TOKEN="$TOKEN"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export ANTHROPIC_MODEL="kimi 2.6"

if ! command -v claude >/dev/null 2>&1; then
  echo "claude not found. Run:"
  echo "  bash $ROOT/01_install_node_claude.sh && source ~/.bashrc"
  exit 1
fi

echo "ok: claude=$(command -v claude) model=$ANTHROPIC_MODEL"
exec claude "$@"
