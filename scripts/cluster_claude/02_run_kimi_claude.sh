#!/usr/bin/env bash
# 启动 Claude Code（走 Kimi API）
# 用法：
#   1) 先跑 01_install_node_claude.sh
#   2) cp kimi.env.example kimi.env 并填入你的 Token
#   3) bash scripts/cluster_claude/02_run_kimi_claude.sh
#
# 或像同事一样：把本脚本拷到集群目录后改名 kimi.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
ENV_FILE="${KIMI_ENV_FILE:-$ROOT/kimi.env}"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Missing $ENV_FILE"
  echo "Run: cp $ROOT/kimi.env.example $ROOT/kimi.env  # then edit Token"
  exit 1
fi

# 加载 env（允许值里有空格，如模型名 "kimi 2.6"）
set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

# 第三方网关：清掉官方 key，避免误连 Anthropic
unset ANTHROPIC_API_KEY || true
export ANTHROPIC_API_KEY=""

if [[ -z "${ANTHROPIC_AUTH_TOKEN:-}" || "$ANTHROPIC_AUTH_TOKEN" == "sk-kimi-REPLACE_ME" ]]; then
  echo "Please set ANTHROPIC_AUTH_TOKEN in $ENV_FILE"
  exit 1
fi

export ANTHROPIC_BASE_URL="${ANTHROPIC_BASE_URL:-https://api.kimi.com/coding/}"
export ANTHROPIC_AUTH_TOKEN
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="${CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC:-1}"
export ANTHROPIC_MODEL="${ANTHROPIC_MODEL:-kimi 2.6}"

if ! command -v claude >/dev/null 2>&1; then
  echo "claude not found in PATH. Did you run 01_install_node_claude.sh and source ~/.bashrc?"
  echo "PATH=$PATH"
  exit 1
fi

echo "Using model: $ANTHROPIC_MODEL"
echo "Base URL:   $ANTHROPIC_BASE_URL"
echo "claude:     $(command -v claude)"
exec claude "$@"
