#!/usr/bin/env bash
# 与同学 kimi.sh 相同：同一套环境变量 + 启动 claude
# 唯一区别：Token 从 kimi.env 读（避免明文进 git），路径在你自己的机器上

set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
ENV_FILE="${KIMI_ENV_FILE:-$ROOT/kimi.env}"

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Missing $ENV_FILE"
  echo "cp $ROOT/kimi.env.example $ROOT/kimi.env  # then set ANTHROPIC_AUTH_TOKEN"
  exit 1
fi

# 加载 env（值里有空格的必须在 kimi.env 里加引号，例如 ANTHROPIC_MODEL="kimi 2.6"）
set -a
# shellcheck disable=SC1090
source "$ENV_FILE"
set +a

# 兼容未加引号的旧 kimi.env
if [[ -z "${ANTHROPIC_MODEL:-}" ]]; then
  export ANTHROPIC_MODEL="kimi 2.6"
fi

# ===== 以下与同学脚本一致 =====
# 1. 清空官方 Key（使用第三方 API 时通常需要）
unset ANTHROPIC_API_KEY
export ANTHROPIC_API_KEY=""

# 2. 设置 Kimi 的 API 地址
export ANTHROPIC_BASE_URL="${ANTHROPIC_BASE_URL:-https://api.kimi.com/coding/}"

# 3. API Token（来自 kimi.env）
if [[ -z "${ANTHROPIC_AUTH_TOKEN:-}" || "$ANTHROPIC_AUTH_TOKEN" == "sk-kimi-REPLACE_ME" ]]; then
  echo "Set ANTHROPIC_AUTH_TOKEN in $ENV_FILE"
  exit 1
fi
export ANTHROPIC_AUTH_TOKEN

# 4. 禁用非必要流量
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC="${CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC:-1}"

# 5. 模型名称（与同学相同）
export ANTHROPIC_MODEL="${ANTHROPIC_MODEL:-kimi 2.6}"

# 6. 启动 Claude Code
if ! command -v claude >/dev/null 2>&1; then
  echo "claude not in PATH. Run 01_install_node_claude.sh && source ~/.bashrc"
  exit 1
fi

exec claude "$@"
