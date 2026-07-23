#!/usr/bin/env bash
# 与同学 kimi.sh 相同用法：改下面 TOKEN，然后 bash kimi.sh
# 注意：不要把填好 Token 的文件 git add / commit / push

set -euo pipefail

############################
# 只改这一行（和同学同一个 Key 就贴同一个）
############################
TOKEN="sk-kimi-REPLACE_ME"
############################

export PATH="/home/ma-user/work/algorithm/cwr_wulan1/tools/claude/Node/nodejs22/bin:/home/ma-user/work/algorithm/cwr_wulan1/tools/claude/Node/npm-global/bin:${PATH:-}"

if [[ "$TOKEN" == "sk-kimi-REPLACE_ME" || -z "$TOKEN" ]]; then
  echo "Edit TOKEN= in this file first:"
  echo "  nano /home/ma-user/work/algorithm/cwr_wulan1/contrastive-loss/scripts/cluster_claude/kimi.sh"
  exit 1
fi

unset ANTHROPIC_API_KEY
export ANTHROPIC_API_KEY=""
export ANTHROPIC_BASE_URL=https://api.kimi.com/coding/
export ANTHROPIC_AUTH_TOKEN="$TOKEN"
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export ANTHROPIC_MODEL="kimi 2.6"

if ! command -v claude >/dev/null 2>&1; then
  echo "claude not found. Run once:"
  echo "  bash /home/ma-user/work/algorithm/cwr_wulan1/contrastive-loss/scripts/cluster_claude/01_install_node_claude.sh"
  echo "  source ~/.bashrc"
  exit 1
fi

exec claude "$@"
