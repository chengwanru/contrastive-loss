#!/usr/bin/env bash
# 同学 kimi.sh —— 只改了 PATH

export PATH="/home/ma-user/work/algorithm/cwr_wulan1/tools/claude/Node/nodejs22/bin:/home/ma-user/work/algorithm/cwr_wulan1/tools/claude/Node/npm-global/bin:$PATH"

unset ANTHROPIC_API_KEY
export ANTHROPIC_API_KEY=""
export ANTHROPIC_BASE_URL=https://api.kimi.com/coding/
export ANTHROPIC_AUTH_TOKEN=sk-kimi-bdGXHeW24lZS4fd6vf3O0ZeTkLct5M2yl0VplxKYIvNN9zImNBEIAgCce6UCZqdW
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
export ANTHROPIC_MODEL="kimi 2.6"

claude
