#!/usr/bin/env bash
# 同学 kimi.sh —— 只改了 PATH 到你的 Node 目录

export PATH="/home/ma-user/work/algorithm/cwr_wulan1/tools/claude/Node/nodejs22/bin:/home/ma-user/work/algorithm/cwr_wulan1/tools/claude/Node/npm-global/bin:$PATH"

# 1. 清空官方 Key（使用第三方 API 时通常需要）
unset ANTHROPIC_API_KEY
export ANTHROPIC_API_KEY=""

# 2. 设置 Kimi 的 API 地址
export ANTHROPIC_BASE_URL=https://api.kimi.com/coding/

# 3. API Token（和同学同一个）
export ANTHROPIC_AUTH_TOKEN=sk-kimi-bdGXHeW24lZS4fd6vf3O0ZeTkLct5M2yl0VplxKYIvNN9zImNBEIAgCce6UCZqdW

# 4. 禁用非必要流量
export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1

# 5. 模型名称
export ANTHROPIC_MODEL="kimi 2.6"

# 6. 启动 Claude Code
claude
