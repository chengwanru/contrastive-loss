#!/usr/bin/env bash
# 兼容旧入口：转调与同学同名的 kimi.sh
exec "$(cd "$(dirname "$0")" && pwd)/kimi.sh" "$@"
