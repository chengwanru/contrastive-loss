# 与同学完全同一套工具（只换路径）

## 对齐清单

| 项目 | 同学 | 你（本仓库脚本） |
|---|---|---|
| Node | v22.11.0 linux-x64 | **相同** |
| Claude Code | v2.1.121 | **相同**（npm 钉死 `@anthropic-ai/claude-code@2.1.121`） |
| API | `https://api.kimi.com/coding/` | **相同** |
| 模型 | `kimi 2.6` | **相同** |
| 环境变量 | `ANTHROPIC_*` + `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` | **相同** |
| 安装目录 | `.../dataset/VideoX_Fun/claude/Node` | `.../algorithm/cwr_wulan1/tools/claude/Node`（**仅路径不同**） |
| Token | 同学自己的 | **你自己的**（不要共用） |

## 安装（一次）

```bash
cd /home/ma-user/work/algorithm/cwr_wulan1/contrastive-loss
git pull
bash scripts/cluster_claude/01_install_node_claude.sh
source ~/.bashrc
node -v          # v22.11.0
claude --version # 2.1.121
```

## 启动（等同同学 `sh kimi.sh`）

```bash
cp scripts/cluster_claude/kimi.env.example scripts/cluster_claude/kimi.env
# 编辑 kimi.env，填你的 ANTHROPIC_AUTH_TOKEN

bash scripts/cluster_claude/kimi.sh
```
