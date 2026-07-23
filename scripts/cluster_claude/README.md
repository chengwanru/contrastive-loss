# 在 GPU/华为云 notebook 上配置 Claude Code（经 Kimi API）

## 集群路径规范（按你们要求）

| 用途 | 路径 |
|---|---|
| 代码（本仓库） | `/home/ma-user/work/algorithm/cwr_wulan1/contrastive-loss` |
| 训练数据 | `/home/ma-user/work/dataset/...` |
| 模型权重 | `/home/ma-user/work/model/...` |
| Claude/Node 工具（本脚本默认） | `/home/ma-user/work/algorithm/cwr_wulan1/tools/claude/Node` |

同事把 Node 放在 `dataset/.../claude` 也能用（都是持久化盘），但更合理的是：**工具跟 algorithm 走，data/model 只放数据和权重**。本仓库默认按后者。

## 一次性安装 Node + Claude Code

在登录节点：

```bash
cd /home/ma-user/work/algorithm/cwr_wulan1/contrastive-loss
bash scripts/cluster_claude/01_install_node_claude.sh
source ~/.bashrc

which node && node -v
which npm && npm -v
which claude && claude --version
```

自定义安装目录：

```bash
INSTALL_DIR=/home/ma-user/work/algorithm/cwr_wulan1/tools/claude/Node \
  bash scripts/cluster_claude/01_install_node_claude.sh
```

ARM 机器：`NODE_ARCH=linux-arm64 bash scripts/cluster_claude/01_install_node_claude.sh`

## 配置 Kimi 并启动

```bash
cd /home/ma-user/work/algorithm/cwr_wulan1/contrastive-loss
cp scripts/cluster_claude/kimi.env.example scripts/cluster_claude/kimi.env
# 编辑 kimi.env：填入你自己的 ANTHROPIC_AUTH_TOKEN（不要提交 git）

bash scripts/cluster_claude/02_run_kimi_claude.sh
```

## 安全

- 不要把 API Token 写进仓库或贴到聊天里；只用本地 `kimi.env`（已 gitignore）。
- 若 Token 已泄露，先在 Kimi 控制台轮换。

## 和训练数据/模型下载的关系

Claude 配好后，数据和 Wan 权重仍按集群规范下载，见 `docs/GPU_NEXT_STEPS.md`：

- 数据 → `/home/ma-user/work/dataset/...`
- 模型 → `/home/ma-user/work/model/...`
