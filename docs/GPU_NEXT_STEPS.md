# GPU / 集群配置清单（pull 代码之后）

## 集群路径规范（必须遵守）

| 用途 | 路径 |
|---|---|
| 代码 | `/home/ma-user/work/algorithm/cwr_wulan1/contrastive-loss` |
| 数据 | `/home/ma-user/work/dataset/...` |
| 模型权重 | `/home/ma-user/work/model/...` |
| Claude/Node 等工具 | `/home/ma-user/work/algorithm/cwr_wulan1/tools/...`（不要塞进 dataset/model） |

流程：`git pull` → 环境 → **下载模型到 model/** → **下载数据到 dataset/** → 锁 `$F^{WM}$` → **提交训练任务** → 评测。

> 训练不要在登录节点直接跑：用集群作业系统提交。见第 5 节。

可选：在登录节点用 Claude Code（Kimi）帮忙看报错 → `scripts/cluster_claude/README.md`。

---

## 1. 拉代码与环境

```bash
cd /home/ma-user/work/algorithm/cwr_wulan1/contrastive-loss
git pull
python -m venv .venv && source .venv/bin/activate
pip install -U pip

# CUDA 12.2 驱动推荐 cu121
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install "huggingface_hub[cli]"
```

自检：

```bash
python scripts/smoke_test.py
# 期望：SMOKE_OK
```

---

## 2. 下载模型（放到 `/home/ma-user/work/model`）

本仓库用 diffusers，优先 **Diffusers 格式**：

| 推荐 | [`Wan-AI/Wan2.2-TI2V-5B-Diffusers`](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers) |
|---|---|

```bash
mkdir -p /home/ma-user/work/model
# 可选加速: pip install hf_transfer && export HF_HUB_ENABLE_HF_TRANSFER=1

huggingface-cli download Wan-AI/Wan2.2-TI2V-5B-Diffusers \
  --local-dir /home/ma-user/work/model/Wan2.2-TI2V-5B-Diffusers
```

写进 `configs/default.yaml`：

```yaml
model:
  pretrained: /home/ma-user/work/model/Wan2.2-TI2V-5B-Diffusers
  use_fake_backbone: false
```

训练作业里：

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

锁定 `$F^{WM}$`：

```bash
cd /home/ma-user/work/algorithm/cwr_wulan1/contrastive-loss
source .venv/bin/activate
python scripts/inspect_wan_blocks.py \
  --pretrained /home/ma-user/work/model/Wan2.2-TI2V-5B-Diffusers
# 把 feat_dim / block_index 写回 configs/default.yaml 后锁定
```

---

## 3. 下载数据（放到 `/home/ma-user/work/dataset`）

只要 **`libero_spatial`**。

### 方式 A：官方脚本

```bash
cd /home/ma-user/work/dataset
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO
pip install -e .   # 如需要

python benchmark_scripts/download_libero_datasets.py \
  --datasets libero_spatial \
  --use-huggingface
```

记下实际含 `libero_spatial/` 的父目录，例如下载后在  
`/home/ma-user/work/dataset/LIBERO/libero/datasets` 或脚本打印的路径。

### 方式 B：HF 直接拉

```bash
mkdir -p /home/ma-user/work/dataset
huggingface-cli download yifengzhu-hf/LIBERO-datasets \
  --repo-type dataset \
  --include "libero_spatial/*" \
  --local-dir /home/ma-user/work/dataset/libero
```

目标布局：

```text
/home/ma-user/work/dataset/libero/
  libero_spatial/
    *.hdf5
```

写进 config：

```yaml
data:
  libero_root: /home/ma-user/work/dataset/libero
  suite: libero_spatial
```

---

## 4. config 最小必改项（集群）

```yaml
data:
  libero_root: /home/ma-user/work/dataset/libero
model:
  pretrained: /home/ma-user/work/model/Wan2.2-TI2V-5B-Diffusers
  use_fake_backbone: false
  feat_dim: <from inspect_wan_blocks>
f_wm:
  block_index: <from inspect_wan_blocks>
  noise_timestep: 500
```

实验输出建议仍写在 repo 内 `runs/`（algorithm 盘），或你们另有结果目录再改 `experiment.output_dir`。

---

## 5. 提交训练任务（不要登录节点直接开训）

入口：

| 组 | 命令 |
|---|---|
| A | `python scripts/train_baseline.py --config configs/default.yaml` |
| B | `python scripts/train_contrastive.py --config configs/default.yaml` |
| C | `python scripts/train_direct.py --config configs/default.yaml` |
| 评测 | `python scripts/eval_probe.py --config configs/default.yaml --ckpt runs/<g>/ckpt_step5000.pt --group <g>` |

Slurm 模板：`scripts/slurm_train.sh`

```bash
cd /home/ma-user/work/algorithm/cwr_wulan1/contrastive-loss
sbatch scripts/slurm_train.sh baseline
sbatch scripts/slurm_train.sh contrastive
sbatch scripts/slurm_train.sh direct
```

非 Slurm：把上表命令填进你们平台的作业入口；工作目录设为 repo；确保能读 `dataset/` 与 `model/`。

建议先提交 A，确认 `runs/baseline/train_log.jsonl` 正常，再提交 B/C。

---

## 6. 可选：登录节点装 Claude Code（Kimi）

与训练无关，方便在集群上看日志/改配置：

```bash
cd /home/ma-user/work/algorithm/cwr_wulan1/contrastive-loss
bash scripts/cluster_claude/01_install_node_claude.sh
# 默认装到 /home/ma-user/work/algorithm/cwr_wulan1/tools/claude/Node
cp scripts/cluster_claude/kimi.env.example scripts/cluster_claude/kimi.env
# 填 Token 后：
bash scripts/cluster_claude/02_run_kimi_claude.sh
```

详见 `scripts/cluster_claude/README.md`。
