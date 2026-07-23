#!/bin/bash
#SBATCH -J clwm
#SBATCH -o logs/%x_%j.out
#SBATCH -e logs/%x_%j.err
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH -c 16
#SBATCH -t 48:00:00
# 按你们集群取消注释并修改：
# #SBATCH -p <partition>
# #SBATCH -A <account>

# Usage:
#   sbatch scripts/slurm_train.sh baseline
#   sbatch scripts/slurm_train.sh contrastive
#   sbatch scripts/slurm_train.sh direct
#   sbatch scripts/slurm_train.sh eval baseline runs/baseline/ckpt_step5000.pt

set -euo pipefail

GROUP="${1:?group required: baseline|contrastive|direct|eval}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p logs

# --- edit these paths / env on your cluster ---
# source "$ROOT/.venv/bin/activate"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
CONFIG="${CONFIG:-configs/default.yaml}"

case "$GROUP" in
  baseline)
    python scripts/train_baseline.py --config "$CONFIG"
    ;;
  contrastive)
    python scripts/train_contrastive.py --config "$CONFIG"
    ;;
  direct)
    python scripts/train_direct.py --config "$CONFIG"
    ;;
  eval)
    NAME="${2:?eval needs group name, e.g. baseline}"
    CKPT="${3:?eval needs ckpt path}"
    python scripts/eval_probe.py --config "$CONFIG" --ckpt "$CKPT" --group "$NAME"
    ;;
  *)
    echo "Unknown group: $GROUP" >&2
    exit 1
    ;;
esac
