# GPU 机配置清单（pull 代码之后）

本机开发 + smoke test。真训练在 GPU 机：`git pull` → 环境 → 数据/权重 → 锁 `$F^{WM}$` → 跑 A/B/C → eval。

## 1. 拉代码与环境

```bash
git pull
cd contrastive-loss
python -m venv .venv && source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
# 按机器 CUDA 版本安装匹配的 torch
```

本地/机上自检（不需要 Wan/LIBERO）：

```bash
python scripts/smoke_test.py
# 期望：SMOKE_OK
```

## 2. 下载模型

- HuggingFace：`Wan-AI/Wan2.2-TI2V-5B`
- 训练前：

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

检查 DiT 层并写回 config：

```bash
python scripts/inspect_wan_blocks.py --pretrained Wan-AI/Wan2.2-TI2V-5B
# 把输出的 feat_dim / suggested block_index 写入 configs/default.yaml 后锁定
```

## 3. 下载数据

- LIBERO demos，只要 `libero_spatial`
- 支持：
  - `{libero_root}/libero_spatial/**/*.hdf5`（含 `data/demo_*` 多 demo 文件）
  - 单 demo 文件（顶层 `actions` + `obs/agentview_rgb`）
- 配置：

```yaml
data:
  libero_root: /path/to/libero_parent   # 其下有 libero_spatial/
model:
  use_fake_backbone: false
  feat_dim: <from inspect>
f_wm:
  block_index: <from inspect, e.g. -3>
  noise_timestep: 500
```

## 4. 正式训练与评测

```bash
python scripts/train_baseline.py --config configs/default.yaml
python scripts/train_contrastive.py --config configs/default.yaml
python scripts/train_direct.py --config configs/default.yaml

python scripts/eval_probe.py --config configs/default.yaml \
  --ckpt runs/baseline/ckpt_step5000.pt --group baseline
# contrastive / direct 同样各跑一次
```

真实路径已实现：

- LIBERO 帧读取：`clwm/libero_io.py`
- Wan flow-matching recon + `$F^{WM}$` hook：`clwm/wan_train.py` + `Trainer._real_wan_recon_loss`

若 peft `target_modules` 与你安装的 diffusers 版 DiT 模块名不一致，根据报错改 `configs/default.yaml` 里的 `model.lora.target_modules`。

## 分工

| 侧 | 负责 |
|---|---|
| 开发机 | 算法/脚本/协议/smoke |
| GPU 机 | 环境、数据、权重、正式训练评测 |
