# Handoff: Contrastive Loss for Action-Relevant World Model Representation — 最小验证实验

本文档面向接手实现的 AI agent。请完整阅读后再写代码，尤其是「明确排除的范围」——不要自行扩展。

配套短版计划见 `Gap1_最小验证实验计划.md`。若两处冲突，以本文为准。

## 1. 背景（简要）

World Action Model 训 video world model 时通常只用 reconstruction / flow-matching，隐式假设表征对 action 有用。诊断工作（*Prediction over Reconstruction*）表明 reconstruction fidelity 与 action-recoverability 可脱钩。

本实验验证：给 `$F^{WM}$` 加 action 监督（InfoNCE，以及对照用的直接 MSE）能否提升 action-recoverability。

## 2. 实验目的（唯一目标）

**在相同设置下，action 监督是否让 `$F^{WM}$` 的 action-recoverability 提升；并区分 contrastive 与直接回归两种注入方式。**

产出：

- 三个 checkpoint 系列：A baseline / B contrastive / C direct
- 对每组：线性 probe（主）、MLP probe（辅）、retrieval@1/@5，含 3 seed 均值±std
- 明确结论（按第 9 节判定表），不要自行扩张到 closed-loop

## 3. 明确排除的范围（本版不做）

- Information Bottleneck
- GigaWorld-Policy 打分难负样本
- 位姿/力度扰动难负样本
- Curriculum / RL 调度
- Closed-loop LIBERO rollout
- 跨架构对比（MoT vs 松耦合）
- 大范围网格搜索（仅结果不明时按第 9 节小扫）
- 多层 `$F^{WM}$` 扫描、多 suite 数据

「顺手能加」也不要加。

## 4. Data

- Suite：仅 `libero_spatial`（10 task × 50 demo ≈ 500 traj）
- 展开 (observation, action) pair；规模以加载后统计为准
- **按轨迹划分**（固定 `split_seed`）：
  - 70% `train` — WM 训练 + probe 拟合
  - 10% `probe_val` — 仅 probe early stopping
  - 20% `held_out` — 仅最终评估；禁止用于 WM 调参
- Action：LIBERO 7-DoF（3 pos + 3 rot + 1 gripper）。训练与评测前按 train split 统计量做标准化，保存 scaler 供 eval 复用。

### 负样本（仅组 B）

优先级从高到低：

1. **In-batch**：同一 batch 内其他样本的 action 全部作负样本（主来源）
2. **同 task 远时刻**：同一 task 内 $|t-t'| \ge \Delta$（默认 `delta_t=10`）额外采样
3. **跨 task**：降低比例，默认每个正样本最多 1 个

不要再把「2 跨任务 + 2 跨阶段、共 4 个」当作唯一策略。

## 5. Environment / Infra

训练前在联网环境准备并拷贝到离线机：

- 权重 `Wan-AI/Wan2.2-TI2V-5B`，代码/接口以 `diffusers` 的 Wan 管线为准
- LIBERO 代码与 assets
- `torch>=2.1`, `diffusers>=0.30`, `peft>=0.10`, `transformers`, `robosuite`/`mujoco` 等

运行前：

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
```

GPU：4×A100/H100（40GB+）为预期；实际卡数不同时调 batch / grad accumulation，保持三组 **有效 batch 一致**。

## 6. $F^{WM}$ 定义（必须写进 config，禁止隐式默认漂移）

```yaml
f_wm:
  block_index: null   # 实现时填具体中后层 index，三组共用；选定后不得改
  noise_timestep: null  # 中等噪声步，训练辅助损失与评测共用
  pooling: mean       # spatial mean pool
```

规则：

- 本版只取 **1 层**
- 组 B/C 计算辅助损失时用的 `(block_index, noise_timestep, pooling)` 必须与 `eval_probe.py` 完全一致
- Probe / retrieval 输入必须是 `$F^{WM}$`，**禁止**使用 projection head 输出

实现：`models/feature_extractor.py` 用 forward hook 取指定 block 输出，再 pooling。

## 7. Code 结构

```
configs/default.yaml
models/
  projection_head.py      # 浅：Linear 或 2 层 MLP，out_dim=128
  action_encoder.py       # 浅 MLP：action -> embed
  feature_extractor.py    # F^WM 抽取
  probe.py                # LinearProbe, MLPProbe
  action_head.py          # 仅组 C 训练用的浅回归头（评测时不用它的权重）
losses/
  contrastive_loss.py     # InfoNCE, cosine sim, temperature τ
  action_mse_loss.py
data/
  libero_dataset.py
  negative_sampler.py
  splits.py               # 轨迹级 70/10/20
scripts/
  train_baseline.py
  train_contrastive.py
  train_direct.py
  eval_probe.py
  smoke_test.py           # 无 GPU/无全量数据时的接口自检
```

LoRA：`peft`，rank=32，alpha=64，注入 DiT attention + FFN linear。

## 8. 实验步骤

**Step 0**  
锁定 `configs/default.yaml`（含 `$F^{WM}$`、划分 seed、λ、τ、Δ）。先跑 `scripts/smoke_test.py`。

**Step 1 — 组 A Baseline**  
- 仅 $\mathcal{L}_{recon}$（flow matching）
- lr=1e-4，5000 step
- 每 500 step：log `L_recon`，存 ckpt

**Step 2 — 组 B Contrastive**  
- $\mathcal{L}=\mathcal{L}_{recon}+\lambda\mathcal{L}_{contrast}$，$\lambda=0.1$，$\tau=0.07$
- 其余超参与 A **逐项一致**
- 每 500 step：对比 A 同 step 的 `L_recon`，相对恶化 >20% 则暂停报告
- 每 1000 step：抽样视频目视

**Step 2b — 组 C Direct**  
- $\mathcal{L}=\mathcal{L}_{recon}+\lambda_{aux}\mathcal{L}_{action\_mse}$，$\lambda_{aux}=0.1$
- 从 `$F^{WM}$` 经 `action_head` 回归标准化 action
- 评测阶段 **丢弃** 该 head，重新训独立 probe（与 A/B 公平）

**Step 3 — 评估**  
对 A/B/C（建议含每 1000 step 的中间 ckpt）：

1. 冻结 WM，抽 `$F^{WM}$`
2. 训 Linear probe（主）与 MLP probe（辅）：train 拟合，probe_val early stop，held_out 报告
3. 分维 MSE、$R^2$；3 seed
4. Retrieval@1/@5（候选：held_out gallery 或 eval batch）
5. 汇总表 + recoverability–step 曲线数据（json/csv）

## 9. 指标与判定

| 指标 | 角色 |
|---|---|
| Linear probe MSE / $R^2$（分维） | 主 |
| MLP probe MSE / $R^2$ | 辅 |
| Retrieval@1/@5 | 对齐检查 |
| `L_recon` + 视频抽检 | 护栏 |

**判定：**

1. B 在线性 probe + retrieval 上稳定优于 A → 假设获初步支持（contrastive 能写入 action 信息）
2. 结合 C：
   - B ≈ C > A → action 监督有用；形式是否必须用 contrastive 未决
   - B > C > A → contrastive 可能有额外收益
   - C > B > A → 直接监督可能更合适
3. 仅 MLP↑、线性/retrieval 不动 → 不宣称成功
4. B ≈ A → 查 `$F^{WM}$`/梯度/负样本；再扫 $\lambda\in\{0.05,0.3,0.5\}$，$\tau\in\{0.05,0.1\}$；仍无差则交人工

不要因「数据量小」作为第一归因；本版数据尺度通常够检出相对差。

## 10. 风险点

- **Projection / probe 过强** → shortcut；保持浅层；评测只用 `$F^{WM}$`
- **三组不公平** → 除 loss 外全部锁定
- **Recon 崩** → 监控 20% 阈值 + 视频抽检
- **梯度路径** → contrastive/direct 必须回传到 LoRA；若 truncate denoising 反传，必须在实现报告写明
- **`$F^{WM}$` 漂移** → block/$t$/pooling 只能来自 config
- **负样本过易** → 必须启用 in-batch + 同任务远时刻

## 11. 后续方向（本版禁止实现）

若本版为正，再按单变量依次加：难负样本 → policy 软标签 → IB → closed-loop → 跨架构 → curriculum。
