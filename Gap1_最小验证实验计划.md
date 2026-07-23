# 实验计划：Contrastive Loss 对 World Model 表征 Action-Relevance 的影响（最小验证版）

## 实验目的

只回答一个问题：给 Wan2.2-TI2V-5B 的中间表征 $F^{WM}$ 注入 action 监督后，表征的 **action-recoverability**（能不能从表征里读出正确的 action）是否有可衡量的提升。

可证伪命题：在相同 backbone、数据、优化预算下，相对纯 reconstruction baseline，**线性可读的 action 信息**是否显著增加，且 recon 不明显崩。

本版包含三组对照，用来区分“任意 action 监督都有用”还是“contrastive 形式有额外好处”：

| 组 | 名称 | Loss |
|---|---|---|
| A | Baseline | $\mathcal{L}_{recon}$ |
| B | Contrastive | $\mathcal{L}_{recon} + \lambda \mathcal{L}_{contrast}$ |
| C | Direct | $\mathcal{L}_{recon} + \lambda_{aux} \mathcal{L}_{action\_mse}$ |

不包含：Information Bottleneck、GigaWorld-Policy 打分、位姿/力度扰动难负样本、curriculum policy、下游 closed-loop 评测、跨架构对比。这些全部留到这一版结果出来之后再决定要不要做。

## $F^{WM}$ 定义（开跑前写死，训练与评测必须一致）

| 项 | 默认选择 | 说明 |
|---|---|---|
| 层 | DiT **中后层** 1 个 block（实现时在 config 写死具体 block index） | 本版只取 1 层，不做多层扫描 |
| 噪声步 $t$ | 训练 contrastive / direct 使用的同一个 $t$（默认中等噪声，config 写死） | probe / retrieval 必须用同一 $t$ |
| 汇聚 | spatial mean pool → 向量 | 三组实验完全相同 |

Probe **只读 $F^{WM}$**，不读 projection head 输出。

## Data

- LIBERO 的 `libero_spatial` suite，10 个 task，每个 task 50 条 demonstration，共约 500 条轨迹。只用这一个 suite。
- 每条轨迹按 (observation, action) pair 展开，估计共 10–15 万个 pair。
- 划分（均按**轨迹**，不按 pair）：
  - 70% train（WM 训练 + probe 训练）
  - 10% probe-val（仅供 probe early stopping，不参与 WM 训练、不进最终报告）
  - 20% held-out（仅最终 probe / retrieval 评估；WM 训练中途不得用它调参）
- 负样本（Contrastive 组，在线采样，不做离线预计算）：
  - **主负样本**：同 task、时间距离 $|t-t'| \ge \Delta$ 的 action（默认 $\Delta=10$）
  - **辅负样本**：跨 task action（比例降低；默认每个正样本最多 1 个）
  - **in-batch negatives**：batch 内其他样本的 action 全部作为负样本（主来源）
  - 不再使用“固定 4 个极易负样本”作为唯一策略

## Code

**Backbone**：`Wan-Video/Wan2.2` + `Wan-AI/Wan2.2-TI2V-5B`，通过 `diffusers` 加载。

**模块**：
```
/configs
  default.yaml           # F^WM、λ、τ、划分、LoRA 等全部超参
/models
  projection_head.py     # 浅层：线性或 1–2 层 MLP，输出 128 维
  action_encoder.py      # action → 向量，浅层 MLP
  feature_extractor.py   # 按 config 抽取 F^WM（层 / t / pooling）
  probe.py               # LinearProbe + MLPProbe
/losses
  contrastive_loss.py    # InfoNCE（cosine sim）
  action_mse_loss.py     # Direct 组辅助损失
/data
  libero_dataset.py
  negative_sampler.py    # 同任务远时刻 + 跨任务（辅）+ in-batch
/scripts
  train_baseline.py      # 组 A
  train_contrastive.py   # 组 B
  train_direct.py        # 组 C
  eval_probe.py          # 线性 + MLP + retrieval
```

**依赖**：`torch>=2.1`, `diffusers>=0.30`, `peft>=0.10`, LIBERO 官方 repo。LoRA：`peft`，rank=32，alpha=64，作用在 DiT attention 与 FFN linear。

**离线运行**：`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`。

## 实验步骤

**Step 0：固定配置**  
写死 `$F^{WM}$`（层 / $t$ / pooling）、数据划分 seed、LoRA、优化器。三组共用同一 config，只改 loss 开关。

**Step 1：训练组 A — Baseline**  
Wan2.2-TI2V-5B + LoRA，只用 flow matching recon loss。lr=1e-4，batch size 先用 1 测显存再上调（或 gradient accumulation）。训练 5000 step。每 500 step 存 ckpt 与 `L_recon`。

**Step 2：训练组 B — Contrastive**  
与 A 完全相同的 LoRA / lr / batch / steps / 优化器。  
$$\mathcal{L} = \mathcal{L}_{recon} + \lambda \mathcal{L}_{contrast}$$  
默认 $\lambda=0.1$，$\tau=0.07$。每 500 step 记录 `L_recon`（相对 A 同 step 恶化 >20% 则暂停检查）、`L_contrast`（应下降），并存 ckpt。每 1000 step 抽样生成少量视频做目视护栏。

**Step 2b：训练组 C — Direct**  
与 A/B 同预算。  
$$\mathcal{L} = \mathcal{L}_{recon} + \lambda_{aux} \mathcal{L}_{action\_mse}$$  
默认 $\lambda_{aux}=0.1$。从 `$F^{WM}$` 经浅层头回归 action（该头仅用于训练 Direct，评测 probe 仍独立重训）。

**Step 3：评测（对 A/B/C 每个 ckpt 协议相同）**  
冻结 WM，**只读 `$F^{WM}$`**：

1. **主指标**：Linear probe → 分维 MSE / $R^2$（pos / rot / gripper）
2. **辅指标**：2 层 MLP probe → 同上
3. **对齐检查**：action retrieval@1 / @5
4. **护栏**：`L_recon` 曲线 + 少量视频目视

Probe 在 train 上训练，用 probe-val early stop，在 held-out 上报最终指标。每个 WM ckpt × 每种 probe × **3 个 seed**，报均值±标准差。  
建议对中间 ckpt（每 1000 step）也跑同一套线性 probe，画 recoverability–step 曲线，避免只看终点。

## 评估指标与判断标准

| 指标 | 角色 | 计算方式 |
|---|---|---|
| Linear probe MSE / $R^2$ | **主** | held-out，分维，3 seed 均值±std |
| MLP probe MSE / $R^2$ | 辅 | 同上 |
| Retrieval@1 / @5 | 对齐检查 | held-out，候选=batch 或固定 gallery |
| `L_recon` | 护栏 | B/C 相对 A 同 step 恶化不超过 20% |

**判定（先看主指标 + retrieval，MLP 作一致性）：**

- **B 在线性 probe + retrieval 上一致优于 A，且超出波动** → action 监督经 contrastive 写入了 `$F^{WM}$`，核心假设获初步支持。
- **再比 C**：
  - B ≈ C > A → action 监督有用，尚不能说必须用 contrastive 形式
  - B > C > A → contrastive 可能有额外好处，值得继续挖
  - C > B > A → 直接辅助监督可能更合适；对比形式非必须
- **仅 MLP 变好、线性/retrieval 不动** → 不下“成功”结论，优先怀疑 probe 补偿或 `$F^{WM}$` 取法。
- **B ≈ A** → 先查 `$F^{WM}$` / 梯度路径 / 负样本 / $\lambda$，再小扫：$\lambda \in \{0.05,0.3,0.5\}$，$\tau \in \{0.05,0.1\}$；仍无差则交还人工，不自行换大方向。

## 资源

- GPU：4 卡 A100/H100（40GB+），LoRA 微调。
- 时间：A/B/C 各约 1–2 天；probe 轻量。整周内应能出第一版结论。
- 数据：LIBERO 公开下载。
