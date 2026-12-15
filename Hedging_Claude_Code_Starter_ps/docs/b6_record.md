# B6 交接记录（30 日训练循环 + 首次测速）

**状态：已交付，待审核。** 只做 B6：30 日 rollout、CVaR 反传、训练循环、保存/重载、CPU 短跑与测速。调参/正式训练（B7）未做。

## 交付内容

| 文件 | 作用 |
|---|---|
| `src/hedging/train.py` | `rollout`（30 日可微）、`train_one_batch`、`train_epoch`、`make_w_c`、`common_premium`、`load_feature_stats`、`save/load_checkpoint` |
| `scripts/smoke_b6.py` | smoke 短跑 + 保存/重载 + MLP/GRU 测速 |
| `policies.py` | `make_model` 加 `.model_type` 标记（rollout 用它识别消融） |

## 训练循环口径（与 protocol §5.1 一致）

- 一轮 = 路径打乱遍历一次；每个 batch 一个费率，四档轮换（`fee_idx = batch_idx % 4`）。
- 每条路径 30 天顺序 rollout，`h_{t-1}` 反喂进下一天输入（**不 detach**，梯度贯穿 30 天）。
- 标准化只 3 列（logS/K、HV、Δ），`h_{t-1}` 原始股数；D/E 额外给 20 收益；消融用 `drop_hv`。
- 期末损失 → 该费率的 `w_c` 的 R-U CVaR 目标 → 一次 backward → Adam step；梯度裁剪 1.0。
- 权利金 = 20% BS 共同常数；`w_c` 初始 0（B7a 锁定）。

## smoke 结果（model B，64 路径，batch 16，1 epoch）

| batch | 费率 | 目标值 | 梯度范数 |
|---|---|---|---|
| 0 | 0 bps | 0.042229 | 9.01 |
| 1 | 1 bps | 0.033197 | 5.26 |
| 2 | 5 bps | 0.055899 | 10.26 |
| 3 | 10 bps | 0.095344 | 15.33 |

- 目标值**并非**单调随费率上升（0.033 < 0.042）。四个 batch 的路径、权重、w_c 都不同，**不能据此判断费用效应或收敛**，只能确认循环能跑、梯度能反传。
- 总耗时 0.28s（4 batch）。保存/重载后同一 batch 前向 loss **完全一致**（reproducibility ✓）。

## 测速（256 路径，前向+反传，单 batch）

| 模型 | 每 batch 耗时 | 参数数 |
|---|---|---|
| A（MLP 6→64→64→1） | **25.2 ms** | 4673 |
| D（MLP 26→55→55→1） | **26.3 ms** | 4621 |
| E（GRU） | **386.7 ms** | 4641 |

**GRU 比 MLP 慢约 15 倍**。原因：E 每天把 20 收益当序列走一遍 GRU，30 天 × 20 步 = 600 次循环单元计算；MLP 每天只做一次 3 层前向。

## 全量训练时间估算（上界，无早停，未含验证）

- 每 epoch 约 195 batch（50000/256）：MLP ≈ 4.9 s，GRU ≈ 75 s。
- 调参（6 模型 × 6 组 × 20 轮）+ 正式（6 模型 × 5 种子 × 50 轮）：
  - 5 个 MLP 模型合计 ≈ **2.6 小时**
  - E（GRU）单独 ≈ **7.7 小时**
  - **合计 ≈ 10 小时**（早停后预计 5–7 小时）

**瓶颈是 E（GRU）**，它占了约 3/4 的训练时间。

## 结论与下一步

- 训练循环正确跑通，可复现，梯度能反传。
- CPU（Rosetta）下全量约 10 小时，**可行（可过夜跑）但不快**。
- 若切原生 arm64 + MPS，MLP 会更快，但 30 天串行 rollout 限制了 GPU 并行度，GRU 未必能按比例提速；需实测。
- 下一步 B7a（调参）前，需用户决定：**先按 CPU 现状跑，还是先切 arm64/MPS**。


## B6 补充：arm64 CPU / MPS 对照测速（2026-12-11）

**环境**：新增原生 arm64 环境 `~/miniforge3/envs/hedging-arm64`（Python 3.11.18，torch 2.15.0，numpy 2.4.6，scipy 1.17.1），保留原 x86_64 py311 环境。hedging 包已在该环境 editable 安装。

**完整训练 batch（forward+CVaR+backward+step，256 路径，float32）**：

| 模型 | x86_64 Rosetta CPU | arm64 CPU | arm64 MPS |
|---|---|---|---|
| A (MLP) | 25.2 ms | **11.6 ms** | 49.1 ms |
| D (MLP) | 26.3 ms | **10.9 ms** | 58.6 ms |
| E (GRU) | 386.7 ms | **214.4 ms** | 273.8 ms |

**结论**：
1. **原生 arm64 CPU 比 Rosetta 快约 2 倍**（MLP 2.2–2.4x，GRU 1.8x）。
2. **MPS 对我们的任务无用甚至更慢**：大矩阵 matmul MPS 快 11x（MPS 是真的），但小网络 + 30 天串行 loop 里每天 CPU↔MPS 设备转移开销 > 计算本身，MLP 慢 4–5x、GRU 稍慢。符合教授"小网络下设备调度开销可能影响结果"的提醒。
3. **数值一致**：arm64 与 Rosetta 的 smoke 目标值几乎相同（0.042229 vs 0.042229 等），跨环境结果一致。

**全量训练时间估算（上界，无早停，未含验证，batch 256）**：
- 5 个 MLP 模型（A/B/C/D/B_noHV）：调参 + 正式 ≈ **1.1 小时**
- E（GRU）：调参 + 正式 ≈ **4.3 小时**
- **合计 ≈ 5.4 小时**（Rosetta 下约 10 小时，几乎减半）

**B7a 决策**：正式训练环境固定为**原生 arm64 CPU**（`~/miniforge3/envs/hedging-arm64`），float32；RQ1 的 A/B/C 同设备同精度。MPS 不采用。
