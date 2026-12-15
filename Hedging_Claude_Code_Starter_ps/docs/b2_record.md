# B2 交接记录（行情与当日信息）

**状态：已交付，待审核。** 只做 B2：GBM 路径、滚动 HV、BS 价格/Delta、五列策略无关特征，以及三份正式模拟数据。未涉及记账、策略、训练。

## 交付内容

| 文件 | 作用 |
|---|---|
| `pyproject.toml` | 包定义，依赖 numpy/scipy/pyyaml，dev=pytest |
| `src/hedging/market.py` | GBM 生成、log-returns、滚动 HV、BS 价格/Delta、五列特征、标准化统计 |
| `src/hedging/cli.py` | `gen-data` 入口（后续块再加 smoke/tune/train/evaluate） |
| `configs/main.yaml` | 正式规模配置 |
| `configs/smoke.yaml` | 小样本 smoke 配置 |
| `tests/test_market.py` | 8 个测试，覆盖 BS 锚、锚点、窗口、防泄漏、复现 |
| `data/simulated/gbm/*.npz` | 三份正式数据 + 特征统计 |

## 数据文件与种子

| 文件 | shape | dtype | sigma | seed | path_id |
|---|---|---|---|---|---|
| `train_20pct.npz` | (50000, 51) | float64 | 0.20 | 1001 | 0–49999 |
| `val_20pct.npz` | (10000, 51) | float64 | 0.20 | 1002 | 50000–59999 |
| `test_30pct.npz` | (20000, 51) | float64 | 0.30 | 1003 | 60000–79999 |
| `feature_stats.npz` | 5 列特征的 mean/std | — | 训练集拟合 | — | — |

- 每条路径 51 个价格；`prices[:,20]=100`（t=0 锚点），前 20 个收益倒推前史，后 30 个收益生成未来。
- `path_id` 全局 80000 个、互斥无重叠。
- t=0 窗口 = `returns[:,0:20]`，t=29 窗口 = `returns[:,29:49]`；最后一段未来收益（index 49 = day 29→30）不进任何决策窗口。

## 特征与标准化（本轮建议，B7a 正式锁定）

五列策略无关特征，按序：`log(S/K)`、`tau/T`、`HV`、`fee_bps`、`BS_delta`。第六输入 `h_{t-1}`（旧持仓）是策略相关量，不存数据集，策略 rollout 时以 [0,1] 原始股数单位填入。

- 标准化只由训练集拟合（50000 路径 × 30 天 × 4 费率）。
- **标准化 3 列**：`log(S/K)`、`HV`、`BS_delta`（下标 0、2、4）。
- **自然单位 2 列**：`tau/T` ∈ [0,1]、`fee_bps` ∈ {0,1,5,10}（即 10^4·c）。
- 训练集参数：log(S/K) mean=-0.0011 std=0.0480；HV mean=0.1974 std=0.0322；BS_delta mean=0.5004 std=0.2978。tau/T mean=0.5167 std=0.2885；fee_bps mean=4.0 std=3.937。

## 测试结果

`python -m pytest -q` → **8 passed**。覆盖：BS 锚（call≈2.7524、delta≈0.51376）、锚点 100、窗口形状、HV 与手算一致、t=0/内部日的未来信息隔离、特征列形状与常量列、同种子复现。

## 待 B7a 锁定（不阻塞 B3）

- 正式确认哪三列标准化、`h_{t-1}` 保持 [0,1] 原始单位（本轮已按此实现，B7a 写进冻结记录）。
- 训练时四费率均衡轮换的调度细节（B6 起）。
- 正式数据种子已在 `configs/main.yaml` 固定，后续不得改。
