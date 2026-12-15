# B3 交接记录（记账与风险）

**状态：已交付，待审核。** 只做 B3：共用记账器（numpy 逐笔 + PyTorch 可微批量）和风险函数（CVaR 目标 + 经验尾均值）。未涉及策略、训练循环。

## 交付内容

| 文件 | 作用 |
|---|---|
| `src/hedging/accounting.py` | 共用账本：`ledger_numpy`（numpy 逐笔）、`ledger_from_paths`（51 价格包装）、`pnl_torch`（PyTorch 可微批量） |
| `src/hedging/risk.py` | `empirical_cvar`（经验尾均值）、`cvar_objective`（R-U 训练目标，numpy/torch）、`demeaned_cvar` |
| `tests/test_accounting.py` | 8 个测试：两日手算、零费、零仓、恒定仓、虚值、全路径包装、torch 对齐、梯度 |
| `tests/test_risk.py` | 4 个测试：CVaR 40 例、目标 w=4、非整尾、torch 对齐 |

## 账本口径（与 proposal §5 / plan §4 一致）

```
hedge_gain        = Σ h_t (S_{t+1} − S_t)
turnover_notional = Σ S_t |h_t − h_{t-1}| + S_T |h_{T-1}|     (含开仓、调仓、平仓)
cost              = c × turnover_notional
payoff            = max(S_T − K, 0)
pnl               = premium + hedge_gain − payoff − cost
loss              = −pnl / S_0
turnover_shares   = Σ |h_t − h_{t-1}| + |h_{T-1}|
```

- 通用函数 `ledger_numpy(S, holdings, ...)`：`S` 形状 `[N, T+1]`（T 个决策日 + 到期），`holdings` 形状 `[N, T]`，`h_{−1}=0` 由内部前置。
- `ledger_from_paths(prices, holdings, ...)`：从 51 价格里取 `prices[:, 20:51]`，即 `S_0..S_30`。
- `pnl_torch`：可微批量版，返回 `(loss, pnl)`；`holdings` 携带计算图，`S/premium/fee/K` 为常数。

## 手算例复算（plan §6）

**两日账本**（100→105→110，持仓 0.50→0.70，K=100，权利金 4，5 bps）：

| 量 | 期望 | 实际 |
|---|---|---|
| hedge_gain | 6.0 | ✓ |
| turnover_notional | 148.0 | ✓ |
| cost | 0.074 | ✓ |
| payoff | 10.0 | ✓ |
| pnl | −0.074 | ✓ |
| loss | 0.00074 | ✓ |
| turnover_shares | 1.40 | ✓ |

**CVaR**（40 个损失：8、4、其余 0）：经验 CVaR = (8+4)/2 = 6 ✓；目标式 w=4、B=40 = 6 ✓。非整尾按分数加权公式验证 ✓。

**边界**：零费→pnl=0；零仓→无费无收益；恒定仓→只收开仓+平仓；到期虚值→赔付 0。全部 ✓。

## 测试结果

`python -m pytest -q` → **20 passed**（8 market + 8 accounting + 4 risk）。torch 可微版与 numpy 逐笔在小样本上逐项一致，且梯度能反传（`holdings.grad` 非空、有限）。

## 环境变更（重要，需用户知悉）

- 本机硬件是 **arm64（Apple Silicon）**，但 py311 conda 环境是 **x86_64（Rosetta）**，因此 torch 只能装到 **2.2.2**（最后一个 Intel Mac 轮子）。
- torch 2.2.2 是照 **numpy 1.x** 编译的，与已装的 numpy 2.4.6 二进制不兼容（`.numpy()` 报 `_ARRAY_API not found`）。
- 解法：**numpy 2.4.6 → 1.26.4**。scipy 1.17.1 要求 `numpy>=1.26.4,<2.7`，所以无需动 scipy。降级后 20 测试全过。
- **含义**：本 x86_64 环境下 torch 被钉在 2.2.2，无 MPS/GPU 加速。B6 会实测 CPU 速度；若太慢，需改用**原生 arm64 环境**（能装新版 torch + MPS）。

## 待后续块（不阻塞 B4）

- 训练循环里 `pnl_torch` 的 `holdings` 由策略输出提供，届时接计算图（B6）。
- 逐路径元数据（path_id/model/seed/fee_bps）由 B8 evaluate 组装。
