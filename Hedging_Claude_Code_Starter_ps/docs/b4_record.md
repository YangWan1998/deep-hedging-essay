# B4 交接记录（经典基准与 A/B/C 策略）

**状态：已交付，待审核。** 只做 B4：经典基准（BS–HV、不交易区间）+ 学习策略 A/B/C。D/E 和 B 消融留 B5；完整 rollout 和标准化接线留 B6；带宽选择留 B7a。

## 交付内容

| 文件 | 作用 |
|---|---|
| `src/hedging/policies.py` | `bs_hv_holding`、`no_transaction_band_holding`（经典）；`DirectMLP`(A/C)、`ResidualMLP`(B)、`make_model` 工厂 |
| `tests/test_policies.py` | 10 个测试 |

## 策略清单与结构

| 策略 | 结构 | 输出 | 初始 |
|---|---|---|---|
| BS–HV | 无网络 | 直接持 Δ̂_t（原始股数） | — |
| 不交易区间 | 无网络 | 旧持仓在 [Δ̂−b, Δ̂+b] 内保留，否则调到最近边界（[0,1] 截断） | — |
| A 直接 MLP | 6→64→64→1 | clip(f(o), 0, 1) 直接持仓 | 输出层 bias=0.5、权重 0 → 约 0.5 股 |
| B 残差 MLP | 6→64→64→1 | clip(Δ̂_raw + u(o), 0, 1) 调整量 | 输出层 bias=0、权重 0 → 调整量约 0 |
| C 初始化 MLP | 同 A（DirectMLP） | 同 A 直接持仓 | 同 A |

- **六输入顺序**：`[log(S/K), τ/T, h_{t-1}, HV, fee_bps, BS_delta]`，`h_{t-1}` 在第 3 位、原始 [0,1] 股数。
- **残差用原始 Delta**：B 的 `act(x6, raw_delta, ...)` 加回的是**未标准化**的 Δ̂ 股数，不是标准化后的输入 Delta。
- **C = A 的架构**：C 与 A 都是 `DirectMLP`，差别只在训练流程（先监督模仿 BS–HV 再 CVaR，B6/B7），架构层无区别。
- **参数数**：A/B/C 各 **4,673**（6×64+64 + 64×64+64 + 64×1+1）。

## 测试核对（plan §6）

| 核对项 | 结果 |
|---|---|
| 不交易区间：Δ=0.60、b=0.05，从 .62/.40/.80 出发 | 输出 .62/.55/.65 ✅ |
| 零带宽（b=0）还原 BS–HV | ✅ |
| 区间边界 [0,1] 截断 | ✅ |
| 零残差（B 权重全零）还原 BS–HV | ✅ |
| B 加回的是原始 Delta 股数 | ✅ |
| A 初始输出 = 0.5 股、B 初始调整量 = 0 | ✅ |
| A/B/C 六输入一致、参数数 4,673 | ✅ |
| C 是直接网络（忽略 raw_delta），非残差 | ✅ |

## 测试结果

`python -m pytest -q` → **30 passed**（8 market + 8 accounting + 4 risk + 10 policies），无警告。

## 顺带修复（用户在中加注释时引起的小问题）

- `risk.py`：用户加的中文说明块放在了 `from __future__ import annotations` 之前，导致 SyntaxError。已把 future import 移到 docstring 之后，**注释保留**。
- `accounting.py`：用户注释里的 `\(t=0\)` 触发转义警告。已把模块 docstring 改为 raw string（`r"""`），**注释保留**、警告消除。

## 待后续块

- D/E 与 B 去显式 HV 消融 → B5。
- 标准化接线、`h_{t-1}` 插入、30 天 rollout → B6。
- 不交易区间带宽 b 的验证集选择 → B7a。
- C 预训练的具体损失/轮次/优化器衔接 → B6/B7a。
