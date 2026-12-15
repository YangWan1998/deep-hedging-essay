# 代码工作流与架构图（持续更新）

**用途**：解释每个文件、每个函数做什么，以及函数之间的数据流。**代码每增加一个 block（B3/B4/…/X1），必须同步更新本文件**，画新的工作流图，不能只写代码不更新图。

**当前版本**：B2（行情生成）。只实现了 `market.py` 的数据层，还没有策略/记账/训练代码。

---

## 1. 文件地图（每个 file 做什么）

| 文件 | 作用 |
|---|---|
| `pyproject.toml` | 包定义：名字 `hedging`，依赖 numpy/scipy/pyyaml，dev 依赖 pytest；`src/` 为包根。 |
| `src/hedging/__init__.py` | 包标记文件，`__version__`。 |
| `src/hedging/market.py` | **核心**：GBM 路径生成、log-returns、滚动 HV、BS 价格/Delta、五列特征、标准化统计。纯 NumPy/scipy，无 PyTorch。 |
| `src/hedging/cli.py` | 命令行入口；当前只有 `gen-data` 一个子命令。 |
| `src/hedging/accounting.py` | 共用账本：numpy 逐笔 `ledger_numpy` + PyTorch 可微批量 `pnl_torch`。 |
| `src/hedging/policies.py` | 经典基准（BS–HV、不交易区间）+ 学习策略（A 直接 / B 残差 / C 初始化 / D 历史窗口 / E GRU / B 去显式 HV 消融）。 |
| `src/hedging/train.py` | 训练循环：`rollout`（30 日可微）、`train_one_batch`、`train_epoch`、`make_w_c`、检查点保存/重载。 |
| `src/hedging/risk.py` | `empirical_cvar`（经验尾均值）+ `cvar_objective`（R-U 训练目标，numpy/torch）。 |
| `configs/main.yaml` | 正式规模配置（50k/10k/20k，种子 1001/1002/1003）。 |
| `configs/smoke.yaml` | 小样本配置（64/32/32，种子 1/2/3），给 B6 smoke 用。 |
| `tests/test_market.py` | B2 的 8 个测试：BS 锚、锚点、窗口、防泄漏、复现。 |

数据产物（`data/simulated/gbm/`）：`train_20pct.npz`、`val_20pct.npz`、`test_30pct.npz`、`feature_stats.npz`。

---

## 2. 函数地图（每个 function 做什么）

### market.py

| 函数 | 输入 → 输出 | 作用 |
|---|---|---|
| `norm_cdf(x)` | 标量/数组 → CDF 值 | 标准正态累积分布，包一层 scipy `norm.cdf`。 |
| `bs_call_price(S,K,tau,sigma,r)` | → call 价格 | BS 公式：先算 d1/d2，再 `S·Φ(d1) − K·e^(-rτ)·Φ(d2)`。 |
| `bs_call_delta(S,K,tau,sigma,r)` | → Δ | `Φ(d1)`，也就是看涨期权对冲比例。 |
| `generate_gbm_prices(rng,n_paths,sigma,…)` | 随机数 → `[N,51]` 价格 | **数据来源**：抽 N×50 个标准正态 Z，按 GBM 精确离散转成 log-收益，锚定 `prices[:,20]=100`，向前 cumsum、向后倒推，取指数。 |
| `log_returns(prices)` | `[N,51]` → `[N,50]` | 每步 `log(P_t/P_{t-1})`。 |
| `rolling_hv(returns,t,window,ddof)` | → `[N]` HV | 取窗口 `returns[:,t:t+20]` 的样本标准差（分母 19）× √252。 |
| `tau_years(t)` | → 年数 | `(30−t)/252`，给 BS 用。 |
| `tau_fraction(t)` | → 占比 | `(30−t)/30`，给网络输入用。 |
| `features_at(returns,prices,t,K,fee_bps)` | → `[N,5]` 特征 | 拼五列：log(S/K)、τ/T、HV、fee_bps、BS Δ。 |
| `observable_features(prices,t,K,fee_bps)` | → `[N,5]` | 上面那个的便捷包装（内部先算 returns）。 |
| `feature_statistics(prices,K,fees_bps)` | → (mean,std) | 训练集上、所有 30 天 × 4 费率，算 5 列特征的均值/标准差。 |

### cli.py

| 函数 | 作用 |
|---|---|
| `_load_config(path)` | 读 YAML 配置。 |
| `_feature_stats_summary(mean,std)` | 把标准化参数格式化成可读文本。 |
| `cmd_gen_data(args)` | 主流程：循环 train/val/test → 生成价格 → 存 npz → 从训练集算特征统计 → 存 feature_stats.npz。 |
| `main(argv)` | argparse 分发子命令。 |

---

## 3. 工作流图（函数之间怎么流）

### 3.1 数据生成主流程（cli → market → 磁盘）

```mermaid
flowchart TD
  A["configs/main.yaml<br/>(seeds, sizes, sigma, fees)"] --> B["cli.cmd_gen_data"]
  B --> C["market.generate_gbm_prices<br/>(每个 split 一次)"]
  C --> D["prices [N,51]"]
  D --> E["np.savez →<br/>train/val/test_*.npz"]
  B --> F["market.feature_statistics<br/>(仅训练集)"]
  F --> G["feature_stats.npz<br/>(mean/std 五列)"]
```

### 3.2 特征计算内部依赖

```mermaid
flowchart TD
  P["prices [N,51]"] --> LR["log_returns"]
  LR --> R["returns [N,50]"]
  R --> HV["rolling_hv"]
  R --> FA["features_at"]
  P --> FA
  FA --> BC["bs_call_delta"]
  BC --> NC["norm_cdf"]
  FA --> TY["tau_years / tau_fraction"]
  FA --> F["features [N,5]"]
```

（文字版）：
`prices → log_returns → returns`；`returns → rolling_hv → HV`；`returns + prices → features_at → (用到 bs_call_delta→norm_cdf、tau_years/tau_fraction) → 五列特征`。

---

## 3.3 B3 账本与风险的调用关系

```mermaid
flowchart LR
  P["prices [N,51]"] --> LF["ledger_from_paths"]
  H["holdings [N,30]"] --> LF
  LF --> L["ledger_numpy<br/>(S=prices[:,20:51])"]
  L --> R["pnl/loss/cost/turnover"]
  H2["holdings (torch, 有梯度)"] --> PT["pnl_torch"]
  P2["prices→torch"] --> PT
  PT --> LOS["loss [N]"]
  LOS --> CV["risk.cvar_objective_torch"]
  CV --> BW["backward()"]
  L --> EC["risk.empirical_cvar<br/>(验证/测试)"]
```

- `ledger_numpy` / `pnl_torch` 是**同一个账本逻辑的两种后端**：前者 numpy 逐笔（测试、逐日账单），后者 PyTorch 可微（训练反传）。
- `risk.empirical_cvar` 用于验证/测试（整集合排序取尾）；`risk.cvar_objective_torch` 用于训练（可训练阈值 w_c）。

## 4. 维护约定（重要）

- 每个新 block（B3 记账、B4 策略、B6 训练、B8 评价、X1 真实数据…）交付后，**都要更新本文件**：补文件地图、函数地图、新的流程图。
- 后续代码多了，图会分层画：**顶层数据流**（谁调用谁）+ **模块内部**（每个模块一张）。
- 命名约定：`market.py`（行情/特征）、`accounting.py`（账本，B3）、`risk.py`（风险，B3）、`policies.py`（策略，B4/B5）、`train.py`（训练，B6）、`evaluate.py`（评价，B8/B9）。这些文件现在还不存在，到对应 block 才创建。
