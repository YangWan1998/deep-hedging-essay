"""Market simulation, observable features, and Black-Scholes pricing.

Scope (B2): exact-discretisation geometric Brownian motion (GBM) paths,
rolling historical volatility, Black-Scholes call price and delta, and the
five policy-independent observable features. Policy-dependent inputs such as
the previous holding are supplied during policy rollout in later blocks, not
stored in the simulated datasets. 
这就是为什么这里不生成第六个特征 previous holding。因为只有真正运行某个对冲策略时，才知道它昨天持有多少股票。

Conventions (approved proposal + execution plan):
  * Each path holds 51 prices: 20 pre-hedging history returns, the anchor
    price at decision day t=0 (prices[:, 20] = 100), and 30 hedging-period
    returns. returns = log(prices[:,1:]/prices[:,:-1]) has shape [N, 50].
  * The input window at decision day t (t = 0..29) is returns[:, t:t+20].
  * Historical volatility is the annualised sample standard deviation of the
    latest 20 log returns, with ddof=1 (sample-variance denominator 19).
  * Black-Scholes uses tau_years = (30 - t) / 252, r = 0, and the daily
    historical volatility estimate.
  * The five policy-independent features, in order, are:
      0  log(S_t / K)
      1  tau_t / T   (remaining time as a fraction of maturity)
      2  HV_t        (annualised 20-day historical volatility)
      3  fee_bps     (10^4 * c, the one-way fee in basis points)
      4  BS delta    (computed from HV_t)
    The sixth network input (previous holding) is policy-dependent, kept in
    raw [0, 1] share units, and is NOT produced here.
  * Standardisation is fitted on training data only. Features 0, 2, 4 are
    standardised; features 1 and 3 are passed in natural units.
"""
from __future__ import annotations

import numpy as np
#SciPy 的统计模块
from scipy.stats import norm

#单次价格变动的时间跨度，每天股价变化对应一年中的 1/252， 我们假设一年有252个交易日
DT = 1.0 / 252.0
#对冲开始前需要20个历史收益率
N_PAST = 20
#期权存续期间需要30个未来收益率。Future 是相对于初始建仓日而言的，不代表对冲策略在建仓时能看到这些未来数据
N_FUTURE = 30
#计算每条路径需要多少个股票价格
N_PRICES = N_PAST + N_FUTURE + 1   # 51
WINDOW = 20

FEATURE_NAMES = ["log(S/K)", "tau/T", "HV", "fee_bps", "BS_delta"]
# index 0,2,4 which are log(S/K)" "HV""BS_delta" needs to standardized
STANDARDIZED_IDXS = (0, 2, 4)


def norm_cdf(x):
    """Standard normal CDF (scipy.stats.norm)."""
    return norm.cdf(x)


def bs_call_price(S, K, tau, sigma, r=0.0):
    """Black-Scholes call price (r=0 default)."""
    #sigma 既可能是单个数值，也可能是一整列数值，np.asarray 就是为了让同一个函数两种都兼容
    #也可能是三条股票路径分别计算出来的 HV
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-12)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    d2 = d1 - sigma * np.sqrt(tau)
    return S * norm_cdf(d1) - K * np.exp(-r * tau) * norm_cdf(d2)


def bs_call_delta(S, K, tau, sigma, r=0.0):
    """Black-Scholes call delta (r=0 default)."""
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-12)
    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * tau) / (sigma * np.sqrt(tau))
    return norm_cdf(d1)


#这是整个 market.py 中最核心的函数，也是整个模拟实验的数据源头。
#generate stock prices path with black-scholes GBM
#rng	NumPy 随机数生成器
'''
rng = np.random.default_rng(42)
prices = generate_gbm_prices(
    rng=rng,
    n_paths=50000,
    sigma=0.20
)
这代表使用20%的真实年化波动率，生成50000条价格路径。
rng 主要是为了控制随机数生成过程，让实验具有可复现
'''



def generate_gbm_prices(rng, n_paths, sigma, S0=100.0, mu=0.0,
                        n_past=N_PAST, n_future=N_FUTURE):
    """Exact-discretisation GBM with the anchor at decision day t=0.

    Draws n_past + n_future independent standard normal increments, forms
    log returns with dt = 1/252, and pins prices[:, n_past] = S0.
    """
    n_ret = n_past + n_future
    z = rng.standard_normal((n_paths, n_ret))
    logret = (mu - 0.5 * sigma ** 2) * DT + sigma * np.sqrt(DT) * z
    
    '''
    
    \[
    \boxed{
    R_t=
    \left(\mu-\frac12\sigma^2\right)\Delta t+
    \sigma\sqrt{\Delta t}Z_t
    }
    \]  
    '''
   
    logp = np.empty((n_paths, n_ret + 1)) #log price
    logp[:, n_past] = np.log(S0)  #n_past=20 表示取第20号下标的列，也就是第21列 设定为S0的log，建仓日
    logp[:, n_past + 1:] = np.log(S0) + np.cumsum(logret[:, n_past:], axis=1)
    for j in range(n_past - 1, -1, -1):
        logp[:, j] = logp[:, j + 1] - logret[:, j]
    return np.exp(logp)


def log_returns(prices):
    """Per-step log returns, shape [N, n_past + n_future]."""
    return np.log(prices[:, 1:] / prices[:, :-1])

#returns	所有路径的对数收益率 -> 年化
def rolling_hv(returns, t, window=WINDOW, ddof=1):
    """Annualised historical volatility at decision day t."""
    w = returns[:, t:t + window]
    #因为这里使用的是样本方差（Sample Variance），而不是总体方差（Population Variance）。
    # ddof=1 表示分母使用 \(N-1=19\)
    return np.std(w, axis=1, ddof=ddof) * np.sqrt(252.0)

#计算期权的剩余期限，以年为单位
def tau_years(t, n_future=N_FUTURE):
    return (n_future - t) / 252.0

#计算剩余期限占整个期权期限的比例，神经网络特征要用
def tau_fraction(t, n_future=N_FUTURE):
    return (n_future - t) / float(n_future)


def features_at(returns, prices, t, K, fee_bps):
    """Five policy-independent features at day t, given precomputed returns."""
    S = prices[:, N_PAST + t] #当天股票价格
    hv = np.std(returns[:, t:t + WINDOW], axis=1, ddof=1) * np.sqrt(252.0)
    delta = bs_call_delta(S, K, tau_years(t), hv)
    n = S.shape[0]
    return np.stack([
        np.log(S / K),
        np.full(n, tau_fraction(t)),
        hv,
        np.full(n, float(fee_bps)),
        delta,
    ], axis=-1)


def observable_features(prices, t, K, fee_bps):
    """Convenience wrapper that computes returns then features."""
    return features_at(log_returns(prices), prices, t, K, fee_bps)

#为 B_scale 模型生成新的输入特征 \(z_t\)
'''
你会发现一个非常重要的现象。
- 股价低于100时，股价每上涨1美元，只要仍低于100，Payoff 不变。
- 股价高于100时，股价每上涨1美元，Payoff 增加1美元。
这也就是为什么临近到期时，Call 的 Delta 会趋近于0或者1。
那么，股价未来是否容易跨过执行价，就会直接影响我们今天应该持有多少股票进行对冲。
'''


def feature_statistics(prices, K, fees_bps):
    """Mean and std of the five policy-independent features over all paths,
    all 30 decision days and all fee rates (training set only)."""
    #个函数的目的不是生成神经网络训练结果，而是计算用于特征标准化的训练集统计量
    returns = log_returns(prices)
    blocks = [features_at(returns, prices, t, K, fee)
              for t in range(N_FUTURE) for fee in fees_bps]
    F = np.concatenate(blocks, axis=0)
    return F.mean(axis=0), F.std(axis=0)


#替换第一个特征 In(S/k)-> 改成离 执行价格有几个波动幅度
#我们希望给神经网络一个能够同时考虑价格距离、波动率、剩余时间的特征
def features_at_bscale(returns, prices, t, K, fee_bps):
    """Five policy-independent features for B_scale.

    Identical to features_at except column 0 is the volatility-scaled
    moneyness z_t = log(S_t/K) / (HV_t * sqrt(tau_t)), tau_t in years.
    Column 0 therefore reads "how many expected-volatility units is the
    price away from the strike".
    """
    raw5 = features_at(returns, prices, t, K, fee_bps)
    tau = tau_years(t)
    hv_safe = np.maximum(raw5[:, 2], 1e-12)      # numerical guard only
    z = raw5[:, 0] / (hv_safe * np.sqrt(tau))
    out = raw5.copy()
    out[:, 0] = z
    return out


def feature_statistics_bscale(prices, K, fees_bps):
    """Mean and std of the five B_scale features over the training set only."""
    returns = log_returns(prices)
    blocks = [features_at_bscale(returns, prices, t, K, fee)
              for t in range(N_FUTURE) for fee in fees_bps]
    F = np.concatenate(blocks, axis=0)
    return F.mean(axis=0), F.std(axis=0)


'''
1. 提前用训练集算标准化参数，验证/测试沿用 ✅
对。 proposal §5「标准化只用训练数据」、§6「拟合特征标准化参数」。

已写：feature_statistics 只用 train_prices 算 mean/std，存进 feature_stats.npz（3 列：log(S/K)、HV、BS_delta）。

注意一点：现在只算好了参数，真正"减均值除标准差"的动作要等 B4/B5 建网络输入时才套用；验证/测试沿用同一套参数，不会重算。

2. 只打乱路径，路径内部严格 t=0→29，不打乱日期 ✅
对，这是关键。 因为记账是递推的：h_t 依赖 h_{t-1}，日期一旦打乱，旧持仓就断了。

出处：proposal §5「每批共用一组参数完成 30 日对冲，保留持仓对后续费用的依赖」；plan §4「数据按整条路径划分」。protocol §5.1 写的是"打乱 50,000 条路径编号"，不是打乱路径内的时间。

已写：generate_gbm_prices 时间维度完整、顺序固定（下标 20→50）。"打乱路径编号"是 B6 训练循环里做，现在还没写。

3. 一个 batch = 一批完整路径 + 一个费率，4 费率轮换，更新同一模型权重 ✅
对。 proposal §6 费用情景原文：「每批使用同一费率，四费率均衡轮换……策略参数共享」。

也就是：一批 256 条完整路径（各走完 30 天）、统一用一个费率；下一批换费率；四费率轮流；始终是同一套网络权重（不是每个费率一个模型）。

现在还没写（B6），但这是明确的设计。

4. 代码每天出 5 个特征，A/B/C 运行时加 h_{t-1} → 每天 6 个输入 ✅
对。 proposal §5 的六特征公式：o_t = (log(S/K), τ/T, h_{t-1}, σ_t, 10⁴c, Δ_t)。

已写：features_at 返回 5 个策略无关特征。第 6 个 h_{t-1} 是策略相关量（每个策略各自的旧持仓），所以不在数据准备里，B4/B5 策略 rollout 时现场拼进去，保持 [0,1] 原始股数。

5. D/E 遵守同一路径顺序，额外加最近 20 日收益，分别 MLP/GRU ✅
对。 proposal §5：D = 当前 6 特征 + 按时间顺序展平的 20 日收益（26→55→55→1）；E = 同一 20 日收益序列交 GRU（20×1、隐状态 32，每窗零状态），末状态拼当前特征（38→32→1）。

D/E 同样"先路径、再 t=0→29 顺序"，只是多了 20 个收益。现在还没写（B5）。

6. 正式 CVaR 训练 = 整批走完 30 天后按期末亏损反传；当前数据函数只管统计 ✅（这条最重要）
对，而且你说到点子上了。 proposal §5「每批……完成 30 日对冲，再从期末 CVaR 反传更新网络」。

现在 market.py / cli.py 只做数据生成和统计量，一行训练逻辑都没有；
训练循环（打乱路径 → 分批 → 一费率一批 → 走 30 天 → 期末亏损 → 一次 backward）还没写，是 B6 的活；
所以"训练循环是否落实这些规则"，现在还没有代码可查，要等 B6 写出来再核。


'''
