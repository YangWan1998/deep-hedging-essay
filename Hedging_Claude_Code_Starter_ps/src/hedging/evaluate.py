"""Evaluation: frozen-model validation and classical band selection."""
from __future__ import annotations

import numpy as np
import torch

from . import market, accounting, risk, policies, train

#模型  在  对应的 bps 下，最差的 5 条路径平均亏多少
def validate_one_fee(model, prices, returns, fee_bps, feature_stats, K, premium,
                     batch_size=1024):
    """Empirical CVaR of a frozen learned model on the full dataset, one fee rate."""
    model.eval() #把模型切到评估模式
    losses = []
    with torch.no_grad(): #下面缩进里的计算只求结果，不记录用于反向传播的梯度信息
        for start in range(0, prices.shape[0], batch_size): #开始取路径
            p = prices[start:start + batch_size] #  (batch_size,prices[1]) batch_size 条路径对应的价格
            r = returns[start:start + batch_size]
            loss, _ = train.rollout(p, r, fee_bps, model, feature_stats, K=K, premium=premium) # 算出每条路径的loss and pnl
            losses.append(loss.cpu().numpy())
    return float(risk.empirical_cvar(np.concatenate(losses), alpha=0.95)) #concatenate 把所有的loss 都首尾相接，变成一个长度为 prices.shape[0] 的数组一起找最差的 5% 的平均事


def validate_4fee(model, prices, returns, fees_bps, feature_stats, K, premium, batch_size=1024): 
    #把四档费率的表现变成一个选参分数（第 24–28 行）
    #它拿同一个模型、同一批验证路径，换四档手续费，调用四次 validate_one_fee。假设得到下面四个 CVaR，数字仅作示例。
    """Equal-weighted mean of the four per-fee empirical CVaRs."""
    cvars = [validate_one_fee(model, prices, returns, f, feature_stats, K, premium, batch_size)
             for f in fees_bps]
    return float(np.mean(cvars)), cvars

#逐日决定持仓，到期计算每条路径的亏损
def band_rollout(prices, returns, fee_bps, b, K, premium):
    """Roll out the no-transaction band (classical, numpy), returning losses [N]."""
    N = prices.shape[0]
    prev = np.zeros(N)
    holdings = []
    for t in range(30):
        raw5 = market.features_at(returns, prices, t, K, fee_bps)
        delta = raw5[:, 4]                              # raw BS delta
        h = policies.no_transaction_band_holding(delta, prev, b)
        holdings.append(h)
        prev = h
    H = np.stack(holdings, axis=1)                      # [N, 30] 得到形状为 [N, 30] 的持仓表
    r = accounting.ledger_numpy(prices[:, 20:51], H, fee_bps / 10000.0, premium, K)
    return r["loss"]


#从一个带宽的分数选到每档费率的赢家
#费固定、带宽也固定，这个策略的验证 CVaR 是多少
def band_cvar(prices, returns, fee_bps, b, K, premium):
    return float(risk.empirical_cvar(band_rollout(prices, returns, fee_bps, b, K, premium)))

#再把这个小问题重复 4 档费率 × 7 个带宽 = 28 次
def select_band(prices, returns, fees_bps, K, premium, widths=(0, 0.01, 0.025, 0.05, 0.10, 0.15, 0.20)):
    """Select the validation-CVaR-minimising band width for each fee rate.

    Returns (best_width, best_cvar), both keyed by fee_bps.
    """
    best = {}
    best_cvar = {}
    for fee in fees_bps:
        scores = {b: band_cvar(prices, returns, fee, b, K, premium) for b in widths}
        best[fee] = min(scores, key=scores.get)
        best_cvar[fee] = scores[best[fee]] #立刻把赢家分数存下来，不然会被cover掉
    return best, best_cvar
