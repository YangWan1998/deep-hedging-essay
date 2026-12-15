r"""Portfolio accounting shared by all strategies.

Two interchangeable implementations:
  * `ledger_numpy` / `ledger_from_paths` -- exact NumPy pathwise ledger
    (per-path scalars plus a per-day trade array) for verification;
  * `pnl_torch` -- differentiable PyTorch batch version used during training.

Conventions
-----------
A hedged position spans T decision days.  The relevant hedging-period prices
are S[0], ..., S[T], where S[T] is the settlement (maturity) price.  The
holding chosen at decision day t is h[t]; the initial holding before day 0 is
h[-1] = 0.  The position is liquidated to zero at maturity.

  hedge_gain        = sum_t h[t] * (S[t+1] - S[t])  股票涨跌赚的钱
  turnover_notional = sum_t S[t] * |h[t] - h[t-1]|  +  S[T] * |h[T-1]| 累计交易金额
  #sum_t S[t] * |h[t] - h[t-1]| 就是建仓和每日调仓， S[T] * |h[T-1]| 为到期平仓金额
  #当 \(t=0\) 时，\(h_{t-1}=h_{-1}=0\)。默认
  
  cost              = fee_rate * turnover_notional 交易手续费
  payoff            = max(S[T] - K, 0)
  
  pnl               = premium + hedge_gain - payoff - cost
  #最终盈亏（Profit and Loss）  premium 为卖出期权收到的权利金
  
  loss              = -pnl / S[0] #归一化后的损失， 提供给后续 CVaR 风险计算及神经网络训练使用的、经过归一化处理的单条路径损失

The full simulated path uses 51 prices (20 pre-hedging + 30 hedging + one
settlement).  `ledger_from_paths` extracts S = prices[:, 20:51], so the
general functions work unchanged on the [N, 31] slice.
"""
from __future__ import annotations

import numpy as np
import torch


def _holdings_with_zero(S, holdings):
    """Prepend the initial zero holding, giving [N, T+1]."""
    n = holdings.shape[0]
    return np.concatenate([np.zeros((n, 1)), holdings], axis=1)
#每天的持仓前面补一个 0，代表最开始没有持有任何股票，holdings = [[0.5, 0.7, 0.6]] ->h = [[0, 0.5, 0.7, 0.6]]


def ledger_numpy(S, holdings, fee_rate, premium, K):
    """Exact pathwise P&L ledger (NumPy).

    S        : [N, T+1] hedging-period prices, S[:, t] = S_t, S[:, -1] = S_T. 	对冲期间股票价格
    holdings : [N, T]   holdings h_0..h_{T-1}; h_{-1} = 0. 每条路径每天的目标持仓
    fee_rate : one-way proportional fee (e.g. 5e-4 for 5 bps).
    premium  : common option premium received (scalar).
    K        : strike (scalar).
    """
    S = np.asarray(S, dtype=np.float64)
    holdings = np.asarray(holdings, dtype=np.float64)
    n = holdings.shape[0] #路径数量

    #计算每天交易的股票数量
    h = _holdings_with_zero(S, holdings)          # [N, T+1], h[:,0] = h_{-1} = 0
    trades = np.abs(np.diff(h, axis=1))           # [N, T], trades[:,t] = |h_t - h_{t-1}| #计算每天的交易股数

    hedge_gain = np.sum(holdings * (S[:, 1:] - S[:, :-1]), axis=1)              # [N] 	计算股票对冲收益
    
    #计算交易金额及手续费
    turnover_notional = (
        np.sum(S[:, :-1] * trades, axis=1) + S[:, -1] * np.abs(holdings[:, -1])
    )
    turnover_shares = np.sum(trades, axis=1) + np.abs(holdings[:, -1])
    cost = fee_rate * turnover_notional
    
    #计算期权赔付、P&L、Loss
    payoff = np.maximum(S[:, -1] - K, 0.0)
    pnl = premium + hedge_gain - payoff - cost
    loss = -pnl / S[:, 0]

    return {
        "pnl": pnl,
        "loss": loss,
        "hedge_gain": hedge_gain,
        "cost": cost,
        "payoff": payoff,
        "turnover_shares": turnover_shares,
        "turnover_notional": turnover_notional,
        "trades": trades,          # per-day traded shares (opening + rebalancing)
    }


'''
每条模拟路径包含 20 天历史数据和 30 天对冲期，共 51 个价格点。
数组索引	用途	数量
0–19	对冲前的历史价格	20
20–49	每日持仓决策时的价格	30
50	到期结算价格	1
'''

#从完整价格路径提取对冲期间数据
def ledger_from_paths(prices, holdings, fee_rate, premium, K):
    """Full-path wrapper: extract hedging-period prices S = prices[:, 20:51]."""
    return ledger_numpy(prices[:, 20:51], holdings, fee_rate, premium, K)

#PyTorch 版本，用于神经网络训练
#PyTorch 支持自动求导（Autograd），可以用于神经网络的反向传播
def pnl_torch(S, holdings, fee_rate, premium, K):
    """Differentiable batch P&L (PyTorch).

    Returns (loss, pnl) as [N] tensors.  `holdings` must carry a computation
    graph (produced by a policy); `S`, `premium`, `fee_rate`, `K` are constants.
    """
    n = holdings.shape[0]
    h = torch.cat(
        [torch.zeros(n, 1, dtype=holdings.dtype, device=holdings.device), holdings],
        dim=1,
    )                                             # [N, T+1], h[:,0] = h_{-1} = 0
    trades = (h[:, 1:] - h[:, :-1]).abs()         # [N, T]
    hedge_gain = (holdings * (S[:, 1:] - S[:, :-1])).sum(dim=1)
    turnover_notional = (S[:, :-1] * trades).sum(dim=1) + S[:, -1] * holdings[:, -1].abs()
    cost = fee_rate * turnover_notional
    payoff = torch.clamp(S[:, -1] - K, min=0.0)
    pnl = premium + hedge_gain - payoff - cost
    loss = -pnl / S[:, 0]
    return loss, pnl

    #返回一个包含两个 Tensor 的 Tuple
    #loss.backward() 会自动应用 Chain Rule（链式法则），沿着计算图反向求导。