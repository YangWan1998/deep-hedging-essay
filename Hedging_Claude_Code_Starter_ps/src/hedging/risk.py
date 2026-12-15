"""Risk measures: empirical CVaR and the trainable CVaR objective."""
from __future__ import annotations

'''
risk.py 接手的时候，30 天的对冲过程已经结束了。

它不需要知道股票每天涨了多少，也不需要知道 MLP 每天做了什么决策。

它只关心最终每条路径亏了多少钱。
'''

import numpy as np
import torch

#算CVar
def empirical_cvar(losses, alpha=0.95):
    """Empirical CVaR of the loss array (full-sample tail mean).

    CVaR_alpha(L) is the mean of the worst (1-alpha) fraction of losses.
    A fractional tail is handled by the standard split-weight formula.
    """
    losses = np.sort(np.asarray(losses, dtype=np.float64))[::-1]   # descending
    n = losses.size
    a = (1.0 - alpha) * n
    k = int(np.floor(a)) #完整取多少条路径
    frac = a - k
    total = losses[:k].sum()
    if frac > 0.0 and k < n:
        total += frac * losses[k]
    return total / a

# 算每个batch的loss J
def cvar_objective(losses, w, alpha=0.95):
    """Rockafellar-Uryasev CVaR objective for one fee rate (NumPy).

    J = w + (1 / ((1-alpha) * B)) * sum_j max(L_j - w, 0).
    """
    losses = np.asarray(losses, dtype=np.float64)
    B = losses.size
    return w + (1.0 / ((1.0 - alpha) * B)) * np.maximum(losses - w, 0.0).sum()

def cvar_objective_torch(losses, w, alpha=0.95):
    """Trainable CVaR objective (PyTorch), differentiable in losses and w."""
    B = losses.numel()
    return w + (1.0 / ((1.0 - alpha) * B)) * torch.clamp(losses - w, min=0.0).sum()

#demeaned Cvar is for RQ2
'''
这个问题和你之前确定的 RQ2 有很大的关系。

你的实验是：
- 训练时真实波动率为 20%。
- 测试时真实波动率为 30%。
- 比较不同策略的对冲表现。
- 考虑不同比例的交易手续费。
'''

def demeaned_cvar(losses, alpha=0.95):
    """CVaR of the demeaned loss (a diagnostic used in RQ2)."""
    losses = np.asarray(losses, dtype=np.float64)
    return empirical_cvar(losses - losses.mean(), alpha)
