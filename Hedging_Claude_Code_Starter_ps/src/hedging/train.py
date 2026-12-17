"""Training loop: 30-day rollout, CVaR objective, gradient updates.

One batch = a set of complete paths at ONE fee rate.  The policy runs through
all 30 decision days (feeding its own previous holding back as an input), then
the terminal losses are turned into the Rockafellar-Uryasev CVaR objective for
that fee rate's trainable threshold w_c, and a single backward pass updates the
shared policy parameters and that threshold.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import market, accounting, risk, policies

FEES_BPS = [0, 1, 5, 10]   # fixed order; w_c[fee_idx] corresponds to FEES_BPS[fee_idx] 设定费率

# 算每天的delta
def common_premium(S0=100.0, K=100.0, sigma=0.20):
    """The single reference premium shared by all strategies (20% BS)."""
    return float(market.bs_call_price(S0, K, market.tau_years(0), sigma))

#这里传进去的字符串就是 path。函数顺着这个地址打开文件，读出各特征的均值、标准差，以及哪些列需要标准化。
def load_feature_stats(path):
    z = np.load(path)
    return {
        "mean": z["mean"],
        "std": z["std"],
        "standardized_idxs": z["standardized_idxs"],
    }


def standardize_features(raw5, mean, std, std_idxs):
    out = raw5.copy()
    for idx in std_idxs:
        out[:, idx] = (out[:, idx] - mean[idx]) / std[idx]
    return out

#给每档费率一个可学习的 \(w\)
#把这个张量变成可学习参数。后面把它放进优化器，训练时就可以根据梯度调整它的值。
#w_c = make_w_c([0, 1, 5, 10] 然后 w_c[0]=init
def make_w_c(fees_bps, init=0.0):
    """One trainable CVaR threshold per fee rate."""
    return nn.ParameterList([nn.Parameter(torch.tensor(float(init))) for _ in fees_bps])


#给定一批已经生成的股价路径，让当前策略沿着每条路径实际做一遍对冲，算出对应的loss & pnl，rollout() 每次处理一个 batch，带着这批路径一起走完 30 个交易日
# prices 为 GMB生成的每条路径长51
#returns 为 每天的对数收益率
#代表当前这个 batch 使用手续费
#model A-E 里面选一个NN模型来用里面的参数算


def rollout(prices, returns, fee_bps, model, feature_stats, K=100.0, S0=100.0, premium=None):
    """Run one batch through all 30 decision days.

    Returns per-path loss and pnl as differentiable tensors.  The previous
    holding is fed back into the next day's input WITHOUT detaching, so the
    gradient flows through all 30 decisions and the terminal loss.
    """
    B = prices.shape[0]
    mean = feature_stats["mean"]
    std = feature_stats["std"]
    std_idxs = feature_stats["standardized_idxs"]
    fee_rate = fee_bps / 10000.0
    if premium is None:
        premium = common_premium(S0, K)
    premium = float(premium)

    prices_t = torch.from_numpy(prices).float()
    returns_t = torch.from_numpy(returns).float()

    use_return_window = isinstance(model, (policies.ReturnWindowMLP, policies.GRUResidual))
    is_ablation = getattr(model, "model_type", None) in ("B_noHV", "B_ablation")
    is_bscale = getattr(model, "model_type", None) == "B_scale"

    prev_holding = torch.zeros(B) #	上一天的持仓	作为今天的神经网络输入
    holdings = [] #	从第 0 天开始的所有持仓	最后统一计算收益和手续费

    #rollout 的签名里确实只有 prices, returns, fee_bps, model, feature_stats, K, S0, premium——没有"features"这个参数。因为：
    #5 个市场特征是从 prices + returns + K + fee_bps + t 现算出来的，不需要提前算好传进来。
    for t in range(30):
        raw5 = (market.features_at_bscale(returns, prices, t, K, fee_bps) if is_bscale #加了个b_scale的补丁
                else market.features_at(returns, prices, t, K, fee_bps))
        raw5_std = standardize_features(raw5, mean, std, std_idxs)
        feat = torch.from_numpy(raw5_std).float()
        raw_delta = torch.from_numpy(raw5[:, 4]).float()
        if is_bscale:
            gap = prev_holding - raw_delta
            x6 = torch.cat([feat[:, :2], gap.unsqueeze(1), feat[:, 2:]], dim=1)
        else:
            x6 = torch.cat([feat[:, :2], prev_holding.unsqueeze(1), feat[:, 2:]], dim=1)
        ret_window = returns_t[:, t:t + 20] if use_return_window else None
        x_input = policies.drop_hv(x6) if is_ablation else x6


        #神经网络终于开始工作了
        h_t = model.act(x_input, raw_delta=raw_delta, return_window=ret_window)
        holdings.append(h_t)
        prev_holding = h_t   # keep the graph: no detach

    holdings = torch.stack(holdings, dim=1)          # [B, 30]
    S = prices_t[:, 20:51]                            # [B, 31] S_0..S_30
    loss, pnl = accounting.pnl_torch(S, holdings, fee_rate, premium, K)
    return loss, pnl


def train_one_batch(model, w_c, optimizer, batch_prices, batch_returns,
                    fee_bps, fee_idx, feature_stats, K, premium, clip=1.0):
    
    #参数（θ / w_c）	网络权重、阈值（模型本身）	✅ 保留，连续更新
    #梯度（.grad）	"每个参数该往哪个方向改多少"的临时计算量	❌ 每个 batch 开始前要清空
    optimizer.zero_grad()
    loss, pnl = rollout(batch_prices, batch_returns, fee_bps, model, feature_stats,
                        K=K, premium=premium)
    objective = risk.cvar_objective_torch(loss, w_c[fee_idx], alpha=0.95) #算batch 对应的 w_c的cvar
    objective.backward() #沿 30 天的计算过程反传，算出梯度
    grad_norm = torch.nn.utils.clip_grad_norm_(
        list(model.parameters()) + list(w_c), clip
    )
    optimizer.step()
    return {
        "objective": float(objective.detach()), #这 16 条路径共同算出的 CVaR 训练目标，刚才就是对它调用了 backward()
        "grad_norm": float(grad_norm),
        "loss": loss.detach().cpu().numpy(), #每条路径各自的期末亏损。
        "pnl": pnl.detach().cpu().numpy(),
    }


def train_epoch(model, w_c, optimizer, prices, returns, fees_bps, batch_size,
                feature_stats, K, premium, rng, clip=1.0, epoch=1):
    N = prices.shape[0]
    perm = rng.permutation(N)
    n_batches = (N + batch_size - 1) // batch_size
    log = []
    for b in range(n_batches):
        start = b * batch_size
        end = min(start + batch_size, N)
        ids = perm[start:end]
        # rotate the starting fee each epoch so the extra (partial) batch
        # cycles among the four rates when batch_size does not divide N evenly
        fee_idx = (b + (epoch - 1)) % len(fees_bps)
        fee_bps = fees_bps[fee_idx]
        r = train_one_batch(model, w_c, optimizer, prices[ids], returns[ids],
                            fee_bps, fee_idx, feature_stats, K, premium, clip)
        log.append({"batch": b, "fee_bps": fee_bps, "paths": len(ids), **r})
    return log




def pretrain_c_epoch(model, optimizer, prices, returns, fees_bps, batch_size,
                     feature_stats, K, rng, clip=1.0):
    """One epoch of C's BS-imitation (supervised MSE to the BS-HV delta).

    The previous holding is taken from the BS demonstration trajectory (zero on
    the first day, then the previous day's BS delta); the target is the current
    day's BS delta.  This is a plain regression, not a recurrent rollout.
    """
    N = prices.shape[0]
    perm = rng.permutation(N)
    n_batches = (N + batch_size - 1) // batch_size
    mean = feature_stats["mean"]
    std = feature_stats["std"]
    std_idxs = feature_stats["standardized_idxs"]

    for b in range(n_batches):
        start = b * batch_size
        end = min(start + batch_size, N)
        ids = perm[start:end]
        bp = prices[ids]
        br = returns[ids]
        fee_bps = fees_bps[b % len(fees_bps)]

        optimizer.zero_grad()
        B = len(ids)
        prev_bs_delta = np.zeros(B)          # demo h_{-1} = 0
        day_loss = 0.0
        for t in range(30):
            raw5 = market.features_at(br, bp, t, K, fee_bps)
            raw5_std = standardize_features(raw5, mean, std, std_idxs)
            feat = torch.from_numpy(raw5_std).float()
            x6 = torch.cat([
                feat[:, :2],
                torch.from_numpy(prev_bs_delta).float().unsqueeze(1),
                feat[:, 2:],
            ], dim=1)
            bs_delta = torch.from_numpy(raw5[:, 4]).float()      # target
            pred = model.forward(x6)                            # raw output
            day_loss = day_loss + ((pred - bs_delta) ** 2).mean()
            prev_bs_delta = raw5[:, 4]                          # demo: today's delta -> tomorrow's input
        loss = day_loss / 30.0
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

def save_checkpoint(path, model, w_c, optimizer, meta):
    torch.save({
        "model_state": model.state_dict(),
        "w_c": [w.detach().clone() for w in w_c],
        "optimizer_state": optimizer.state_dict(),
        "meta": meta,
    }, path)


def load_checkpoint(path, model, w_c, optimizer):
    ckpt = torch.load(path)
    model.load_state_dict(ckpt["model_state"])
    for i, w in enumerate(w_c):
        w.data.copy_(ckpt["w_c"][i])
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer_state"])
    return ckpt["meta"]
