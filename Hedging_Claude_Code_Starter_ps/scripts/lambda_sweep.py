"""建议②的 λ 诊断：冻结 B，只缩放残差 h_t = clip(Δ + λ·u(o_t), 0, 1)。 加一个residual scaling factor

不改权重、不重训。扫 λ 在 30% 测试集上算 0/5 bps 的 CVaR。
"""

'''
RQ2（B8）—— Model B 在波动率发生变化后的表现及原因分析，也是教授建议的 λ 诊断实验。
先回忆一下你原来的 Model B。
\[
\boxed{h_t=\operatorname{clip}(\Delta_t+u_\theta(o_t),0,1)}
\]

假如神经网络在 20% 波动率环境下学习出来的调整量，到了 30% 波动率环境下调整过头了，那么减少神经网络的调整幅度，会不会反而表现得更好？

因此引入一个新的参数 \(\lambda\)。
\[
\boxed{
h_t=\operatorname{clip}
\left(\Delta_t+\lambda u_\theta(o_t),0,1\right)
}
\]
'''

import csv, json, time
import numpy as np
import torch
from hedging import market, accounting, risk, policies, train

FEES = [0, 5]
LAMBDAS = [0.0, 0.25, 0.5, 0.75, 1.0] #控制神经网络调整量的使用比例。这种依次尝试多个参数取值
SEED = 100  # 与之前 λ 诊断用的同一个冻结 B


def load_test():
    t = np.load("data/simulated/gbm/test_30pct.npz")
    return t["prices"], market.log_returns(t["prices"])


def load_model(model_type, seed):
    ckpt = torch.load(f"runs/formal/checkpoints/{model_type}_seed{seed}_best.pt",
                      map_location="cpu")
    m = policies.make_model(model_type)
    m.load_state_dict(ckpt["model_state"])
    m.eval()
    return m


def rollout_lambda(prices, returns, fee_bps, model, fs, K, lam): #加了residual scale factor
    mean, std, std_idxs = fs["mean"], fs["std"], fs["standardized_idxs"]
    N = prices.shape[0]
    prev = np.zeros(N)
    holdings = []
    with torch.no_grad():
        for t in range(30):
            raw5 = market.features_at(returns, prices, t, K, fee_bps)
            raw5_std = train.standardize_features(raw5, mean, std, std_idxs)
            feat = torch.from_numpy(raw5_std).float()
            x6 = torch.cat([feat[:, :2], torch.from_numpy(prev).float().unsqueeze(1), feat[:, 2:]], dim=1)
            raw_delta = torch.from_numpy(raw5[:, 4]).float()
            adj = model.forward(x6)               # 原始残差 u（未缩放）
            h = torch.clamp(raw_delta + lam * adj, 0.0, 1.0).numpy()
            holdings.append(h)
            prev = h
    return np.stack(holdings, axis=1)


def main():
    t0 = time.time()
    prices, returns = load_test()
    fs = train.load_feature_stats("data/simulated/gbm/feature_stats.npz")
    premium = train.common_premium()
    K = 100.0
    model = load_model("B", SEED)

    rows = []
    for lam in LAMBDAS:
        for fee in FEES:
            H = rollout_lambda(prices, returns, fee, model, fs, K, lam)
            r = accounting.ledger_numpy(prices[:, 20:51], H, fee / 10000.0, premium, K)
            cvar = float(risk.empirical_cvar(r["loss"]))
            rows.append({"seed": SEED, "lambda": lam, "fee_bps": fee, "cvar": cvar})
            print(f"lambda={lam:<4} fee={fee}bps  cvar={cvar:.5f}  ({time.time()-t0:.0f}s)", flush=True)

    with open("runs/formal/lambda_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "lambda", "fee_bps", "cvar"])
        w.writeheader()
        w.writerows(rows)
    print(f"saved runs/formal/lambda_sweep.csv ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
