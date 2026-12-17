"""B8: RQ2 — frozen strategies on the 30% test set, four fee rates."""

#也就是模型在波动率发生变化后的泛化能力测试。
'''
整个文件最重要的是三个知识点：
- Frozen Rollout（冻结模型进行模拟对冲）
- Performance Evaluation（计算对冲表现）
- Paired Bootstrap（成对自助抽样，判断策略之间的差异是否具有统计显著性）

'''

import csv
import json
import time

import numpy as np
import torch

from hedging import market, accounting, risk, policies, train

FEES = train.FEES_BPS          # [0, 1, 5, 10]
SEEDS = [100, 101, 102, 103, 104] #五个 seed 对应五个已经训练好的模型，测试路径仍然是相同的那 20,000 条。
LEARNED = ["A", "B", "C", "D", "E"] 
N_BOOT = 2000 #表示每次进行统计比较时，重复 Bootstrap 抽样 2,000 次
BOOT_SEED = 0


def load_test():
    t = np.load("data/simulated/gbm/test_30pct.npz")
    return t["prices"], market.log_returns(t["prices"]), t["path_id"]


def load_band_widths(): #抽取对应的手续费的最佳bands
    q = json.load(open("runs/tuning/qstar.json"))
    return {int(k): float(v) for k, v in q["band_width"].items()}


def load_model(model_type, seed):
    ckpt = torch.load(f"runs/formal/checkpoints/{model_type}_seed{seed}_best.pt",
                      map_location="cpu")
    m = policies.make_model(model_type)
    m.load_state_dict(ckpt["model_state"])
    m.eval()
    return m


def rollout_holdings(prices, returns, fee_bps, model, fs, K):
    """Frozen rollout, return holdings [N, 30] (numpy)."""
    mean, std, std_idxs = fs["mean"], fs["std"], fs["standardized_idxs"]
    N = prices.shape[0]
    prev = np.zeros(N)
    holdings = []
    use_ret = isinstance(model, (policies.ReturnWindowMLP, policies.GRUResidual))
    is_ablation = getattr(model, "model_type", None) in ("B_noHV", "B_ablation")
    with torch.no_grad():
        for t in range(30):
            raw5 = market.features_at(returns, prices, t, K, fee_bps)
            raw5_std = train.standardize_features(raw5, mean, std, std_idxs)
            feat = torch.from_numpy(raw5_std).float()
            x6 = torch.cat([feat[:, :2], torch.from_numpy(prev).float().unsqueeze(1), feat[:, 2:]], dim=1)
            raw_delta = torch.from_numpy(raw5[:, 4]).float()
            ret_w = torch.from_numpy(returns[:, t:t+20]).float() if use_ret else None
            x_input = policies.drop_hv(x6) if is_ablation else x6
            h = model.act(x_input, raw_delta=raw_delta, return_window=ret_w).numpy()
            holdings.append(h)
            prev = h
    return np.stack(holdings, axis=1)


def classical_holdings(prices, returns, fee_bps, strategy, band_w, K):
    """BS-HV or no-transaction band holdings [N, 30] (numpy)."""
    N = prices.shape[0]
    prev = np.zeros(N)
    holdings = []
    for t in range(30):
        raw5 = market.features_at(returns, prices, t, K, fee_bps)
        delta = raw5[:, 4]
        if strategy == "BSHV":
            h = delta
        else:
            h = policies.no_transaction_band_holding(delta, prev, band_w)
        holdings.append(h)
        prev = h
    return np.stack(holdings, axis=1)


def ledger_from_holdings(prices, H, fee_bps, premium, K):
    return accounting.ledger_numpy(prices[:, 20:51], H, fee_bps / 10000.0, premium, K)


def metrics(loss, pnl, cost, to_shares, to_notional): #计算五个评价指标
    return {
        "cvar": float(risk.empirical_cvar(loss)),
        "mean_pnl": float(np.mean(pnl)),
        "mean_cost": float(np.mean(cost)),
        "mean_turnover_shares": float(np.mean(to_shares)), #交易股数
        "mean_turnover_notional": float(np.mean(to_notional)),# 交易金额
    }


'''
7.1 为什么需要 Bootstrap？
假设我们运行完实验，得到以下结果。
策略	CVaR
Band	0.0300
Model B	0.0280


那么差值为：
\[
D=0.0280-0.0300=-0.0020
\]
看起来 Model B 更好。

但是教授或审稿人可能会问：
如果换另外 20,000 条测试路径，Model B 还会比 Band 更好吗？这次的差异会不会只是随机模拟产生的误差？

这就是 Bootstrap 需要解决的问题。

它通过对已有测试路径重复进行有放回抽样，估计统计量的抽样不确定性。
'''

def paired_bootstrap_cvar_diff(loss_s, loss_band, n_boot=N_BOOT, seed=BOOT_SEED, alpha=0.95):
    rng = np.random.default_rng(seed)
    N = len(loss_s)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, N, N)
        diffs[i] = risk.empirical_cvar(loss_s[idx], alpha) - risk.empirical_cvar(loss_band[idx], alpha)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(diffs.mean()), float(lo), float(hi)


def main():
    t0 = time.time()
    prices, returns, path_id = load_test()
    fs = train.load_feature_stats("data/simulated/gbm/feature_stats.npz")
    premium = train.common_premium()
    K = 100.0
    band_w = load_band_widths()

    rows = []
    ci_rows = []
    per_path = {"path_id": path_id}

    # 经典基准（无种子，确定性）
    for strat in ["BSHV", "band"]:
        for fee in FEES:
            H = classical_holdings(prices, returns, fee, strat, band_w[fee], K)
            r = ledger_from_holdings(prices, H, fee, premium, K)
            m = metrics(r["loss"], r["pnl"], r["cost"], r["turnover_shares"], r["turnover_notional"])
            rows.append({"strategy": strat, "seed": "classical", "fee_bps": fee, **m})
            per_path[f"{strat}_fee{fee}_loss"] = r["loss"]
            if strat == "band":
                per_path[f"band_fee{fee}_loss"] = r["loss"]
            print(f"[{strat} fee={fee:>2}] cvar={m['cvar']:.6f} pnl={m['mean_pnl']:.4f} ({time.time()-t0:.0f}s)", flush=True)

    # 学习模型（5 种子）
    for model_type in LEARNED:
        for seed in SEEDS:
            model = load_model(model_type, seed)
            for fee in FEES:
                H = rollout_holdings(prices, returns, fee, model, fs, K)
                r = ledger_from_holdings(prices, H, fee, premium, K)
                m = metrics(r["loss"], r["pnl"], r["cost"], r["turnover_shares"], r["turnover_notional"])
                rows.append({"strategy": model_type, "seed": seed, "fee_bps": fee, **m})
                per_path[f"{model_type}_seed{seed}_fee{fee}_loss"] = r["loss"]
                # bootstrap vs band
                band_loss = per_path[f"band_fee{fee}_loss"]
                d, lo, hi = paired_bootstrap_cvar_diff(r["loss"], band_loss)
                ci_rows.append({"strategy": model_type, "seed": seed, "fee_bps": fee,
                                "d_cvar_vs_band": d, "ci_lo": lo, "ci_hi": hi})
            print(f"[{model_type} seed {seed}] done ({time.time()-t0:.0f}s)", flush=True)

    # 写 CSV
    fieldnames = ["strategy", "seed", "fee_bps", "cvar", "mean_pnl", "mean_cost",
                  "mean_turnover_shares", "mean_turnover_notional"]
    with open("runs/formal/rq2_by_fee.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    ci_fields = ["strategy", "seed", "fee_bps", "d_cvar_vs_band", "ci_lo", "ci_hi"]
    with open("runs/formal/rq2_paired_ci.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ci_fields)
        w.writeheader()
        w.writerows(ci_rows)

    np.savez("runs/formal/rq2_per_path.npz", **per_path)
    print(f"saved rq2_by_fee.csv, rq2_paired_ci.csv, rq2_per_path.npz ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
