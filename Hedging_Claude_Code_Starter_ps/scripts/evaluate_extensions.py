"""Extension evaluation on the two new holdout sets (30% and 20%).

Saves: extensions_holdout.csv (summary CVaR) and
       extensions_per_path_{set}.npz (per-path losses for paired bootstrap).

Strategies (all at 0/1/5/10 bps):
  classical: BSHV (20-day), band, extended-window delta (ext), 0.75-mix.
  learned:   B (original), B_scale, B_mix  (5 seeds each).
"""
import csv
import json
import time

import numpy as np
import torch

from hedging import market, accounting, risk, policies, train

FEES = [0, 1, 5, 10]
SEEDS = [100, 101, 102, 103, 104]
PREMIUM = train.common_premium()
K = 100.0
MIX_CANDIDATES = [0.0, 0.25, 0.5, 0.75, 1.0]


def load_band_widths():
    q = json.load(open("runs/tuning/qstar.json"))
    return {int(k): float(v) for k, v in q["band_width"].items()}


def delta_20(returns, prices, t):
    S = prices[:, 20 + t]
    hv = np.std(returns[:, t:t + 20], axis=1, ddof=1) * np.sqrt(252.0)
    return market.bs_call_delta(S, K, market.tau_years(t), hv)


def delta_ext(returns, prices, t):
    S = prices[:, 20 + t]
    hv = np.std(returns[:, :20 + t], axis=1, ddof=1) * np.sqrt(252.0)
    return market.bs_call_delta(S, K, market.tau_years(t), hv)


def classical_holdings(returns, prices, fee_bps, mode, band_w=None, lam=0.75):
    N = prices.shape[0]
    prev = np.zeros(N)
    holdings = []
    for t in range(30):
        d20 = delta_20(returns, prices, t)
        if mode == "BSHV":
            h = d20
        elif mode == "band":
            h = policies.no_transaction_band_holding(d20, prev, band_w)
        elif mode == "ext":
            h = delta_ext(returns, prices, t)
        elif mode == "mix":
            h = d20 + lam * (delta_ext(returns, prices, t) - d20)
        else:
            raise ValueError(mode)
        holdings.append(h)
        prev = h
    return np.stack(holdings, axis=1)


def learned_holdings(returns, prices, fee_bps, model, fs):
    mean, std, std_idxs = fs["mean"], fs["std"], fs["standardized_idxs"]
    N = prices.shape[0]
    prev = np.zeros(N)
    holdings = []
    is_bscale = getattr(model, "model_type", None) == "B_scale"
    with torch.no_grad():
        for t in range(30):
            if is_bscale:
                raw5 = market.features_at_bscale(returns, prices, t, K, fee_bps)
            else:
                raw5 = market.features_at(returns, prices, t, K, fee_bps)
            raw5_std = train.standardize_features(raw5, mean, std, std_idxs)
            feat = torch.from_numpy(raw5_std).float()
            raw_delta = torch.from_numpy(raw5[:, 4]).float()
            if is_bscale:
                gap = torch.from_numpy(prev).float() - raw_delta
                x6 = torch.cat([feat[:, :2], gap.unsqueeze(1), feat[:, 2:]], dim=1)
            else:
                x6 = torch.cat([feat[:, :2],
                                torch.from_numpy(prev).float().unsqueeze(1),
                                feat[:, 2:]], dim=1)
            h = model.act(x6, raw_delta=raw_delta).numpy()
            holdings.append(h)
            prev = h
    return np.stack(holdings, axis=1)


def ledger(prices, H, fee_bps):
    return accounting.ledger_numpy(prices[:, 20:51], H, fee_bps / 10000.0, PREMIUM, K)


def summary_of(r):
    return {
        "cvar": float(risk.empirical_cvar(r["loss"])),
        "mean_pnl": float(np.mean(r["pnl"])),
        "mean_cost": float(np.mean(r["cost"])),
        "mean_turnover_shares": float(np.mean(r["turnover_shares"])),
        "mean_turnover_notional": float(np.mean(r["turnover_notional"])),
    }


def load_model(factory, save_name, seed):
    ckpt = torch.load(f"runs/formal/checkpoints/{save_name}_seed{seed}_best.pt",
                      map_location="cpu")
    m = policies.make_model(factory)
    m.load_state_dict(ckpt["model_state"])
    m.eval()
    return m


def select_mix(val_prices, val_returns):
    scores = {}
    for lam in MIX_CANDIDATES:
        cv = []
        for fee in FEES:
            H = classical_holdings(val_returns, val_prices, fee, "mix", lam=lam)
            cv.append(summary_of(ledger(val_prices, H, fee))["cvar"])
        scores[lam] = float(np.mean(cv))
    best = min(scores, key=scores.get)
    return best, scores


def main():
    t0 = time.time()
    val = np.load("data/simulated/gbm/val_20pct.npz")["prices"]
    valr = market.log_returns(val)
    band_w = load_band_widths()

    best_lam, mix_scores = select_mix(val, valr)
    print(f"0.75 复现 argmin={best_lam}, 各比例={ {lam: round(s,6) for lam,s in mix_scores.items()} }", flush=True)
    lam = best_lam

    fs_orig = train.load_feature_stats("data/simulated/gbm/feature_stats.npz")
    fs_bs = train.load_feature_stats("data/simulated/gbm/feature_stats_bscale.npz")
    fs_mix = train.load_feature_stats("data/simulated/gbm/feature_stats_mix.npz")

    rows = []
    for set_name, fname in [("30pct", "test_30pct_holdout.npz"),
                            ("20pct", "test_20pct_holdout.npz")]:
        z = np.load(f"data/simulated/gbm/{fname}")
        prices, returns = z["prices"], market.log_returns(z["prices"])
        per_path = {"path_id": z["path_id"]}
        print(f"\n=== {set_name} holdout ({prices.shape[0]} paths) ===", flush=True)

        for mode in ["BSHV", "band", "ext", "mix"]:
            for fee in FEES:
                H = classical_holdings(returns, prices, fee, mode,
                                       band_w=band_w[fee], lam=lam)
                r = ledger(prices, H, fee)
                rows.append({"set": set_name, "strategy": mode, "seed": "classical",
                             "fee_bps": fee, **summary_of(r)})
                per_path[f"{mode}_fee{fee}_loss"] = r["loss"]
            print(f"  [{mode}] done ({time.time()-t0:.0f}s)", flush=True)

        for strategy, factory, save_name, fs in [
            ("B", "B", "B", fs_orig),
            ("B_scale", "B_scale", "B_scale", fs_bs),
            ("B_mix", "B", "B_mix", fs_mix),
        ]:
            for seed in SEEDS:
                model = load_model(factory, save_name, seed)
                for fee in FEES:
                    H = learned_holdings(returns, prices, fee, model, fs)
                    r = ledger(prices, H, fee)
                    rows.append({"set": set_name, "strategy": strategy, "seed": seed,
                                 "fee_bps": fee, **summary_of(r)})
                    per_path[f"{strategy}_seed{seed}_fee{fee}_loss"] = r["loss"]
            print(f"  [{strategy}] 5 seeds done ({time.time()-t0:.0f}s)", flush=True)

        np.savez(f"runs/formal/extensions_per_path_{set_name}.npz", **per_path)

    fields = ["set", "strategy", "seed", "fee_bps", "cvar", "mean_pnl",
              "mean_cost", "mean_turnover_shares", "mean_turnover_notional"]
    with open("runs/formal/extensions_holdout.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"\nsaved extensions_holdout.csv + per-path npz ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
