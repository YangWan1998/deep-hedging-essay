"""B9: RQ3 — sensitivity to volatility estimation and history.

A. Initial-HV grouping (rq3_bins.csv): 7 strategies x 4 fees x 3 bins.
B. B-D and D-E differences (rq3_bd_de.csv), overall + by bin, paired bootstrap.
C. Explicit-HV ablation B_noHV vs B (rq3_ablation.csv).
D. Paired-history test A/B/BS-HV at 5 bps (rq3_history_pairs.csv).
"""
import csv
import time

import numpy as np
import torch

from hedging import market, accounting, risk, policies, train

FEES = [0, 1, 5, 10]
SEEDS = [100, 101, 102, 103, 104]
K = 100.0
PREMIUM = train.common_premium()
N_BOOT = 2000
BOOT_SEED = 0
BIN_EDGES = [("low", None, 0.25), ("mid", 0.25, 0.35), ("high", 0.35, None)]


def load_test():
    t = np.load("data/simulated/gbm/test_30pct.npz")
    return t["prices"], market.log_returns(t["prices"]), t["path_id"]


def hv0(returns):
    return market.rolling_hv(returns, 0)


def bin_of(h):
    if h < 0.25:
        return "low"
    if h <= 0.35:
        return "mid"
    return "high"


def load_model(model_type, seed):
    ckpt = torch.load(f"runs/formal/checkpoints/{model_type}_seed{seed}_best.pt",
                      map_location="cpu")
    m = policies.make_model(model_type)
    m.load_state_dict(ckpt["model_state"])
    m.eval()
    return m


def learned_holdings(prices, returns, fee_bps, model, fs):
    mean, std, std_idxs = fs["mean"], fs["std"], fs["standardized_idxs"]
    N = prices.shape[0]
    prev = np.zeros(N)
    holdings = []
    is_ablation = getattr(model, "model_type", None) in ("B_noHV", "B_ablation")
    with torch.no_grad():
        for t in range(30):
            raw5 = market.features_at(returns, prices, t, K, fee_bps)
            raw5_std = train.standardize_features(raw5, mean, std, std_idxs)
            feat = torch.from_numpy(raw5_std).float()
            x6 = torch.cat([feat[:, :2], torch.from_numpy(prev).float().unsqueeze(1), feat[:, 2:]], dim=1)
            raw_delta = torch.from_numpy(raw5[:, 4]).float()
            x_input = policies.drop_hv(x6) if is_ablation else x6
            h = model.act(x_input, raw_delta=raw_delta).numpy()
            holdings.append(h)
            prev = h
    return np.stack(holdings, axis=1)


def bshv_holdings(returns, prices, fee_bps):
    N = prices.shape[0]
    H = []
    for t in range(30):
        raw5 = market.features_at(returns, prices, t, K, fee_bps)
        H.append(raw5[:, 4])
    return np.stack(H, axis=1)


def ledger(prices, H, fee_bps):
    return accounting.ledger_numpy(prices[:, 20:51], H, fee_bps / 10000.0, PREMIUM, K)


def loss_of(prices, returns, fee_bps, model, fs):
    return ledger(prices, learned_holdings(prices, returns, fee_bps, model, fs), fee_bps)["loss"]


def boot_cvar_diff(a_list, b_list, idx_pool, n_boot=N_BOOT, seed=BOOT_SEED):
    """CVaR(a)-CVaR(b), per-seed diff then mean over seeds."""
    rng = np.random.default_rng(seed)
    m = len(idx_pool)
    out = np.empty(n_boot)
    for i in range(n_boot):
        ridx = idx_pool[rng.integers(0, m, m)]
        d = 0.0
        for a, b in zip(a_list, b_list):
            d += risk.empirical_cvar(a[ridx]) - risk.empirical_cvar(b[ridx])
        out[i] = d / len(a_list)
    return float(out.mean()), float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    t0 = time.time()
    prices, returns, path_id = load_test()
    rq2 = np.load("runs/formal/rq2_per_path.npz")
    fs = train.load_feature_stats("data/simulated/gbm/feature_stats.npz")

    hv = hv0(returns)
    bins = np.array([bin_of(h) for h in hv])
    bin_counts = {b: int((bins == b).sum()) for b in ["low", "mid", "high"]}
    print(f"HV_0 分组样本数: {bin_counts} ({time.time()-t0:.0f}s)", flush=True)

    # ---- A. 初始 HV 分组 (rq3_bins.csv) ----
    rows = []
    classical = ["BSHV", "band"]
    learned = ["A", "B", "C", "D", "E"]
    for strat in classical:
        for fee in FEES:
            loss = rq2[f"{strat}_fee{fee}_loss"]
            for b in ["low", "mid", "high"]:
                m = loss[bins == b]
                if m.size == 0:
                    cvar = float("nan")
                else:
                    cvar = risk.empirical_cvar(m)
                rows.append({"strategy": strat, "seed": "classical", "fee_bps": fee,
                             "bin": b, "n_paths": int(m.size), "cvar": cvar})
    for strat in learned:
        for seed in SEEDS:
            for fee in FEES:
                loss = rq2[f"{strat}_seed{seed}_fee{fee}_loss"]
                for b in ["low", "mid", "high"]:
                    m = loss[bins == b]
                    cvar = risk.empirical_cvar(m) if m.size else float("nan")
                    rows.append({"strategy": strat, "seed": seed, "fee_bps": fee,
                                 "bin": b, "n_paths": int(m.size), "cvar": cvar})
    with open("runs/formal/rq3_bins.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["strategy", "seed", "fee_bps", "bin", "n_paths", "cvar"])
        w.writeheader()
        w.writerows(rows)
    print(f"A. rq3_bins.csv 完成 ({time.time()-t0:.0f}s)", flush=True)

    # ---- B. B-D / D-E 差值与 bootstrap (rq3_bd_de.csv) ----
    scopes = [("overall", np.arange(len(path_id)))]
    for b in ["low", "mid", "high"]:
        scopes.append((b, np.where(bins == b)[0]))
    bd_rows = []
    for comparison, hi_strat, lo_strat in [("D-B", "D", "B"), ("E-D", "E", "D")]:
        for fee in FEES:
            hi_list = [rq2[f"{hi_strat}_seed{s}_fee{fee}_loss"] for s in SEEDS]
            lo_list = [rq2[f"{lo_strat}_seed{s}_fee{fee}_loss"] for s in SEEDS]
            for scope_name, idx in scopes:
                if idx.size == 0:
                    continue
                m, lo, hi = boot_cvar_diff(hi_list, lo_list, idx)
                bd_rows.append({"comparison": comparison, "fee_bps": fee,
                                "scope": scope_name, "mean_diff": m,
                                "ci_lo": lo, "ci_hi": hi})
    with open("runs/formal/rq3_bd_de.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["comparison", "fee_bps", "scope", "mean_diff", "ci_lo", "ci_hi"])
        w.writeheader()
        w.writerows(bd_rows)
    print(f"B. rq3_bd_de.csv 完成 ({time.time()-t0:.0f}s)", flush=True)

    # ---- C. B_noHV 消融 (rq3_ablation.csv) ----
    bn_loss = {}
    for seed in SEEDS:
        m = load_model("B_noHV", seed)
        for fee in FEES:
            bn_loss[f"{seed}_{fee}"] = loss_of(prices, returns, fee, m, fs)
    np.savez("runs/formal/rq3_bnohv_per_path.npz", path_id=path_id,
             **{f"B_noHV_seed{seed}_fee{fee}_loss": bn_loss[f"{seed}_{fee}"]
                for seed in SEEDS for fee in FEES})
    ab_rows = []
    for fee in FEES:
        bn_list = [bn_loss[f"{s}_{fee}"] for s in SEEDS]
        b_list = [rq2[f"B_seed{s}_fee{fee}_loss"] for s in SEEDS]
        for scope_name, idx in scopes:
            if idx.size == 0:
                continue
            m, lo, hi = boot_cvar_diff(bn_list, b_list, idx)
            ab_rows.append({"comparison": "B_noHV-B", "fee_bps": fee,
                            "scope": scope_name, "mean_diff": m, "ci_lo": lo, "ci_hi": hi})
    with open("runs/formal/rq3_ablation.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["comparison", "fee_bps", "scope", "mean_diff", "ci_lo", "ci_hi"])
        w.writeheader()
        w.writerows(ab_rows)
    print(f"C. rq3_ablation.csv 完成 ({time.time()-t0:.0f}s)", flush=True)

    # ---- D. 固定未来换前史 (rq3_history_pairs.csv) ----
    pre = np.load("data/simulated/gbm/paired_prehistory_30pct.npz")["prices"]
    new_prices = np.concatenate([pre, prices[:, 21:51]], axis=1)
    new_returns = market.log_returns(new_prices)
    fee = 5
    H = {}
    # BS-HV
    l_orig = ledger(prices, bshv_holdings(returns, prices, fee), fee)["loss"]
    l_new = ledger(new_prices, bshv_holdings(new_returns, new_prices, fee), fee)["loss"]
    H["BSHV"] = {"seed": "classical", "H": float(np.mean(np.abs(l_orig - l_new)))}
    hist_rows = [{"model": "BSHV", "seed": "classical", "H": H["BSHV"]["H"]}]
    # A, B
    dA = {}
    dB = {}
    for strat in ["A", "B"]:
        for seed in SEEDS:
            m = load_model(strat, seed)
            lo_ = ledger(prices, learned_holdings(prices, returns, fee, m, fs), fee)["loss"]
            ln_ = ledger(new_prices, learned_holdings(new_prices, new_returns, fee, m, fs), fee)["loss"]
            hval = float(np.mean(np.abs(lo_ - ln_)))
            hist_rows.append({"model": strat, "seed": seed, "H": hval})
            if strat == "A":
                dA[seed] = np.abs(lo_ - ln_)
            else:
                dB[seed] = np.abs(lo_ - ln_)
    # H_B - H_A 配对 bootstrap（按共同未来 ID 重抽）
    rng = np.random.default_rng(BOOT_SEED)
    N = len(path_id)
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, N, N)
        d = 0.0
        for s in SEEDS:
            d += dB[s][idx].mean() - dA[s][idx].mean()
        out[i] = d / len(SEEDS)
    hb_ha_mean = float(out.mean())
    hb_ha_lo, hb_ha_hi = float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))
    with open("runs/formal/rq3_history_pairs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "seed", "H"])
        w.writeheader()
        w.writerows(hist_rows)
    print(f"D. rq3_history_pairs.csv 完成：H_BSHV={H['BSHV']['H']:.6f}, "
          f"H_B-H_A={hb_ha_mean:.6f} [{hb_ha_lo:.6f}, {hb_ha_hi:.6f}] ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
