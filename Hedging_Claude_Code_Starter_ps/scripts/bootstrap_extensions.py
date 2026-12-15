"""Paired bootstrap for the extension comparisons (2000 resamples).

For each holdout set and fee rate, resample path indices with replacement;
all strategies and all 5 seeds use the SAME resampled indices.  CVaR is
computed per strategy, then differences; learned-vs-learned differences are
averaged over the 5 seeds.  Reports 95% percentile interval.
"""
import csv
import numpy as np

from hedging import risk

N_BOOT = 2000
BOOT_SEED = 0
FEES = [0, 1, 5, 10]
SEEDS = [100, 101, 102, 103, 104]


def load_per_path(set_name):
    return np.load(f"runs/formal/extensions_per_path_{set_name}.npz")


def cvar_on(loss, idx):
    return risk.empirical_cvar(loss[idx], alpha=0.95)


def boot_two(a, b, n, rng):
    """a, b: [N] arrays -> bootstrap distribution of CVaR(a)-CVaR(b)."""
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        out[i] = cvar_on(a, idx) - cvar_on(b, idx)
    return out


def boot_two_multiseed(a_list, b_list, n, rng):
    """a_list, b_list: 5 seed arrays -> mean over seeds of per-seed CVaR diff."""
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        d = 0.0
        for a, b in zip(a_list, b_list):
            d += cvar_on(a, idx) - cvar_on(b, idx)
        out[i] = d / len(a_list)
    return out


def summary(diffs):
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    rows = []
    for set_name in ["30pct", "20pct"]:
        pp = load_per_path(set_name)
        n = pp["path_id"].shape[0]
        for fee in FEES:
            f = f"_fee{fee}_loss"
            bshv = pp[f"BSHV{f}"]
            ext = pp[f"ext{f}"]
            b_list = [pp[f"B_seed{s}{f}"] for s in SEEDS]
            bs_list = [pp[f"B_scale_seed{s}{f}"] for s in SEEDS]
            bm_list = [pp[f"B_mix_seed{s}{f}"] for s in SEEDS]

            rng = np.random.default_rng(BOOT_SEED)

            # B_scale - B (multiseed)
            d = boot_two_multiseed(bs_list, b_list, n, rng)
            m, lo, hi = summary(d)
            rows.append({"set": set_name, "fee_bps": fee, "comparison": "B_scale-B",
                         "mean_diff": m, "ci_lo": lo, "ci_hi": hi})

            # B_mix - B (multiseed)
            d = boot_two_multiseed(bm_list, b_list, n, rng)
            m, lo, hi = summary(d)
            rows.append({"set": set_name, "fee_bps": fee, "comparison": "B_mix-B",
                         "mean_diff": m, "ci_lo": lo, "ci_hi": hi})

            # B_mix - BSHV (multiseed vs single)
            # 先每种子差、再平均
            d = np.empty(N_BOOT)
            for i in range(N_BOOT):
                idx = rng.integers(0, n, n)
                dd = 0.0
                for bm in bm_list:
                    dd += cvar_on(bm, idx) - cvar_on(bshv, idx)
                d[i] = dd / len(bm_list)
            m, lo, hi = summary(d)
            rows.append({"set": set_name, "fee_bps": fee, "comparison": "B_mix-BSHV",
                         "mean_diff": m, "ci_lo": lo, "ci_hi": hi})

            # ext - BSHV (single vs single)
            d = boot_two(ext, bshv, n, rng)
            m, lo, hi = summary(d)
            rows.append({"set": set_name, "fee_bps": fee, "comparison": "ext-BSHV",
                         "mean_diff": m, "ci_lo": lo, "ci_hi": hi})

            print(f"[{set_name} fee={fee}] B_scale-B={rows[-4]['mean_diff']:+.6f} "
                  f"B_mix-B={rows[-3]['mean_diff']:+.6f} "
                  f"B_mix-BSHV={rows[-2]['mean_diff']:+.6f} "
                  f"ext-BSHV={rows[-1]['mean_diff']:+.6f}", flush=True)

    with open("runs/formal/extensions_bootstrap.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["set", "fee_bps", "comparison",
                                          "mean_diff", "ci_lo", "ci_hi"])
        w.writeheader()
        w.writerows(rows)
    print("saved runs/formal/extensions_bootstrap.csv")


if __name__ == "__main__":
    main()
