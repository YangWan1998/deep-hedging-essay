"""B−A 配对 bootstrap（补做 RQ2 核心比较的区间）。

从 rq2_per_path.npz 的逐路径 loss 直接计算，无需重训。
- 逐 seed：5 seed × 4 fee = 20 个区间（每个 seed 各自 vs 共同 path 重抽）。
- 五种子平均差值：4 fee 个区间（每次对 5 个 seed 用同一组 path_id，逐 seed 求差再平均）。
"""
import csv
import numpy as np

from hedging import risk

N_BOOT = 2000
BOOT_SEED = 0
FEES = [0, 1, 5, 10]
SEEDS = [100, 101, 102, 103, 104]


def cvar(loss, idx):
    return risk.empirical_cvar(loss[idx], alpha=0.95)


def boot_single(a, b, n, rng):
    """CVaR(a) - CVaR(b)，单个 seed，2000 次重抽。"""
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        out[i] = cvar(a, idx) - cvar(b, idx)
    return out


def boot_mean(a_list, b_list, n, rng):
    """逐 seed 求差再平均（5 个 seed 用同一组 path_id）。"""
    out = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        d = 0.0
        for a, b in zip(a_list, b_list):
            d += cvar(a, idx) - cvar(b, idx)
        out[i] = d / len(a_list)
    return out


def summary(d):
    return float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main():
    pp = np.load("runs/formal/rq2_per_path.npz")
    n = pp["path_id"].shape[0]
    rows = []

    for fee in FEES:
        f = f"_fee{fee}_loss"
        a_list = [pp[f"A_seed{s}{f}"] for s in SEEDS]
        b_list = [pp[f"B_seed{s}{f}"] for s in SEEDS]

        # 逐 seed
        rng = np.random.default_rng(BOOT_SEED)
        for s, a, b in zip(SEEDS, a_list, b_list):
            m, lo, hi = summary(boot_single(b, a, n, rng))
            rows.append({"type": "per_seed", "seed": s, "fee_bps": fee,
                         "mean_diff": m, "ci_lo": lo, "ci_hi": hi})
            print(f"[per_seed fee={fee} seed={s}] B-A={m:+.6f} [{lo:+.6f}, {hi:+.6f}]", flush=True)

        # 五种子平均
        rng = np.random.default_rng(BOOT_SEED)
        m, lo, hi = summary(boot_mean(b_list, a_list, n, rng))
        rows.append({"type": "mean", "seed": "mean", "fee_bps": fee,
                     "mean_diff": m, "ci_lo": lo, "ci_hi": hi})
        print(f"[mean fee={fee}] B-A={m:+.6f} [{lo:+.6f}, {hi:+.6f}]", flush=True)

    with open("runs/formal/rq2_ba_bootstrap.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["type", "seed", "fee_bps", "mean_diff", "ci_lo", "ci_hi"])
        w.writeheader()
        w.writerows(rows)
    print("saved runs/formal/rq2_ba_bootstrap.csv")


if __name__ == "__main__":
    main()
