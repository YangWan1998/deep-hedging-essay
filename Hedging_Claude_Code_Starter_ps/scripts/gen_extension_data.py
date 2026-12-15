"""生成扩展实验所需的数据与标准化统计（B_scale / B_mix / 新留出集）。

- train_mix: 50,000 条，每条固定 vol ∈ {15%,20%,25%}（seed=2000）。
- feature_stats_mix.npz: B_mix 的标准化（在混合训练集上拟合）。
- feature_stats_bscale.npz: B_scale 的标准化（在原 20% 训练集上拟合）。
- test_30pct_holdout.npz: 新留出 30% 集（seed=74031，20,000 条，path_id 80000–99999）。
- test_20pct_holdout.npz: 新留出 20% 集（seed=74032，20,000 条，path_id 100000–119999）。
"""
import numpy as np
from hedging import market, train

MIX_SEED = 2000
HOLD30_SEED = 74031
HOLD20_SEED = 74032
N_TRAIN = 50000
N_TEST = 20000
VOLS = [0.15, 0.20, 0.25]
FEES = train.FEES_BPS


def gen_single(rng, n, sigma, seed, path_id0):
    prices = market.generate_gbm_prices(rng, n, sigma)
    pid = np.arange(path_id0, path_id0 + n)
    return {"prices": prices, "path_id": pid, "sigma": np.float64(sigma),
            "seed": np.int64(seed), "S0": np.float64(100.0), "mu": np.float64(0.0),
            "r": np.float64(0.0), "n_past": np.int64(20), "n_future": np.int64(30)}


def gen_mixed(n=N_TRAIN, vols=VOLS, seed=MIX_SEED):
    rng = np.random.default_rng(seed)
    vol_choices = rng.choice(vols, size=n)
    parts = []
    for v in vols:
        nv = int((vol_choices == v).sum())
        parts.append(market.generate_gbm_prices(rng, nv, v))
    prices = np.concatenate(parts, axis=0)
    perm = rng.permutation(n)
    prices, vol_choices = prices[perm], vol_choices[perm]
    counts = {v: int((vol_choices == v).sum()) for v in vols}
    return prices, vol_choices, counts


if __name__ == "__main__":
    out = "data/simulated/gbm"

    # 1) 混合波动率训练集
    mix_prices, mix_vols, mix_counts = gen_mixed()
    print(f"train_mix: {mix_prices.shape}, 各波动率条数={mix_counts}")
    np.savez(f"{out}/train_mix.npz", prices=mix_prices,
             path_id=np.arange(N_TRAIN), sigma=mix_vols,
             seed=np.int64(MIX_SEED), S0=np.float64(100.0), mu=np.float64(0.0),
             r=np.float64(0.0), n_past=np.int64(20), n_future=np.int64(30))

    # 2) 混合集标准化（B_mix 用）
    m, s = market.feature_statistics(mix_prices, 100.0, FEES)
    np.savez(f"{out}/feature_stats_mix.npz", mean=m, std=s,
             standardized_idxs=np.array(market.STANDARDIZED_IDXS))
    print("feature_stats_mix: mean=", np.round(m, 4))

    # 3) B_scale 标准化（原 20% 训练集上拟合）
    tr = np.load(f"{out}/train_20pct.npz")["prices"]
    mb, sb = market.feature_statistics_bscale(tr, 100.0, FEES)
    np.savez(f"{out}/feature_stats_bscale.npz", mean=mb, std=sb,
             standardized_idxs=np.array(market.STANDARDIZED_IDXS))
    print("feature_stats_bscale: mean=", np.round(mb, 4), " std=", np.round(sb, 4))

    # 4) 新留出 30% 集（seed 74031）
    rng30 = np.random.default_rng(HOLD30_SEED)
    d30 = gen_single(rng30, N_TEST, 0.30, HOLD30_SEED, 80000)
    np.savez(f"{out}/test_30pct_holdout.npz", **d30)
    print("test_30pct_holdout: seed=74031 path_id 80000-99999")

    # 5) 新留出 20% 集（seed 74032）
    rng20 = np.random.default_rng(HOLD20_SEED)
    d20 = gen_single(rng20, N_TEST, 0.20, HOLD20_SEED, 100000)
    np.savez(f"{out}/test_20pct_holdout.npz", **d20)
    print("test_20pct_holdout: seed=74032 path_id 100000-119999")

    print("ALL DATA GENERATED")
