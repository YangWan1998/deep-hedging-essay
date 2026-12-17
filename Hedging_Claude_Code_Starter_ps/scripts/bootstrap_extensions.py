"""Paired bootstrap for the extension comparisons (2000 resamples).

For each holdout set and fee rate, resample path indices with replacement;
all strategies and all 5 seeds use the SAME resampled indices.  CVaR is
computed per strategy, then differences; learned-vs-learned differences are
averaged over the 5 seeds.  Reports 95% percentile interval.
"""


'''

一、RQ2 和 RQ3 有什么区别？
	RQ2	RQ3
研究问题	波动率从 20% 变成 30%，哪个模型表现更好？	历史波动率估计误差如何影响模型表现？
测试集	30% GBM	同一个 30% GBM
测试路径	20,000 条	20,000 条
手续费	0、1、5、10 bps	0、1、5、10 bps
HV 分组	整体评价	分成 low、mid、high
消融实验	—	B_noHV vs B
更换历史数据	—	固定未来，替换过去 20 天


举个例子。

虽然我们生成测试集时设定的真实波动率都是 30%，但是每条路径根据过去 20 天估计出来的 HV 并不一样。
Path ID	真实波动率	估计 HV₀
1	30%	22%
2	30%	29%
3	30%	38%
4	30%	31%
5	30%	21%


RQ2 把这些路径放在一起计算 CVaR。

RQ3 想进一步知道：
- 当 HV 被严重低估时，Model B 还表现好吗？
- 当 HV 被严重高估时，哪个模型更加稳健？
- 如果不给 Model B 显式的 HV 输入，会发生什么？
- 如果未来股价完全一样，仅仅改变过去的历史数据，最终亏损会变化多少？

'''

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
