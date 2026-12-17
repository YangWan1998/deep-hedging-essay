"""B9 实验 4：生成配对前史（paired pre-history）。

对 20,000 条 30% 测试路径，各生成一段独立同分布（σ=30%）的 20 日前史，
终点锚在 100。保存 [20000, 21] 前史价格 + 原测试 path_id。
与原测试未来价格 [:,21:51] 拼接后为 [20000, 51]，未来 30 日完全一致。
额外前史种子：1004（生成前登记）。
这个 gen_prehistory() 函数就是为刚才 evaluate_rq3.py 中的 实验 D（固定未来，替换历史） 准备数据的。

它的任务是重新生成 20,000 条路径的过去 20 天股价，并且保证每条路径在 Day 0 的股价都是 100。
"""
import numpy as np
from hedging import market

PAIRED_SEED = 1004
N_PAST = 20


def gen_prehistory(rng, n, sigma=0.30, S0=100.0, mu=0.0):
    z = rng.standard_normal((n, N_PAST))
    logret = (mu - 0.5 * sigma ** 2) * market.DT + sigma * np.sqrt(market.DT) * z
    logp = np.empty((n, N_PAST + 1))
    logp[:, N_PAST] = np.log(S0)
    for j in range(N_PAST - 1, -1, -1):
        logp[:, j] = logp[:, j + 1] - logret[:, j]
    return np.exp(logp)


def main():
    test = np.load("data/simulated/gbm/test_30pct.npz")
    path_id = test["path_id"]
    rng = np.random.default_rng(PAIRED_SEED)
    pre = gen_prehistory(rng, len(path_id), sigma=0.30)
    assert pre.shape == (len(path_id), N_PAST + 1), pre.shape
    # 终点必须锚在 100
    assert np.allclose(pre[:, N_PAST], 100.0), pre[:, N_PAST][:5]
    np.savez("data/simulated/gbm/paired_prehistory_30pct.npz",
             prices=pre, path_id=path_id, seed=np.int64(PAIRED_SEED),
             sigma=np.float64(0.30), S0=np.float64(100.0), mu=np.float64(0.0),
             r=np.float64(0.0), n_past=np.int64(N_PAST), n_future=np.int64(30))
    print(f"paired_prehistory_30pct.npz: {pre.shape}, seed={PAIRED_SEED}, "
          f"path_id {path_id.min()}..{path_id.max()}")


if __name__ == "__main__":
    main()
