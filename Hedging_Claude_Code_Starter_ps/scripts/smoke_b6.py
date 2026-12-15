"""B6 smoke: one-epoch training run + save/reload + MLP-vs-GRU speed test."""
import time

import numpy as np
import torch

from hedging import market, policies, train


def main():
    fs = train.load_feature_stats("data/simulated/gbm/feature_stats.npz")
    premium = train.common_premium()

    # --- smoke: model B, 64 paths, batch 16, one epoch (4 fees cycled) ---
    rng = np.random.default_rng(0)
    prices = market.generate_gbm_prices(rng, 64, 0.20)
    returns = market.log_returns(prices)

    model = policies.make_model("B")
    w_c = train.make_w_c(train.FEES_BPS, init=0.0)
    opt = torch.optim.Adam(list(model.parameters()) + list(w_c), lr=1e-3)

    rng_epoch = np.random.default_rng(1)
    t0 = time.time()
    log = train.train_epoch(model, w_c, opt, prices, returns, train.FEES_BPS,
                            batch_size=16, feature_stats=fs, K=100.0, premium=premium, rng=rng_epoch)
    t1 = time.time()

    print("=== smoke: model B, 64 paths, batch 16, 1 epoch ===")
    for r in log:
        print(f"  batch {r['batch']}: fee={r['fee_bps']:>2}bps  paths={r['paths']:>2}  "
              f"objective={r['objective']:.6f}  grad_norm={r['grad_norm']:.6f}")
    print(f"  total time = {t1 - t0:.2f}s  ({len(log)} batches)")

    # --- save / reload ---
    ckpt = "/tmp/smoke_b6.pt"
    train.save_checkpoint(ckpt, model, w_c, opt, {"epoch": 1, "model": "B"})
    model2 = policies.make_model("B")
    w_c2 = train.make_w_c(train.FEES_BPS)
    opt2 = torch.optim.Adam(list(model2.parameters()) + list(w_c2), lr=1e-3)
    train.load_checkpoint(ckpt, model2, w_c2, opt2)

    rng_v = np.random.default_rng(99)
    vp = market.generate_gbm_prices(rng_v, 16, 0.20)
    vr = market.log_returns(vp)
    l1, _ = train.rollout(vp, vr, 5, model, fs, premium=premium)
    l2, _ = train.rollout(vp, vr, 5, model2, fs, premium=premium)
    print(f"  reload reproducibility: loss match = {torch.allclose(l1, l2)}")

    # --- speed test: MLP (A) vs GRU (E), 256 paths, forward + backward ---
    print("=== speed test (256 paths, forward + backward, one batch) ===")
    for mtype in ["A", "D", "E"]:
        m = policies.make_model(mtype)
        w = train.make_w_c(train.FEES_BPS)
        o = torch.optim.Adam(list(m.parameters()) + list(w), lr=1e-3)
        rng_s = np.random.default_rng(0)
        sp = market.generate_gbm_prices(rng_s, 256, 0.20)
        sr = market.log_returns(sp)
        # warm-up (import/MKL one-time cost)
        train.train_one_batch(m, w, o, sp, sr, 5, 2, fs, 100.0, premium)
        t0 = time.time()
        train.train_one_batch(m, w, o, sp, sr, 5, 2, fs, 100.0, premium)
        t1 = time.time()
        print(f"  model {mtype}: {(t1 - t0) * 1000:.1f} ms/batch  (params={policies.count_parameters(m)})")


if __name__ == "__main__":
    main()
