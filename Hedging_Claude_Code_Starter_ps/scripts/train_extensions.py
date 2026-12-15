"""Train B_scale and B_mix (5 seeds each), replicating B's formal budget.

B_scale: ResidualMLP, z-moneyness + (h-Delta) inputs, train on 20%, validate
         on 20% val with bscale stats.  lr=0.0003, batch=256, 50 epochs, patience 5.
B_mix:   ResidualMLP (standard inputs), train on 15/20/25% mixture, validate
         on 20% val with mix stats.  Same lr/batch/epochs/patience.
"""
import csv
import time

import numpy as np
import torch

from hedging import market, policies, train, evaluate

SEEDS = [100, 101, 102, 103, 104]
MAX_EPOCHS = 50
PATIENCE = 5
LR = 0.0003
BATCH = 256


def train_one(factory, save_name, train_prices, train_returns, val_prices, val_returns,
              fs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = policies.make_model(factory)
    w_c = train.make_w_c(train.FEES_BPS, init=0.0)
    opt = torch.optim.Adam(list(model.parameters()) + list(w_c), lr=LR)
    rng = np.random.default_rng(seed)
    premium = train.common_premium()
    K = 100.0

    start_cvar, _ = evaluate.validate_4fee(model, val_prices, val_returns,
                                           train.FEES_BPS, fs, K, premium)
    best_cvar = start_cvar
    best_epoch = 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_w = [w.detach().clone() for w in w_c]

    patience = 0
    stop = "max_epochs"
    stopped = MAX_EPOCHS

    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        train.train_epoch(model, w_c, opt, train_prices, train_returns,
                          train.FEES_BPS, BATCH, fs, K, premium, rng, epoch=epoch)
        mean_cvar, _ = evaluate.validate_4fee(model, val_prices, val_returns,
                                              train.FEES_BPS, fs, K, premium)
        if mean_cvar < best_cvar - 1e-12:
            best_cvar = mean_cvar
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_w = [w.detach().clone() for w in w_c]
            patience = 0
        else:
            patience += 1
        if patience >= PATIENCE:
            stop = "early_stop"
            stopped = epoch
            break

    ckpt = f"runs/formal/checkpoints/{save_name}_seed{seed}_best.pt"
    torch.save({
        "model_state": best_state,
        "w_c": best_w,
        "meta": {"factory": factory, "save_name": save_name, "seed": seed,
                 "lr": LR, "batch": BATCH, "best_cvar": best_cvar,
                 "best_epoch": best_epoch, "stop": stop, "stopped": stopped},
    }, ckpt)

    return {"save_name": save_name, "seed": seed, "start_cvar": start_cvar,
            "best_cvar": best_cvar, "best_epoch": best_epoch,
            "stop": stop, "stopped": stopped}


def main():
    tr = np.load("data/simulated/gbm/train_20pct.npz")["prices"]
    trr = market.log_returns(tr)
    val = np.load("data/simulated/gbm/val_20pct.npz")["prices"]
    valr = market.log_returns(val)
    mix = np.load("data/simulated/gbm/train_mix.npz")["prices"]
    mixr = market.log_returns(mix)

    fs_bscale = train.load_feature_stats("data/simulated/gbm/feature_stats_bscale.npz")
    fs_mix = train.load_feature_stats("data/simulated/gbm/feature_stats_mix.npz")

    jobs = [
        ("B_scale", "B_scale", tr, trr, fs_bscale),
        ("B_mix", "B", mix, mixr, fs_mix),
    ]

    rows = []
    for save_name, factory, tp, tr_, fs in jobs:
        for seed in SEEDS:
            t0 = time.time()
            r = train_one(factory, save_name, tp, tr_, val, valr, fs, seed)
            rows.append(r)
            print(f"[{save_name} seed {seed}] start={r['start_cvar']:.6f} "
                  f"best={r['best_cvar']:.6f}@ep{r['best_epoch']} "
                  f"{r['stop']}@{r['stopped']} ({time.time()-t0:.0f}s)", flush=True)

    with open("runs/formal/extensions_train.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("saved runs/formal/extensions_train.csv", flush=True)


if __name__ == "__main__":
    main()
