"""B7b formal training: 6 models x 5 seeds, RQ1 first-reaching recording."""
import csv
import json
import os
import time

import numpy as np
import torch

from hedging import market, policies, train, evaluate

FORMAL_SEEDS = [100, 101, 102, 103, 104]
MODELS = ["A", "B", "C", "D", "E", "B_noHV"]
MAX_EPOCHS = 50
PATIENCE = 5
N_TRAIN = 50000


def load_frozen():
    sel = json.load(open("runs/tuning/selection.json"))
    q = json.load(open("runs/tuning/qstar.json"))
    return sel, float(q["qstar"])


def train_one_seed(model_type, seed, lr, batch, train_prices, train_returns,
                   val_prices, val_returns, fs, premium, K, qstar):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = policies.make_model(model_type)
    w_c = train.make_w_c(train.FEES_BPS, init=0.0)
    opt = torch.optim.Adam(list(model.parameters()) + list(w_c), lr=lr)
    rng = np.random.default_rng(seed)

    is_c = (model_type == "C")
    pretrain_epochs = 5 if is_c else 0

    # --- epoch 0: initial validation (start risk) ---
    t0 = time.time()
    start_cvar, _ = evaluate.validate_4fee(model, val_prices, val_returns,
                                           train.FEES_BPS, fs, K, premium)
    cum_val_seconds = time.time() - t0
    cum_train_seconds = 0.0
    cum_path_calls = 0

    reached = start_cvar <= qstar
    first_epoch = 0 if reached else None
    first_path_calls = 0 if reached else None
    first_train_seconds = 0.0 if reached else None

    best_cvar = start_cvar
    best_epoch = 0
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_w = [w.detach().clone() for w in w_c]

    curves = [{
        "model": model_type, "seed": seed, "epoch": 0, "phase": "start",
        "mean_cvar": start_cvar, "cum_path_calls": 0,
        "cum_train_seconds": 0.0, "cum_val_seconds": cum_val_seconds,
    }]

    patience = 0
    stop_reason = "max_epochs"
    stopped_epoch = MAX_EPOCHS

    for epoch in range(1, MAX_EPOCHS + 1):
        t1 = time.time()
        if is_c and epoch <= pretrain_epochs:
            train.pretrain_c_epoch(model, opt, train_prices, train_returns,
                                   train.FEES_BPS, batch, fs, K, rng)
            phase = "pretrain"
        else:
            train.train_epoch(model, w_c, opt, train_prices, train_returns,
                              train.FEES_BPS, batch, fs, K, premium, rng,
                              epoch=epoch)
            phase = "cvar"
        cum_train_seconds += time.time() - t1
        cum_path_calls += N_TRAIN

        t2 = time.time()
        mean_cvar, cvars = evaluate.validate_4fee(model, val_prices, val_returns,
                                                  train.FEES_BPS, fs, K, premium)
        cum_val_seconds += time.time() - t2

        curves.append({
            "model": model_type, "seed": seed, "epoch": epoch, "phase": phase,
            "mean_cvar": mean_cvar, "cvars": cvars,
            "cum_path_calls": cum_path_calls,
            "cum_train_seconds": cum_train_seconds,
            "cum_val_seconds": cum_val_seconds,
        })

        if not reached and mean_cvar <= qstar:
            reached = True
            first_epoch = epoch
            first_path_calls = cum_path_calls
            first_train_seconds = cum_train_seconds

        if mean_cvar < best_cvar - 1e-12:
            best_cvar = mean_cvar
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best_w = [w.detach().clone() for w in w_c]
            patience = 0
        elif epoch > pretrain_epochs:
            patience += 1
        if patience >= PATIENCE:
            stop_reason = "early_stop"
            stopped_epoch = epoch
            break

    # save best checkpoint (used for B8/B9 evaluation)
    ckpt = f"runs/formal/checkpoints/{model_type}_seed{seed}_best.pt"
    torch.save({
        "model_state": best_state,
        "w_c": best_w,
        "meta": {"model_type": model_type, "seed": seed, "lr": lr, "batch": batch,
                 "best_cvar": best_cvar, "best_epoch": best_epoch},
    }, ckpt)

    resource = {
        "model": model_type, "seed": seed,
        "start_cvar": start_cvar,
        "best_cvar": best_cvar, "best_epoch": best_epoch,
        "first_epoch": first_epoch,
        "first_path_calls": first_path_calls,
        "first_train_seconds": first_train_seconds,
        "reached": reached,
        "stop_reason": stop_reason, "stop_epoch": stopped_epoch,
        "total_path_calls": cum_path_calls,
        "total_train_seconds": cum_train_seconds,
        "total_val_seconds": cum_val_seconds,
    }
    return {"curves": curves, "resource": resource}


def main():
    sel, qstar = load_frozen()
    train_prices, train_returns, val_prices, val_returns = (
        np.load("data/simulated/gbm/train_20pct.npz")["prices"],
        market.log_returns(np.load("data/simulated/gbm/train_20pct.npz")["prices"]),
        np.load("data/simulated/gbm/val_20pct.npz")["prices"],
        market.log_returns(np.load("data/simulated/gbm/val_20pct.npz")["prices"]),
    )
    fs = train.load_feature_stats("data/simulated/gbm/feature_stats.npz")
    premium = train.common_premium()
    K = 100.0
    print(f"qstar = {qstar!r}", flush=True)

    curves_all = []
    resources_all = []

    for model_type in MODELS:
        lr = sel[model_type]["best_combo"]["lr"]
        batch = sel[model_type]["best_combo"]["batch"]
        for seed in FORMAL_SEEDS:
            t0 = time.time()
            r = train_one_seed(model_type, seed, lr, batch, train_prices, train_returns,
                               val_prices, val_returns, fs, premium, K, qstar)
            curves_all.extend(r["curves"])
            resources_all.append(r["resource"])
            rr = r["resource"]
            print(f"[{model_type} seed {seed}] reached={rr['reached']} "
                  f"first_epoch={rr['first_epoch']} best_cvar={rr['best_cvar']:.6f} "
                  f"stop={rr['stop_reason']}@{rr['stop_epoch']} ({time.time()-t0:.0f}s)", flush=True)

    # write curves
    with open("runs/formal/rq1_curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "seed", "epoch", "phase", "mean_cvar",
                    "cvar_0", "cvar_1", "cvar_5", "cvar_10",
                    "cum_path_calls", "cum_train_seconds", "cum_val_seconds"])
        for c in curves_all:
            cv = c.get("cvars", [None, None, None, None])
            w.writerow([c["model"], c["seed"], c["epoch"], c["phase"], c["mean_cvar"],
                        cv[0], cv[1], cv[2], cv[3],
                        c["cum_path_calls"], c["cum_train_seconds"], c["cum_val_seconds"]])

    # write resources
    with open("runs/formal/rq1_resources.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(resources_all[0].keys()))
        w.writeheader()
        w.writerows(resources_all)

    print("saved runs/formal/rq1_curves.csv and rq1_resources.csv")


if __name__ == "__main__":
    main()
