"""Command-line entry points (B2: data generation; later blocks add more)."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from . import market


def _load_config(path):
    return yaml.safe_load(Path(path).read_text())


def _feature_stats_summary(mean, std):
    out = []
    for i, name in enumerate(market.FEATURE_NAMES):
        tag = "standardised" if i in market.STANDARDIZED_IDXS else "natural"
        out.append(f"    {name:10s} mean={mean[i]:.6f} std={std[i]:.6f} ({tag})")
    return "\n".join(out)


def cmd_gen_data(args):
    cfg = _load_config(args.config)["data"]
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)

    K = float(cfg.get("K", cfg["S0"]))
    base = 0
    for split in ["train", "val", "test"]:
        spec = cfg["splits"][split]
        sigma = float(spec["sigma"])
        n = int(spec["n"])
        seed = int(spec["seed"])
        rng = np.random.default_rng(seed)
        prices = market.generate_gbm_prices(rng, n, sigma,
                                            S0=float(cfg["S0"]), mu=float(cfg["mu"]))
        path_id = np.arange(base, base + n)
        base += n
        fname = f"{split}_{int(round(sigma * 100))}pct.npz"
        path = out / fname
        np.savez(path, prices=prices, path_id=path_id, sigma=sigma, seed=seed,
                 S0=float(cfg["S0"]), mu=float(cfg["mu"]), r=float(cfg.get("r", 0.0)),
                 n_past=market.N_PAST, n_future=market.N_FUTURE)
        print(f"[gen-data] {split:5s} -> {path}  shape={prices.shape}  "
              f"n={n}  sigma={sigma}  seed={seed}")

    train_spec = cfg["splits"]["train"]
    train_path = out / f"train_{int(round(float(train_spec['sigma']) * 100))}pct.npz"
    train_prices = np.load(train_path)["prices"]
    mean, std = market.feature_statistics(train_prices, K, cfg["fees_bps"])
    stats_path = out / "feature_stats.npz"
    np.savez(stats_path, feature_names=market.FEATURE_NAMES, mean=mean, std=std,
             standardized_idxs=np.array(market.STANDARDIZED_IDXS, dtype=int))
    print(f"[gen-data] feature_stats -> {stats_path} "
          f"(fitted on {train_prices.shape[0]} train paths, "
          f"{market.N_FUTURE} days x {len(cfg['fees_bps'])} fee rates)")
    print(_feature_stats_summary(mean, std))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog="hedging")
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen-data", help="generate simulated market data")
    g.add_argument("--config", required=True)
    g.set_defaults(func=cmd_gen_data)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
