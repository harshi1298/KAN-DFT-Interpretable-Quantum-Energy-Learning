"""Accuracy benchmark (N-sweep) + learning curve + functional-derivative analysis.

Writes ``results/benchmark.json`` consumed by ``make_figures.py`` and ``reproduce.py``.
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import asdict

from _common import add_common_args, get_config, results_dir, save_json, setup_logging
from kanof.data import load_or_generate, make_split
from kanof.evaluate import (
    evaluate_functional_derivative,
    run_accuracy,
    run_learning_curve,
)
from kanof.features import energy_scale

logger = logging.getLogger("kanof")


def main() -> None:
    setup_logging()
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = get_config(args)

    out: dict = {
        "accuracy": {}, "derivative": {}, "energy_scale": {},
        "meta": {
            "seed": cfg.seed, "G": cfg.grid.G, "M": cfg.data.M, "profile": cfg.profile,
            "N_values": list(cfg.data.N_values), "n_train": cfg.data.n_train,
            "n_test": cfg.data.n_test,
        },
    }
    t_start = time.time()

    # --- accuracy + functional derivative for each N ---
    for N in cfg.data.N_values:
        ds = load_or_generate(cfg, N, regenerate=args.regenerate)
        split = make_split(cfg, N)
        out["energy_scale"][str(N)] = energy_scale(ds.kinetic, cfg.benchmark.energy_scale)

        logger.info("[N=%d] accuracy benchmark ...", N)
        acc, fitted = run_accuracy(cfg, ds, split)
        out["accuracy"][str(N)] = {name: asdict(a) for name, a in acc.items()}
        for name, a in acc.items():
            logger.info("  %-3s  MAE=%.3e Ha (%.2f%%)  RMSE=%.3e  params=%d  %.1fs",
                        name, a.mae, a.mae_pct, a.rmse, a.n_params, a.train_time_s)

        logger.info("[N=%d] functional derivative ...", N)
        deriv: dict = {}
        for name in ("mlp", "kan"):  # reuse the models fitted during the accuracy stage
            res = evaluate_functional_derivative(fitted[name], ds, split, cfg)
            deriv[name] = asdict(res)
            logger.info("  %-3s  support-MAE=%.3e Ha  roughness=%.3e", name,
                        res.support_mae, res.roughness)
        out["derivative"][str(N)] = deriv

    # --- learning curve at the representative N (reuse the full-train accuracy point) ---
    Nlc = cfg.benchmark.learning_curve_N
    logger.info("learning curve at N=%d ...", Nlc)
    ds = load_or_generate(cfg, Nlc)
    split = make_split(cfg, Nlc)
    full_mae = {name: a["mae"] for name, a in out["accuracy"].get(str(Nlc), {}).items()}
    curves = run_learning_curve(cfg, ds, split, full_size_mae=full_mae)
    out["learning_curve"] = {"N": Nlc, "curves": curves}

    out["meta"]["wall_clock_s"] = round(time.time() - t_start, 1)
    save_json(out, results_dir(cfg) / "benchmark.json")
    logger.info("benchmark done in %.1fs -> results/benchmark.json", out["meta"]["wall_clock_s"])


if __name__ == "__main__":
    main()
