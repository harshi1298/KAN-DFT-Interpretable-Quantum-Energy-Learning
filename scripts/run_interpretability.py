"""PCA-reduced interpretability: KAN vs MLP edge functions + symbolic read-off.

Writes ``results/interpretability.json``.
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import asdict

from _common import add_common_args, get_config, results_dir, save_json, setup_logging
from kanof.data import load_or_generate, make_split
from kanof.interpret import run_pca_interpretability

logger = logging.getLogger("kanof")


def main() -> None:
    setup_logging()
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = get_config(args)

    N = cfg.interpret.N if cfg.interpret.N in cfg.data.N_values else cfg.data.N_values[0]
    ds = load_or_generate(cfg, N, regenerate=args.regenerate)
    split = make_split(cfg, N)

    logger.info("PCA interpretability at N=%d (k=%d) ...", N, cfg.features.pca_k)
    res = run_pca_interpretability(cfg, ds, split)
    logger.info("  KAN test MAE=%.3e Ha (%.2f%%), MLP test MAE=%.3e Ha (%.2f%%)",
                res.kan_mae, res.kan_mae_pct, res.mlp_mae, res.mlp_mae_pct)
    logger.info("  symbolic: %s", res.symbolic_formula[:160])
    save_json(asdict(res), results_dir(cfg) / "interpretability.json")
    logger.info("interpretability done -> results/interpretability.json")


if __name__ == "__main__":
    main()
