"""Generate (and cache) the datasets for every electron count N in the config sweep."""

from __future__ import annotations

import argparse
import logging
import time

from _common import add_common_args, get_config, setup_logging
from kanof.data import load_or_generate

logger = logging.getLogger("kanof")


def main() -> None:
    setup_logging()
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    args = parser.parse_args()
    cfg = get_config(args)

    for N in cfg.data.N_values:
        t0 = time.time()
        ds = load_or_generate(cfg, N, regenerate=args.regenerate)
        logger.info("dataset N=%d ready: M=%d G=%d (%.1fs)", N, ds.M, ds.G, time.time() - t0)


if __name__ == "__main__":
    main()
