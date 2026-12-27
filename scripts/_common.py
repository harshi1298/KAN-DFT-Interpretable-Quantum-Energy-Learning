"""Shared helpers for the pipeline scripts: config loading, logging, JSON IO."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from kanof import Config, set_global_seed


def add_common_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--config", default=None, help="Path to a YAML config (default: bundled).")
    parser.add_argument("--fast", action="store_true", help="Use the tiny `fast` profile.")
    parser.add_argument("--regenerate", action="store_true", help="Ignore dataset cache.")
    return parser


def get_config(args: argparse.Namespace) -> Config:
    """Load config, applying the `fast` profile when requested, and seed all RNGs."""
    cfg = Config.load(args.config, profile="fast" if getattr(args, "fast", False) else None)
    set_global_seed(cfg.seed)
    return cfg


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S"
    )


def results_dir(cfg: Config) -> Path:
    d = Path(cfg.paths.results_dir)
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)
