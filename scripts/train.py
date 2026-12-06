#!/usr/bin/env python
"""Train the deterministic WeatherBench 2 U-Net."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from climatesim.config import load_config
from climatesim.training import train_model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--output", type=Path, default=Path("checkpoints/climatesim.pt"))
    parser.add_argument("--log", type=Path, default=Path("reports/train_log.json"))
    parser.add_argument("--summary", type=Path, default=Path("reports/train_summary.json"))
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--rollout", type=int, default=None, help="autoregressive training steps")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    config = load_config(args.config)
    train = config.train
    if args.epochs is not None:
        train = replace(train, epochs=args.epochs)
    if args.rollout is not None:
        if args.rollout < 1:
            parser.error("--rollout must be positive")
        train = replace(train, rollout_steps=args.rollout)
    if args.seed is not None:
        train = replace(train, seed=args.seed)
    config = replace(config, train=train)
    summary = train_model(
        config,
        output=args.output,
        log_path=args.log,
        summary_path=args.summary,
    )
    print(f"checkpoint: {args.output}")
    print(f"summary: {args.summary}")
    print(f"best epoch: {summary['best_epoch']}  val loss: {summary['best_val_loss']:.6f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
