#!/usr/bin/env python
"""Evaluate on the held-out 2020 split against all baselines."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from climatesim.config import load_config
from climatesim.evaluation import evaluate_checkpoint, render_markdown


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/climatesim.pt"))
    parser.add_argument("--out", type=Path, default=Path("reports/eval.json"))
    parser.add_argument("--markdown", type=Path, default=Path("reports/eval.md"))
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument(
        "--limit", type=int, default=None, help="smoke-test on the first N test states only"
    )
    args = parser.parse_args()
    config = load_config(args.config)
    report = evaluate_checkpoint(
        config,
        args.checkpoint,
        output=args.out,
        markdown=args.markdown,
        make_plots=not args.no_plots,
        limit=args.limit,
    )
    print(render_markdown(report))
    print(f"json: {args.out}")
    print(f"markdown: {args.markdown}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
