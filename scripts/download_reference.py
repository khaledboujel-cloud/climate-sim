#!/usr/bin/env python
"""Download public WeatherBench 2 baseline scores (64x32, 2020).

These are the official comparator files, not our own baseline evaluations. Our
report recomputes persistence and climatology on its exact test set and uses
these files only as public context. The files are not redistributed in Git.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

BASE = "https://storage.googleapis.com/weatherbench2/benchmark_results/"
FILES = (
    "persistence_vs_era5_64x32_2020.nc",
    "climatology_vs_era5_64x32_2020.nc",
    "hres_vs_era5_64x32_2020.nc",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/reference"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        destination = args.out / name
        if destination.exists() and not args.force:
            print(f"exists: {destination}")
            continue
        url = BASE + name
        temp = destination.with_suffix(".tmp")
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, temp)
        temp.replace(destination)
        print(f"wrote {destination} ({destination.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
