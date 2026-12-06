#!/usr/bin/env python
"""Download a small WeatherBench 2 ERA5 subset for local experiments.

The remote store is public and read anonymously. This script deliberately
downloads a bounded subset instead of the full 0.25 degree archive: 5.625
degree, 6-hourly, 2010-2020, seven dynamic fields and two static fields.

ERA5 is Copernicus data. Read the licence before using it:
https://cds.climate.copernicus.eu/licences
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gcsfs
import xarray as xr

SOURCE = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr"
SURFACE = {
    "t2m": "2m_temperature",
    "msl": "mean_sea_level_pressure",
    "u10": "10m_u_component_of_wind",
    "v10": "10m_v_component_of_wind",
    "tp6": "total_precipitation_6hr",
}
PRESSURE = {"z500": ("geopotential", 500), "t850": ("temperature", 850)}
STATIC = {"lsm": "land_sea_mask", "z_surface": "geopotential_at_surface"}


def build_subset(
    start: str,
    end: str,
    *,
    variables: tuple[str, ...],
    static_variables: tuple[str, ...],
) -> xr.Dataset:
    fs = gcsfs.GCSFileSystem(token="anon")
    ds = xr.open_zarr(fs.get_mapper(SOURCE), consolidated=True)
    time = slice(start, end)
    fields = []
    units = {}
    long_names = {}
    for name in variables:
        if name in SURFACE:
            source_name = SURFACE[name]
            field = ds[source_name].sel(time=time)
        elif name in PRESSURE:
            source_name, level = PRESSURE[name]
            field = ds[source_name].sel(time=time, level=level)
        else:
            raise SystemExit(f"unknown variable {name!r}")
        if "level" in field.coords:
            field = field.drop_vars("level")
        field = field.transpose("time", "longitude", "latitude").expand_dims(channel=[name])
        fields.append(field)
        units[name] = str(ds[source_name].attrs.get("units", ""))
        long_names[name] = str(ds[source_name].attrs.get("long_name", source_name))
    state = xr.concat(fields, dim="channel").transpose("time", "latitude", "longitude", "channel")
    state = state.assign_coords(channel=list(variables))
    state.name = "state"
    state.attrs = {
        "source": SOURCE,
        "license": "ERA5/Copernicus; see https://cds.climate.copernicus.eu/licences",
        "variables": json.dumps(list(variables)),
        "units": json.dumps(units, sort_keys=True),
        "long_names": json.dumps(long_names, sort_keys=True),
        "transform": "raw physical units, channel-last",
    }

    static_fields = []
    for name in static_variables:
        if name not in STATIC:
            raise SystemExit(f"unknown static variable {name!r}")
        source_name = STATIC[name]
        field = (
            ds[source_name].transpose("longitude", "latitude").expand_dims(static_channel=[name])
        )
        static_fields.append(field)
    static = xr.concat(static_fields, dim="static_channel").transpose(
        "latitude", "longitude", "static_channel"
    )
    static = static.assign_coords(static_channel=list(static_variables))
    static.name = "static"
    static.attrs = {
        "source": SOURCE,
        "variables": json.dumps(list(static_variables)),
        "units": json.dumps(
            {name: str(ds[STATIC[name]].attrs.get("units", "")) for name in static_variables},
            sort_keys=True,
        ),
    }
    result = xr.Dataset({"state": state, "static": static})
    result.attrs = {
        "dataset": "WeatherBench 2 / ERA5",
        "resolution": "5.625 degree (64x32, poles excluded)",
        "frequency": "6-hourly",
        "period": f"{start}..{end}",
        "source": SOURCE,
        "license": "ERA5/Copernicus; WeatherBench 2 is a research benchmark",
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2010-01-01")
    parser.add_argument("--end", default="2020-12-31T18:00")
    parser.add_argument("--out", type=Path, default=Path("data/processed/wb2_64x32_2010_2020.nc"))
    parser.add_argument(
        "--variables",
        nargs="+",
        default=["t2m", "msl", "u10", "v10", "z500", "t850", "tp6"],
    )
    parser.add_argument("--static", nargs="+", default=["lsm", "z_surface"])
    parser.add_argument(
        "--accept-license",
        action="store_true",
        help="acknowledge that ERA5 is Copernicus data and its licence applies",
    )
    args = parser.parse_args()
    if not args.accept_license:
        raise SystemExit(
            "refusing to download ERA5 without --accept-license; read the Copernicus licence first"
        )
    subset = build_subset(
        args.start,
        args.end,
        variables=tuple(args.variables),
        static_variables=tuple(args.static),
    )
    print(
        "loading",
        subset.sizes,
        f"~{subset.nbytes / 1e6:.0f} MB in memory",
        flush=True,
    )
    subset.load()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(".tmp.nc")
    subset.to_netcdf(temp, engine="netcdf4")
    if args.out.exists():
        args.out.unlink()
    temp.rename(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
