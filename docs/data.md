# Data: WeatherBench 2 / ERA5 at 5.625°

## Source

- **Reanalysis**: ERA5 (Copernicus Climate Change Service), distributed through WeatherBench 2.
- **GCS object**:
  `gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-64x32_equiangular_conservative.zarr`
- **Public reference scores**:
  `gs://weatherbench2/benchmark_results/` (files `*_vs_era5_64x32_2020.nc`).
- **ERA5 licence**: <https://cds.climate.copernicus.eu/licences>. Check the licence and attribution terms before any use, including commercial use.
- **Paper**: Rasp et al., *WeatherBench 2: A Benchmark for the Next Generation of Data-Driven Global Weather Models*, JAMES, 2024, <https://doi.org/10.1029/2023MS004019>.

## Downloaded subset

`scripts/download_wb2.py --accept-license` downloads only 2010–2020, 6-hourly, on the 64×32 grid. The resulting file is about 0.9 GB and is not versioned.

| Property | Value |
| --- | --- |
| Grid | 64 longitudes × 32 latitudes, 5.625° |
| Latitude | -87.1875° to 87.1875°; poles excluded |
| Longitude | 0° to 354.375°, periodic |
| Time | 2010-01-01 00:00 → 2020-12-31 18:00, 6 h step |
| Samples | 16,072 time steps |
| Dynamic channels | 7 |
| Static channels | 2 |

### Dynamic variables

| Name | Description | Native unit |
| --- | --- | --- |
| `t2m` | 2 m temperature | K |
| `msl` | mean sea-level pressure | Pa |
| `u10` | 10 m zonal wind component | m s⁻¹ |
| `v10` | 10 m meridional wind component | m s⁻¹ |
| `z500` | geopotential at 500 hPa | m² s⁻² |
| `t850` | temperature at 850 hPa | K |
| `tp6` | total precipitation accumulated over 6 h | m |

`tp6` is stored in metres in the NetCDF file and displayed in mm/6 h in reports (`1 m = 1000 mm`). No logarithmic transform is applied.

### Static variables

| Name | Description | Native unit |
| --- | --- | --- |
| `lsm` | land–sea mask | 0–1 |
| `z_surface` | surface geopotential | m² s⁻² |

## Temporal split

| Split | Years | Samples | Purpose |
| --- | --- | --- | --- |
| Train | 2010–2017 | 11,687 | fit weights, mean, standard deviation, climatology |
| Validation | 2018–2019 | 2,919 | best-checkpoint selection, early stopping |
| Test | 2020 | 1,463 | final evaluation only; 1,452 states usable for a 72 h rollout |

Indices are **contiguous** and never shuffled. For an `(input, target)` pair, both timestamps must belong to the same split. The last input of a split is therefore excluded when its target falls in the following year. For multi-step rollouts, `WeatherData.rollout_indices` checks that the final target stays inside the split.

## Normalisation and climatology

- `cos(latitude)`-weighted mean and standard deviation, computed on the training years only.
- Climatology `day of year × 6 h slot` (366 × 4), also on the training set.
- Validation and test years contribute neither to the statistics nor to model selection.
- Latitude weighting is applied to the loss, the metrics and the global means, so a polar cell weighs much less than an equatorial cell.

## WeatherBench 2 reference scores

`scripts/download_reference.py` fetches the public files:

- `persistence_vs_era5_64x32_2020.nc`
- `climatology_vs_era5_64x32_2020.nc`
- `hres_vs_era5_64x32_2020.nc`

These official scores use 00/12 UTC initialisations. Our test set keeps 00/06/12/18 UTC in order to use all available data; the comparison is therefore contextual, not a strict ranking. Our own baselines are recomputed on exactly our test set.

## What is not included

- No CMIP6 data and no future forcing scenario.
- No in-situ observations and no data assimilation.
- No regional downscaling.
- NetCDF/Zarr files, checkpoints and logs are not versioned. `.gitignore` excludes `data/`, `*.nc`, `*.pt` and `*.log`; the diagnostic figures in `reports/figures/` stay versioned so the README and the showcase site remain readable.

## Checks

```bash
python scripts/download_wb2.py --accept-license
python scripts/download_reference.py
pytest -q
```

The download deliberately fails without `--accept-license`: the ERA5 licence must be read and accepted explicitly.
