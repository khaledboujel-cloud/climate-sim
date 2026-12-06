# Held-out WeatherBench 2 evaluation

- Test period: **2020–2020** (1452 initial states, all daily 6-hourly times)
- Variables: `t2m, msl, u10, v10, z500, t850, tp6` on 5.625° (64×32), 6-hourly ERA5
- Checkpoint: `checkpoints\climatesim.pt` (1,763,815 parameters)
- Model selection used validation only; 2020 was never used for training or tuning.
- Scores are latitude-weighted (cosine latitude); no random split is used.

## Deterministic RMSE

| Variable (unit) | 6 h persistence | 6 h climatology | 6 h linear | 6 h U-Net | 72 h persistence | 72 h climatology | 72 h linear | 72 h U-Net |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| t2m (K) | 2.526 | 2.490 | 2.020 | 0.878 | 2.624 | 2.489 | 3.325 | 3.531 |
| msl (Pa) | 245.567 | 744.109 | 196.103 | 91.169 | 854.851 | 744.404 | 714.535 | 707.232 |
| u10 (m s-1) | 1.487 | 3.620 | 1.316 | 0.741 | 4.365 | 3.622 | 3.517 | 3.858 |
| v10 (m s-1) | 1.802 | 3.803 | 1.559 | 0.749 | 4.956 | 3.804 | 3.767 | 3.941 |
| z500 (m2 s-2) | 220.055 | 841.495 | 180.998 | 105.834 | 923.756 | 842.012 | 801.860 | 721.425 |
| t850 (K) | 1.193 | 3.393 | 1.035 | 0.773 | 3.996 | 3.392 | 3.554 | 3.406 |
| tp6 (mm/6h) | 0.910 | 1.330 | 0.801 | 0.550 | 1.724 | 1.331 | 1.300 | 2.060 |

The final lead is 72 h. Precipitation is shown in mm/6h; the JSON
report stores native ERA5 units (metres). Full curves are in
`reports/figures/rmse_by_lead.png` and `acc_by_lead.png`.

## Anomaly correlation (ACC)

| Variable | 6 h persistence | 6 h U-Net | 72 h persistence | 72 h U-Net |
| --- | ---: | ---: | ---: | ---: |
| t2m | 0.672 | 0.938 | 0.440 | 0.451 |
| msl | 0.946 | 0.992 | 0.340 | 0.576 |
| u10 | 0.916 | 0.979 | 0.273 | 0.474 |
| v10 | 0.887 | 0.980 | 0.151 | 0.474 |
| z500 | 0.966 | 0.992 | 0.398 | 0.648 |
| t850 | 0.938 | 0.974 | 0.308 | 0.564 |
| tp6 | 0.768 | 0.910 | 0.162 | 0.190 |

## U-Net RMSE change relative to persistence

Positive values mean the U-Net is better. A negative value is reported as
a real failure, not hidden by an aggregate score.

| Variable | 6 h | 72 h |
| --- | ---: | ---: |
| t2m | +65.2% | -34.6% |
| msl | +62.9% | +17.3% |
| u10 | +50.2% | +11.6% |
| v10 | +58.4% | +20.5% |
| z500 | +51.9% | +21.9% |
| t850 | +35.2% | +14.8% |
| tp6 | +39.6% | -19.5% |

## Extreme-anomaly audit

Each initial state selects its own top 5% of absolute ERA5 anomalies at
the final lead (72 h). The amplitude ratio is mean |forecast
anomaly| / mean |truth anomaly|; a value below 1 indicates damping.

| Variable | Tail threshold | Amplitude ratio | Tail RMSE |
| --- | ---: | ---: | ---: |
| t2m | 5.445 | 0.829 | 6.822 |
| z500 | 1942 | 0.705 | 1356 |

This is a coarse tail diagnostic over the whole sphere, not a cyclone,
heatwave or regional event catalogue. It does not establish extreme-event
skill, and a ratio near 1 would not prove physical realism.

## Public WeatherBench 2 reference (2020, 6 h lead)

| Variable (unit) | WB2 persistence | WB2 climatology | WB2 HRES |
| --- | ---: | ---: | ---: |
| t2m (K) | 2.629 | 2.405 | 0.597 |
| msl (Pa) | 245.561 | 704.766 | 32.177 |
| u10 (m s-1) | 1.493 | 3.432 | 0.298 |
| v10 (m s-1) | 1.807 | 3.609 | 0.312 |
| z500 (m2 s-2) | 220.076 | 798.821 | 22.303 |
| t850 (K) | 1.169 | 3.228 | 0.412 |
| tp6 (mm/6h) | 0.873 | 1.252 | 0.564 |

WeatherBench 2 scores are evaluated on 00/12 UTC initial states; our test
set uses all 00/06/12/18 UTC states. The reference is context, not a strict
like-for-like ranking; our persistence and climatology are recomputed on
exactly our test set. WB2 numbers are read from the local reference files.

## Probabilistic diagnostics

### Initial-condition perturbation ensemble

363 test states (every 4th), 8 members, noise = 0.10 × train standard deviation.

| Variable | CRPS 6 h | spread/RMSE 6 h | CRPS 72 h | spread/RMSE 72 h |
| --- | ---: | ---: | ---: | ---: |
| t2m | 0.614 | 1.26 | 2.004 | 0.46 |
| msl | 58.788 | 1.11 | 376.261 | 0.43 |
| u10 | 0.434 | 0.62 | 2.050 | 0.48 |
| v10 | 0.439 | 0.58 | 2.097 | 0.49 |
| z500 | 96.075 | 1.69 | 393.767 | 0.47 |
| t850 | 0.531 | 1.23 | 1.957 | 0.50 |
| tp6 | 0.200 | 0.29 | 0.748 | 0.44 |

A spread/RMSE ratio near 1 is desirable. Below 1 is under-dispersive;
above 1 is over-dispersive. This ensemble perturbs only the initial state
with smoothed Gaussian noise, so it is a diagnostic, not a calibrated
operational ensemble and not evidence of reliable extreme-event forecasts.

### MC-dropout probe (6 h)

| Variable | MC-dropout CRPS | spread/RMSE |
| --- | ---: | ---: |
| t2m | 0.578 | 0.02 |
| msl | 65.074 | 0.02 |
| u10 | 0.552 | 0.01 |
| v10 | 0.558 | 0.01 |
| z500 | 73.459 | 0.02 |
| t850 | 0.543 | 0.01 |
| tp6 | 0.252 | 0.00 |

MC dropout measures epistemic uncertainty in the network, not chaotic
initial-condition uncertainty. It is kept as a cheap secondary probe.

## What this does and does not establish

- It establishes held-out 6 h to 72 h skill against persistence,
  climatology and a pointwise linear baseline on one resolution and period.
- It does not establish sub-seasonal, seasonal or climate skill. The model
  was trained on 2010–2017 and tested on 2020; no future forcing scenario,
  no CMIP6 experiment and no out-of-distribution climate test is included.
- The 72 h rollout is an error-growth diagnostic, not evidence of stable
  multi-week simulation. See `reports/rollout.md` for the long-run probe.
- No data assimilation, conservation law, cyclone tracking, heatwave
  catalogue or regional downscaling evaluation is claimed here.

> Do not use these outputs for alerts, safety decisions or climate policy.
> Refer to national meteorological services and the IPCC for those uses.
