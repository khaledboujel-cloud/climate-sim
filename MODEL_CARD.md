# Model card — ClimateSim U-Net 64×32

## Identity

- **Name**: ClimateSim deterministic U-Net
- **Code version**: 0.1.0 (2026-12-06)
- **Task**: deterministic next-step (6 h) forecasting followed by autoregressive short-range rollout (72 h documented, 30 days as a diagnostic).
- **Resolution**: 64×32 equiangular grid, i.e. 5.625°; poles excluded.
- **Variables**: `t2m`, `msl`, `u10`, `v10`, `z500`, `t850`, `tp6`.
- **Parameters**: about 1.7 million.
- **Weights**: not versioned (generated artefact, ignored by Git). The checkpoint is reproducible with the documented configuration and seed.

## Intended use

- Research and learning: comparing atmospheric forecasting architectures at low resolution.
- Reproducing a complete pipeline: data, baselines, training, latitude-weighted evaluation, uncertainty and stability.
- Studying how a deterministic model degrades under rollout.

## Out-of-scope use

- Official forecasts, weather alerts, safety of people or property.
- Agricultural, energy, aviation or maritime decisions.
- Climate projections, CMIP6 scenarios, attribution of warming.
- Regional or local forecasting: the grid is too coarse; no downscaling is included.
- Forecasting extremes, tropical cyclones or convective phenomena: no dedicated evaluation is provided and the model tends to smooth.
- Operational data assimilation: the model starts from a perfect ERA5 state, not from observations.

## Training data

- ERA5 via WeatherBench 2, 6-hourly, 5.625°, 2010–2020.
- Training 2010–2017; validation 2018–2019; test 2020.
- Normalisation and climatology computed on the training set only.
- Static fields: land–sea mask and surface geopotential.
- Licence: Copernicus/ERA5 data; see [docs/data.md](docs/data.md).

Data are not redistributed. The download script requires explicit licence acceptance.

## Evaluation

The 2020 test set is disjoint and was used neither for training nor for selection. Scores are weighted by `cos(latitude)` and computed per variable and per lead time from 6 h to 72 h. Public WeatherBench 2 references are shown as context, with a caveat about initialisation hours.

See the results block of the [README](README.md#results-regenerated-by-script), [reports/eval.md](reports/eval.md) and [reports/rollout.md](reports/rollout.md). Numbers are not copied here so they cannot drift from the JSON source; `scripts/render_readme.py` regenerates the summary.

## Uncertainty

Two diagnostics only:

1. **Initial-condition perturbations**: smoothed Gaussian noise at 0.10 training standard deviation, 8 members, CRPS and spread/error ratio.
2. **MC-dropout**: epistemic uncertainty probe at 6 h.

Neither is a calibrated operational ensemble. The second does not represent chaotic initial-condition uncertainty. Spread/error ratios are reported without calibration correction.

## Known limitations

- A single training step for the main run; multi-step rollout is available but has not been validated at scale.
- One seed and one resolution; no confidence intervals on scores.
- No mass or energy conservation constraint. Precipitation is only clipped at zero during evaluation.
- No ocean coupling, radiative forcing, aerosols, chemistry or carbon cycle: this is not a climate model.
- Long-rollout drift is an expected result, not a fixed bug: the documented 30-day rollout diverges physically (`t2m` range is not plausible). At 72 h the model loses to persistence on `t2m` and `tp6`, local linear regression is still better on `t2m`, `u10`, `v10` and `tp6`, and seasonal climatology remains better on 5/7 variables.
- The model learns ERA5 biases and the 2010–2017 period; it is not validated on a warmer climate.
- The extreme-anomaly audit is global and coarse: no cyclone or heatwave catalogue, and the zonal spectrum is an uncalibrated visual diagnostic, not a turbulence measurement.

## Ethical and environmental considerations

- Do not present outputs as official forecasts or IPCC projections.
- Always display uncertainty and the coarse resolution.
- Compute is deliberately small (CPU); costs and hardware are documented in the [experiment log](docs/experiments.md).
- Data and checkpoints must not be committed; use a download link or Git LFS if sharing is needed.

## Licence

Code under MIT. Weights, if published, must be accompanied by this model card and the licence of the data used. ERA5 data are not covered by the MIT licence of the code.
