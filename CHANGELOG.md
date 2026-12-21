# Changelog

## 0.1.0 — 2026-12-06

### Added

- Bounded WeatherBench 2 / ERA5 5.625° download, 2010–2020, with explicit licence acceptance.
- Strict temporal train/validation/test split; normalisation and climatology computed on training data only.
- Persistence, seasonal climatology and pointwise local linear regression baselines.
- Deterministic U-Net with periodic longitude padding, replicated latitude padding, latitude weighting and residual output.
- Single-step training and support for multi-step rollout (`train.rollout_steps`).
- 2020 evaluation: RMSE and ACC per variable and lead time, comparison with baselines and WeatherBench 2 reference files.
- Probabilistic diagnostics: initial-condition perturbation ensemble with CRPS and spread/error ratio; MC-dropout probe at 6 h.
- 30-day stability probe: error growth, global-mean drift and physical bounds.
- Synthetic tests for splits, normalisation, metrics, spherical padding, loss, rollout and report generation.
- GitHub Actions CI, ruff, README, model card, experiment log.
- Static French showcase site in `site/`, generated from the JSON reports (`scripts/export_site_data.py`) and deployed to GitHub Pages.

### Explicitly not claimed

- Operational forecasting, alerts or safety decisions.
- Climate projection, CMIP6 scenarios or generalisation to a warmer climate.
- Calibrated probabilistic ensemble, diffusion or data assimilation.
- Downscaling or interactive forecast maps.

### Results of the 0.1.0 run

- 6 h: U-Net ahead of the three baselines on all seven variables.
- 72 h: U-Net ahead of persistence on 5/7 variables; documented losses on `t2m` and `tp6`. Local linear regression remains ahead of the U-Net on `t2m`, `u10`, `v10` and `tp6`; seasonal climatology remains ahead on 5/7 variables.
- 30-day rollout: physically implausible divergence, reported as a stability failure.
- Details regenerated in the [README](README.md) and [reports/eval.md](reports/eval.md).

### Known limitations

- One seed, one resolution and one main run.
- Extremes are smoothed: amplitude ratio 0.83 (`t2m`) and 0.71 (`z500`) in the tail audit.
- Long rollouts drift; the diagnostic documents it without fixing it.
- Weights are not distributed in the repository.
