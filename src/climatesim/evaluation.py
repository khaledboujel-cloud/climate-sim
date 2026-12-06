"""Held-out 2020 evaluation, rollout, baselines and uncertainty.

The test split is 2020, the official WeatherBench 2 evaluation year. We report
all four daily initialisations for our own comparison and separately summarise
the public WB2 scores at the 6-hour lead. We never mix years or select a model
on the test split.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import xarray as xr
from scipy.ndimage import gaussian_filter

from climatesim.baselines import LinearBaseline, climatology_forecast, persistence_forecast
from climatesim.config import ClimateConfig, ModelConfig
from climatesim.data import WeatherData, load_weather_data
from climatesim.metrics import (
    anomaly_correlation,
    crps_ensemble,
    ensemble_spread,
    weighted_bias,
    weighted_rmse,
)
from climatesim.models import build_model, parameter_count

REFERENCE_MAP = {
    "t2m": ("2m_temperature", None),
    "msl": ("mean_sea_level_pressure", None),
    "u10": ("10m_u_component_of_wind", None),
    "v10": ("10m_v_component_of_wind", None),
    "z500": ("geopotential", 500),
    "t850": ("temperature", 850),
    "tp6": ("total_precipitation_6hr", None),
}

UNITS = {
    "t2m": "K",
    "msl": "Pa",
    "u10": "m s-1",
    "v10": "m s-1",
    "z500": "m2 s-2",
    "t850": "K",
    "tp6": "mm/6h",
}


def _display_value(variable: str, value: float) -> float:
    return 1000.0 * value if variable == "tp6" else value


def _format_value(variable: str, value: float | None) -> str:
    if value is None:
        return "n/a"
    value = float(value)
    if not np.isfinite(value):
        return "n/a"
    value = _display_value(variable, value)
    if abs(value) >= 1000:
        return f"{value:.0f}"
    if abs(value) < 0.01 and value != 0:
        return f"{value:.4f}"
    return f"{value:.3f}"


def _format_ratio(value: float | None) -> str:
    if value is None:
        return "n/a"
    value = float(value)
    return "n/a" if not np.isfinite(value) else f"{value:.3f}"


def load_checkpoint(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != "climatesim-checkpoint-v1":
        raise ValueError(f"{path} is not a climatesim checkpoint")
    return payload


def model_from_checkpoint(checkpoint: dict[str, Any]) -> torch.nn.Module:
    model_config = ModelConfig(**checkpoint["config"]["model"])
    in_channels = len(checkpoint["variables"]) + len(checkpoint["static_variables"])
    model = build_model(model_config, in_channels, len(checkpoint["variables"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def load_model_for_data(
    checkpoint_path: Path, data: WeatherData
) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = load_checkpoint(checkpoint_path)
    if tuple(checkpoint["variables"]) != tuple(data.variables):
        raise ValueError("checkpoint variables do not match the data")
    if tuple(checkpoint["static_variables"]) != tuple(data.static_variables):
        raise ValueError("checkpoint static variables do not match the data")
    return model_from_checkpoint(checkpoint), checkpoint


def _model_input(initial: np.ndarray, data: WeatherData) -> torch.Tensor:
    """Channel-last physical state -> normalized channel-first batch."""

    current = (initial - data.mean) / data.std
    static = np.broadcast_to(data.normalized_static, (*current.shape[:-1], data.static.shape[2]))
    features = np.concatenate([current, static], axis=-1)
    return torch.from_numpy(np.ascontiguousarray(features.transpose(0, 3, 1, 2))).float()


def _enforce_physical_bounds(values: np.ndarray, data: WeatherData) -> np.ndarray:
    """Clamp precipitation to non-negative values in place and return values."""

    if "tp6" in data.variables:
        channel = data.variables.index("tp6")
        values[..., channel] = np.maximum(values[..., channel], 0.0)
    return values


def rollout_model(
    model: torch.nn.Module,
    data: WeatherData,
    initial: np.ndarray,
    steps: int,
) -> np.ndarray:
    """Autoregressive deterministic rollout for one batch.

    ``initial`` is ``(B,H,W,C)``; return is physical ``(B,steps,H,W,C)``.
    The precipitation channel is clipped at zero and the clipped state is fed
    back, so the rollout does not carry unphysical negative rain into the next
    step. This is a one-line physical guard, not a conservation scheme.
    """

    if steps < 1:
        raise ValueError("steps must be positive")
    current = (np.asarray(initial, dtype=np.float32) - data.mean) / data.std
    static = data.normalized_static
    outputs = []
    model.eval()
    with torch.no_grad():
        for _ in range(steps):
            batch = current.shape[0]
            features = np.concatenate(
                [current, np.broadcast_to(static, (batch, *static.shape))], axis=-1
            )
            tensor = torch.from_numpy(np.ascontiguousarray(features.transpose(0, 3, 1, 2))).float()
            prediction = model(tensor).numpy().transpose(0, 2, 3, 1)
            physical = _enforce_physical_bounds(prediction * data.std + data.mean, data)
            current = (physical - data.mean) / data.std
            outputs.append(physical)
    return np.stack(outputs, axis=1)


def _batched_climatology(data: WeatherData, indices: np.ndarray, steps: int) -> np.ndarray:
    rows = []
    for lead in range(1, steps + 1):
        rows.append(data.climatology_at(data.time[indices + lead]))
    return np.stack(rows, axis=1)


def _baseline_forecasts(
    name: str,
    data: WeatherData,
    indices: np.ndarray,
    initial: np.ndarray,
    steps: int,
    linear: LinearBaseline | None,
) -> np.ndarray:
    if name == "persistence":
        return np.repeat(initial[:, None], steps, axis=1)
    if name == "climatology":
        return _batched_climatology(data, indices, steps)
    if name == "linear":
        if linear is None:
            raise ValueError("linear baseline has not been fitted")
        forecasts = np.stack([linear.forecast(item, steps) for item in initial], axis=0)
        for index in range(forecasts.shape[0]):
            _enforce_physical_bounds(forecasts[index], data)
        return forecasts
    raise ValueError(f"unknown baseline {name}")


def _empty_stats(steps: int, channels: int) -> dict[str, np.ndarray]:
    return {
        "rmse_sum": np.zeros((steps, channels), dtype=np.float64),
        "bias_sum": np.zeros((steps, channels), dtype=np.float64),
        "acc_sum": np.zeros((steps, channels), dtype=np.float64),
        "acc_count": np.zeros((steps, channels), dtype=np.int64),
        "n": np.zeros(steps, dtype=np.int64),
    }


def _update_stats(
    stats: dict[str, np.ndarray],
    prediction: np.ndarray,
    truth: np.ndarray,
    climatology: np.ndarray,
    weights: np.ndarray,
    lead: int,
) -> None:
    """prediction/truth/climatology are channel-first (B,C,H,W)."""

    batch = prediction.shape[0]
    # Metrics are per channel: averaging them before recording would make the
    # per-variable report and score curves meaningless.
    stats["rmse_sum"][lead] += weighted_rmse(prediction, truth, weights).sum(axis=0)
    stats["bias_sum"][lead] += weighted_bias(prediction, truth, weights).sum(axis=0)
    acc = anomaly_correlation(prediction, truth, climatology, weights)
    valid = np.isfinite(acc)
    stats["acc_sum"][lead] += np.nansum(acc, axis=0)
    stats["acc_count"][lead] += valid.sum(axis=0)
    stats["n"][lead] += batch


def _finalize_extremes(
    extremes: dict[str, dict[str, float]], steps: int
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for name, values in extremes.items():
        samples = max(int(values["samples"]), 1)
        cells = max(int(values["selected_cells"]), 1)
        truth_abs = float(values["truth_abs"])
        result[name] = {
            "lead_hours": 6 * steps,
            "tail_quantile": 0.95,
            "samples": samples,
            "selected_cells": cells,
            "threshold": float(values["threshold"]) / samples,
            "amplitude_ratio": (
                float(values["pred_abs"]) / truth_abs if truth_abs > 1e-12 else float("nan")
            ),
            "rmse": float(np.sqrt(float(values["squared"]) / cells)),
        }
    return result


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, quantile: float) -> float:
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    flat = np.asarray(values, dtype=np.float64).ravel()
    flat_weights = np.asarray(weights, dtype=np.float64).ravel()
    order = np.argsort(flat)
    cumulative = np.cumsum(flat_weights[order])
    if cumulative.size == 0 or cumulative[-1] <= 0:
        return float("nan")
    index = int(np.searchsorted(cumulative / cumulative[-1], quantile))
    return float(flat[order[min(index, flat.size - 1)]])


def _finalize_stats(stats: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    n = np.maximum(stats["n"], 1)[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = np.where(stats["acc_count"] > 0, stats["acc_sum"] / stats["acc_count"], np.nan)
    return {
        "rmse": stats["rmse_sum"] / n,
        "bias": stats["bias_sum"] / n,
        "acc": acc,
        "n": stats["n"].copy(),
    }


def evaluate_checkpoint(
    config: ClimateConfig,
    checkpoint_path: Path,
    *,
    output: Path,
    markdown: Path,
    make_plots: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    data = load_weather_data(config)
    model, checkpoint = load_model_for_data(checkpoint_path, data)
    steps = config.eval.lead_steps
    test_indices = data.rollout_indices("test", steps)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        test_indices = test_indices[:limit]
    if test_indices.size == 0:
        raise ValueError("test split is too short for the requested lead time")
    channels = len(data.variables)
    methods = ("persistence", "climatology", "linear", "unet")
    stats = {name: _empty_stats(steps, channels) for name in methods}
    references = load_reference_scores(config.data.reference_dir)
    extreme_names = [name for name in ("t2m", "z500") if name in data.variables]
    extremes = {
        name: {
            "truth_abs": 0.0,
            "pred_abs": 0.0,
            "squared": 0.0,
            "threshold": 0.0,
            "selected_cells": 0,
            "samples": 0,
        }
        for name in extreme_names
    }
    linear = LinearBaseline(data).fit()

    case: dict[str, Any] = {}
    batch_size = config.eval.batch_size
    for start in range(0, test_indices.size, batch_size):
        indices = test_indices[start : start + batch_size]
        initial = data.state[indices]
        truth_all = data.state[indices[:, None] + np.arange(1, steps + 1)[None, :]]
        for method in ("persistence", "climatology", "linear"):
            forecasts = _baseline_forecasts(method, data, indices, initial, steps, linear)
            for lead in range(steps):
                prediction = np.moveaxis(forecasts[:, lead], -1, 1)
                truth = np.moveaxis(truth_all[:, lead], -1, 1)
                climatology = np.moveaxis(data.climatology_at(data.time[indices + lead + 1]), -1, 1)
                _update_stats(stats[method], prediction, truth, climatology, data.lat_weights, lead)
                if method == "persistence" and not case:
                    case = _make_case(data, indices[0], forecasts[0], method)
        forecasts = rollout_model(model, data, initial, steps)
        for lead in range(steps):
            prediction = np.moveaxis(forecasts[:, lead], -1, 1)
            truth = np.moveaxis(truth_all[:, lead], -1, 1)
            climatology = np.moveaxis(data.climatology_at(data.time[indices + lead + 1]), -1, 1)
            _update_stats(stats["unet"], prediction, truth, climatology, data.lat_weights, lead)
            if lead == steps - 1:
                for variable in extreme_names:
                    channel = data.variables.index(variable)
                    for sample in range(prediction.shape[0]):
                        truth_anomaly = truth[sample, channel] - climatology[sample, channel]
                        pred_anomaly = prediction[sample, channel] - climatology[sample, channel]
                        weights = np.broadcast_to(data.lat_weights[:, None], truth_anomaly.shape)
                        threshold = _weighted_quantile(
                            np.abs(truth_anomaly), weights, quantile=0.95
                        )
                        mask = np.abs(truth_anomaly) >= threshold
                        if not mask.any():
                            continue
                        extremes[variable]["threshold"] += threshold
                        extremes[variable]["truth_abs"] += float(np.abs(truth_anomaly[mask]).sum())
                        extremes[variable]["pred_abs"] += float(np.abs(pred_anomaly[mask]).sum())
                        extremes[variable]["squared"] += float(
                            ((pred_anomaly - truth_anomaly)[mask] ** 2).sum()
                        )
                        extremes[variable]["selected_cells"] += int(mask.sum())
                        extremes[variable]["samples"] += 1
            if not case:
                case = _make_case(data, indices[0], forecasts[0], "unet")
    # Fill the case with all methods for the same initial state.
    case = _complete_case(data, model, linear, test_indices[0], steps)
    report = {
        "dataset": "WeatherBench 2 / ERA5, 5.625 degree, 6-hourly",
        "test_years": list(config.data.test_years),
        "test_samples": int(test_indices.size),
        "variables": list(data.variables),
        "lead_times_hours": [6 * (lead + 1) for lead in range(steps)],
        "model_parameters": parameter_count(model),
        "checkpoint": str(checkpoint_path),
        "config_fingerprint": checkpoint["config_fingerprint"],
        "methods": {name: _finalize_stats(stats[name]) for name in methods},
        "extremes": _finalize_extremes(extremes, steps),
        "reference": references,
    }
    report["probabilistic"] = evaluate_mc_dropout(
        model,
        data,
        test_indices,
        config.eval.ensemble_members,
        seed=config.train.seed,
    )
    report["ensemble"] = evaluate_perturbation_ensemble(
        model,
        data,
        test_indices,
        members=config.eval.ensemble_members,
        stride=config.eval.ensemble_stride,
        steps=steps,
        seed=config.train.seed + 1,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")
    markdown.write_text(render_markdown(report), encoding="utf-8")
    if make_plots:
        from climatesim.plots import make_all_plots

        make_all_plots(report, case, data, output.parent / "figures")
    return report


def _make_case(data: WeatherData, index: int, forecast: np.ndarray, method: str) -> dict[str, Any]:
    return {
        "index": int(index),
        "time": str(data.time[index]),
        "method": method,
        "forecast": forecast,
    }


def _complete_case(
    data: WeatherData,
    model: torch.nn.Module,
    linear: LinearBaseline,
    index: int,
    steps: int,
) -> dict[str, Any]:
    initial = data.state[index : index + 1]
    truth = data.state[index + 1 : index + steps + 1]
    return {
        "index": int(index),
        "time": str(data.time[index]),
        "truth": truth,
        "persistence": persistence_forecast(initial[0], steps),
        "climatology": climatology_forecast(data, index, steps),
        "linear": linear.forecast(initial[0], steps),
        "unet": rollout_model(model, data, initial, steps)[0],
    }


def evaluate_mc_dropout(
    model: torch.nn.Module,
    data: WeatherData,
    indices: np.ndarray,
    members: int,
    *,
    seed: int = 7,
) -> dict[str, Any]:
    """MC-dropout ensemble at the first lead time (6 hours)."""

    if members < 2:
        raise ValueError("at least two ensemble members are required")
    torch.manual_seed(seed)
    sums = np.zeros(len(data.variables), dtype=np.float64)
    spread_sum = np.zeros(len(data.variables), dtype=np.float64)
    error_sum = np.zeros(len(data.variables), dtype=np.float64)
    count = 0
    batch_size = 64
    model.train()
    with torch.no_grad():
        for start in range(0, indices.size, batch_size):
            batch_indices = indices[start : start + batch_size]
            initial = data.state[batch_indices]
            truth = data.state[batch_indices + 1]
            members_raw = []
            for _ in range(members):
                prediction = model(_model_input(initial, data)).numpy().transpose(0, 2, 3, 1)
                physical = _enforce_physical_bounds(prediction * data.std + data.mean, data)
                members_raw.append(physical)
            ensemble = np.stack(members_raw, axis=0)  # M,B,H,W,C
            mean = ensemble.mean(axis=0)
            for sample in range(initial.shape[0]):
                ensemble_cf = np.moveaxis(ensemble[:, sample], -1, 1)
                truth_cf = np.moveaxis(truth[sample], -1, 0)
                mean_cf = np.moveaxis(mean[sample], -1, 0)
                sums += crps_ensemble(ensemble_cf, truth_cf, data.lat_weights)
                spread_sum += ensemble_spread(ensemble_cf, data.lat_weights)
                error_sum += weighted_rmse(mean_cf, truth_cf, data.lat_weights)
            count += initial.shape[0]
    model.eval()
    count = max(count, 1)
    return {
        "lead_hours": 6,
        "members": members,
        "method": "MC dropout; not a calibrated operational ensemble",
        "crps": {
            name: float(value) for name, value in zip(data.variables, sums / count, strict=True)
        },
        "spread": {
            name: float(value)
            for name, value in zip(data.variables, spread_sum / count, strict=True)
        },
        "rmse": {
            name: float(value)
            for name, value in zip(data.variables, error_sum / count, strict=True)
        },
    }


def evaluate_perturbation_ensemble(
    model: torch.nn.Module,
    data: WeatherData,
    indices: np.ndarray,
    *,
    members: int,
    stride: int,
    steps: int,
    noise_scale: float = 0.10,
    seed: int = 7,
) -> dict[str, Any]:
    """Diagnostic initial-condition ensemble with smoothed Gaussian noise.

    Each member perturbs the initial state by ``noise_scale`` times the
    train-only standard deviation, using spatially smoothed noise. This is a
    toy perturbation, not a calibrated data-assimilation ensemble, and it does
    not represent model error. CRPS is still useful as an honest diagnostic of
    whether the ensemble is under- or over-dispersive.
    """

    if members < 2:
        raise ValueError("at least two ensemble members are required")
    if stride < 1 or steps < 1:
        raise ValueError("stride and steps must be positive")
    selected = np.asarray(indices, dtype=np.int64)[::stride]
    if selected.size == 0:
        raise ValueError("no test states selected for the ensemble")
    rng = np.random.default_rng(seed)
    channels = len(data.variables)
    crps_sum = np.zeros((steps, channels), dtype=np.float64)
    spread_sum = np.zeros((steps, channels), dtype=np.float64)
    rmse_sum = np.zeros((steps, channels), dtype=np.float64)
    count = 0
    batch_size = 64
    for start in range(0, selected.size, batch_size):
        batch_indices = selected[start : start + batch_size]
        initial = data.state[batch_indices]
        truth_all = data.state[batch_indices[:, None] + np.arange(1, steps + 1)[None, :]]
        noise = rng.normal(size=(members, *initial.shape)).astype(np.float32)
        noise = gaussian_filter(
            noise,
            sigma=(0, 0, 1, 1, 0),
            mode=("nearest", "nearest", "reflect", "wrap", "nearest"),
        )
        noise /= max(float(noise.std()), 1e-6)
        perturbed = initial[None] + noise * (noise_scale * data.std)
        perturbed = _enforce_physical_bounds(perturbed, data)
        flat = perturbed.reshape(members * initial.shape[0], *initial.shape[1:])
        forecasts = rollout_model(model, data, flat, steps)
        forecasts = forecasts.reshape(members, initial.shape[0], steps, *initial.shape[1:])
        for lead in range(steps):
            for sample in range(initial.shape[0]):
                ensemble = np.moveaxis(forecasts[:, sample, lead], -1, 1)
                truth = np.moveaxis(truth_all[sample, lead], -1, 0)
                mean = np.moveaxis(forecasts[:, sample, lead].mean(axis=0), -1, 0)
                crps_sum[lead] += crps_ensemble(ensemble, truth, data.lat_weights)
                spread_sum[lead] += ensemble_spread(ensemble, data.lat_weights)
                rmse_sum[lead] += weighted_rmse(mean, truth, data.lat_weights)
        count += initial.shape[0]
    count = max(count, 1)
    crps = crps_sum / count
    spread = spread_sum / count
    rmse = rmse_sum / count
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(rmse > 1e-12, spread / rmse, np.nan)
    return {
        "method": "smoothed initial-condition perturbations; diagnostic, not calibrated",
        "members": members,
        "noise_scale_std": noise_scale,
        "samples": int(selected.size),
        "stride": stride,
        "lead_times_hours": [6 * (lead + 1) for lead in range(steps)],
        "crps": {name: crps[:, i] for i, name in enumerate(data.variables)},
        "spread": {name: spread[:, i] for i, name in enumerate(data.variables)},
        "rmse": {name: rmse[:, i] for i, name in enumerate(data.variables)},
        "spread_error_ratio": {name: ratio[:, i] for i, name in enumerate(data.variables)},
    }


def load_reference_scores(reference_dir: Path) -> dict[str, Any]:
    result: dict[str, Any] = {}
    files = {
        "persistence": "persistence_vs_era5_64x32_2020.nc",
        "climatology": "climatology_vs_era5_64x32_2020.nc",
        "hres": "hres_vs_era5_64x32_2020.nc",
    }
    for method, filename in files.items():
        path = reference_dir / filename
        if not path.is_file():
            continue
        with xr.open_dataset(path) as ds:
            values: dict[str, float] = {}
            for variable, (source_name, level) in REFERENCE_MAP.items():
                key = f"rmse.{source_name}"
                if key not in ds:
                    continue
                array = ds[key].sel(region="global")
                if "level" in array.dims:
                    if level is None:
                        continue
                    array = array.sel(level=level)
                if "lead_time" not in array.dims:
                    continue
                values[variable] = float(array.sel(lead_time=6, method="nearest").values)
            if values:
                result[method] = values
    return result


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def render_markdown(report: dict[str, Any]) -> str:
    names = report["variables"]
    leads = report["lead_times_hours"]
    first, last = 0, len(leads) - 1
    methods = report["methods"]
    lines = [
        "# Held-out WeatherBench 2 evaluation",
        "",
        f"- Test period: **{report['test_years'][0]}–{report['test_years'][1]}** "
        f"({report['test_samples']} initial states, all daily 6-hourly times)",
        f"- Variables: `{', '.join(names)}` on 5.625° (64×32), 6-hourly ERA5",
        f"- Checkpoint: `{report['checkpoint']}` ({report['model_parameters']:,} parameters)",
        "- Model selection used validation only; 2020 was never used for training or tuning.",
        "- Scores are latitude-weighted (cosine latitude); no random split is used.",
        "",
        "## Deterministic RMSE",
        "",
        "| Variable (unit) | 6 h persistence | 6 h climatology | 6 h linear | 6 h U-Net "
        f"| {leads[last]} h persistence | {leads[last]} h climatology "
        f"| {leads[last]} h linear | {leads[last]} h U-Net |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, variable in enumerate(names):
        row = [f"{variable} ({UNITS.get(variable, '')})"]
        for method in ("persistence", "climatology", "linear"):
            row.append(_format_value(variable, methods[method]["rmse"][first][i]))
        row.append(_format_value(variable, methods["unet"]["rmse"][first][i]))
        for method in ("persistence", "climatology", "linear"):
            row.append(_format_value(variable, methods[method]["rmse"][last][i]))
        row.append(_format_value(variable, methods["unet"]["rmse"][last][i]))
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        f"The final lead is {leads[last]} h. Precipitation is shown in mm/6h; the JSON",
        "report stores native ERA5 units (metres). Full curves are in",
        "`reports/figures/rmse_by_lead.png` and `acc_by_lead.png`.",
        "",
        "## Anomaly correlation (ACC)",
        "",
        f"| Variable | {leads[first]} h persistence | {leads[first]} h U-Net "
        f"| {leads[last]} h persistence | {leads[last]} h U-Net |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for i, variable in enumerate(names):
        row = [variable]
        for method in ("persistence", "unet"):
            row.append(_format_ratio(methods[method]["acc"][first][i]))
        for method in ("persistence", "unet"):
            row.append(_format_ratio(methods[method]["acc"][last][i]))
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "## U-Net RMSE change relative to persistence",
        "",
        "Positive values mean the U-Net is better. A negative value is reported as",
        "a real failure, not hidden by an aggregate score.",
        "",
        f"| Variable | {leads[first]} h | {leads[last]} h |",
        "| --- | ---: | ---: |",
    ]
    for i, variable in enumerate(names):
        row = [variable]
        for lead in (first, last):
            baseline = float(methods["persistence"]["rmse"][lead][i])
            model = float(methods["unet"]["rmse"][lead][i])
            change = (baseline - model) / baseline * 100 if baseline else float("nan")
            row.append("n/a" if not np.isfinite(change) else f"{change:+.1f}%")
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "## Extreme-anomaly audit",
        "",
        "Each initial state selects its own top 5% of absolute ERA5 anomalies at",
        f"the final lead ({leads[last]} h). The amplitude ratio is mean |forecast",
        "anomaly| / mean |truth anomaly|; a value below 1 indicates damping.",
        "",
        "| Variable | Tail threshold | Amplitude ratio | Tail RMSE |",
        "| --- | ---: | ---: | ---: |",
    ]
    for variable, values in report.get("extremes", {}).items():
        ratio = float(values["amplitude_ratio"])
        lines.append(
            f"| {variable} | {_format_value(variable, values['threshold'])} "
            f"| {'n/a' if not np.isfinite(ratio) else f'{ratio:.3f}'} "
            f"| {_format_value(variable, values['rmse'])} |"
        )
    lines += [
        "",
        "This is a coarse tail diagnostic over the whole sphere, not a cyclone,",
        "heatwave or regional event catalogue. It does not establish extreme-event",
        "skill, and a ratio near 1 would not prove physical realism.",
        "",
        "## Public WeatherBench 2 reference (2020, 6 h lead)",
        "",
        "| Variable (unit) | WB2 persistence | WB2 climatology | WB2 HRES |",
        "| --- | ---: | ---: | ---: |",
    ]
    ref = report.get("reference", {})
    for variable in names:
        row = [f"{variable} ({UNITS.get(variable, '')})"]
        for method in ("persistence", "climatology", "hres"):
            row.append(_format_value(variable, ref.get(method, {}).get(variable, float("nan"))))
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "WeatherBench 2 scores are evaluated on 00/12 UTC initial states; our test",
        "set uses all 00/06/12/18 UTC states. The reference is context, not a strict",
        "like-for-like ranking; our persistence and climatology are recomputed on",
        "exactly our test set. WB2 numbers are read from the local reference files.",
        "",
        "## Probabilistic diagnostics",
        "",
        "### Initial-condition perturbation ensemble",
        "",
        f"{report['ensemble']['samples']} test states (every "
        f"{report['ensemble']['stride']}th), {report['ensemble']['members']} members, "
        f"noise = {report['ensemble']['noise_scale_std']:.2f} × train standard deviation.",
        "",
        f"| Variable | CRPS {leads[first]} h | spread/RMSE {leads[first]} h "
        f"| CRPS {leads[last]} h | spread/RMSE {leads[last]} h |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    ensemble = report["ensemble"]
    for variable in names:
        row = [variable]
        for lead in (first, last):
            crps = float(ensemble["crps"][variable][lead])
            ratio = float(ensemble["spread_error_ratio"][variable][lead])
            row.append(_format_value(variable, crps))
            row.append("n/a" if not np.isfinite(ratio) else f"{ratio:.2f}")
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "A spread/RMSE ratio near 1 is desirable. Below 1 is under-dispersive;",
        "above 1 is over-dispersive. This ensemble perturbs only the initial state",
        "with smoothed Gaussian noise, so it is a diagnostic, not a calibrated",
        "operational ensemble and not evidence of reliable extreme-event forecasts.",
        "",
        "### MC-dropout probe (6 h)",
        "",
        "| Variable | MC-dropout CRPS | spread/RMSE |",
        "| --- | ---: | ---: |",
    ]
    prob = report["probabilistic"]
    for variable in names:
        spread = float(prob["spread"][variable])
        error = float(prob["rmse"][variable])
        ratio = spread / error if error else float("nan")
        ratio_text = "n/a" if not np.isfinite(ratio) else f"{ratio:.2f}"
        lines.append(
            f"| {variable} | {_format_value(variable, prob['crps'][variable])} | {ratio_text} |"
        )
    lines += [
        "",
        "MC dropout measures epistemic uncertainty in the network, not chaotic",
        "initial-condition uncertainty. It is kept as a cheap secondary probe.",
        "",
        "## What this does and does not establish",
        "",
        "- It establishes held-out 6 h to 72 h skill against persistence,",
        "  climatology and a pointwise linear baseline on one resolution and period.",
        "- It does not establish sub-seasonal, seasonal or climate skill. The model",
        "  was trained on 2010–2017 and tested on 2020; no future forcing scenario,",
        "  no CMIP6 experiment and no out-of-distribution climate test is included.",
        "- The 72 h rollout is an error-growth diagnostic, not evidence of stable",
        "  multi-week simulation. See `reports/rollout.md` for the long-run probe.",
        "- No data assimilation, conservation law, cyclone tracking, heatwave",
        "  catalogue or regional downscaling evaluation is claimed here.",
        "",
        "> Do not use these outputs for alerts, safety decisions or climate policy.",
        "> Refer to national meteorological services and the IPCC for those uses.",
        "",
    ]
    return "\n".join(lines)
