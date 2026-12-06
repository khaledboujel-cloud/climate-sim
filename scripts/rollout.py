#!/usr/bin/env python
"""Run a multi-week autoregressive rollout and report stability, not climate skill.

This script deliberately starts from four held-out 2020 initial states (one per
season) and runs the deterministic U-Net for a configurable number of days. It
measures error growth, global-mean drift, finite values and physical ranges.
It is a stability diagnostic, not a climate projection.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from climatesim.config import load_config
from climatesim.data import WeatherData, load_weather_data
from climatesim.evaluation import (
    _jsonable,
    load_model_for_data,
    rollout_model,
)
from climatesim.metrics import spatial_weighted_mean, weighted_rmse

START_DATES = ("2020-01-01T00", "2020-04-01T00", "2020-07-01T00", "2020-10-01T00")
UNITS = {
    "t2m": "K",
    "msl": "Pa",
    "u10": "m s-1",
    "v10": "m s-1",
    "z500": "m2 s-2",
    "t850": "K",
    "tp6": "mm/6h",
}


def _start_indices(data: WeatherData, count: int) -> np.ndarray:
    indices = []
    for value in START_DATES[:count]:
        matches = np.flatnonzero(data.time == np.datetime64(value))
        if matches.size == 0:
            raise ValueError(f"start date {value} is not in the dataset")
        indices.append(int(matches[0]))
    return np.asarray(indices, dtype=np.int64)


def _display(variable: str, value: float) -> float:
    return 1000.0 * value if variable == "tp6" else value


def _number(variable: str, value: float, digits: int = 3) -> str:
    value = _display(variable, float(value))
    if not np.isfinite(value):
        return "n/a"
    if abs(value) >= 1000:
        return f"{value:.0f}"
    return f"{value:.{digits}g}"


def run_rollout(
    data: WeatherData,
    model: Any,
    *,
    days: int,
    starts: int,
) -> dict[str, Any]:
    if days < 1:
        raise ValueError("days must be positive")
    steps = 4 * days
    indices = _start_indices(data, starts)
    if int(indices.max()) + steps >= data.time.size:
        raise ValueError("not enough held-out truth for this rollout length")
    initial = data.state[indices]
    truth = data.state[indices[:, None] + np.arange(1, steps + 1)[None, :]]
    forecast = rollout_model(model, data, initial, steps)
    persistence = np.repeat(initial[:, None], steps, axis=1)
    if forecast.shape != truth.shape:
        raise RuntimeError(f"forecast shape {forecast.shape} != truth {truth.shape}")

    rmse_unet = np.zeros((steps, len(data.variables)), dtype=np.float32)
    rmse_persistence = np.zeros_like(rmse_unet)
    mean_unet = np.zeros((steps, indices.size, len(data.variables)), dtype=np.float32)
    mean_truth = np.zeros_like(mean_unet)
    for lead in range(steps):
        model_fields = np.moveaxis(forecast[:, lead], -1, 1)
        truth_fields = np.moveaxis(truth[:, lead], -1, 1)
        persistence_fields = np.moveaxis(persistence[:, lead], -1, 1)
        rmse_unet[lead] = weighted_rmse(model_fields, truth_fields, data.lat_weights).mean(axis=0)
        rmse_persistence[lead] = weighted_rmse(
            persistence_fields, truth_fields, data.lat_weights
        ).mean(axis=0)
        mean_unet[lead] = spatial_weighted_mean(
            np.moveaxis(forecast[:, lead], -1, 1), data.lat_weights
        )
        mean_truth[lead] = spatial_weighted_mean(
            np.moveaxis(truth[:, lead], -1, 1), data.lat_weights
        )

    t2m = data.variables.index("t2m")
    bias = mean_unet[:, :, t2m] - mean_truth[:, :, t2m]
    final_week = slice(max(0, steps - 7 * 4), steps)
    finite = bool(np.isfinite(forecast).all())
    t2m_values = forecast[..., t2m]
    t2m_min = float(t2m_values.min())
    t2m_max = float(t2m_values.max())
    plausible = finite and t2m_min >= 150.0 and t2m_max <= 350.0
    report = {
        "start_times": [str(data.time[index]) for index in indices],
        "start_indices": indices.tolist(),
        "days": days,
        "steps": steps,
        "lead_days": [lead / 4 for lead in range(steps)],
        "variables": list(data.variables),
        "rmse_unet": rmse_unet,
        "rmse_persistence": rmse_persistence,
        "global_mean_unet": mean_unet,
        "global_mean_truth": mean_truth,
        "finite": finite,
        "plausible": bool(plausible),
        "t2m_min": t2m_min,
        "t2m_max": t2m_max,
        "final_week_t2m_bias": {
            str(data.time[index]): float(bias[final_week, i].mean())
            for i, index in enumerate(indices)
        },
        "final_day_rmse_unet": {
            variable: float(rmse_unet[-1, i]) for i, variable in enumerate(data.variables)
        },
        "final_day_rmse_persistence": {
            variable: float(rmse_persistence[-1, i]) for i, variable in enumerate(data.variables)
        },
        "verdict": (
            "physically plausible finite rollout; multi-week skill is still not claimed"
            if plausible
            else "finite but physically implausible rollout; the one-step model diverges"
        ),
    }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    variables = report["variables"]
    days = report["days"]
    steps = report["steps"]
    starts = len(report["start_times"])
    start_note = "four seasons" if starts == 4 else f"{starts} start states"
    selected_days = sorted({day for day in (1, 5, 10, days) if day <= days})
    selected = [min(steps, 4 * day) - 1 for day in selected_days]
    rmse_unet = np.asarray(report["rmse_unet"])
    rmse_persistence = np.asarray(report["rmse_persistence"])
    header = "| Variable " + "".join(
        f"| {day} d U-Net | {day} d persistence " for day in selected_days
    ) + "|"
    divider = "| --- " + "| ---: | ---: " * len(selected_days) + "|"
    lines = [
        "# Long-rollout stability probe",
        "",
        f"- Start states: {', '.join(f'`{value}`' for value in report['start_times'])}",
        f"- Length: {days} days ({steps} × 6 h steps), {start_note}",
        f"- Finite values: **{report['finite']}**",
        f"- Physically plausible: **{report.get('plausible', 'n/a')}**",
        f"- Global t2m range: **{report['t2m_min']:.1f}–{report['t2m_max']:.1f} K**",
        f"- Verdict: {report['verdict']}",
        "- This is a stability diagnostic, not a climate simulation. The model",
        "  has no external forcing, no ocean coupling and no conservation scheme.",
        "",
        "## RMSE by variable and lead",
        "",
        header,
        divider,
    ]
    for i, variable in enumerate(variables):
        row = [f"{variable} ({UNITS.get(variable, '')})"]
        for lead in selected:
            row.append(_number(variable, rmse_unet[lead, i]))
            row.append(_number(variable, rmse_persistence[lead, i]))
        lines.append("| " + " | ".join(row) + " |")
    lines += [
        "",
        "## Global-mean t2m drift",
        "",
        "Mean bias (model − ERA5) over the final week, by start:",
        "",
        "| Start | t2m bias (K) |",
        "| --- | ---: |",
    ]
    for start, value in report["final_week_t2m_bias"].items():
        lines.append(f"| {start} | {value:+.2f} |")
    lines += [
        "",
        "## Reading the result",
        "",
        f"- {report['verdict']}. A finite {days}-day rollout is not evidence of a stable",
        "  climate model. Persistent large biases or growing RMSE after the first week",
        "  are the expected failure modes and are reported rather than hidden.",
        "- The U-Net was trained for one-step prediction; autoregressive error growth",
        "  is not corrected by this diagnostic.",
        "- No claim about El Niño, seasonal forecasts, future warming or extreme",
        "  events is made here.",
        "",
        "> Do not use these outputs for alerts, safety decisions or climate policy.",
        "",
    ]
    return "\n".join(lines)


def make_plots(report: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    variables = report["variables"]
    days = np.asarray(report["lead_days"])
    figure, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True)
    for i, variable in enumerate(variables):
        ax = axes.flat[i]
        scale = 1000.0 if variable == "tp6" else 1.0
        ax.plot(days, report["rmse_unet"][:, i] * scale, label="U-Net", color="#c43c4b")
        ax.plot(
            days,
            report["rmse_persistence"][:, i] * scale,
            label="persistence",
            color="#7f7f7f",
        )
        ax.set_title(f"{variable} ({UNITS.get(variable, '')})")
        ax.set_xlabel("lead time (days)")
        ax.set_ylabel("RMSE")
        ax.grid(alpha=0.25)
    axes.flat[0].legend(frameon=False)
    axes.flat[-1].axis("off")
    figure.suptitle(
        f"{report['days']}-day deterministic rollout — error growth is a diagnostic", y=0.995
    )
    figure.tight_layout()
    figure.savefig(out_dir / "rollout_rmse.png", dpi=150, bbox_inches="tight")
    plt.close(figure)

    t2m = variables.index("t2m")
    figure, ax = plt.subplots(figsize=(10, 4))
    for i, start in enumerate(report["start_times"]):
        ax.plot(days, report["global_mean_unet"][:, i, t2m], label=f"U-Net {start[:10]}")
        ax.plot(days, report["global_mean_truth"][:, i, t2m], linestyle="--", alpha=0.65)
    ax.set_xlabel("lead time (days)")
    ax.set_ylabel("global-mean t2m (K)")
    ax.set_title("Global-mean temperature drift (dashed = ERA5 truth)")
    ax.grid(alpha=0.25)
    ax.legend(ncol=2, fontsize=8, frameon=False)
    figure.tight_layout()
    figure.savefig(out_dir / "rollout_t2m_drift.png", dpi=150, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    # Windows consoles default to cp1252 and cannot print the typographic
    # minus sign used in the report.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/climatesim.pt"))
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--starts", type=int, default=4, choices=[1, 2, 3, 4])
    parser.add_argument("--out", type=Path, default=Path("reports/rollout.json"))
    parser.add_argument("--markdown", type=Path, default=Path("reports/rollout.md"))
    parser.add_argument("--figures", type=Path, default=Path("reports/figures"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    data = load_weather_data(config)
    model, _ = load_model_for_data(args.checkpoint, data)
    report = run_rollout(data, model, days=args.days, starts=args.starts)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(_jsonable(report), indent=2) + "\n", encoding="utf-8")
    args.markdown.write_text(render_markdown(report), encoding="utf-8")
    if not args.no_plots:
        make_plots(report, args.figures)
    print(render_markdown(report))
    print(f"json: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
