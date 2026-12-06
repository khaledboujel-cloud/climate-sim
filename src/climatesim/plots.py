"""Plots and animations for the WeatherBench 2 report."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from climatesim.data import WeatherData

METHODS = ("persistence", "climatology", "linear", "unet")
COLORS = {
    "persistence": "#7f7f7f",
    "climatology": "#9c6b2f",
    "linear": "#2f7d8c",
    "unet": "#c43c4b",
}


def _display(field: np.ndarray) -> np.ndarray:
    """Roll 0..360 longitude to -180..180 for a conventional map."""

    return np.roll(field, field.shape[-1] // 2, axis=-1)


def _plain_map(ax: Any, field: np.ndarray, title: str, cmap: str = "RdBu_r") -> None:
    image = ax.imshow(
        _display(field),
        origin="lower",
        extent=(-180, 180, -90, 90),
        cmap=cmap,
        aspect="auto",
    )
    ax.set_title(title, fontsize=9)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_yticks([-60, 0, 60])
    ax.grid(color="white", alpha=0.25, linewidth=0.5)
    plt.colorbar(image, ax=ax, fraction=0.035, pad=0.02)


def _cartopy_map(fig: Any, fields: list[np.ndarray], titles: list[str], cmap: str) -> Any | None:
    try:
        import cartopy.crs as ccrs
    except ImportError:
        return None
    projection = ccrs.PlateCarree()
    axes = fig.subplots(2, 3, subplot_kw={"projection": projection})
    for ax, field, title in zip(axes.flat, fields, titles, strict=False):
        image = ax.imshow(
            _display(field),
            origin="lower",
            extent=(-180, 180, -90, 90),
            transform=projection,
            cmap=cmap,
            aspect="auto",
        )
        with contextlib.suppress(Exception):
            ax.coastlines(resolution="110m", linewidth=0.4, color="0.2")
        ax.gridlines(draw_labels=False, linewidth=0.3, alpha=0.5)
        ax.set_title(title, fontsize=9)
        plt.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    return axes


def plot_score_curves(report: dict[str, Any], out: Path, metric: str = "rmse") -> None:
    variables = report["variables"]
    leads = report["lead_times_hours"]
    figure, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True)
    for ax, variable in zip(axes.flat, variables, strict=False):
        for method in METHODS:
            values = np.asarray(
                report["methods"][method][metric], dtype=float
            )[:, variables.index(variable)]
            if np.all(~np.isfinite(values)):
                continue
            ax.plot(leads, values, label=method, color=COLORS[method], linewidth=1.6)
        ax.set_title(variable)
        ax.set_xlabel("lead time (h)")
        ax.set_ylabel(metric.upper())
        ax.grid(alpha=0.25)
    axes.flat[-1].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower right", ncol=4, frameon=False)
    figure.suptitle("WeatherBench 2 64×32 / ERA5 2020 — held-out scores", y=0.995)
    figure.tight_layout()
    figure.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(figure)


def plot_case_maps(
    case: dict[str, Any], data: WeatherData, out: Path, variable: str = "t2m"
) -> None:
    channel = data.variables.index(variable)
    lead = -1
    lead_hours = 6 * case["truth"].shape[0]
    fields = [
        case["truth"][lead, :, :, channel],
        case["persistence"][lead, :, :, channel],
        case["climatology"][lead, :, :, channel],
        case["linear"][lead, :, :, channel],
        case["unet"][lead, :, :, channel],
    ]
    titles = [
        f"ERA5 truth, {data.variables[channel]} +{lead_hours} h",
        "Persistence",
        "Climatology",
        "Linear regression",
        "U-Net forecast",
    ]
    figure = plt.figure(figsize=(14, 7))
    axes = _cartopy_map(figure, fields, titles, "RdBu_r")
    if axes is None:
        grid = figure.subplots(2, 3)
        for ax, field, title in zip(grid.flat, fields, titles, strict=False):
            _plain_map(ax, field, title)
        grid.flat[-1].axis("off")
    figure.suptitle(
        f"Held-out 2020 case {case['time']} — {data.variables[channel]} at {lead_hours} h"
    )
    figure.tight_layout()
    figure.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_rollout_gif(
    case: dict[str, Any], data: WeatherData, out: Path, variable: str = "t2m"
) -> None:
    channel = data.variables.index(variable)
    frames = []
    vmin = np.nanmin(
        np.concatenate([case["truth"][..., channel].ravel(), case["unet"][..., channel].ravel()])
    )
    vmax = np.nanmax(
        np.concatenate([case["truth"][..., channel].ravel(), case["unet"][..., channel].ravel()])
    )
    for step in range(case["truth"].shape[0]):
        figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))
        for ax, field, title in (
            (axes[0], case["truth"][step, :, :, channel], "ERA5 truth"),
            (axes[1], case["unet"][step, :, :, channel], "U-Net"),
        ):
            image = ax.imshow(
                _display(field),
                origin="lower",
                extent=(-180, 180, -90, 90),
                cmap="RdBu_r",
                vmin=vmin,
                vmax=vmax,
                aspect="auto",
            )
            ax.set_title(f"{title}  +{6 * (step + 1)} h", fontsize=10)
            ax.set_xticks([-180, 0, 180])
            ax.set_yticks([-60, 0, 60])
            ax.grid(color="white", alpha=0.25, linewidth=0.5)
        figure.colorbar(image, ax=axes, fraction=0.035, pad=0.02)
        figure.suptitle(f"{variable} rollout, held-out 2020 initial state", fontsize=11)
        figure.tight_layout()
        figure.canvas.draw()
        frame = np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()
        frames.append(frame)
        plt.close(figure)
    from PIL import Image

    images = [Image.fromarray(frame) for frame in frames]
    images[0].save(
        out,
        save_all=True,
        append_images=images[1:],
        duration=500,
        loop=0,
        optimize=True,
    )


def zonal_spectrum(field: np.ndarray, latitude: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Longitude-resolved power spectrum averaged over latitude.

    A dissipation-heavy forecast loses power at small scales; this is a visual
    reality check, not a calibrated turbulence measurement.
    """

    values = np.asarray(field, dtype=np.float64)
    centered = values - values.mean(axis=-1, keepdims=True)
    power = np.abs(np.fft.rfft(centered, axis=-1)) ** 2 / values.shape[-1]
    weights = np.cos(np.deg2rad(np.asarray(latitude, dtype=np.float64)))
    weights = np.maximum(weights, 0.0)
    weights = weights / weights.sum()
    spectrum = np.sum(power * weights[:, None], axis=0)
    wavenumber = np.arange(spectrum.size)
    return wavenumber[1:], spectrum[1:]


def plot_spectrum(
    case: dict[str, Any], data: WeatherData, out: Path, variable: str = "t2m"
) -> None:
    channel = data.variables.index(variable)
    lead_hours = 6 * case["truth"].shape[0]
    truth = case["truth"][-1, :, :, channel]
    model = case["unet"][-1, :, :, channel]
    figure, ax = plt.subplots(figsize=(7, 4.5))
    for field, label, color in ((truth, "ERA5 truth", "#333333"), (model, "U-Net", "#c43c4b")):
        wavenumber, spectrum = zonal_spectrum(field, data.latitude)
        ax.loglog(wavenumber, spectrum, label=label, color=color, linewidth=1.4)
    ax.set_xlabel("zonal wavenumber")
    ax.set_ylabel("power")
    ax.set_title(
        f"{variable} zonal spectrum at {lead_hours} h — small scales are smoothed"
    )
    ax.grid(alpha=0.25, which="both")
    ax.legend(frameon=False)
    figure.tight_layout()
    figure.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(figure)


def make_all_plots(
    report: dict[str, Any],
    case: dict[str, Any],
    data: WeatherData,
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    last_lead = report["lead_times_hours"][-1]
    plot_score_curves(report, figures_dir / "rmse_by_lead.png", "rmse")
    plot_score_curves(report, figures_dir / "acc_by_lead.png", "acc")
    plot_case_maps(case, data, figures_dir / f"t2m_maps_{last_lead}h.png", "t2m")
    plot_spectrum(case, data, figures_dir / f"t2m_spectrum_{last_lead}h.png", "t2m")
    make_rollout_gif(case, data, figures_dir / "t2m_rollout.gif", "t2m")
