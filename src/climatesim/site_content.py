"""Display values for the showcase site, derived from ``reports/*.json``.

This module is the site's view model: pure functions that turn report
dictionaries into formatted text, table bodies and the chart payload read by
``site/assets/app.js``. It knows nothing about files, HTML templates or the
command line. ``scripts/export_site_data.py`` loads the reports, injects these
values into ``site/index.html`` and writes ``site/assets/data.js``.

Data flow::

    reports/eval.json ──────────┐
    reports/rollout.json ───────┼─▶ chart_payload()   → window.CLIMATESIM in data.js
    reports/train_summary.json ───▶ inline_numbers()  → <span data-num="…"> texts
                                    table_rows()      → <!-- ROWS:… --> bodies
"""

from __future__ import annotations

from typing import Any

NBSP = "\u202f"
MINUS = "\u2212"
TP6_SCALE = 1000.0
UNITS = {
    "t2m": "K",
    "msl": "Pa",
    "u10": "m s⁻¹",
    "v10": "m s⁻¹",
    "z500": "m² s⁻²",
    "t850": "K",
    "tp6": "mm/6 h",
}
BIAS_LABELS = (
    "1<sup>er</sup> janv.",
    "1<sup>er</sup> avril",
    "1<sup>er</sup> juil.",
    "1<sup>er</sup> oct.",
)
RMSE_ORDER = ("persistence", "climatology", "linear", "unet")


# ---------------------------------------------------------------------------
# Formatting (French typography, matching the page)
# ---------------------------------------------------------------------------


def _scale(variable: str) -> float:
    """Precipitation is stored in metres in the reports and shown in mm/6 h."""
    return TP6_SCALE if variable == "tp6" else 1.0


def fmt(value: float, decimals: int = 3, *, signed: bool = False) -> str:
    text = f"{value:+,.{decimals}f}" if signed else f"{value:,.{decimals}f}"
    text = text.replace(",", NBSP).replace(".", ",")
    if text.startswith("-"):
        text = MINUS + text[1:]
    return text


def _scale_rows(rows: list[list[float]], variables: list[str]) -> list[list[float]]:
    return [
        [round(value * _scale(var), 6) for var, value in zip(variables, row, strict=True)]
        for row in rows
    ]


# ---------------------------------------------------------------------------
# Chart payload (only what site/assets/app.js reads)
# ---------------------------------------------------------------------------


def chart_payload(evaluation: dict[str, Any], rollout: dict[str, Any]) -> dict[str, Any]:
    variables = evaluation["variables"]
    methods = {
        name: {
            "rmse": _scale_rows(data["rmse"], variables),
            "acc": data["acc"],
        }
        for name, data in evaluation["methods"].items()
    }
    return {
        "meta": {
            "variables": variables,
            "lead_times_hours": evaluation["lead_times_hours"],
        },
        "methods": methods,
        "ensemble": {
            "spread_error_ratio": evaluation["ensemble"]["spread_error_ratio"],
        },
        "rollout": {
            "lead_days": rollout["lead_days"],
            "rmse_unet": _scale_rows(rollout["rmse_unet"], variables),
            "rmse_persistence": _scale_rows(rollout["rmse_persistence"], variables),
            "global_mean_unet": rollout["global_mean_unet"],
            "global_mean_truth": rollout["global_mean_truth"],
        },
    }


# ---------------------------------------------------------------------------
# Inline numbers: one token per <span data-num="…"> in index.html
# ---------------------------------------------------------------------------


def _hero_numbers(evaluation: dict[str, Any], training: dict[str, Any]) -> dict[str, str]:
    leads = evaluation["lead_times_hours"]
    ensemble = evaluation["ensemble"]
    return {
        "params_m": fmt(float(training["parameters"]) / 1e6, 2),
        "params_full": fmt(float(training["parameters"]), 0),
        "test_samples": fmt(float(evaluation["test_samples"]), 0),
        "test_year": str(evaluation["test_years"][0]),
        "lead_first": str(leads[0]),
        "lead_last": str(leads[-1]),
        "lead_count": str(len(leads)),
        "split_train": fmt(float(training["data"]["splits"]["train"]["samples"]), 0),
        "split_val": fmt(float(training["data"]["splits"]["val"]["samples"]), 0),
        "epochs": str(len(training["history"])),
        "best_epoch": str(training["best_epoch"]),
        "val_loss": fmt(float(training["best_val_loss"]), 6),
        "ensemble_members": str(ensemble["members"]),
        "ensemble_samples": str(ensemble["samples"]),
        "ensemble_noise": fmt(float(ensemble["noise_scale_std"]), 2),
    }


def _result_numbers(evaluation: dict[str, Any]) -> dict[str, str]:
    variables = evaluation["variables"]
    leads = evaluation["lead_times_hours"]
    first, last = 0, len(leads) - 1
    methods = evaluation["methods"]
    total = len(variables)

    def better_than(model: str, baseline: str) -> int:
        return sum(
            float(methods[model]["rmse"][last][i]) < float(methods[baseline]["rmse"][last][i])
            for i in range(total)
        )

    unet_best_first = sum(
        all(
            float(methods["unet"]["rmse"][first][i]) < float(methods[base]["rmse"][first][i])
            for base in ("persistence", "climatology", "linear")
        )
        for i in range(total)
    )
    return {
        "chip_6h_all": f"{unet_best_first}/{total}",
        "chip_72h_persistence": f"{better_than('unet', 'persistence')}/{total}",
        "chip_72h_climatology": f"{better_than('climatology', 'unet')}/{total}",
        "chip_72h_linear": f"{better_than('linear', 'unet')}/{total}",
    }


def _rollout_numbers(evaluation: dict[str, Any], rollout: dict[str, Any]) -> dict[str, str]:
    variables = evaluation["variables"]
    t2m = variables.index("t2m")
    steps = int(rollout["steps"])

    # Rollout marks follow the report convention: the end of the 4 * day-th step.
    def mark(day: int) -> int:
        return min(steps, 4 * day) - 1

    biases = [float(v) for v in rollout["final_week_t2m_bias"].values()]
    final_unet = rollout["final_day_rmse_unet"]
    final_persistence = rollout["final_day_rmse_persistence"]
    return {
        "rollout_days": str(rollout["days"]),
        "rollout_steps": str(steps),
        "t2m_min": fmt(float(rollout["t2m_min"]), 1),
        "t2m_max": fmt(float(rollout["t2m_max"]), 1),
        "rollout_t2m_d1": fmt(float(rollout["rmse_unet"][mark(1)][t2m]), 2),
        "rollout_t2m_d5": fmt(float(rollout["rmse_unet"][mark(5)][t2m]), 2),
        "rollout_t2m_d30": fmt(float(final_unet["t2m"]), 1),
        "pers_t2m_d1": fmt(float(rollout["rmse_persistence"][mark(1)][t2m]), 2),
        "pers_t2m_d5": fmt(float(rollout["rmse_persistence"][mark(5)][t2m]), 2),
        "pers_t2m_d30": fmt(float(final_persistence["t2m"]), 1),
        "pers_t2m_d30_exact": fmt(float(final_persistence["t2m"]), 2),
        "z500_30d_unet": fmt(float(final_unet["z500"]), 0),
        "z500_30d_persistence": fmt(float(final_persistence["z500"]), 0),
        "bias_min_1dp": fmt(min(biases), 1, signed=True),
        "bias_max_1dp": fmt(max(biases), 1, signed=True),
    }


def _uncertainty_numbers(evaluation: dict[str, Any]) -> dict[str, str]:
    variables = evaluation["variables"]
    first = 0
    ensemble = evaluation["ensemble"]
    probabilistic = evaluation["probabilistic"]
    extremes = evaluation["extremes"]
    ratios_first = {v: float(ensemble["spread_error_ratio"][v][first]) for v in variables}
    ratio_min_var = min(ratios_first, key=lambda v: ratios_first[v])
    ratio_max_var = max(ratios_first, key=lambda v: ratios_first[v])
    mc_ratios = [
        float(probabilistic["spread"][v]) / float(probabilistic["rmse"][v]) for v in variables
    ]
    return {
        "ratio_6h_min": fmt(ratios_first[ratio_min_var], 2),
        "ratio_6h_min_var": ratio_min_var,
        "ratio_6h_max": fmt(ratios_first[ratio_max_var], 2),
        "ratio_6h_max_var": ratio_max_var,
        "mc_ratio_min": fmt(min(mc_ratios), 2),
        "mc_ratio_max": fmt(max(mc_ratios), 2),
        "ext_tail_pct": f"{(1.0 - float(extremes['t2m']['tail_quantile'])) * 100:.0f}",
        "ext_t2m_pct": f"{float(extremes['t2m']['amplitude_ratio']) * 100:.0f}",
        "ext_z500_pct": f"{float(extremes['z500']['amplitude_ratio']) * 100:.0f}",
        "ext_t2m_rmse": fmt(float(extremes["t2m"]["rmse"]), 2),
        "ext_z500_rmse": fmt(float(extremes["z500"]["rmse"]), 0),
    }


def inline_numbers(
    evaluation: dict[str, Any],
    rollout: dict[str, Any],
    training: dict[str, Any],
) -> dict[str, str]:
    return {
        **_hero_numbers(evaluation, training),
        **_result_numbers(evaluation),
        **_rollout_numbers(evaluation, rollout),
        **_uncertainty_numbers(evaluation),
    }


# ---------------------------------------------------------------------------
# Table / list bodies: one entry per <!-- ROWS:name --> region in index.html
# ---------------------------------------------------------------------------


def _row_label(variable: str, *, unit: bool = True) -> str:
    suffix = f" <small>{UNITS[variable]}</small>" if unit else ""
    return f'<th scope="row">{variable}{suffix}</th>'


def _rmse_cells(methods: dict[str, Any], lead: int, index: int, variable: str) -> str:
    values = [float(methods[m]["rmse"][lead][index]) for m in RMSE_ORDER]
    best = min(values)
    cells = []
    for method, value in zip(RMSE_ORDER, values, strict=True):
        classes = (["best"] if value == best else []) + (["unet-col"] if method == "unet" else [])
        attr = f' class="{" ".join(classes)}"' if classes else ""
        cells.append(f"<td{attr}>{fmt(value * _scale(variable))}</td>")
    return "".join(cells)


def _rmse_table(evaluation: dict[str, Any]) -> str:
    variables = evaluation["variables"]
    first, last = 0, len(evaluation["lead_times_hours"]) - 1
    methods = evaluation["methods"]
    rows = []
    for i, variable in enumerate(variables):
        persistence = float(methods["persistence"]["rmse"][last][i])
        unet = float(methods["unet"]["rmse"][last][i])
        delta = (persistence - unet) / persistence * 100.0
        delta_class = "delta-good" if delta >= 0 else "delta-bad"
        rows.append(
            "              <tr>\n"
            f"                {_row_label(variable)}\n"
            f"                {_rmse_cells(methods, first, i, variable)}\n"
            f"                {_rmse_cells(methods, last, i, variable)}"
            f'<td class="{delta_class}">{fmt(delta, 1, signed=True)} %</td>\n'
            "              </tr>"
        )
    return "\n".join(rows)


def _wb2_table(evaluation: dict[str, Any]) -> str:
    variables = evaluation["variables"]
    reference = evaluation["reference"]
    columns = ("persistence", "climatology", "hres")
    rows = []
    for variable in variables:
        cells = "".join(
            f"<td>{fmt(float(reference[column][variable]) * _scale(variable))}</td>"
            for column in columns
        )
        rows.append(f"                <tr>{_row_label(variable)}{cells}</tr>")
    return "\n".join(rows)


def _crps_table(evaluation: dict[str, Any]) -> str:
    variables = evaluation["variables"]
    ensemble = evaluation["ensemble"]
    first, last = 0, len(ensemble["lead_times_hours"]) - 1
    rows = []
    for variable in variables:
        scale = _scale(variable)
        cells = (
            fmt(float(ensemble["crps"][variable][first]) * scale),
            fmt(float(ensemble["spread_error_ratio"][variable][first]), 2),
            fmt(float(ensemble["crps"][variable][last]) * scale),
            fmt(float(ensemble["spread_error_ratio"][variable][last]), 2),
        )
        rows.append(
            "                  <tr>"
            + _row_label(variable, unit=variable == "tp6")
            + "".join(f"<td>{c}</td>" for c in cells)
            + "</tr>"
        )
    return "\n".join(rows)


def _bias_list(rollout: dict[str, Any]) -> str:
    values = [float(v) for v in rollout["final_week_t2m_bias"].values()]
    peak = max(values) if values else 1.0
    rows = []
    for label, value in zip(BIAS_LABELS, values, strict=False):
        width = max(0.0, value) / peak * 100.0 if peak > 0 else 0.0
        width_text = f"{width:.1f}"
        if width_text.endswith(".0"):
            width_text = width_text[:-2]
        rows.append(
            f'                <div class="bias-item"><span>{label}</span><div class="bias-bar">'
            f'<span style="width:{width_text}%"></span></div>'
            f"<b>{fmt(value, 2, signed=True)} K</b></div>"
        )
    return "\n".join(rows)


def table_rows(evaluation: dict[str, Any], rollout: dict[str, Any]) -> dict[str, str]:
    return {
        "rmse": _rmse_table(evaluation),
        "wb2": _wb2_table(evaluation),
        "crps": _crps_table(evaluation),
        "bias": _bias_list(rollout),
    }
