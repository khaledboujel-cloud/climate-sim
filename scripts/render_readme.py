#!/usr/bin/env python
"""Inject generated results into README.md between stable markers.

Everything in the block comes from reports/eval.json, reports/rollout.json and
reports/train_summary.json. Re-running the pipeline and this script updates the
README numbers without hand editing.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from climatesim.evaluation import UNITS, _format_ratio, _format_value

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}; run the documented pipeline first")
    return json.loads(path.read_text(encoding="utf-8"))


def _change(baseline: float | None, model: float | None) -> str:
    if baseline is None or model is None or not baseline:
        return "n/a"
    return f"{(float(baseline) - float(model)) / float(baseline) * 100:+.1f}%"


def _comparison(name: str, count: int, total: int) -> str:
    if count == 0:
        return f"{name} is not better than the U-Net"
    if count == total:
        return f"{name} remains better on every variable"
    return f"{name} remains better on {count}/{total} variables"


def render(
    evaluation: dict[str, Any],
    rollout: dict[str, Any],
    training: dict[str, Any],
) -> str:
    variables = evaluation["variables"]
    leads = evaluation["lead_times_hours"]
    first, last = 0, len(leads) - 1
    methods = evaluation["methods"]
    lines = [
        f"**Training**: {training['parameters']:,} parameters, best epoch "
        f"{training['best_epoch']}, validation loss "
        f"`{training['best_val_loss']:.6f}`. 2020 test set: "
        f"{evaluation['test_samples']} initial states, {len(variables)} variables, "
        f"{leads[first]} h → {leads[last]} h.",
        "",
        f"### RMSE at {leads[first]} h and {leads[last]} h",
        "",
        f"| Variable | persistence {leads[first]} h | U-Net {leads[first]} h "
        f"| persistence {leads[last]} h | U-Net {leads[last]} h | Δ vs persistence |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, variable in enumerate(variables):
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{variable} ({UNITS.get(variable, '')})",
                    _format_value(variable, methods["persistence"]["rmse"][first][i]),
                    _format_value(variable, methods["unet"]["rmse"][first][i]),
                    _format_value(variable, methods["persistence"]["rmse"][last][i]),
                    _format_value(variable, methods["unet"]["rmse"][last][i]),
                    _change(
                        float(methods["persistence"]["rmse"][last][i]),
                        float(methods["unet"]["rmse"][last][i]),
                    ),
                ]
            )
            + " |"
        )
    better = sum(
        float(methods["unet"]["rmse"][last][i]) < float(methods["persistence"]["rmse"][last][i])
        for i in range(len(variables))
    )
    linear_better = sum(
        float(methods["linear"]["rmse"][last][i]) < float(methods["unet"]["rmse"][last][i])
        for i in range(len(variables))
    )
    climatology_better = sum(
        float(methods["climatology"]["rmse"][last][i])
        < float(methods["unet"]["rmse"][last][i])
        for i in range(len(variables))
    )
    climatology_phrase = _comparison(
        "Seasonal climatology", climatology_better, len(variables)
    )
    linear_phrase = _comparison("local linear regression", linear_better, len(variables))
    lines += [
        "",
        f"At {leads[last]} h, the U-Net beats persistence on **{better}/{len(variables)}** "
        f"variables. {climatology_phrase}, and {linear_phrase} at this lead time. "
        "Variables where the U-Net loses are kept, and the full baseline table is in "
        "[reports/eval.md](reports/eval.md).",
        "",
        f"### Probabilistic check at {leads[last]} h",
        "",
        "| Variable | Ensemble CRPS | spread / RMSE |",
        "| --- | ---: | ---: |",
    ]
    ensemble = evaluation["ensemble"]
    for variable in variables:
        lines.append(
            f"| {variable} | {_format_value(variable, ensemble['crps'][variable][last])} "
            f"| {_format_ratio(ensemble['spread_error_ratio'][variable][last])} |"
        )
    lines += [
        "",
        f"{ensemble['members']}-member ensemble over {ensemble['samples']} states "
        f"(one in {ensemble['stride']}) with smoothed initial perturbations; an "
        "uncalibrated diagnostic, not an operational ensemble forecast.",
        "",
        "### 30-day stability",
        "",
        f"- Finite values: **{rollout['finite']}**; physically plausible: "
        f"**{rollout.get('plausible', 'n/a')}**; global `t2m` range: "
        f"**{rollout['t2m_min']:.1f}–{rollout['t2m_max']:.1f} K**.",
        f"- Verdict: {rollout['verdict']}.",
        f"- 30-day RMSE (`t2m`): U-Net "
        f"`{rollout['final_day_rmse_unet']['t2m']:.2f} K`, persistence "
        f"`{rollout['final_day_rmse_persistence']['t2m']:.2f} K`.",
        f"- 30-day RMSE (`z500`): U-Net "
        f"`{rollout['final_day_rmse_unet']['z500']:.1f} m² s⁻²`, persistence "
        f"`{rollout['final_day_rmse_persistence']['z500']:.1f} m² s⁻²`.",
        "- A finite rollout, even a physically implausible one, is not evidence of "
        "climate stability; the drift and final-week biases are in "
        "[reports/rollout.md](reports/rollout.md).",
        "",
        "Detailed scores, curves and maps: [reports/eval.md](reports/eval.md), "
        "[reports/rollout.md](reports/rollout.md), `reports/figures/`.",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--eval", type=Path, default=Path("reports/eval.json"))
    parser.add_argument("--rollout", type=Path, default=Path("reports/rollout.json"))
    parser.add_argument("--train", type=Path, default=Path("reports/train_summary.json"))
    args = parser.parse_args()
    block = render(_load(args.eval), _load(args.rollout), _load(args.train))
    text = args.readme.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.DOTALL)
    if not pattern.search(text):
        raise ValueError(f"markers {START} / {END} not found in {args.readme}")
    replacement = f"{START}\n{block}\n{END}"
    args.readme.write_text(pattern.sub(replacement, text, count=1), encoding="utf-8")
    print(f"updated {args.readme}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
