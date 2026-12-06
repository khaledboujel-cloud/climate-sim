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
        return f"{name} n'est pas meilleure que le U-Net"
    if count == total:
        return f"{name} reste meilleure sur toutes les variables"
    return f"{name} reste meilleure sur {count}/{total} variables"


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
        f"**Entraînement** : {training['parameters']:,} paramètres, meilleure "
        f"époque {training['best_epoch']}, loss de validation "
        f"`{training['best_val_loss']:.6f}`. Test 2020 : "
        f"{evaluation['test_samples']} états initiaux, {len(variables)} variables, "
        f"{leads[0]} h → {leads[last]} h.",
        "",
        f"### RMSE à {leads[first]} h et {leads[last]} h",
        "",
        f"| Variable | persistance {leads[first]} h | U-Net {leads[first]} h "
        f"| persistance {leads[last]} h | U-Net {leads[last]} h | Δ vs persistance |",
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
        "La climatologie saisonnière", climatology_better, len(variables)
    )
    linear_phrase = _comparison("la régression linéaire locale", linear_better, len(variables))
    lines += [
        "",
        f"À {leads[last]} h, le U-Net bat la persistance sur **{better}/{len(variables)}** "
        f"variables. {climatology_phrase} et {linear_phrase} à cette échéance. Les "
        "variables où le U-Net perd sont conservées et le tableau complet des "
        "baselines est dans [reports/eval.md](reports/eval.md).",
        "",
        "### Contrôle probabiliste à 72 h",
        "",
        "| Variable | CRPS ensemble | dispersion / RMSE |",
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
        f"Ensemble de {ensemble['members']} membres sur {ensemble['samples']} états "
        f"(un sur {ensemble['stride']}) avec des perturbations initiales lissées ; "
        "diagnostic non calibré, pas une prévision d'ensemble opérationnelle.",
        "",
        "### Stabilité à 30 jours",
        "",
        f"- Valeurs finies : **{rollout['finite']}** ; physiquement plausible : "
        f"**{rollout.get('plausible', 'n/a')}** ; plage globale de `t2m` : "
        f"**{rollout['t2m_min']:.1f}–{rollout['t2m_max']:.1f} K**.",
        f"- Verdict : {rollout['verdict']}.",
        f"- RMSE à 30 jours (`t2m`) : U-Net "
        f"`{rollout['final_day_rmse_unet']['t2m']:.2f} K`, persistance "
        f"`{rollout['final_day_rmse_persistence']['t2m']:.2f} K`.",
        f"- RMSE à 30 jours (`z500`) : U-Net "
        f"`{rollout['final_day_rmse_unet']['z500']:.1f} m² s⁻²`, persistance "
        f"`{rollout['final_day_rmse_persistence']['z500']:.1f} m² s⁻²`.",
        "- Un rollout fini, même physiquement non plausible, n'est pas une preuve de "
        "stabilité climatique ; la dérive et les biais de la dernière semaine sont dans "
        "[reports/rollout.md](reports/rollout.md).",
        "",
        "Scores détaillés, courbes et cartes : [reports/eval.md](reports/eval.md), "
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
