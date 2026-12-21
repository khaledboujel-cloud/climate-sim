"""Exporte les rapports JSON et les figures vers le site statique (site/).

Usage : python scripts/export_site_data.py
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SITE = ROOT / "site"

# Facteur d'affichage : les précipitations sont stockées en mètres dans les JSON.
DISPLAY_SCALE = {
    "t2m": 1.0,
    "msl": 1.0,
    "u10": 1.0,
    "v10": 1.0,
    "z500": 1.0,
    "t850": 1.0,
    "tp6": 1000.0,
}


def _scale_rows(rows: list[list[float]], variables: list[str]) -> list[list[float]]:
    """Met à l'échelle les lignes [échéance][variable] pour l'affichage."""
    return [
        [round(value * DISPLAY_SCALE[var], 6) for var, value in zip(variables, row, strict=True)]
        for row in rows
    ]


def build_payload() -> dict:
    evaluation = json.loads((REPORTS / "eval.json").read_text(encoding="utf-8"))
    rollout = json.loads((REPORTS / "rollout.json").read_text(encoding="utf-8"))
    training = json.loads((REPORTS / "train_summary.json").read_text(encoding="utf-8"))
    variables = evaluation["variables"]

    methods = {
        name: {
            "rmse": _scale_rows(data["rmse"], variables),
            "acc": data["acc"],
        }
        for name, data in evaluation["methods"].items()
    }

    reference = {
        name: {var: round(value * DISPLAY_SCALE[var], 6) for var, value in scores.items()}
        for name, scores in evaluation["reference"].items()
    }

    ensemble = evaluation["ensemble"]
    ensemble_out = {
        "lead_times_hours": ensemble["lead_times_hours"],
        "members": ensemble["members"],
        "samples": ensemble["samples"],
        "crps": {
            var: [round(v * DISPLAY_SCALE[var], 6) for v in values]
            for var, values in ensemble["crps"].items()
        },
        "spread_error_ratio": ensemble["spread_error_ratio"],
    }

    rollout_out = {
        "days": rollout["days"],
        "steps": rollout["steps"],
        "lead_days": rollout["lead_days"],
        "rmse_unet": _scale_rows(rollout["rmse_unet"], variables),
        "rmse_persistence": _scale_rows(rollout["rmse_persistence"], variables),
        "global_mean_unet": rollout["global_mean_unet"],
        "global_mean_truth": rollout["global_mean_truth"],
        "start_times": rollout["start_times"],
        "finite": rollout["finite"],
        "plausible": rollout["plausible"],
        "t2m_min": round(rollout["t2m_min"], 1),
        "t2m_max": round(rollout["t2m_max"], 1),
        "verdict": rollout["verdict"],
    }

    extremes = {
        var: {
            "threshold": round(item["threshold"], 3),
            "amplitude_ratio": round(item["amplitude_ratio"], 3),
            "rmse": round(item["rmse"] * DISPLAY_SCALE[var], 3),
        }
        for var, item in evaluation["extremes"].items()
    }

    return {
        "meta": {
            "test_samples": evaluation["test_samples"],
            "parameters": evaluation["model_parameters"],
            "lead_times_hours": evaluation["lead_times_hours"],
            "variables": variables,
            "best_epoch": training["best_epoch"],
            "best_val_loss": round(training["best_val_loss"], 6),
            "epochs": len(training["history"]),
            "history": [
                {
                    "epoch": row["epoch"],
                    "train_loss": row["train_loss"],
                    "val_loss": row["val_loss"],
                }
                for row in training["history"]
            ],
        },
        "methods": methods,
        "reference": reference,
        "extremes": extremes,
        "ensemble": ensemble_out,
        "rollout": rollout_out,
    }


def main() -> None:
    payload = build_payload()
    target = SITE / "assets" / "data.js"
    target.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    target.write_text(
        "// Généré par scripts/export_site_data.py depuis reports/*.json.\n"
        "// Ne pas éditer à la main : relancer le script après une nouvelle évaluation.\n"
        f"window.CLIMATESIM = {body};\n",
        encoding="utf-8",
    )

    figures_target = SITE / "assets" / "figures"
    figures_target.mkdir(parents=True, exist_ok=True)
    for figure in sorted((REPORTS / "figures").iterdir()):
        if figure.is_file():
            shutil.copy2(figure, figures_target / figure.name)

    print(f"Site data written: {target} ({target.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
