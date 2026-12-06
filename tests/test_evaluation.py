from __future__ import annotations

import numpy as np
import pytest

from climatesim.evaluation import (
    _empty_stats,
    _finalize_extremes,
    _finalize_stats,
    _jsonable,
    _update_stats,
    _weighted_quantile,
    render_markdown,
)

VARIABLES = ["t2m", "msl", "u10", "v10", "z500", "t850", "tp6"]


def test_score_accumulation_keeps_channels_separate():
    weights = np.array([0.5, 0.5])
    stats = _empty_stats(steps=1, channels=2)
    prediction = np.zeros((1, 2, 2, 2))
    truth = np.ones((1, 2, 2, 2))
    truth[:, 1] *= 2.0
    climatology = np.zeros_like(truth)
    _update_stats(stats, prediction, truth, climatology, weights, lead=0)
    final = _finalize_stats(stats)
    np.testing.assert_allclose(final["rmse"][0], [1.0, 2.0])
    np.testing.assert_allclose(final["bias"][0], [-1.0, -2.0])
    assert np.isnan(final["acc"]).all()
    assert final["n"][0] == 1


def test_jsonable_converts_non_finite_values_to_null():
    assert _jsonable(float("nan")) is None
    assert _jsonable(np.float64("inf")) is None
    assert _jsonable({"ok": np.float32(1.5)}) == {"ok": 1.5}


def test_weighted_quantile_uses_weights_not_raw_counts():
    values = np.array([0.0, 1.0, 2.0, 3.0])
    weights = np.array([0.7, 0.1, 0.1, 0.1])
    # The 50th weighted percentile is still the first bin because it holds 70%.
    assert _weighted_quantile(values, weights, 0.5) == 0.0
    assert _weighted_quantile(values, weights, 0.95) == 3.0
    with pytest.raises(ValueError):
        _weighted_quantile(values, weights, 1.5)


def test_extreme_audit_reports_damping_and_tail_rmse():
    report = _finalize_extremes(
        {
            "t2m": {
                "truth_abs": 10.0,
                "pred_abs": 5.0,
                "squared": 40.0,
                "threshold": 2.0,
                "selected_cells": 10,
                "samples": 2,
            }
        },
        steps=12,
    )
    assert report["t2m"]["amplitude_ratio"] == 0.5
    assert report["t2m"]["rmse"] == 2.0
    assert report["t2m"]["lead_hours"] == 72


def test_markdown_reports_per_variable_scores_and_ensemble_caveat():
    steps, channels = 2, len(VARIABLES)
    methods = {}
    for name in ("persistence", "climatology", "linear", "unet"):
        base = 2.0 if name == "persistence" else 1.0
        methods[name] = {
            "rmse": np.full((steps, channels), base),
            "bias": np.full((steps, channels), 0.1),
            "acc": np.full((steps, channels), 0.5),
            "n": np.full(steps, 10),
        }
    report = {
        "test_years": [2020, 2020],
        "test_samples": 10,
        "variables": VARIABLES,
        "lead_times_hours": [6, 72],
        "model_parameters": 1000,
        "checkpoint": "checkpoints/test.pt",
        "reference": {
            "persistence": dict.fromkeys(VARIABLES, 1.0),
            "climatology": dict.fromkeys(VARIABLES, 1.0),
            "hres": dict.fromkeys(VARIABLES, 0.5),
        },
        "methods": methods,
        "probabilistic": {
            "crps": dict.fromkeys(VARIABLES, 0.2),
            "spread": dict.fromkeys(VARIABLES, 0.1),
            "rmse": dict.fromkeys(VARIABLES, 0.3),
        },
        "ensemble": {
            "samples": 10,
            "stride": 4,
            "members": 8,
            "noise_scale_std": 0.1,
            "crps": {name: [0.2, 0.4] for name in VARIABLES},
            "spread_error_ratio": {name: [0.5, 0.8] for name in VARIABLES},
        },
        "extremes": {
            "t2m": {"threshold": 2.0, "amplitude_ratio": 0.7, "rmse": 1.2},
        },
    }
    text = render_markdown(report)
    assert "The table above is the first variable" not in text
    assert "t2m (K)" in text
    assert "72 h linear" in text
    assert "Positive values mean the U-Net is better" in text
    assert "Amplitude ratio" in text
    assert "0.700" in text
    assert "not evidence of reliable extreme-event forecasts" in text
    assert "+50.0%" in text
