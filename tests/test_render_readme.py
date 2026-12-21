from __future__ import annotations

from scripts.render_readme import render


def _method(value: float) -> dict[str, list[list[float]]]:
    return {
        "rmse": [[value, value], [value, value]],
        "acc": [[0.5, 0.5], [0.5, 0.5]],
    }


def test_readme_block_keeps_per_variable_scores_and_failure_visible():
    evaluation = {
        "variables": ["t2m", "tp6"],
        "lead_times_hours": [6, 72],
        "test_samples": 10,
        "methods": {
            "persistence": _method(2.0),
            "climatology": _method(3.0),
            "linear": _method(2.5),
            "unet": _method(1.0),
        },
        "ensemble": {
            "members": 8,
            "samples": 10,
            "stride": 4,
            "crps": {"t2m": [0.1, 0.2], "tp6": [0.1, 0.2]},
            "spread_error_ratio": {"t2m": [0.5, 0.4], "tp6": [0.3, 0.2]},
        },
    }
    rollout = {
        "finite": True,
        "plausible": True,
        "verdict": "physically plausible finite rollout; multi-week skill is still not claimed",
        "t2m_min": 230.0,
        "t2m_max": 310.0,
        "final_day_rmse_unet": {"t2m": 2.0, "z500": 100.0},
        "final_day_rmse_persistence": {"t2m": 3.0, "z500": 200.0},
    }
    training = {"parameters": 1234, "best_epoch": 7, "best_val_loss": 0.01}
    text = render(evaluation, rollout, training)
    assert "1,234 parameters" in text
    assert "| t2m (K) | 2.000 | 1.000 |" in text
    assert "+50.0%" in text
    assert "2/2" in text
    assert "local linear regression is not better than the U-Net" in text
    assert "8-member ensemble over 10 states" in text
    assert "uncalibrated diagnostic" in text
