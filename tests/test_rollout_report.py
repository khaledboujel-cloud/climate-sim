from __future__ import annotations

import numpy as np

from scripts.rollout import render_markdown


def test_rollout_markdown_reports_stability_and_baseline_comparison():
    variables = ["t2m", "tp6"]
    steps = 8
    report = {
        "start_times": ["2020-01-01T00:00:00", "2020-04-01T00:00:00"],
        "days": 2,
        "steps": steps,
        "variables": variables,
        "finite": True,
        "plausible": True,
        "verdict": "physically plausible finite rollout; multi-week skill is still not claimed",
        "t2m_min": 230.0,
        "t2m_max": 310.0,
        "rmse_unet": np.ones((steps, 2)),
        "rmse_persistence": np.full((steps, 2), 2.0),
        "final_week_t2m_bias": {"2020-01-01T00:00:00": -0.5},
    }
    text = render_markdown(report)
    assert "Finite values: **True**" in text
    assert "t2m (K)" in text
    assert "tp6 (mm/6h)" in text
    assert "not a climate simulation" in text
    assert "2020-01-01T00:00:00" in text
