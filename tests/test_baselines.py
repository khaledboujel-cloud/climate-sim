from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climatesim.baselines import LinearBaseline, climatology_forecast, persistence_forecast
from climatesim.data import WeatherData


def test_persistence_repeats_the_initial_field_for_every_lead():
    initial = np.arange(12, dtype=np.float32).reshape(1, 3, 4)
    forecast = persistence_forecast(initial, steps=3)
    assert forecast.shape == (3, 1, 3, 4)
    for step in forecast:
        np.testing.assert_array_equal(step, initial)
    with pytest.raises(ValueError):
        persistence_forecast(initial, steps=0)


def test_climatology_forecast_reads_the_target_calendar_slots(synthetic_data: WeatherData):
    data = synthetic_data
    index = int(data.splits["val"].indices[10])
    steps = 4
    forecast = climatology_forecast(data, index, steps)
    expected = data.climatology_at(data.time[index + 1 : index + steps + 1])
    assert forecast.shape == (steps, 4, 8, len(data.variables))
    np.testing.assert_allclose(forecast, expected)
    assert np.isfinite(forecast).all()


def test_linear_baseline_fits_and_rolls_out_in_physical_units(synthetic_data: WeatherData):
    data = synthetic_data
    baseline = LinearBaseline(data).fit()
    index = int(data.splits["val"].indices[0])
    initial = data.state[index]
    normalized = baseline.predict_normalized(initial, steps=2)
    assert normalized.shape == (2, 4, 8, len(data.variables))
    assert np.isfinite(normalized).all()
    physical = baseline.forecast(initial, steps=2)
    assert physical.shape == normalized.shape
    if data.std[0] > 0:
        np.testing.assert_allclose(
            physical[0, ..., 0],
            normalized[0, ..., 0] * data.std[0] + data.mean[0],
            rtol=1e-4,
            atol=1e-3,
        )


def test_split_boundary_sample_is_excluded(synthetic_data: WeatherData):
    data = synthetic_data
    val = data.splits["val"].indices
    test = data.splits["test"].indices
    assert int(val[-1]) + 1 < int(test[0])
    assert pd.Timestamp(data.time[int(val[-1]) + 1]).year == 2011
    assert pd.Timestamp(data.time[int(test[0])]).year == 2012
