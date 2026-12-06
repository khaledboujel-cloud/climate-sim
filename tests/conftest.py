from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from climatesim.data import WeatherData

VARIABLES = ("t2m", "msl", "u10", "v10", "z500", "t850", "tp6")
STATIC = ("lsm", "z_surface")


@pytest.fixture
def synthetic_data() -> WeatherData:
    rng = np.random.default_rng(11)
    time = pd.date_range("2010-01-01", "2012-12-31 18:00", freq="6h").to_numpy()
    state = rng.normal(size=(time.size, 4, 8, len(VARIABLES))).astype(np.float32)
    state[..., 0] += 280.0
    state[..., 1] += 101000.0
    state[..., 4] += 55000.0
    state[..., 5] += 280.0
    static = rng.uniform(0, 1, size=(4, 8, len(STATIC))).astype(np.float32)
    return WeatherData(
        state,
        static,
        time,
        np.linspace(-60, 60, 4),
        np.arange(0, 360, 45),
        VARIABLES,
        STATIC,
        train_years=(2010, 2010),
        val_years=(2011, 2011),
        test_years=(2012, 2012),
    )
