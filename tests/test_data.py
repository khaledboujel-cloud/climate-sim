from __future__ import annotations

import numpy as np
import pandas as pd

from climatesim.data import WeatherDataset, year_mask


def test_temporal_splits_are_ordered_and_do_not_overlap(synthetic_data):
    train = synthetic_data.splits["train"]
    val = synthetic_data.splits["val"]
    test = synthetic_data.splits["test"]
    assert train.indices.max() < val.indices.min()
    assert val.indices.max() < test.indices.min()
    assert year_mask(synthetic_data.time, (2010, 2010)).sum() == 1460
    assert year_mask(synthetic_data.time, (2011, 2011)).sum() == 1460


def test_normalization_uses_training_years_only(synthetic_data):
    data = synthetic_data
    train = data.state[year_mask(data.time, data.train_years)]
    expected_mean = np.sum(train * data.lat_weights[None, :, None, None], axis=(0, 1, 2)) / (
        data.lat_weights.sum() * train.shape[0] * train.shape[2]
    )
    np.testing.assert_allclose(data.mean, expected_mean, rtol=1e-5, atol=1e-4)
    assert np.all(data.std > 0)


def test_dataset_returns_channel_first_normalized_example(synthetic_data):
    data = synthetic_data
    dataset = WeatherDataset(data, data.splits["val"].indices[:4], split="val")
    x, y = dataset[0]
    assert tuple(x.shape) == (len(data.variables) + len(data.static_variables), 4, 8)
    assert tuple(y.shape) == (len(data.variables), 4, 8)
    assert x.dtype.is_floating_point
    assert np.isfinite(x.numpy()).all()


def test_climatology_has_a_value_for_every_day_and_6h_bin(synthetic_data):
    data = synthetic_data
    assert data.climatology.shape == (366, 4, 4, 8, len(data.variables))
    values = data.climatology_at(pd.date_range("2012-01-01", periods=8, freq="6h").to_numpy())
    assert values.shape == (8, 4, 8, len(data.variables))
    assert np.isfinite(values).all()
