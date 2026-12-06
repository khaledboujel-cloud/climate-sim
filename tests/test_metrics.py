from __future__ import annotations

import numpy as np

from climatesim.metrics import (
    anomaly_correlation,
    crps_ensemble,
    ensemble_spread,
    spatial_weighted_mean,
    weighted_rmse,
)


def test_latitude_weighted_mean_uses_longitude_and_latitude_correctly():
    weights = np.array([0.75, 0.25])
    values = np.array([[1.0, 1.0], [0.0, 0.0]])
    assert spatial_weighted_mean(values, weights) == 0.75


def test_weighted_rmse_is_zero_for_exact_fields():
    weights = np.array([0.25, 0.25, 0.25, 0.25])
    field = np.ones((4, 3))
    assert weighted_rmse(field, field, weights) == 0.0


def test_acc_is_one_for_identical_anomalies_and_nan_for_constant():
    weights = np.array([0.5, 0.3, 0.2])
    truth = np.arange(12, dtype=float).reshape(3, 4)
    climatology = np.zeros_like(truth)
    assert np.isclose(anomaly_correlation(truth, truth, climatology, weights), 1.0)
    assert np.isnan(anomaly_correlation(np.zeros_like(truth), truth, climatology, weights))


def test_crps_is_zero_for_a_perfect_degenerate_ensemble():
    weights = np.array([0.5, 0.5])
    truth = np.ones((1, 2, 3))
    ensemble = np.repeat(truth[None], 4, axis=0)
    assert np.allclose(crps_ensemble(ensemble, truth, weights), 0.0)
    assert np.allclose(ensemble_spread(ensemble, weights), 0.0)


def test_crps_matches_the_two_member_identity():
    weights = np.array([0.5, 0.5])
    truth = np.ones((1, 2, 2))
    ensemble = np.stack([np.zeros((1, 2, 2)), np.full((1, 2, 2), 2.0)])
    # E|x-y| = 1 and E|x-x'| = (0 + 2 + 2 + 0) / 4 = 1, so CRPS = 0.5.
    assert np.allclose(crps_ensemble(ensemble, truth, weights), 0.5)
