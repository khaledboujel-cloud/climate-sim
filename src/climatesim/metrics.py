"""Verification metrics for gridded weather fields.

All spatial metrics take a normalized cosine-latitude weight vector. A grid
cell near the pole therefore has much less influence than one near the
equator. Missing/zero denominator cases are reported as NaN instead of being
silently converted into a perfect score.
"""

from __future__ import annotations

import numpy as np


def _weights_2d(weights: np.ndarray) -> np.ndarray:
    array = np.asarray(weights, dtype=np.float64)
    if array.ndim != 1 or array.size < 2:
        raise ValueError("weights must be a one-dimensional latitude vector")
    return array[:, None]


def spatial_weighted_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted mean over the last two axes, preserving leading dimensions."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim < 2:
        raise ValueError("values need at least latitude and longitude axes")
    w = _weights_2d(weights)
    # The weights are normalized over latitude only; sum over longitude adds
    # the number of longitudes, so divide by both factors.
    return np.sum(array * w, axis=(-2, -1)) / (w.sum() * array.shape[-1])


def weighted_rmse(prediction: np.ndarray, truth: np.ndarray, weights: np.ndarray) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if prediction.shape != truth.shape:
        raise ValueError(f"shape mismatch: {prediction.shape} vs {truth.shape}")
    return np.sqrt(np.maximum(spatial_weighted_mean((prediction - truth) ** 2, weights), 0.0))


def weighted_mse(prediction: np.ndarray, truth: np.ndarray, weights: np.ndarray) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if prediction.shape != truth.shape:
        raise ValueError(f"shape mismatch: {prediction.shape} vs {truth.shape}")
    return spatial_weighted_mean((prediction - truth) ** 2, weights)


def weighted_bias(prediction: np.ndarray, truth: np.ndarray, weights: np.ndarray) -> np.ndarray:
    prediction = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if prediction.shape != truth.shape:
        raise ValueError(f"shape mismatch: {prediction.shape} vs {truth.shape}")
    return spatial_weighted_mean(prediction - truth, weights)


def anomaly_correlation(
    prediction: np.ndarray,
    truth: np.ndarray,
    climatology: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Weighted spatial ACC for one or many fields.

    ``prediction`` and ``truth`` are ``(..., H, W)``; ``climatology`` broadcasts
    against them. A constant anomaly field returns NaN, not 1.
    """

    prediction = np.asarray(prediction, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    climatology = np.asarray(climatology, dtype=np.float64)
    if prediction.shape != truth.shape:
        raise ValueError(f"shape mismatch: {prediction.shape} vs {truth.shape}")
    pred_anomaly = prediction - climatology
    true_anomaly = truth - climatology
    w = _weights_2d(weights)
    numerator = np.sum(pred_anomaly * true_anomaly * w, axis=(-2, -1))
    pred_var = np.sum(pred_anomaly**2 * w, axis=(-2, -1))
    true_var = np.sum(true_anomaly**2 * w, axis=(-2, -1))
    denominator = np.sqrt(np.maximum(pred_var * true_var, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        result = numerator / denominator
    return np.where(denominator > 1e-12, result, np.nan)


def crps_ensemble(ensemble: np.ndarray, truth: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """CRPS for an ensemble of one field.

    ``ensemble`` is ``(M, C, H, W)`` and ``truth`` is ``(C, H, W)``. The result
    has one value per channel. This is the finite-ensemble CRPS identity:
    E|x-y| - 0.5 E|x-x'|.
    """

    ensemble = np.asarray(ensemble, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)
    if ensemble.ndim != 4 or truth.ndim != 3:
        raise ValueError("expected ensemble (M,C,H,W) and truth (C,H,W)")
    if ensemble.shape[1:] != truth.shape or ensemble.shape[0] < 2:
        raise ValueError("ensemble/truth shapes are inconsistent or too small")
    first = np.mean(np.abs(ensemble - truth[None]), axis=0)
    pairwise = np.abs(ensemble[:, None] - ensemble[None, :]).mean(axis=(0, 1))
    return np.asarray(spatial_weighted_mean(first - 0.5 * pairwise, weights))


def ensemble_spread(ensemble: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Weighted mean ensemble standard deviation per channel."""

    ensemble = np.asarray(ensemble, dtype=np.float64)
    if ensemble.ndim != 4:
        raise ValueError("expected ensemble (M,C,H,W)")
    spread = np.std(ensemble, axis=0)
    return np.asarray(spatial_weighted_mean(spread, weights))
