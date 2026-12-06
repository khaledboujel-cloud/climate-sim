"""Required baselines: persistence, climatology and pointwise linear regression."""

from __future__ import annotations

import numpy as np

from climatesim.data import WeatherData


def persistence_forecast(initial: np.ndarray, steps: int) -> np.ndarray:
    """Repeat the initial field for every lead time."""

    if steps < 1:
        raise ValueError("steps must be positive")
    return np.repeat(np.asarray(initial)[None], steps, axis=0)


def climatology_forecast(data: WeatherData, index: int, steps: int) -> np.ndarray:
    """Climatology at each target timestamp for one initial index."""

    if steps < 1:
        raise ValueError("steps must be positive")
    targets = data.time[index + 1 : index + steps + 1]
    return data.climatology_at(targets)


class LinearBaseline:
    """One linear map per grid cell from all channels to the next state.

    This is deliberately local and linear: it can capture a little persistence
    and cross-variable coupling, but it cannot represent advection. It is a
    stronger baseline than persistence on smooth fields and a useful control
    for the U-Net.
    """

    def __init__(self, data: WeatherData) -> None:
        self.data = data
        self.coefficients: np.ndarray | None = None

    def fit(self) -> LinearBaseline:
        normalized = self.data.normalized
        train = self.data.splits["train"].indices
        _, height, width, channels = normalized.shape
        coefficients = np.zeros((height, width, channels + 1, channels), dtype=np.float32)
        ones = np.ones((train.size, 1), dtype=np.float32)
        for row in range(height):
            for col in range(width):
                x = normalized[train, row, col, :]
                y = normalized[train + 1, row, col, :]
                design = np.concatenate([x, ones], axis=1)
                solution, *_ = np.linalg.lstsq(design, y, rcond=None)
                coefficients[row, col] = solution.astype(np.float32)
        self.coefficients = coefficients
        return self

    def predict_normalized(self, initial: np.ndarray, steps: int) -> np.ndarray:
        """Forecast one channel-last field; return normalized ``(steps,H,W,C)``."""

        if self.coefficients is None:
            raise RuntimeError("fit() must be called first")
        if steps < 1:
            raise ValueError("steps must be positive")
        current = (np.asarray(initial) - self.data.mean) / self.data.std
        forecasts = []
        for _ in range(steps):
            ones = np.ones((*current.shape[:-1], 1), dtype=np.float32)
            design = np.concatenate([current, ones], axis=-1)
            current = np.einsum("hwf,hwfc->hwc", design, self.coefficients, optimize=True)
            forecasts.append(current)
        return np.stack(forecasts, axis=0)

    def forecast(self, initial: np.ndarray, steps: int) -> np.ndarray:
        """Return physical ``(steps, H, W, C)`` forecasts with iterative rollout."""

        normalized = self.predict_normalized(initial, steps)
        return normalized * self.data.std + self.data.mean
