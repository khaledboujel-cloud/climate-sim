"""WeatherBench 2 data loading, temporal splits and normalization.

The data file is a small channel-last NetCDF produced by
``scripts/download_wb2.py``. This module never chooses a random split: weather
is strongly autocorrelated, so train/validation/test are separated by year and
the boundary sample is excluded when its target falls in the next split.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
from torch.utils.data import Dataset

from climatesim.config import ClimateConfig


@dataclass(frozen=True, slots=True)
class Split:
    name: str
    years: tuple[int, int]
    indices: np.ndarray


def latitude_weights(latitude: np.ndarray) -> np.ndarray:
    """Cosine latitude weights normalized to sum to one."""

    lat = np.asarray(latitude, dtype=np.float64)
    if lat.ndim != 1 or lat.size < 2:
        raise ValueError("latitude must be a one-dimensional array")
    weights = np.cos(np.deg2rad(lat))
    weights = np.maximum(weights, 0.0)
    total = weights.sum()
    if total <= 0:
        raise ValueError("latitude weights sum to zero")
    return (weights / total).astype(np.float64)


def _year_array(time: np.ndarray) -> np.ndarray:
    return time.astype("datetime64[Y]").astype(np.int64) + 1970


def year_mask(time: np.ndarray, years: tuple[int, int]) -> np.ndarray:
    years_array = _year_array(time)
    return (years_array >= years[0]) & (years_array <= years[1])


def split_indices(time: np.ndarray, years: tuple[int, int]) -> np.ndarray:
    """Indices whose input and target both live inside the year range."""

    mask = year_mask(time, years)
    if mask.size < 2:
        return np.zeros(0, dtype=np.int64)
    valid = mask[:-1] & mask[1:]
    return np.flatnonzero(valid).astype(np.int64)


def assert_temporal_order(splits: Iterable[Split]) -> None:
    ordered = list(splits)
    for previous, following in pairwise(ordered):
        if previous.years[1] >= following.years[0]:
            raise ValueError(
                f"{previous.name} ends in {previous.years[1]} but "
                f"{following.name} starts in {following.years[0]}"
            )
        if (
            previous.indices.size
            and following.indices.size
            and previous.indices.max() >= following.indices.min()
        ):
            raise ValueError(f"index leakage between {previous.name} and {following.name}")


class WeatherData:
    """Raw fields, train-only statistics, climatology and temporal splits."""

    def __init__(
        self,
        state: np.ndarray,
        static: np.ndarray,
        time: np.ndarray,
        latitude: np.ndarray,
        longitude: np.ndarray,
        variables: tuple[str, ...],
        static_variables: tuple[str, ...],
        *,
        train_years: tuple[int, int],
        val_years: tuple[int, int],
        test_years: tuple[int, int],
    ) -> None:
        if state.ndim != 4:
            raise ValueError(f"state must be (time, lat, lon, channel), got {state.shape}")
        if static.ndim != 3:
            raise ValueError(f"static must be (lat, lon, channel), got {static.shape}")
        if state.shape[1:3] != static.shape[:2]:
            raise ValueError("state and static grids differ")
        if state.shape[3] != len(variables) or static.shape[2] != len(static_variables):
            raise ValueError("channel names do not match array shapes")
        if len(time) != state.shape[0]:
            raise ValueError("time coordinate does not match state")
        self.state = np.asarray(state, dtype=np.float32)
        self.static = np.asarray(static, dtype=np.float32)
        self.time = np.asarray(time, dtype="datetime64[ns]")
        self.latitude = np.asarray(latitude, dtype=np.float32)
        self.longitude = np.asarray(longitude, dtype=np.float32)
        self.variables = tuple(variables)
        self.static_variables = tuple(static_variables)
        self.train_years = train_years
        self.val_years = val_years
        self.test_years = test_years
        self.lat_weights = latitude_weights(self.latitude)
        train_state = self._train_state()
        self.mean, self.std = self._weighted_stats(train_state)
        self.static_mean, self.static_std = self._static_stats()
        self.splits = {
            "train": Split("train", train_years, split_indices(self.time, train_years)),
            "val": Split("val", val_years, split_indices(self.time, val_years)),
            "test": Split("test", test_years, split_indices(self.time, test_years)),
        }
        assert_temporal_order(self.splits.values())
        if any(split.indices.size == 0 for split in self.splits.values()):
            raise ValueError("one or more temporal splits are empty")

    def _train_state(self) -> np.ndarray:
        mask = year_mask(self.time, self.train_years)
        if not mask.any():
            raise ValueError("training years contain no samples")
        return self.state[mask]

    def _weighted_stats(self, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        weights = self.lat_weights[None, :, None, None]
        denominator = weights.sum() * values.shape[0] * values.shape[2]
        mean = np.sum(values * weights, axis=(0, 1, 2)) / denominator
        variance = np.sum((values - mean) ** 2 * weights, axis=(0, 1, 2)) / denominator
        return mean.astype(np.float32), np.maximum(variance, 1e-8).astype(np.float32) ** 0.5

    def _static_stats(self) -> tuple[np.ndarray, np.ndarray]:
        weights = self.lat_weights[:, None, None]
        denominator = weights.sum() * self.static.shape[1]
        mean = np.sum(self.static * weights, axis=(0, 1)) / denominator
        variance = np.sum((self.static - mean) ** 2 * weights, axis=(0, 1)) / denominator
        return mean.astype(np.float32), np.maximum(variance, 1e-8).astype(np.float32) ** 0.5

    @cached_property
    def normalized(self) -> np.ndarray:
        return ((self.state - self.mean) / self.std).astype(np.float32)

    @cached_property
    def normalized_static(self) -> np.ndarray:
        return ((self.static - self.static_mean) / self.static_std).astype(np.float32)

    @cached_property
    def climatology(self) -> np.ndarray:
        """Day-of-year x 6-hour-bin mean, fitted only on training years."""

        days = pd.DatetimeIndex(self.time).day_of_year.to_numpy()
        hours = pd.DatetimeIndex(self.time).hour.to_numpy() // 6
        n_days, n_bins = 366, 4
        total = np.zeros((n_days, n_bins, *self.state.shape[1:]), dtype=np.float64)
        count = np.zeros((n_days, n_bins), dtype=np.int64)
        for index in self.splits["train"].indices:
            day, hour = int(days[index]) - 1, int(hours[index])
            total[day, hour] += self.state[index]
            count[day, hour] += 1
        result = np.zeros_like(total, dtype=np.float32)
        for day in range(n_days):
            for hour in range(n_bins):
                if count[day, hour]:
                    result[day, hour] = (total[day, hour] / count[day, hour]).astype(np.float32)
                else:
                    fallback_day = 364 if day == 365 else max(0, day - 1)
                    result[day, hour] = result[fallback_day, hour]
        return result

    def climatology_at(self, time_values: np.ndarray) -> np.ndarray:
        days = pd.DatetimeIndex(time_values).day_of_year.to_numpy()
        hours = pd.DatetimeIndex(time_values).hour.to_numpy() // 6
        return self.climatology[days - 1, hours]

    def _dataset(
        self, split: str, *, augment: bool = False, rollout_steps: int = 1
    ) -> WeatherDataset:
        return WeatherDataset(
            self,
            self.rollout_indices(split, rollout_steps),
            split=split,
            augment=augment,
            rollout_steps=rollout_steps,
        )

    def rollout_indices(self, split: str, steps: int) -> np.ndarray:
        """Split indices whose whole ``steps``-long target window stays in-split.

        Without this filter a multi-step rollout could train on a target from the
        next year and silently leak the validation/test boundary.
        """

        if steps < 1:
            raise ValueError("rollout steps must be positive")
        window = self.splits[split].indices
        window = window[window + steps < self.time.size]
        inside = year_mask(self.time, self.splits[split].years)
        return window[inside[window + steps]]

    def datasets(
        self, *, rollout_steps: int = 1
    ) -> tuple[WeatherDataset, WeatherDataset, WeatherDataset]:
        return (
            self._dataset("train", augment=True, rollout_steps=rollout_steps),
            self._dataset("val", rollout_steps=rollout_steps),
            self._dataset("test", rollout_steps=rollout_steps),
        )

    def summary(self) -> dict[str, object]:
        return {
            "variables": self.variables,
            "static_variables": self.static_variables,
            "times": int(self.time.size),
            "latitude": [float(self.latitude[0]), float(self.latitude[-1])],
            "longitude": [float(self.longitude[0]), float(self.longitude[-1])],
            "splits": {
                name: {
                    "years": split.years,
                    "samples": int(split.indices.size),
                    "first_index": int(split.indices[0]),
                    "last_index": int(split.indices[-1]),
                }
                for name, split in self.splits.items()
            },
            "mean": {
                name: float(value) for name, value in zip(self.variables, self.mean, strict=True)
            },
            "std": {
                name: float(value) for name, value in zip(self.variables, self.std, strict=True)
            },
        }


class WeatherDataset(Dataset):
    """One normalized state -> one or more future normalized states."""

    def __init__(
        self,
        data: WeatherData,
        indices: np.ndarray,
        *,
        split: str,
        augment: bool = False,
        rollout_steps: int = 1,
    ) -> None:
        if rollout_steps < 1:
            raise ValueError("rollout_steps must be positive")
        self.data = data
        self.indices = np.asarray(indices, dtype=np.int64)
        self.split = split
        self.augment = augment
        self.rollout_steps = rollout_steps
        self.rng = np.random.default_rng(0)

    def __len__(self) -> int:
        return int(self.indices.size)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor]:
        index = int(self.indices[item])
        current = self.data.normalized[index]
        targets = self.data.normalized[index + 1 : index + 1 + self.rollout_steps]
        # Longitude roll is not applied: it is only a symmetry for a full,
        # physically consistent sphere, and land/sea mismatch would remain.
        inputs = np.concatenate([current, self.data.normalized_static], axis=-1)
        x = np.ascontiguousarray(inputs.transpose(2, 0, 1))
        if self.rollout_steps == 1:
            y = np.ascontiguousarray(targets[0].transpose(2, 0, 1))
        else:
            y = np.ascontiguousarray(targets.transpose(0, 3, 1, 2))
        return torch.from_numpy(x), torch.from_numpy(y)


def load_weather_data(config: ClimateConfig) -> WeatherData:
    path = Path(config.data.path)
    if not path.is_file():
        raise FileNotFoundError(
            f"missing {path}; run scripts/download_wb2.py --accept-license first"
        )
    with xr.open_dataset(path) as ds:
        variables = tuple(str(item) for item in ds.channel.values)
        static_variables = tuple(str(item) for item in ds.static_channel.values)
        missing = [name for name in config.data.variables if name not in variables]
        missing_static = [
            name for name in config.data.static_variables if name not in static_variables
        ]
        if missing or missing_static:
            raise ValueError(f"dataset missing variables {missing + missing_static}")
        state = ds.state.sel(channel=list(config.data.variables)).to_numpy()
        static = ds.static.sel(static_channel=list(config.data.static_variables)).to_numpy()
        time = ds.time.to_numpy()
        latitude = ds.latitude.to_numpy()
        longitude = ds.longitude.to_numpy()
    return WeatherData(
        state,
        static,
        time,
        latitude,
        longitude,
        tuple(config.data.variables),
        tuple(config.data.static_variables),
        train_years=config.data.train_years,
        val_years=config.data.val_years,
        test_years=config.data.test_years,
    )
