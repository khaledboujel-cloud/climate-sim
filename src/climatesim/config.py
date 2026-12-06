"""Strict, small configuration layer for reproducible runs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when a configuration is ambiguous or unsafe."""


@dataclass(frozen=True, slots=True)
class DataConfig:
    path: Path = Path("data/processed/wb2_64x32_2010_2020.nc")
    reference_dir: Path = Path("data/reference")
    variables: tuple[str, ...] = ("t2m", "msl", "u10", "v10", "z500", "t850", "tp6")
    static_variables: tuple[str, ...] = ("lsm", "z_surface")
    train_years: tuple[int, int] = (2010, 2017)
    val_years: tuple[int, int] = (2018, 2019)
    test_years: tuple[int, int] = (2020, 2020)
    batch_size: int = 32
    num_workers: int = 0


@dataclass(frozen=True, slots=True)
class ModelConfig:
    base_channels: int = 32
    depth: int = 3
    dropout: float = 0.10
    periodic_longitude: bool = True


@dataclass(frozen=True, slots=True)
class TrainConfig:
    seed: int = 42
    epochs: int = 30
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 7
    num_threads: int = 4
    grad_clip: float = 1.0
    rollout_steps: int = 1


@dataclass(frozen=True, slots=True)
class EvalConfig:
    lead_steps: int = 12
    ensemble_members: int = 8
    ensemble_stride: int = 4
    batch_size: int = 64


@dataclass(frozen=True, slots=True)
class ClimateConfig:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    def as_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for section in ("data",):
            for key in payload[section]:
                path = getattr(getattr(self, section), key)
                if isinstance(path, Path):
                    payload[section][key] = str(path)
        return payload

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(self.as_dict(), sort_keys=True, default=str).encode()
        return hashlib.sha256(encoded).hexdigest()


def _section(cls: type, payload: Any, name: str):
    if payload is None:
        return cls()
    if not isinstance(payload, dict):
        raise ConfigError(f"{name} must be a mapping")
    allowed = {item.name for item in fields(cls)}
    unknown = set(payload) - allowed
    if unknown:
        raise ConfigError(f"unknown key(s) in {name}: {sorted(unknown)}")
    try:
        return cls(**payload)
    except TypeError as exc:
        raise ConfigError(f"invalid {name}: {exc}") from exc


def _years(value: tuple[int, int], name: str) -> None:
    start, end = value
    if not (1900 <= start <= end <= 2100):
        raise ConfigError(f"{name} must be an ordered [start, end] year pair")


def load_config(path: Path) -> ClimateConfig:
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ConfigError("config must be a mapping")
    unknown = set(payload) - {"data", "model", "train", "eval"}
    if unknown:
        raise ConfigError(f"unknown top-level key(s): {sorted(unknown)}")

    raw_data = payload.get("data") or {}
    if not isinstance(raw_data, dict):
        raise ConfigError("data must be a mapping")
    raw_data = dict(raw_data)
    for key in ("variables", "static_variables", "train_years", "val_years", "test_years"):
        if key in raw_data and isinstance(raw_data[key], list):
            raw_data[key] = tuple(raw_data[key])
    data = _section(DataConfig, raw_data, "data")
    data = DataConfig(
        path=Path(data.path),
        reference_dir=Path(data.reference_dir),
        variables=tuple(data.variables),
        static_variables=tuple(data.static_variables),
        train_years=tuple(data.train_years),
        val_years=tuple(data.val_years),
        test_years=tuple(data.test_years),
        batch_size=data.batch_size,
        num_workers=data.num_workers,
    )
    _years(data.train_years, "data.train_years")
    _years(data.val_years, "data.val_years")
    _years(data.test_years, "data.test_years")
    if data.train_years[1] >= data.val_years[0]:
        raise ConfigError("training years must end before validation years")
    if data.val_years[1] >= data.test_years[0]:
        raise ConfigError("validation years must end before test years")
    if data.batch_size < 1:
        raise ConfigError("data.batch_size must be positive")

    model = _section(ModelConfig, payload.get("model"), "model")
    if model.base_channels < 4 or model.depth < 1:
        raise ConfigError("model.base_channels must be >= 4 and depth >= 1")
    if not 0.0 <= model.dropout < 0.9:
        raise ConfigError("model.dropout must be in [0, 0.9)")

    train = _section(TrainConfig, payload.get("train"), "train")
    if train.epochs < 1 or train.patience < 1 or train.rollout_steps < 1:
        raise ConfigError("train epochs, patience and rollout_steps must be positive")
    if train.lr <= 0:
        raise ConfigError("train.lr must be positive")

    eval_cfg = _section(EvalConfig, payload.get("eval"), "eval")
    if eval_cfg.lead_steps < 1 or eval_cfg.ensemble_members < 1 or eval_cfg.ensemble_stride < 1:
        raise ConfigError("eval lead_steps, ensemble_members and ensemble_stride must be positive")
    return ClimateConfig(data=data, model=model, train=train, eval=eval_cfg)


def save_config(config: ClimateConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(config.as_dict(), sort_keys=False), encoding="utf-8")
