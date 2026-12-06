from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from climatesim.config import ConfigError, load_config, save_config


def test_default_config_has_ordered_splits_and_stable_fingerprint(tmp_path: Path):
    config = load_config(Path("configs/default.yaml"))
    assert config.data.train_years[1] < config.data.val_years[0]
    assert config.data.val_years[1] < config.data.test_years[0]
    copied = tmp_path / "copy.yaml"
    save_config(config, copied)
    assert load_config(copied).fingerprint == config.fingerprint


def test_unknown_config_key_is_rejected(tmp_path: Path):
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump({"mystery": 1}), encoding="utf-8")
    with pytest.raises(ConfigError, match="unknown top-level"):
        load_config(path)


def test_overlapping_years_are_rejected(tmp_path: Path):
    path = tmp_path / "leak.yaml"
    payload = {
        "data": {
            "train_years": [2010, 2018],
            "val_years": [2018, 2019],
            "test_years": [2020, 2020],
        }
    }
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ConfigError, match="training years"):
        load_config(path)
