"""Single-step training for the WeatherBench 2 U-Net."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from climatesim.config import ClimateConfig
from climatesim.data import WeatherData, WeatherDataset, load_weather_data
from climatesim.models import build_model, parameter_count


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _loader(dataset: WeatherDataset, batch_size: int, shuffle: bool, num_workers: int = 0):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=False,
        pin_memory=False,
    )


def latitude_tensor(data: WeatherData) -> torch.Tensor:
    weights = torch.from_numpy(data.lat_weights.astype(np.float32))
    return weights.view(1, 1, -1, 1)


def batch_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    *,
    channel_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    loss = (prediction - target) ** 2
    width = loss.shape[-1]
    loss = (loss * weights).sum(dim=(-2, -1)) / (weights.sum() * width)
    if channel_weights is not None:
        loss = loss * channel_weights.view(1, -1)
    return loss.mean()


def rollout_loss(
    model: nn.Module,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Multi-step autoregressive loss for normalized fields.

    ``targets`` is ``(B,C,H,W)`` for one step or ``(B,S,C,H,W)`` for a rollout.
    Static channels are taken from the tail of ``inputs`` and re-attached at
    every step; the model's residual base is already the current dynamic state.
    """

    if targets.ndim == 4:
        return batch_loss(model(inputs), targets, weights)
    if targets.ndim != 5:
        raise ValueError(f"targets must be (B,C,H,W) or (B,S,C,H,W), got {tuple(targets.shape)}")
    steps = targets.shape[1]
    dynamic_channels = targets.shape[2]
    static = inputs[:, dynamic_channels:]
    current = model(inputs)
    losses = []
    for step in range(steps):
        losses.append(batch_loss(current, targets[:, step], weights))
        if step + 1 < steps:
            current = model(torch.cat([current, static], dim=1))
    return torch.stack(losses).mean()


@torch.no_grad()
def validation_loss(
    model: nn.Module,
    loader: DataLoader,
    weights: torch.Tensor,
) -> float:
    model.eval()
    total = 0.0
    seen = 0
    for inputs, targets in loader:
        loss = rollout_loss(model, inputs, targets, weights)
        total += float(loss.item()) * inputs.shape[0]
        seen += inputs.shape[0]
    return total / max(seen, 1)


def train_model(
    config: ClimateConfig,
    *,
    output: Path,
    log_path: Path | None = None,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    set_seed(config.train.seed)
    torch.set_num_threads(config.train.num_threads)
    data = load_weather_data(config)
    rollout_steps = config.train.rollout_steps
    train_dataset, val_dataset, _ = data.datasets(rollout_steps=rollout_steps)
    model = build_model(
        config.model,
        len(data.variables) + len(data.static_variables),
        len(data.variables),
    )
    weights = latitude_tensor(data)
    train_loader = _loader(train_dataset, config.data.batch_size, True, config.data.num_workers)
    val_loader = _loader(val_dataset, config.data.batch_size, False, config.data.num_workers)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.train.lr, weight_decay=config.train.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    history: list[dict[str, float | int]] = []
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    stale = 0
    output.parent.mkdir(parents=True, exist_ok=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.train.epochs + 1):
        model.train()
        total = 0.0
        seen = 0
        for inputs, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = rollout_loss(model, inputs, targets, weights)
            loss.backward()
            if config.train.grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.train.grad_clip)
            optimizer.step()
            total += float(loss.item()) * inputs.shape[0]
            seen += inputs.shape[0]
        train_loss = total / max(seen, 1)
        val_loss = validation_loss(model, val_loader, weights)
        scheduler.step(val_loss)
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "lr": round(float(optimizer.param_groups[0]["lr"]), 8),
        }
        history.append(row)
        print(json.dumps(row), flush=True)
        if log_path is not None:
            log_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        if val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            stale = 0
        else:
            stale += 1
            if stale >= config.train.patience:
                print(f"early stopping at epoch {epoch}", flush=True)
                break

    if best_state is None:
        raise RuntimeError("training produced no checkpoint")
    model.load_state_dict(best_state)
    checkpoint = {
        "format": "climatesim-checkpoint-v1",
        "config": config.as_dict(),
        "config_fingerprint": config.fingerprint,
        "data": data.summary(),
        "variables": list(data.variables),
        "static_variables": list(data.static_variables),
        "mean": data.mean.tolist(),
        "std": data.std.tolist(),
        "static_mean": data.static_mean.tolist(),
        "static_std": data.static_std.tolist(),
        "lat_weights": data.lat_weights.tolist(),
        "model_state": best_state,
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "parameters": parameter_count(model),
        "rollout_steps": rollout_steps,
        "history": history,
    }
    torch.save(checkpoint, output)
    summary = {
        "checkpoint": str(output),
        "parameters": parameter_count(model),
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "wall_time_seconds": round(time.perf_counter() - started, 1),
        "history": history,
        "data": data.summary(),
        "config": config.as_dict(),
    }
    if summary_path is not None:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return summary
