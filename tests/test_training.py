from __future__ import annotations

import numpy as np
import torch
from torch import nn

from climatesim.data import WeatherData, WeatherDataset
from climatesim.training import batch_loss, rollout_loss


class IdentityModel(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x[:, : self.channels]


def test_batch_loss_weights_latitude_and_channels():
    weights = torch.tensor([[0.75], [0.25]]).view(1, 1, 2, 1)
    prediction = torch.zeros(1, 1, 2, 2)
    target = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    assert batch_loss(prediction, target, weights).item() == 0.75

    prediction = torch.zeros(1, 2, 2, 2)
    target = torch.ones(1, 2, 2, 2)
    channel_weights = torch.tensor([1.0, 3.0])
    # Channel means are 1 and 1; weighted mean is (1 + 3) / 2.
    assert batch_loss(prediction, target, weights, channel_weights=channel_weights).item() == 2.0


def test_rollout_loss_reuses_the_static_channels_and_averages_steps():
    model = IdentityModel(channels=1)
    weights = torch.tensor([0.5, 0.5]).view(1, 1, 2, 1)
    inputs = torch.zeros(1, 2, 2, 2)
    inputs[:, 0] = 1.0
    inputs[:, 1] = 9.0
    targets = torch.zeros(1, 2, 1, 2, 2)
    # Step 1 predicts 1 (error 1); step 2 feeds 1 back (error 1). Mean = 1.
    assert rollout_loss(model, inputs, targets, weights).item() == 1.0


def test_multi_step_dataset_targets_and_split_safety(synthetic_data: WeatherData):
    data = synthetic_data
    indices = data.rollout_indices("val", 2)
    assert indices.size > 0
    assert np.all(indices + 2 < data.time.size)
    dataset = WeatherDataset(data, indices, split="val", rollout_steps=2)
    x, y = dataset[0]
    index = int(indices[0])
    assert tuple(y.shape) == (2, len(data.variables), 4, 8)
    expected = data.normalized[index + 1 : index + 3].transpose(0, 3, 1, 2)
    np.testing.assert_allclose(y.numpy(), expected, rtol=1e-6)
    assert tuple(x.shape) == (len(data.variables) + len(data.static_variables), 4, 8)
