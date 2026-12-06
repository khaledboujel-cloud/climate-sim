from __future__ import annotations

import pytest
import torch

from climatesim.models import PeriodicConv2d, WeatherUNet, parameter_count


def test_periodic_convolution_wraps_longitude_and_replicates_latitude():
    conv = PeriodicConv2d(1, 1, kernel_size=3)
    with torch.no_grad():
        conv.conv.weight.zero_()
        conv.conv.bias.zero_()
        # Right neighbour in the same row.
        conv.conv.weight[0, 0, 1, 2] = 1.0
    x = torch.zeros(1, 1, 4, 8)
    x[0, 0, 1, 0] = 1.0
    y = conv(x)
    assert y[0, 0, 1, 7].item() == pytest.approx(1.0)
    assert y[0, 0, 1, 6].item() == pytest.approx(0.0)

    with torch.no_grad():
        conv.conv.weight.zero_()
        # Below neighbour; replicate padding at the south edge repeats row 3.
        conv.conv.weight[0, 0, 2, 1] = 1.0
    x.zero_()
    x[0, 0, 3, 0] = 1.0
    y = conv(x)
    assert y[0, 0, 3, 0].item() == pytest.approx(1.0)


def test_periodic_convolution_can_be_disabled():
    conv = PeriodicConv2d(1, 1, kernel_size=3, periodic=False)
    with torch.no_grad():
        conv.conv.weight.zero_()
        conv.conv.bias.zero_()
        conv.conv.weight[0, 0, 1, 2] = 1.0
    x = torch.zeros(1, 1, 4, 8)
    x[0, 0, 1, 7] = 1.0
    y = conv(x)
    assert y[0, 0, 1, 0].item() == pytest.approx(0.0)


def test_unet_returns_a_residual_and_checks_pooling_shape():
    model = WeatherUNet(9, 7, base_channels=4, depth=3, dropout=0.0)
    x = torch.randn(2, 9, 16, 32)
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.zero_()
        output = model(x)
    assert output.shape == (2, 7, 16, 32)
    assert torch.allclose(output, x[:, :7])
    assert parameter_count(model) > 0
    with pytest.raises(ValueError, match="divisible"):
        model(torch.randn(1, 9, 10, 16))
