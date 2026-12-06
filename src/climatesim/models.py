"""Small U-Net for a 64x32 spherical-ish grid.

Longitude is periodic; latitude is not. A plain ``padding_mode='circular'``
would wrap the poles, so every convolution pads longitude circularly and
latitude by replication, then validates the output shape.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from climatesim.config import ModelConfig


class PeriodicConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        *,
        periodic: bool = True,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        self.pad = pad
        self.periodic = periodic
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad:
            lon_mode = "circular" if self.periodic else "replicate"
            x = F.pad(x, (self.pad, self.pad, 0, 0), mode=lon_mode)
            x = F.pad(x, (0, 0, self.pad, self.pad), mode="replicate")
        return self.conv(x)


class ConvBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, *, periodic_longitude: bool = True
    ) -> None:
        super().__init__()
        groups = min(8, out_channels)
        self.conv1 = PeriodicConv2d(in_channels, out_channels, periodic=periodic_longitude)
        self.norm1 = nn.GroupNorm(groups, out_channels)
        self.conv2 = PeriodicConv2d(out_channels, out_channels, periodic=periodic_longitude)
        self.norm2 = nn.GroupNorm(groups, out_channels)
        self.activation = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.activation(self.norm1(self.conv1(x)))
        x = self.activation(self.norm2(self.conv2(x)))
        return x


class WeatherUNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        base_channels: int = 32,
        depth: int = 3,
        dropout: float = 0.1,
        periodic_longitude: bool = True,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be at least 1")
        self.depth = depth
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.periodic_longitude = periodic_longitude
        features = [base_channels * (2**level) for level in range(depth + 1)]
        self.stem = ConvBlock(
            in_channels, features[0], periodic_longitude=periodic_longitude
        )
        self.downs = nn.ModuleList(
            [
                ConvBlock(
                    features[level],
                    features[level + 1],
                    periodic_longitude=periodic_longitude,
                )
                for level in range(depth)
            ]
        )
        self.bottleneck = ConvBlock(
            features[-1], features[-1], periodic_longitude=periodic_longitude
        )
        self.dropout = nn.Dropout2d(dropout) if dropout else nn.Identity()
        self.ups = nn.ModuleList(
            [
                ConvBlock(
                    features[level + 1] + features[level],
                    features[level],
                    periodic_longitude=periodic_longitude,
                )
                for level in range(depth - 1, -1, -1)
            ]
        )
        self.head = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"expected (B, {self.in_channels}, H, W), got {tuple(x.shape)}")
        stride = 2**self.depth
        if x.shape[-2] % stride or x.shape[-1] % stride:
            raise ValueError(
                f"height and width must be divisible by {stride} for depth {self.depth}, "
                f"got {tuple(x.shape[-2:])}"
            )
        skips = []
        hidden = self.stem(x)
        for down in self.downs:
            skips.append(hidden)
            hidden = down(F.max_pool2d(hidden, kernel_size=2))
        hidden = self.dropout(self.bottleneck(hidden))
        for up, skip in zip(self.ups, reversed(skips), strict=True):
            hidden = F.interpolate(
                hidden, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            hidden = up(torch.cat([hidden, skip], dim=1))
        delta = self.head(hidden)
        return delta + x[:, : self.out_channels]


def build_model(config: ModelConfig, in_channels: int, out_channels: int) -> WeatherUNet:
    return WeatherUNet(
        in_channels,
        out_channels,
        base_channels=config.base_channels,
        depth=config.depth,
        dropout=config.dropout,
        periodic_longitude=config.periodic_longitude,
    )


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
