"""Convolutional waveform encoder."""

from __future__ import annotations

import math

import torch
from torch import nn


def _group_count(channels: int, maximum: int = 8) -> int:
    return math.gcd(channels, maximum)


class ResidualBlock1d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = _group_count(channels)
        self.layers = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, kernel_size=1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.layers(inputs)


class AudioEncoder(nn.Module):
    """Maps [B, 1, T] into [B, latent_dim, ceil(T / hop_length)]."""

    def __init__(
        self,
        in_channels: int = 1,
        channels: tuple[int, ...] = (64, 96, 128, 128),
        strides: tuple[int, ...] = (5, 4, 4, 4),
        latent_dim: int = 128,
    ) -> None:
        super().__init__()
        if len(channels) != len(strides) or not channels:
            raise ValueError("channels and strides must have equal non-zero lengths")

        self.stem = nn.Conv1d(in_channels, channels[0], kernel_size=7, padding=3)
        stages: list[nn.Module] = []
        current_channels = channels[0]
        for output_channels, stride in zip(channels, strides):
            stages.append(ResidualBlock1d(current_channels))
            stages.append(
                nn.Conv1d(
                    current_channels,
                    output_channels,
                    kernel_size=2 * stride + 1,
                    stride=stride,
                    padding=stride,
                )
            )
            stages.append(ResidualBlock1d(output_channels))
            current_channels = output_channels

        self.stages = nn.Sequential(*stages)
        self.head = nn.Sequential(
            nn.GroupNorm(_group_count(current_channels), current_channels),
            nn.GELU(),
            nn.Conv1d(current_channels, latent_dim, kernel_size=3, padding=1),
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.ndim != 3:
            raise ValueError(f"Expected [batch, channels, samples], got {tuple(waveform.shape)}")
        return self.head(self.stages(self.stem(waveform)))
