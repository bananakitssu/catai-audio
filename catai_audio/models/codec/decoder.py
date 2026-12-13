"""Transposed-convolution waveform decoder."""

from __future__ import annotations

import torch
from torch import nn

from catai_audio.models.codec.encoder import ResidualBlock1d, _group_count


class AudioDecoder(nn.Module):
    """Maps [B, latent_dim, frames] into [B, 1, frames * hop_length]."""

    def __init__(
        self,
        out_channels: int = 1,
        channels: tuple[int, ...] = (64, 96, 128, 128),
        strides: tuple[int, ...] = (5, 4, 4, 4),
        latent_dim: int = 128,
    ) -> None:
        super().__init__()
        if len(channels) != len(strides) or not channels:
            raise ValueError("channels and strides must have equal non-zero lengths")

        self.stem = nn.Conv1d(latent_dim, channels[-1], kernel_size=3, padding=1)
        stages: list[nn.Module] = []
        current_channels = channels[-1]
        for index in reversed(range(len(strides))):
            output_channels = channels[index - 1] if index > 0 else channels[0]
            stride = strides[index]
            stages.append(ResidualBlock1d(current_channels))
            stages.append(
                nn.ConvTranspose1d(
                    current_channels,
                    output_channels,
                    kernel_size=2 * stride + 1,
                    stride=stride,
                    padding=stride,
                    output_padding=stride - 1,
                )
            )
            stages.append(ResidualBlock1d(output_channels))
            current_channels = output_channels

        self.stages = nn.Sequential(*stages)
        self.head = nn.Sequential(
            nn.GroupNorm(_group_count(current_channels), current_channels),
            nn.GELU(),
            nn.Conv1d(current_channels, out_channels, kernel_size=7, padding=3),
            nn.Tanh(),
        )

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        if latents.ndim != 3:
            raise ValueError(f"Expected [batch, latent_channels, frames], got {tuple(latents.shape)}")
        return self.head(self.stages(self.stem(latents)))
