"""End-to-end neural audio codec."""

from __future__ import annotations

import torch
from torch import nn

from catai_audio.config import CodecConfig
from catai_audio.models.codec.decoder import AudioDecoder
from catai_audio.models.codec.encoder import AudioEncoder
from catai_audio.models.codec.quantizer import ResidualVectorQuantizer


class AudioCodec(nn.Module):
    def __init__(self, config: CodecConfig | None = None) -> None:
        super().__init__()
        self.config = config or CodecConfig()
        self.encoder = AudioEncoder(
            in_channels=self.config.in_channels,
            channels=self.config.encoder_channels,
            strides=self.config.strides,
            latent_dim=self.config.latent_dim,
        )
        self.quantizer = ResidualVectorQuantizer(
            num_quantizers=self.config.num_quantizers,
            codebook_size=self.config.codebook_size,
            embedding_dim=self.config.latent_dim,
            commitment_weight=self.config.commitment_weight,
        )
        self.decoder = AudioDecoder(
            out_channels=self.config.in_channels,
            channels=self.config.encoder_channels,
            strides=self.config.strides,
            latent_dim=self.config.latent_dim,
        )

    def encode(self, waveform: torch.Tensor) -> torch.Tensor:
        """Encode waveform [B,1,T] into discrete codes [B,Q,ceil(T/hop)]."""
        latents = self.encoder(waveform)
        _, indices, _, _ = self.quantizer(latents)
        return indices

    def decode(self, codes: torch.Tensor, output_length: int | None = None) -> torch.Tensor:
        """Decode discrete codes into waveform; optionally crop to an original length."""
        latents = self.quantizer.decode(codes)
        waveform = self.decoder(latents)
        if output_length is not None:
            if output_length < 0 or output_length > waveform.shape[-1]:
                raise ValueError("output_length must be between zero and decoded length")
            waveform = waveform[..., :output_length]
        return waveform

    def forward(self, waveform: torch.Tensor) -> dict[str, torch.Tensor]:
        if waveform.ndim != 3:
            raise ValueError(f"Expected [batch, channels, samples], got {tuple(waveform.shape)}")
        if waveform.shape[1] != self.config.in_channels:
            raise ValueError(f"Expected {self.config.in_channels} channel(s), got {waveform.shape[1]}")

        latents = self.encoder(waveform)
        quantized, codes, commitment_loss, codebook_loss = self.quantizer(latents)
        reconstruction = self.decoder(quantized)[..., : waveform.shape[-1]]
        return {
            "reconstruction": reconstruction,
            "codes": codes,
            "latents": quantized,
            "commitment_loss": commitment_loss,
            "codebook_loss": codebook_loss,
        }
