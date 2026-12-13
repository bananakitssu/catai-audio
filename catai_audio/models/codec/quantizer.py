"""Residual vector quantization with a straight-through estimator."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ResidualVectorQuantizer(nn.Module):
    """Quantize latent vectors with a stack of independently learned codebooks."""

    def __init__(
        self,
        num_quantizers: int = 4,
        codebook_size: int = 256,
        embedding_dim: int = 128,
        commitment_weight: float = 0.25,
    ) -> None:
        super().__init__()
        if num_quantizers <= 0 or codebook_size <= 1 or embedding_dim <= 0:
            raise ValueError("Invalid RVQ dimensions")
        self.num_quantizers = num_quantizers
        self.codebook_size = codebook_size
        self.embedding_dim = embedding_dim
        self.commitment_weight = commitment_weight
        self.codebooks = nn.ModuleList(
            [nn.Embedding(codebook_size, embedding_dim) for _ in range(num_quantizers)]
        )
        for embedding in self.codebooks:
            nn.init.uniform_(embedding.weight, -1.0 / codebook_size, 1.0 / codebook_size)

    def _nearest_code(self, vectors: torch.Tensor, codebook: nn.Embedding) -> tuple[torch.Tensor, torch.Tensor]:
        weights = codebook.weight
        distances = (
            vectors.square().sum(dim=1, keepdim=True)
            + weights.square().sum(dim=1).unsqueeze(0)
            - 2.0 * vectors @ weights.t()
        )
        indices = distances.argmin(dim=1)
        return codebook(indices), indices

    def forward(self, latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return straight-through latents, indices [B,Q,T], commitment and codebook losses."""
        if latents.ndim != 3 or latents.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Expected [batch, {self.embedding_dim}, frames], got {tuple(latents.shape)}"
            )

        batch, channels, frames = latents.shape
        residual = latents.transpose(1, 2).reshape(-1, channels)
        quantized_sum = torch.zeros_like(residual)
        all_indices: list[torch.Tensor] = []
        commitment_losses: list[torch.Tensor] = []
        codebook_losses: list[torch.Tensor] = []

        for codebook in self.codebooks:
            quantized, indices = self._nearest_code(residual, codebook)
            codebook_losses.append(F.mse_loss(quantized, residual.detach()))
            commitment_losses.append(F.mse_loss(residual, quantized.detach()))
            quantized_sum = quantized_sum + quantized
            all_indices.append(indices.reshape(batch, frames))
            residual = residual - quantized.detach()

        quantized_sum = quantized_sum.reshape(batch, frames, channels).transpose(1, 2)
        straight_through = latents + (quantized_sum - latents).detach()
        indices_tensor = torch.stack(all_indices, dim=1)
        commitment_loss = torch.stack(commitment_losses).mean() * self.commitment_weight
        codebook_loss = torch.stack(codebook_losses).mean()
        return straight_through, indices_tensor, commitment_loss, codebook_loss

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        """Convert integer codes [B,Q,T] back into summed quantized latents [B,D,T]."""
        if indices.ndim != 3 or indices.shape[1] != self.num_quantizers:
            raise ValueError(
                f"Expected codes [batch, {self.num_quantizers}, frames], got {tuple(indices.shape)}"
            )
        quantized = None
        for stage, codebook in enumerate(self.codebooks):
            stage_codes = indices[:, stage, :]
            if stage_codes.numel() and (
                stage_codes.min().item() < 0 or stage_codes.max().item() >= self.codebook_size
            ):
                raise ValueError("Codebook index is out of range")
            stage_vectors = codebook(stage_codes).transpose(1, 2)
            quantized = stage_vectors if quantized is None else quantized + stage_vectors
        assert quantized is not None
        return quantized
