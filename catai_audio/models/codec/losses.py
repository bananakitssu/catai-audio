"""Waveform and multi-resolution spectral reconstruction losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def multi_resolution_stft_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    fft_sizes: tuple[int, ...] = (256, 512, 1024),
) -> torch.Tensor:
    """Average magnitude and log-magnitude STFT losses over several resolutions."""
    if prediction.shape != target.shape:
        raise ValueError("Prediction and target must have identical shapes")
    prediction = prediction.float()
    target = target.float()
    losses: list[torch.Tensor] = []

    for fft_size in fft_sizes:
        if target.shape[-1] < fft_size:
            continue
        hop_length = fft_size // 4
        window = torch.hann_window(fft_size, device=target.device, dtype=target.dtype)
        pred_spec = torch.stft(
            prediction.squeeze(1),
            n_fft=fft_size,
            hop_length=hop_length,
            win_length=fft_size,
            window=window,
            center=True,
            return_complex=True,
        ).abs()
        target_spec = torch.stft(
            target.squeeze(1),
            n_fft=fft_size,
            hop_length=hop_length,
            win_length=fft_size,
            window=window,
            center=True,
            return_complex=True,
        ).abs()
        spectral = F.l1_loss(pred_spec, target_spec)
        log_spectral = F.l1_loss(
            torch.log(pred_spec.clamp_min(1e-5)),
            torch.log(target_spec.clamp_min(1e-5)),
        )
        losses.append(spectral + log_spectral)

    if not losses:
        return F.l1_loss(prediction, target) * 0.0
    return torch.stack(losses).mean()


def codec_reconstruction_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    commitment_loss: torch.Tensor,
    codebook_loss: torch.Tensor,
    spectral_weight: float = 1.0,
    codebook_weight: float = 1.0,
) -> dict[str, torch.Tensor]:
    waveform_loss = F.l1_loss(prediction.float(), target.float())
    spectral_loss = multi_resolution_stft_loss(prediction, target)
    total = (
        waveform_loss
        + spectral_weight * spectral_loss
        + commitment_loss
        + codebook_weight * codebook_loss
    )
    return {
        "loss": total,
        "waveform_loss": waveform_loss,
        "spectral_loss": spectral_loss,
        "commitment_loss": commitment_loss,
        "codebook_loss": codebook_loss,
    }
