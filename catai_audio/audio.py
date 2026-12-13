"""Audio I/O and deterministic sample-rate conversion."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly


def resample_waveform(waveform: torch.Tensor, source_rate: int, target_rate: int) -> torch.Tensor:
    """Resample a [channels, samples] tensor using polyphase filtering."""
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive")
    if source_rate == target_rate:
        return waveform.contiguous()
    if waveform.ndim != 2:
        raise ValueError(f"Expected [channels, samples], received {tuple(waveform.shape)}")

    divisor = math.gcd(source_rate, target_rate)
    converted = resample_poly(
        waveform.detach().cpu().numpy(),
        up=target_rate // divisor,
        down=source_rate // divisor,
        axis=-1,
    )
    return torch.from_numpy(np.asarray(converted, dtype=np.float32).copy())


def load_audio(path: str | Path, sample_rate: int = 16_000, mono: bool = True) -> torch.Tensor:
    """Read audio as float32 [channels, samples], optionally mono and resampled."""
    audio_path = Path(path)
    samples, source_rate = sf.read(audio_path, dtype="float32", always_2d=True)
    if samples.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")
    samples = np.nan_to_num(samples, nan=0.0, posinf=0.0, neginf=0.0)
    waveform = torch.from_numpy(samples.T.copy())

    if mono:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate is not None and source_rate != sample_rate:
        waveform = resample_waveform(waveform, source_rate, sample_rate)
    return waveform.contiguous().float()


def save_audio(path: str | Path, waveform: torch.Tensor, sample_rate: int = 16_000) -> None:
    """Write a mono or multichannel waveform to a PCM-16 WAV file."""
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    audio = waveform.detach().float().cpu()

    if audio.ndim == 3:
        if audio.shape[0] != 1:
            raise ValueError("save_audio accepts one batch item at a time")
        audio = audio[0]
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    if audio.ndim != 2:
        raise ValueError(f"Expected [channels, samples], received {tuple(audio.shape)}")
    if audio.shape[0] == 0 or audio.shape[-1] == 0:
        raise ValueError("Cannot save an empty waveform")

    samples = audio.clamp(-1.0, 1.0).transpose(0, 1).numpy()
    sf.write(output_path, samples, sample_rate, subtype="PCM_16", format="WAV")
