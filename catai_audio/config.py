"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class CodecConfig:
    sample_rate: int = 16_000
    in_channels: int = 1
    latent_dim: int = 128
    encoder_channels: tuple[int, ...] = (64, 96, 128, 128)
    strides: tuple[int, ...] = (5, 4, 4, 4)
    num_quantizers: int = 4
    codebook_size: int = 256
    commitment_weight: float = 0.25

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if self.in_channels != 1:
            raise ValueError("CatAI Audio 0.1 currently supports mono input only")
        if not self.encoder_channels or len(self.encoder_channels) != len(self.strides):
            raise ValueError("encoder_channels and strides must have equal non-zero lengths")
        if any(channel <= 0 for channel in self.encoder_channels):
            raise ValueError("encoder_channels must contain positive values")
        if any(stride <= 1 for stride in self.strides):
            raise ValueError("Every downsampling stride must be greater than one")
        if self.latent_dim <= 0 or self.num_quantizers <= 0 or self.codebook_size <= 1:
            raise ValueError("latent_dim/num_quantizers/codebook_size are invalid")
        if self.commitment_weight < 0:
            raise ValueError("commitment_weight cannot be negative")

    @property
    def hop_length(self) -> int:
        result = 1
        for stride in self.strides:
            result *= stride
        return result


@dataclass(frozen=True)
class TrainConfig:
    train_manifest: str
    validation_manifest: str
    segment_seconds: float = 2.0
    batch_size: int = 2
    num_workers: int = 0
    epochs: int = 100
    learning_rate: float = 2e-4
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    amp: bool = True
    seed: int = 42
    log_every_steps: int = 20
    output_dir: str = "checkpoints"
    save_every_epochs: int = 1
    scheduler: str = "cosine"
    resume_from: str | None = None

    def __post_init__(self) -> None:
        if self.segment_seconds <= 0:
            raise ValueError("segment_seconds must be positive")
        if self.batch_size <= 0 or self.epochs <= 0:
            raise ValueError("batch_size and epochs must be positive")
        if self.num_workers < 0 or self.learning_rate <= 0:
            raise ValueError("num_workers or learning_rate is invalid")
        if self.scheduler not in {"cosine", "none"}:
            raise ValueError("scheduler must be 'cosine' or 'none'")


def load_config(path: str | Path) -> tuple[CodecConfig, TrainConfig, dict[str, Any]]:
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    codec_values = dict(raw.get("codec") or {})
    train_values = dict(raw.get("train") or {})
    if "encoder_channels" in codec_values:
        codec_values["encoder_channels"] = tuple(codec_values["encoder_channels"])
    if "strides" in codec_values:
        codec_values["strides"] = tuple(codec_values["strides"])

    if "train_manifest" not in train_values or "validation_manifest" not in train_values:
        raise ValueError("Configuration must define train.train_manifest and train.validation_manifest")

    return CodecConfig(**codec_values), TrainConfig(**train_values), raw
