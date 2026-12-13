"""Fixed-duration audio dataset for codec training."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from catai_audio.audio import load_audio
from catai_audio.data.manifest import read_manifest, resolve_audio_path


class AudioManifestDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        manifest_path: str | Path,
        sample_rate: int = 16_000,
        segment_seconds: float = 2.0,
        random_crop: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.rows = list(read_manifest(self.manifest_path))
        if not self.rows:
            raise ValueError(f"Manifest contains no recordings: {self.manifest_path}")
        self.sample_rate = sample_rate
        self.segment_samples = int(round(sample_rate * segment_seconds))
        if self.segment_samples <= 0:
            raise ValueError("segment_seconds must produce at least one sample")
        self.random_crop = random_crop

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        path = resolve_audio_path(row, self.manifest_path)
        waveform = load_audio(path, sample_rate=self.sample_rate, mono=True)
        total_samples = waveform.shape[-1]

        if total_samples > self.segment_samples:
            max_start = total_samples - self.segment_samples
            start = random.randint(0, max_start) if self.random_crop else max_start // 2
            waveform = waveform[:, start : start + self.segment_samples]
        elif total_samples < self.segment_samples:
            waveform = torch.nn.functional.pad(waveform, (0, self.segment_samples - total_samples))

        return {
            "audio": waveform,
            "caption": str(row.get("caption", "")),
            "id": str(row.get("id", index)),
            "metadata": row,
        }


def collate_audio_batch(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        raise ValueError("Cannot collate an empty batch")
    return {
        "audio": torch.stack([item["audio"] for item in items], dim=0),
        "captions": [item["caption"] for item in items],
        "ids": [item["id"] for item in items],
        "metadata": [item["metadata"] for item in items],
    }
