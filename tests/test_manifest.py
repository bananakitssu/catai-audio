import json

import numpy as np
import soundfile as sf

from catai_audio.data.dataset import AudioManifestDataset
from catai_audio.data.prepare import prepare_manifest


def test_prepare_manifest_and_dataset(tmp_path) -> None:
    source_dir = tmp_path / "source"
    source_dir.mkdir()
    audio_path = source_dir / "tone.wav"
    tone = np.zeros((8000, 2), dtype=np.float32)
    sf.write(audio_path, tone, 8000)

    manifest = source_dir / "raw.jsonl"
    manifest.write_text(
        json.dumps(
            {
                "id": "tone_001",
                "audio": "tone.wav",
                "caption": "A quiet test tone.",
                "license": "CC0-1.0",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    prepared = prepare_manifest(manifest, tmp_path / "processed")
    dataset = AudioManifestDataset(prepared, sample_rate=16_000, segment_seconds=1.0)
    item = dataset[0]

    assert item["audio"].shape == (1, 16_000)
    assert item["caption"] == "A quiet test tone."
    assert item["id"] == "tone_001"
