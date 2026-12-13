"""Convert a source JSONL manifest into a consistent 16 kHz mono WAV dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from catai_audio.audio import load_audio, save_audio
from catai_audio.data.manifest import read_manifest, resolve_audio_path, write_manifest


def prepare_manifest(
    manifest_path: str | Path,
    output_dir: str | Path,
    sample_rate: int = 16_000,
) -> Path:
    source_manifest = Path(manifest_path).expanduser().resolve()
    destination = Path(output_dir).expanduser().resolve()
    audio_dir = destination / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    prepared_rows: list[dict[str, Any]] = []
    for index, row in enumerate(read_manifest(source_manifest)):
        source_path = resolve_audio_path(row, source_manifest)
        if not source_path.is_file():
            raise FileNotFoundError(f"Audio file from manifest does not exist: {source_path}")

        waveform = load_audio(source_path, sample_rate=sample_rate, mono=True)
        clip_id = str(row.get("id") or f"clip_{index:06d}")
        safe_id = "".join(character if character.isalnum() or character in "-_" else "_" for character in clip_id)
        relative_audio = Path("audio") / f"{safe_id}.wav"
        save_audio(destination / relative_audio, waveform, sample_rate=sample_rate)

        prepared = dict(row)
        prepared.update(
            {
                "id": clip_id,
                "audio": relative_audio.as_posix(),
                "sample_rate": sample_rate,
                "channels": 1,
                "duration": waveform.shape[-1] / sample_rate,
            }
        )
        prepared_rows.append(prepared)

    output_manifest = destination / "manifest.jsonl"
    write_manifest(output_manifest, prepared_rows)
    return output_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="Input JSONL manifest")
    parser.add_argument("--output-dir", required=True, help="Directory for processed audio and manifest")
    parser.add_argument("--sample-rate", type=int, default=16_000)
    args = parser.parse_args()

    result = prepare_manifest(args.manifest, args.output_dir, args.sample_rate)
    print(f"Prepared {result}")


if __name__ == "__main__":
    main()
