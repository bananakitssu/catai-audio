"""JSON Lines manifest utilities with path and provenance handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator


def read_manifest(path: str | Path) -> Iterator[dict[str, Any]]:
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on {manifest_path}:{line_number}: {error}") from error
            if not isinstance(row, dict) or not row.get("audio"):
                raise ValueError(f"Manifest row {line_number} must be an object with an audio field")
            yield row


def resolve_audio_path(row: dict[str, Any], manifest_path: str | Path) -> Path:
    audio_path = Path(str(row["audio"])).expanduser()
    if not audio_path.is_absolute():
        audio_path = Path(manifest_path).expanduser().resolve().parent / audio_path
    return audio_path.resolve()


def write_manifest(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
