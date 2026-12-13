"""Create reproducible train/validation JSONL splits by source recording."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

from catai_audio.data.manifest import read_manifest, write_manifest


def split_manifest(
    manifest_path: str | Path,
    train_output: str | Path,
    validation_output: str | Path,
    validation_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[Path, Path]:
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")

    rows = list(read_manifest(manifest_path))
    if len(rows) < 2:
        raise ValueError("At least two recordings are required for a train/validation split")

    generator = random.Random(seed)
    generator.shuffle(rows)
    validation_count = max(1, round(len(rows) * validation_fraction))
    validation_count = min(validation_count, len(rows) - 1)
    validation_rows = rows[:validation_count]
    train_rows = rows[validation_count:]

    train_path = Path(train_output)
    validation_path = Path(validation_output)
    write_manifest(train_path, train_rows)
    write_manifest(validation_path, validation_rows)
    return train_path, validation_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--train-output", required=True)
    parser.add_argument("--validation-output", required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_path, validation_path = split_manifest(
        args.manifest,
        args.train_output,
        args.validation_output,
        args.validation_fraction,
        args.seed,
    )
    print(f"Train manifest: {train_path}")
    print(f"Validation manifest: {validation_path}")


if __name__ == "__main__":
    main()
