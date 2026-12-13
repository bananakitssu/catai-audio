import json

from catai_audio.data.manifest import read_manifest
from catai_audio.data.split_manifest import split_manifest


def test_split_manifest_is_reproducible_and_disjoint(tmp_path) -> None:
    manifest = tmp_path / "all.jsonl"
    manifest.write_text(
        "".join(json.dumps({"id": f"clip_{index}", "audio": f"clip_{index}.wav"}) + "\n" for index in range(10)),
        encoding="utf-8",
    )
    train_a = tmp_path / "train_a.jsonl"
    val_a = tmp_path / "val_a.jsonl"
    train_b = tmp_path / "train_b.jsonl"
    val_b = tmp_path / "val_b.jsonl"

    split_manifest(manifest, train_a, val_a, validation_fraction=0.2, seed=17)
    split_manifest(manifest, train_b, val_b, validation_fraction=0.2, seed=17)

    train_rows = list(read_manifest(train_a))
    val_rows = list(read_manifest(val_a))
    assert len(train_rows) == 8
    assert len(val_rows) == 2
    assert {row["id"] for row in train_rows}.isdisjoint({row["id"] for row in val_rows})
    assert train_a.read_text(encoding="utf-8") == train_b.read_text(encoding="utf-8")
    assert val_a.read_text(encoding="utf-8") == val_b.read_text(encoding="utf-8")
