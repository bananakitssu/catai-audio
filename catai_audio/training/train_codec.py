"""Train the CatAI Audio neural codec."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from catai_audio.config import load_config
from catai_audio.data.dataset import AudioManifestDataset, collate_audio_batch
from catai_audio.models.codec import AudioCodec
from catai_audio.models.codec.losses import codec_reconstruction_loss
from catai_audio.training.checkpoint import load_checkpoint, save_checkpoint


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_epoch(
    model: AudioCodec,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: Any,
    amp_enabled: bool,
    grad_clip_norm: float,
    log_every_steps: int = 0,
    global_step: int = 0,
) -> tuple[dict[str, float], int]:
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    batches = 0

    for batch_index, batch in enumerate(loader, start=1):
        audio = batch["audio"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=amp_enabled and device.type == "cuda",
            ):
                output = model(audio)
            losses = codec_reconstruction_loss(
                output["reconstruction"],
                audio,
                output["commitment_loss"],
                output["codebook_loss"],
            )

            if training:
                scaler.scale(losses["loss"]).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                global_step += 1

        for name, value in losses.items():
            totals[name] = totals.get(name, 0.0) + float(value.detach().cpu())
        batches += 1

        if training and log_every_steps > 0 and batch_index % log_every_steps == 0:
            average = totals.get("loss", 0.0) / batches
            print(f"step={global_step} batch={batch_index}/{len(loader)} loss={average:.5f}")

    if batches == 0:
        raise ValueError("DataLoader produced no batches")
    return {name: value / batches for name, value in totals.items()}, global_step


def train(config_path: str | Path, resume_path: str | None = None) -> Path:
    codec_config, train_config, raw_config = load_config(config_path)
    set_seed(train_config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = train_config.amp and device.type == "cuda"

    train_dataset = AudioManifestDataset(
        train_config.train_manifest,
        sample_rate=codec_config.sample_rate,
        segment_seconds=train_config.segment_seconds,
        random_crop=True,
    )
    validation_dataset = AudioManifestDataset(
        train_config.validation_manifest,
        sample_rate=codec_config.sample_rate,
        segment_seconds=train_config.segment_seconds,
        random_crop=False,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        num_workers=train_config.num_workers,
        collate_fn=collate_audio_batch,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=train_config.batch_size,
        shuffle=False,
        num_workers=train_config.num_workers,
        collate_fn=collate_audio_batch,
        pin_memory=device.type == "cuda",
    )

    model = AudioCodec(codec_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_config.learning_rate,
        weight_decay=train_config.weight_decay,
    )
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_config.epochs)
        if train_config.scheduler == "cosine"
        else None
    )
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch = 0
    global_step = 0
    best_validation_loss = float("inf")
    checkpoint_to_load = resume_path or train_config.resume_from
    if checkpoint_to_load:
        payload = load_checkpoint(
            checkpoint_to_load,
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            map_location=device,
        )
        start_epoch = int(payload.get("epoch", 0))
        global_step = int(payload.get("step", 0))
        best_validation_loss = float(payload.get("best_validation_loss", float("inf")))

    output_dir = Path(train_config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.jsonl"

    print(
        f"device={device} amp={use_amp} train_items={len(train_dataset)} "
        f"validation_items={len(validation_dataset)} hop={codec_config.hop_length}"
    )

    for epoch in range(start_epoch, train_config.epochs):
        train_metrics, global_step = _run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            scaler,
            use_amp,
            train_config.grad_clip_norm,
            train_config.log_every_steps,
            global_step,
        )
        validation_metrics, _ = _run_epoch(
            model,
            validation_loader,
            device,
            optimizer=None,
            scaler=scaler,
            amp_enabled=use_amp,
            grad_clip_norm=train_config.grad_clip_norm,
        )
        if scheduler is not None:
            scheduler.step()

        current_validation = validation_metrics["loss"]
        improved = current_validation < best_validation_loss
        if improved:
            best_validation_loss = current_validation

        record = {
            "epoch": epoch + 1,
            "step": global_step,
            "train": train_metrics,
            "validation": validation_metrics,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

        print(
            f"epoch={epoch + 1}/{train_config.epochs} "
            f"train_loss={train_metrics['loss']:.5f} "
            f"val_loss={validation_metrics['loss']:.5f} "
            f"best={best_validation_loss:.5f}"
        )

        checkpoint_args = {
            "model": model,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "scaler": scaler,
            "epoch": epoch + 1,
            "step": global_step,
            "best_validation_loss": best_validation_loss,
            "config": {
                "codec": asdict(codec_config),
                "train": asdict(train_config),
                "raw": raw_config,
            },
        }
        save_checkpoint(output_dir / "codec_last.pt", **checkpoint_args)
        if improved:
            save_checkpoint(output_dir / "codec_best.pt", **checkpoint_args)
        if train_config.save_every_epochs > 0 and (epoch + 1) % train_config.save_every_epochs == 0:
            save_checkpoint(output_dir / f"codec_epoch_{epoch + 1:04d}.pt", **checkpoint_args)

    return output_dir / "codec_best.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/codec.yaml")
    parser.add_argument("--resume", default=None, help="Optional checkpoint to resume from")
    args = parser.parse_args()
    best = train(args.config, resume_path=args.resume)
    print(f"Training complete. Best checkpoint: {best}")


if __name__ == "__main__":
    main()
