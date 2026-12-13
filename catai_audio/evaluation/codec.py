"""Evaluate codec reconstruction on a single input recording."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from catai_audio.audio import load_audio, save_audio
from catai_audio.config import load_config
from catai_audio.models.codec import AudioCodec
from catai_audio.models.codec.losses import multi_resolution_stft_loss
from catai_audio.training.checkpoint import load_checkpoint


def evaluate_recording(
    config_path: str | Path,
    checkpoint_path: str | Path,
    audio_path: str | Path,
    output_path: str | Path,
) -> dict[str, float]:
    codec_config, _, _ = load_config(config_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AudioCodec(codec_config).to(device)
    load_checkpoint(checkpoint_path, model, map_location=device)
    model.eval()

    waveform = load_audio(audio_path, sample_rate=codec_config.sample_rate, mono=True).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(waveform)
        reconstruction = output["reconstruction"]
        waveform_l1 = F.l1_loss(reconstruction, waveform)
        spectral = multi_resolution_stft_loss(reconstruction, waveform)

    save_audio(output_path, reconstruction[0], sample_rate=codec_config.sample_rate)
    return {
        "waveform_l1": float(waveform_l1.cpu()),
        "multi_resolution_stft": float(spectral.cpu()),
        "duration_seconds": waveform.shape[-1] / codec_config.sample_rate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/codec.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--audio", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    metrics = evaluate_recording(args.config, args.checkpoint, args.audio, args.output)
    print("Codec reconstruction metrics:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.6f}")


if __name__ == "__main__":
    main()
