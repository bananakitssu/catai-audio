"""Run a small end-to-end codec forward/backward smoke test."""

from __future__ import annotations

import torch

from catai_audio.config import CodecConfig
from catai_audio.models.codec import AudioCodec
from catai_audio.models.codec.losses import codec_reconstruction_loss


def main() -> None:
    torch.manual_seed(7)
    config = CodecConfig(
        encoder_channels=(16, 24, 32, 32),
        latent_dim=32,
        num_quantizers=4,
        codebook_size=64,
    )
    model = AudioCodec(config)
    waveform = torch.randn(2, 1, 16_000) * 0.1

    output = model(waveform)
    loss = codec_reconstruction_loss(
        output["reconstruction"],
        waveform,
        output["commitment_loss"],
        output["codebook_loss"],
    )
    loss["loss"].backward()

    assert output["reconstruction"].shape == waveform.shape
    assert output["codes"].shape == (2, 4, 50)
    assert torch.isfinite(loss["loss"])
    print(
        "Codec smoke test passed:",
        f"reconstruction={tuple(output['reconstruction'].shape)}",
        f"codes={tuple(output['codes'].shape)}",
        f"loss={loss['loss'].item():.6f}",
    )


if __name__ == "__main__":
    main()
