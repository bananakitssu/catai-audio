import torch

from catai_audio.config import CodecConfig
from catai_audio.models.codec import AudioCodec, ResidualVectorQuantizer
from catai_audio.models.codec.losses import codec_reconstruction_loss


def small_config() -> CodecConfig:
    return CodecConfig(
        encoder_channels=(16, 24, 32, 32),
        latent_dim=32,
        num_quantizers=4,
        codebook_size=64,
    )


def test_codec_shapes_and_arbitrary_length() -> None:
    model = AudioCodec(small_config())
    waveform = torch.randn(2, 1, 16_123) * 0.1
    output = model(waveform)

    assert output["reconstruction"].shape == waveform.shape
    assert output["codes"].shape == (2, 4, 51)


def test_codec_loss_backpropagates() -> None:
    model = AudioCodec(small_config())
    waveform = torch.randn(2, 1, 4096) * 0.1
    output = model(waveform)
    losses = codec_reconstruction_loss(
        output["reconstruction"],
        waveform,
        output["commitment_loss"],
        output["codebook_loss"],
    )
    losses["loss"].backward()

    assert torch.isfinite(losses["loss"])
    assert model.encoder.stem.weight.grad is not None


def test_rvq_encode_decode_indices() -> None:
    quantizer = ResidualVectorQuantizer(4, 32, 16)
    latents = torch.randn(2, 16, 11)
    _, indices, commitment, codebook = quantizer(latents)
    decoded = quantizer.decode(indices)

    assert indices.shape == (2, 4, 11)
    assert decoded.shape == latents.shape
    assert torch.isfinite(commitment)
    assert torch.isfinite(codebook)


def test_encode_then_decode_roundtrip_shape() -> None:
    model = AudioCodec(small_config())
    waveform = torch.randn(1, 1, 5000) * 0.1
    codes = model.encode(waveform)
    decoded = model.decode(codes, output_length=waveform.shape[-1])
    assert decoded.shape == waveform.shape
