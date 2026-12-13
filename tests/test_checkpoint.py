import torch

from catai_audio.config import CodecConfig
from catai_audio.models.codec import AudioCodec
from catai_audio.training.checkpoint import load_checkpoint, save_checkpoint


def test_checkpoint_roundtrip(tmp_path) -> None:
    config = CodecConfig(
        encoder_channels=(8, 8, 8, 8),
        latent_dim=8,
        num_quantizers=2,
        codebook_size=16,
    )
    model = AudioCodec(config)
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "codec.pt"
    save_checkpoint(path, model, optimizer=optimizer, epoch=3, step=12)

    restored = AudioCodec(config)
    restored_optimizer = torch.optim.AdamW(restored.parameters())
    payload = load_checkpoint(path, restored, optimizer=restored_optimizer)

    assert payload["epoch"] == 3
    assert payload["step"] == 12
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, restored.state_dict()[name])
