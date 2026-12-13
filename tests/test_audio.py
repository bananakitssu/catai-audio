import numpy as np
import soundfile as sf
import torch

from catai_audio.audio import load_audio, resample_waveform, save_audio


def test_resample_waveform_length() -> None:
    waveform = torch.zeros(1, 44_100)
    converted = resample_waveform(waveform, 44_100, 16_000)
    assert converted.shape == (1, 16_000)


def test_load_mono_resampled_and_save(tmp_path) -> None:
    source = tmp_path / "stereo.wav"
    time = np.arange(44_100, dtype=np.float32) / 44_100
    stereo = np.stack(
        [np.sin(2 * np.pi * 440 * time), np.sin(2 * np.pi * 220 * time)],
        axis=1,
    )
    sf.write(source, stereo, 44_100)

    waveform = load_audio(source, sample_rate=16_000, mono=True)
    assert waveform.shape == (1, 16_000)

    destination = tmp_path / "out.wav"
    save_audio(destination, waveform, 16_000)
    saved, sample_rate = sf.read(destination)
    assert sample_rate == 16_000
    assert saved.shape == (16_000,)
