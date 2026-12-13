# CatAI Audio

Open-source research implementation of CatAI Audio: a from-scratch, text-conditioned sound-effect generation project.

The first milestone is a trainable neural audio codec. The codec converts 16 kHz mono waveforms into discrete residual-vector-quantized (RVQ) tokens and reconstructs waveforms from those tokens. A text-conditioned autoregressive token generator is the next model stage; it is not included as a trained model in this codec-first implementation.

## CatAI Audio 0.1 decisions

- Task: short sound-effect generation.
- Audio: 16,000 Hz, mono, floating-point waveform in [-1, 1].
- Codec downsampling: 320x (50 latent frames per second).
- Codec latent width: 128.
- Quantization: 4 residual codebooks, each with 256 entries.
- Generator direction: text-only conditioning and autoregressive token prediction (future stage).
- Framework: PyTorch.
- Code and model implementation license: Apache-2.0. Dataset recordings retain their own licenses.

## Implemented

- Python package and YAML configuration.
- Audio loading, mono downmixing, resampling and WAV writing.
- JSONL manifests, deterministic train/validation splitting and fixed-length audio dataset.
- Convolutional encoder and decoder.
- Trainable residual vector quantizer.
- Waveform and multi-resolution STFT reconstruction losses.
- Codec training, validation, checkpoint/resume and reconstruction evaluation.
- CPU unit tests and GitHub Actions test workflow.

The text-conditioned generator, caption/audio alignment pipeline and trained model weights are future milestones.

## Setup

Python 3.10+ is supported. Install PyTorch for your platform first if you need a specific CUDA build, then install the project:

    python -m venv .venv
    # Windows: .venv\Scripts\activate
    # Linux/macOS: source .venv/bin/activate
    python -m pip install --upgrade pip
    python -m pip install -e ".[dev]"

## Prepare and split a dataset

Create a JSONL file with one recording per line. Each row needs an audio path; captions and categories are optional for codec training.

    {"id":"rain_001","audio":"raw/rain.wav","caption":"Steady rain falling on a window.","category":"nature","license":"CC0-1.0","source":"original_recording"}

Paths are resolved relative to the input manifest. Keep a record of the original source and license for every clip. Do not redistribute recordings unless their terms permit it.

    catai-audio-prepare --manifest datasets/raw.jsonl --output-dir datasets/processed

This writes processed 16 kHz mono WAV files and a manifest under the output directory. It does not perform loudness normalization; preserving source dynamics is intentional.

Split by recording (not by randomly sampled audio windows) to reduce train/validation leakage:

    catai-audio-split-manifest --manifest datasets/processed/manifest.jsonl --train-output datasets/processed/train.jsonl --validation-output datasets/processed/validation.jsonl --validation-fraction 0.1

The split uses a fixed seed by default. Keep a separate untouched test manifest for final model comparisons.

## Train the codec

Edit configs/codec.yaml to match your dataset and hardware:

    catai-audio-train-codec --config configs/codec.yaml

Resume from a checkpoint:

    catai-audio-train-codec --config configs/codec.yaml --resume checkpoints/codec_last.pt

Training defaults are intentionally modest. Tune batch size, segment duration and model width to available GPU memory. CPU training is supported for smoke tests; meaningful training will generally benefit from a CUDA GPU.

## Evaluate and reconstruct a recording

    catai-audio-evaluate-codec --config configs/codec.yaml --checkpoint checkpoints/codec_best.pt --audio datasets/processed/audio/rain_001.wav --output outputs/rain_reconstruction.wav

Evaluation reports waveform L1 and multi-resolution STFT loss and writes reconstructed audio.

## Quick smoke test

    python scripts/codec_smoke_test.py

This runs a synthetic forward/backward pass without requiring a dataset. It is a structural smoke test, not a quality benchmark.

## Architecture

    waveform [B, 1, samples]
          |
       encoder
          |
    latent [B, 128, frames]
          |
      4-stage RVQ
          |
    codes [B, 4, frames]
          |
       decoder
          |
    reconstruction [B, 1, samples]

The encoder uses four stride stages (5, 4, 4, 4), for a total hop length of 320 samples and 50 latent frames per second. Arbitrary waveform lengths are rounded up to a complete latent frame; reconstructions are cropped to the original input length.

RVQ indices are ordered by quantizer stage. Each stage quantizes the residual left by previous stages. Codebook and commitment losses train the quantizers, while a straight-through estimator sends reconstruction gradients to the encoder.

## Dataset provenance

Required manifest field: audio (relative or absolute path).

Recommended fields: id, caption, category, license, source and source_url. Keep train, validation and test recordings disjoint. Captions are retained for the future generator, but the codec is not conditioned on text.

The source code is Apache-2.0. Audio datasets and trained checkpoints must be reviewed separately for source-recording rights and license compatibility.
