"""Thin wrapper around demucs returning mono stems as numpy arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from demucs.separate import apply_model, get_model_from_args, load_track

from .schemas import STEM_NAMES

_model = None


def _device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def get_model():
    """Lazy-load demucs model once per process."""
    global _model
    if _model is None:
        # Create minimal args object for get_model_from_args
        class Args:
            model = None
            name = "htdemucs"
            repo = None
            shifts = 1
            overlap = 0.25
            device = _device()
            channels = 0
            stems = None
            int24 = False
            float32 = False
            mp3 = False
            mp3_rate = 320
            verbose = False
            jobs = 1

        _model = get_model_from_args(Args())
    return _model


def separate(audio_path: Path) -> tuple[dict[str, np.ndarray], int]:
    """Split a stereo track into 4 mono stems.

    Returns:
        (stems, sample_rate) where stems maps stem name -> mono float32 array.
    """
    model = get_model()
    device = _device()
    waveform = load_track(str(audio_path), model.audio_channels, model.samplerate)
    waveform = waveform.to(device)
    stems = apply_model(model, waveform[None], device=device, shifts=1, overlap=0.25, split=True)

    # stems shape: (batch=1, num_sources, channels, samples)
    mono_stems: dict[str, np.ndarray] = {}
    for i, name in enumerate(model.sources):
        if name in STEM_NAMES:
            tensor = stems[0, i].cpu().numpy().astype(np.float32)  # (channels, samples)
            mono_stems[name] = tensor.mean(axis=0)

    return mono_stems, model.samplerate
