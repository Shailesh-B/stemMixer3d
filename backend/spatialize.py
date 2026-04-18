"""Binaural spatialization of mono stems using ITD, ILD, head-shadow, and simple
front/back + elevation cues. Self-contained — no external HRIR dataset needed.

This is an approximation of HRTF rendering: it won't match per-subject HRIRs, but
on headphones it produces a clear sense of direction (left/right, near/far, and a
weaker but usable front/back cue).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from .schemas import Position

# Max interaural time difference ~ head_radius / speed_of_sound ~ 0.09 / 343 s ≈ 0.66 ms
_MAX_ITD_S = 0.00066


def _delay_samples(x: np.ndarray, n: int) -> np.ndarray:
    """Delay a 1-D signal by n samples (positive n only) by left-padding."""
    if n <= 0:
        return x
    return np.concatenate([np.zeros(n, dtype=x.dtype), x[:-n]])


def _lowpass(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    sos = butter(2, cutoff_hz, btype="low", fs=sr, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def _highshelf_attenuate(x: np.ndarray, sr: int, cutoff_hz: float, amount: float) -> np.ndarray:
    """Cut highs above cutoff by `amount` in [0,1]. Rough front/back cue."""
    if amount <= 0:
        return x
    sos = butter(2, cutoff_hz, btype="low", fs=sr, output="sos")
    low = sosfilt(sos, x).astype(np.float32)
    high = x - low
    return low + high * (1.0 - amount)


def spatialize_mono(
    mono: np.ndarray, sr: int, pos: Position
) -> tuple[np.ndarray, np.ndarray]:
    """Render a mono stem to a binaural (L, R) stereo pair at the given position."""
    az = np.deg2rad(pos.azimuth)
    el = np.deg2rad(pos.elevation)

    # --- ITD: delay the far ear ---
    itd_s = _MAX_ITD_S * np.sin(az) * np.cos(el)
    itd_n = int(round(itd_s * sr))
    if itd_n >= 0:
        # source on the right: delay LEFT ear
        left = _delay_samples(mono, itd_n)
        right = mono.copy()
    else:
        right = _delay_samples(mono, -itd_n)
        left = mono.copy()

    # --- Head shadow: far ear loses highs when source is off-axis ---
    # Lateral factor: 0 at front/back, 1 at full side
    lateral = abs(np.sin(az)) * np.cos(el)
    if lateral > 0.05:
        # the farther the ear, the lower the cutoff (3 kHz at full side)
        shadow_cutoff = float(3000 + (1 - lateral) * 15000)
        shadow_cutoff = max(2000, min(shadow_cutoff, sr * 0.45))
        if np.sin(az) > 0:  # source right → shadow LEFT ear
            left = _lowpass(left, sr, shadow_cutoff)
        else:
            right = _lowpass(right, sr, shadow_cutoff)

    # --- Front/back cue: behind sources lose a bit of top-end on both ears ---
    if np.cos(az) < 0:
        # cos(az) in [-1, 0) when behind; amount up to 0.35
        amount = float(min(0.35, -np.cos(az) * 0.35))
        left = _highshelf_attenuate(left, sr, 4000, amount)
        right = _highshelf_attenuate(right, sr, 4000, amount)

    # --- Elevation cue: gentle peak EQ around 7 kHz for above, attenuate for below ---
    if abs(el) > np.deg2rad(10):
        # Above → subtle high boost; below → subtle high cut.
        amount = float(np.sin(el) * 0.25)  # -0.25..+0.25
        sos = butter(2, 5000, btype="low", fs=sr, output="sos")
        low_l, low_r = sosfilt(sos, left).astype(np.float32), sosfilt(sos, right).astype(np.float32)
        high_l, high_r = left - low_l, right - low_r
        left = low_l + high_l * (1.0 + amount)
        right = low_r + high_r * (1.0 + amount)

    # --- ILD: equal-power pan scaled by cos(elevation) ---
    pan = np.sin(az) * np.cos(el)  # -1..+1
    gain_l = np.sqrt((1 - pan) / 2)
    gain_r = np.sqrt((1 + pan) / 2)

    # --- Distance: simple 1/d amplitude attenuation ---
    distance_gain = 1.0 / max(pos.distance, 0.5)

    left = left * gain_l * distance_gain
    right = right * gain_r * distance_gain

    return left.astype(np.float32), right.astype(np.float32)


def mix_stems(
    stems: dict[str, np.ndarray],
    sr: int,
    positions: dict[str, Position],
) -> np.ndarray:
    """Spatialize each stem and sum to a (samples, 2) stereo array, peak-normalized."""
    length = max(len(s) for s in stems.values())
    out_l = np.zeros(length, dtype=np.float32)
    out_r = np.zeros(length, dtype=np.float32)

    for name, mono in stems.items():
        pos = positions[name]
        l, r = spatialize_mono(mono, sr, pos)
        # pad to common length if needed
        if len(l) < length:
            l = np.pad(l, (0, length - len(l)))
            r = np.pad(r, (0, length - len(r)))
        out_l += l[:length]
        out_r += r[:length]

    stereo = np.stack([out_l, out_r], axis=1)

    # Peak-normalize to -1 dBFS (0.891)
    peak = float(np.max(np.abs(stereo)))
    if peak > 0:
        stereo *= 0.891 / peak

    return stereo
