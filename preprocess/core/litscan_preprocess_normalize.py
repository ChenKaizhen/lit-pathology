"""Normalize with fixed reference percentiles."""
from __future__ import annotations

import numpy as np


def normalize_channel(image: np.ndarray, window: tuple[float, float], *, clip: bool = True) -> np.ndarray:
    """(x - low) / (high - low) with the frozen reference-domain window.

    The window is not re-estimated per target layer: after domain alignment the target
    is in reference units, so a fixed window keeps intensities comparable across Z and
    patients and does not stretch away genuine signal differences.
    """
    low, high = map(float, window)
    if not (np.isfinite(low) and np.isfinite(high) and high > low):
        raise ValueError(f"Invalid normalization window {window}")
    x = np.asarray(image, dtype=np.float32)
    out = (x - np.float32(low)) / np.float32(high - low)
    out[x <= 0] = 0.0  # zero canvas / background-subtracted zeros stay 0
    if clip:
        np.clip(out, 0.0, 1.0, out=out)
    return out


def normalize_pair(pair, windows, *, clip: bool = True) -> list[np.ndarray]:
    """Normalize aligned (C0, C1) by reference windows [(low0, high0), (low1, high1)]."""
    if len(pair) != 2 or len(windows) != 2:
        raise ValueError("Expected two channels [C0, C1] and two windows.")
    return [normalize_channel(pair[c], windows[c], clip=clip) for c in (0, 1)]


def reference_windows(reference: dict) -> list[tuple[float, float]]:
    return [(c['window_low'], c['window_high']) for c in reference['channels']]
