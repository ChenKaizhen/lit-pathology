"""Step 5: Fixed reference P1/P99 window normalization and Beer-Lambert pseudo-H&E rendering."""
from __future__ import annotations

import numpy as np

from .config import PseudoHEConfig

H_OD = np.array([0.17, 0.27, 0.105], dtype=np.float32)
E_OD = np.array([0.05, 1.00, 0.54], dtype=np.float32)


def normalize_channel(image: np.ndarray, window: tuple[float, float], *, clip: bool = True) -> np.ndarray:
    """(x - low) / (high - low) with the frozen reference-domain window (P1, P99).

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

def render_pseudo_he(
    pair: list[np.ndarray] | tuple[np.ndarray, np.ndarray],
    windows: list[tuple[float, float]] | None = None,
    cfg: PseudoHEConfig | None = None,
    *,
    already_normalized: bool = False,
) -> np.ndarray:
    """Render C0 (cytoplasm) and C1 (nucleus) as uint8 Beer-Lambert pseudo-H&E RGB.

    When ``already_normalized=False`` (default), applies the reference windows
    first; when ``already_normalized=True``, ``pair`` is already in [0, 1].
    """
    cfg = cfg or PseudoHEConfig()
    if len(pair) != 2:
        raise ValueError("Expected [C0, C1] pair.")
    c0, c1 = (np.asarray(im, dtype=np.float32) for im in pair)
    if c0.shape != c1.shape:
        raise ValueError(f"C0 shape {c0.shape} != C1 shape {c1.shape}")
    if cfg.kh < 0 or cfg.ke < 0 or cfg.strength < 0:
        raise ValueError("Pseudo-H&E colour coefficients must be nonnegative.")

    if already_normalized:
        cyto = np.maximum(c0, 0.0)
        nucleus = np.maximum(c1, 0.0)
    else:
        if windows is None or len(windows) != 2:
            raise ValueError("windows=[(low0, high0), (low1, high1)] is required when already_normalized=False.")
        cyto = normalize_channel(c0, windows[0], clip=False)
        nucleus = normalize_channel(c1, windows[1], clip=False)

    if cfg.clip_normalized:
        cyto = np.clip(cyto, 0.0, 1.0)
        nucleus = np.clip(nucleus, 0.0, 1.0)
    if cfg.c1_baseline > 0:
        # Non-nuclear C1 (cytoplasm/stroma/haze) should not be rendered as hematoxylin.
        nucleus = np.maximum(nucleus - np.float32(cfg.c1_baseline), 0.0)

    od = np.float32(cfg.strength) * (
        np.float32(cfg.kh) * nucleus[..., None] * H_OD
        + np.float32(cfg.ke) * cyto[..., None] * E_OD
    )
    return np.rint(255.0 * np.exp(-od)).clip(0, 255).astype(np.uint8)


