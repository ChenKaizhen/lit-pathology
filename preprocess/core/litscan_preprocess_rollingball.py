"""C1-only rolling-ball haze removal."""
from __future__ import annotations
import time
from typing import Any
import numpy as np
from scipy import ndimage as ndi
from skimage.restoration import ellipsoid_kernel, rolling_ball
from ..config.litscan_preprocess_config import C1HazeConfig
from .litscan_preprocess_background_utils import _coarse_positive_mean, _subtract_coarse_surface


def estimate_rolling_ball(
    image: np.ndarray,
    pixel_um: float,
    *,
    radius_um: float = 500.0,
    downsample: int | None = None,
    height: float | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate coarse-grid true rolling-ball haze surface (ported from preprocess_v4/background.py)."""
    if not np.isfinite(radius_um) or radius_um <= 0:
        raise ValueError("radius_um must be positive")
    native_radius = float(radius_um) / float(pixel_um)
    ds = (
        int(downsample)
        if downsample is not None
        else min(max(1, int(np.ceil(native_radius / 32.0))), max(1, min(image.shape) // 8))
    )
    if ds < 1:
        raise ValueError("downsample must be a positive integer")

    small, valid = _coarse_positive_mean(image, ds)
    r = native_radius / ds
    kernel_radius = max(1, int(np.ceil(r)))
    if kernel_radius > 256:
        raise ValueError("Coarse rolling-ball kernel too large; increase downsample explicitly")
    amplitude = float(height) if height is not None else native_radius
    if not np.isfinite(amplitude) or amplitude <= 0:
        raise ValueError("height must be positive")

    if valid.any():
        indices = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
        small_filled = small[tuple(indices)]
        kernel = ellipsoid_kernel((2 * kernel_radius + 1,) * 2, amplitude)
        bg = rolling_ball(small_filled, kernel=kernel).astype(np.float32)
        bg_vals = bg[valid]
        surf_p50 = float(np.percentile(bg_vals, 50))
        surf_p90 = float(np.percentile(bg_vals, 90))
    else:
        bg = np.zeros_like(small, dtype=np.float32)
        surf_p50 = 0.0
        surf_p90 = 0.0

    details = dict(
        method="rolling_ball",
        radius_um=float(radius_um),
        downsample=ds,
        kernel_radius_coarse=kernel_radius,
        effective_radius_um=float(kernel_radius * ds * pixel_um),
        intensity_height=amplitude,
        surface_p50=surf_p50,
        surface_p90=surf_p90,
    )
    return bg, details


def subtract_rolling_ball(
    image: np.ndarray,
    pixel_um: float,
    *,
    radius_um: float = 500.0,
    downsample: int | None = None,
    height: float | None = None,
    clip: bool = True,
    strip_rows: int = 192,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate and subtract coarse rolling-ball haze from a 2D array."""
    t0 = time.perf_counter()
    bg_surface, details = estimate_rolling_ball(
        image, pixel_um, radius_um=radius_um, downsample=downsample, height=height
    )
    out = _subtract_coarse_surface(
        image, bg_surface, details["downsample"], clip=clip, strip_rows=max(1, int(strip_rows))
    )
    details["seconds"] = float(time.perf_counter() - t0)
    return out, details


def subtract_c1_haze_pair(pair, pixel_um: float, cfg: C1HazeConfig | None = None):
    """Remove interior diffuse nuclear haze on C1 only (after distance gain); C0 is untouched."""
    cfg = cfg or C1HazeConfig()
    if not cfg.enabled:
        return [pair[0], pair[1]], dict(enabled=False, reason='disabled', channel=1)
    c1_out, details = subtract_rolling_ball(
        pair[1],
        pixel_um,
        radius_um=cfg.radius_um,
        downsample=cfg.downsample,
        height=cfg.height,
        clip=cfg.clip,
        strip_rows=cfg.strip_rows,
    )
    details["enabled"] = True
    details["channel"] = 1
    return [pair[0], c1_out], details