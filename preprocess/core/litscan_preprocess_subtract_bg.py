"""Background subtraction: outside-tissue smooth surface (Step 2) and C1-only rolling-ball haze removal (post-distance)."""
from __future__ import annotations
import time
from typing import Any
import numpy as np
from scipy import ndimage as ndi
from skimage.restoration import ellipsoid_kernel, rolling_ball
from ..config.litscan_preprocess_config import BackgroundConfig, C1HazeConfig
from . import litscan_preprocess_foreground as field
def estimate_constant_background(
    image: np.ndarray,
    pixel_um: float,
    *,
    dilate_um: float = 60.0,
    downsample: int | None = None,
    working_size: int = 1024,
    min_bg_pixels: int = 32,
) -> tuple[float, float, dict[str, Any], dict[str, Any]]:
    """Estimate constant background (median) and noise (1.4826*MAD) outside dilated tissue."""
    if not np.isfinite(pixel_um) or pixel_um <= 0:
        raise ValueError("pixel_um must be positive")
    if not np.isfinite(dilate_um) or dilate_um < 0:
        raise ValueError("dilate_um must be nonnegative")
    if int(min_bg_pixels) < 1:
        raise ValueError("min_bg_pixels must be >= 1")

    h, w = image.shape
    ds = (
        max(1, int(np.ceil(max(h, w) / max(1, int(working_size)))))
        if downsample is None
        else int(downsample)
    )
    if ds < 1:
        raise ValueError("downsample must be a positive integer")

    small, valid = _coarse_positive_mean(image, ds)
    coarse_um = float(pixel_um) * ds
    if not valid.any():
        raise ValueError("Background estimation failed: image has no finite positive pixels.")

    indices = ndi.distance_transform_edt(~valid, return_distances=False, return_indices=True)
    small_filled = small[tuple(indices)]

    notes: list[str] = []
    offset_init, noise_init = field._background(small_filled, None, None, notes)
    foreground, _ = field._foreground(small_filled, None, offset_init, noise_init)
    foreground = foreground & valid

    if dilate_um > 0 and foreground.any():
        dist_out_um = ndi.distance_transform_edt(~foreground) * coarse_um
        fg_dil = foreground | (dist_out_um <= float(dilate_um))
    else:
        fg_dil = foreground

    bg_mask = valid & (~fg_dil) & np.isfinite(small) & (small > 0.0)
    bg_count = int(np.count_nonzero(bg_mask))
    if bg_count < int(min_bg_pixels):
        raise ValueError(
            f"Insufficient background pixels outside dilated tissue mask: "
            f"{bg_count} < {int(min_bg_pixels)} (no fallback)."
        )

    bg_vals = small[bg_mask].astype(np.float64)
    bg_median = float(np.median(bg_vals))
    raw_mad = float(1.4826 * np.median(np.abs(bg_vals - bg_median)))
    noise_sigma = max(raw_mad, float(np.max(small[valid])) * 1e-6)

    details = dict(
        method="constant_outside_dilated_tissue",
        dilate_um=float(dilate_um),
        downsample=ds,
        coarse_pixel_um=coarse_um,
        working_shape=list(small.shape),
        bg_median=bg_median,
        noise_sigma=noise_sigma,
        raw_mad_noise=raw_mad,
        bg_pixel_count=bg_count,
        valid_pixel_count=int(np.count_nonzero(valid)),
        bg_fraction_of_valid=float(bg_count / max(1, int(np.count_nonzero(valid)))),
        fg_fraction_of_valid=float(np.count_nonzero(foreground) / max(1, int(np.count_nonzero(valid)))),
        bg_p10=float(np.percentile(bg_vals, 10)),
        bg_p50=bg_median,
        bg_p90=float(np.percentile(bg_vals, 90)),
    )
    artifacts = dict(
        small=small,
        valid_mask=valid.astype(np.uint8),
        foreground_mask=foreground.astype(np.uint8),
        dilated_fg_mask=fg_dil.astype(np.uint8),
        bg_mask=bg_mask.astype(np.uint8),
        downsample=ds,
        coarse_pixel_um=coarse_um,
    )
    return bg_median, noise_sigma, details, artifacts

def _coarse_positive_mean(image: np.ndarray, ds: int) -> tuple[np.ndarray, np.ndarray]:
    """Downsample by positive-only block mean so zero-padded stitch canvas is excluded."""
    h, w = image.shape
    small = np.zeros(((h + ds - 1) // ds, (w + ds - 1) // ds), dtype=np.float32)
    valid = np.zeros(small.shape, dtype=bool)
    for i, y in enumerate(range(0, h, ds)):
        a = np.asarray(image[y : y + ds], dtype=np.float32)
        if not np.isfinite(a).all() or np.any(a < 0):
            raise ValueError("Background estimation requires finite nonnegative input")
        padding = small.shape[1] * ds - w
        if padding:
            a = np.pad(a, ((0, 0), (0, padding)))
        a = a.reshape(a.shape[0], small.shape[1], ds)
        count = (a > 0).sum((0, 2))
        small[i] = a.sum((0, 2)) / np.maximum(count, 1)
        valid[i] = count > 0
    return small, valid

def _subtract_coarse_surface(
    image: np.ndarray,
    bg_surface: np.ndarray,
    ds: int,
    *,
    clip: bool = True,
    strip_rows: int = 256,
) -> np.ndarray:
    """Bilinearly upsample a coarse background surface and subtract strip-by-strip."""
    cols = (np.arange(image.shape[1], dtype=np.float64) - (ds - 1) / 2.0) / ds
    out = np.empty(image.shape, dtype=np.float32)
    for y in range(0, image.shape[0], strip_rows):
        stop = min(y + strip_rows, image.shape[0])
        rows = (np.arange(y, stop, dtype=np.float64) - (ds - 1) / 2.0) / ds
        coords = np.broadcast_arrays(rows[:, None], cols[None, :])
        bg_slab = ndi.map_coordinates(
            bg_surface, np.asarray(coords), order=1, mode="nearest", prefilter=False
        ).astype(np.float32)
        block = np.asarray(image[y:stop], dtype=np.float32)
        sub = block - bg_slab
        if clip:
            np.maximum(sub, 0.0, out=sub)
        sub[block == 0.0] = 0.0
        out[y:stop] = sub
    return out

def subtract_smooth_surface(
    image: np.ndarray,
    pixel_um: float,
    *,
    cfg: BackgroundConfig | None = None,
    return_artifacts: bool = False,
):
    """Gaussian distance-weighted inpainting from background pixels only."""
    cfg = cfg or BackgroundConfig()
    if not np.isfinite(cfg.sigma_um) or cfg.sigma_um <= 0 or cfg.robust_iterations < 1:
        raise ValueError("Require positive finite sigma_um and robust_iterations >= 1")
    start = time.perf_counter()
    _, _, details, art = estimate_constant_background(
        image, pixel_um, dilate_um=cfg.dilate_um, working_size=cfg.working_size,
        min_bg_pixels=cfg.min_bg_pixels,
    )
    small = art["small"].astype(np.float64)
    bg = art["bg_mask"].astype(bool)
    valid = art["valid_mask"].astype(bool)
    weights = bg.astype(np.float64)
    sigma = cfg.sigma_um / art["coarse_pixel_um"]
    denominator = ndi.gaussian_filter(weights, sigma, mode="reflect")
    supported = denominator > 1e-12
    if not supported.any():
        raise ValueError("Smooth background surface has no supported pixels")
    nearest = ndi.distance_transform_edt(~supported, return_distances=False, return_indices=True)
    values = np.where(bg, small, 0.0)
    noise_floor = max(float(np.max(small[valid])) * 1e-6, 1e-6)
    limits = np.percentile(small[bg], [5, 95])

    def smooth(sample):
        numerator = ndi.gaussian_filter(sample, sigma, mode="reflect")
        surface = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=supported)
        # Beyond Gaussian support use the nearest supported surface (explicitly audited).
        surface = surface[tuple(nearest)]
        return np.clip(surface, limits[0], limits[1])

    surface = smooth(values)
    for _ in range(cfg.robust_iterations):
        residual = small[bg] - surface[bg]
        noise = max(1.4826 * float(np.median(np.abs(residual - np.median(residual)))), noise_floor)
        values[bg] = surface[bg] + np.clip(residual, -3 * noise, 3 * noise)
        surface = smooth(values)
    residual = small - surface
    noise = max(
        1.4826 * float(np.median(np.abs(residual[bg] - np.median(residual[bg])))),
        noise_floor,
    )
    tissue = art["foreground_mask"].astype(bool)
    details.update(
        method="smooth_surface", sigma_um=cfg.sigma_um, robust_iterations=cfg.robust_iterations,
        noise_sigma=noise, bg_median=float(np.median(surface[bg])),
        surface_clip_p5_p95=limits.tolist(),
        surface_inside_p5_p50_p95=np.percentile(surface[tissue], [5, 50, 95]).tolist() if tissue.any() else None,
        surface_outside_p5_p50_p95=np.percentile(surface[bg], [5, 50, 95]).tolist(),
        inpainting_method="normalized_gaussian_distance_weights_from_background_only",
        inpainted_fraction=float(np.mean(~bg[valid])),
        nearest_extension_fraction=float(np.mean(~supported[valid])),
        residual_bg_median=float(np.median(residual[bg])),
    )
    art.update(
        surface_work=surface.astype(np.float32), residual_work=residual.astype(np.float32),
        inpainted_mask=(valid & ~bg).astype(np.uint8),
    )
    out = _subtract_coarse_surface(
        image, art["surface_work"], art["downsample"], clip=cfg.clip,
        strip_rows=max(1, cfg.strip_rows),
    )
    details["seconds"] = time.perf_counter() - start
    return (out, details, art) if return_artifacts else (out, details)

def subtract_background_pair(pair, pixel_um, cfg=None):
    cfg = cfg or BackgroundConfig()
    if not cfg.enabled:
        return [pair[0], pair[1]], [dict(enabled=False, reason='disabled') for _ in pair]
    results = [subtract_smooth_surface(image, pixel_um, cfg=cfg) for image in pair]
    return [r[0] for r in results], [r[1] for r in results]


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
