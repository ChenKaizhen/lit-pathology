"""Shared coarse-grid operations for background subtraction."""
import numpy as np
from scipy import ndimage as ndi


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