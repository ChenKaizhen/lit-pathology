"""Perimeter-segmented local surface-distance gain per disconnected tissue region.

Each connected tissue region is partitioned along its outer contour into ~1 mm
perimeter segments. Near the edge (d <= dim_max_distance_um), each segment fits
its own radial log-intensity profile against its local deep reference so bright
mucosal rims are dimmed without distorting dim stromal rims. Deep brightening
(d > dim_max_distance_um) uses a single region-level profile to stay continuous
across the medial axis, followed by cyclic perimeter and in-region spatial smoothing.
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import find_contours
from .foreground import region_geometry
from .config import ContourGainConfig
from .io_utils import apply_gain


def _decreasing(values, weights):
    """Weighted pooled-adjacent-violators fit of a nonincreasing sequence."""
    blocks = []
    for i, (value, weight) in enumerate(zip(values, weights)):
        blocks.append([i, i + 1, float(value), float(weight)])
        while len(blocks) > 1 and blocks[-2][2] < blocks[-1][2]:
            a, b = blocks[-2:]
            w = a[3] + b[3]
            blocks[-2:] = [[a[0], b[1], (a[2]*a[3] + b[2]*b[3])/w, w]]
    out = np.empty(len(values))
    for start, end, value, _ in blocks:
        out[start:end] = value
    return out


def _weighted_median(values, weights):
    order = np.argsort(values)
    cum = np.cumsum(np.asarray(weights, float)[order])
    return float(np.asarray(values)[order][np.searchsorted(cum, cum[-1] / 2)])


def binned_log_profile(image, valid, distance, bin_width_um, min_samples):
    """Median log intensity and pixel count per distance bin, starting at d = 0."""
    dmax = float(distance[valid].max()) if valid.any() else 0.0
    nbin = max(1, int(np.ceil((dmax + 1e-6) / bin_width_um)))
    centers = (np.arange(nbin) + .5) * bin_width_um
    index = np.minimum((distance[valid] / bin_width_um).astype(int), nbin - 1)
    logs = np.log(image[valid])
    medians, counts = np.full(nbin, np.nan), np.bincount(index, minlength=nbin)
    for b in np.flatnonzero(counts >= min_samples):
        medians[b] = np.median(logs[index == b])
    return centers, medians, counts


def dim_weight(distance_um, cfg):
    """1 up to dim_max - taper, cosine to 0 at dim_max_distance_um."""
    start = cfg.dim_max_distance_um - cfg.dim_taper_um
    t = np.clip((distance_um - start) / max(cfg.dim_taper_um, 1e-6), 0, 1)
    return 0.5 * (1 + np.cos(np.pi * t))


def _deep_reference_log(image, valid, distance, cfg, fallback=None):
    """Median log intensity of deep pixels; falls back to deepest 30% or given fallback."""
    band = valid & (distance >= cfg.ref_min_distance_um) & (distance <= cfg.ref_max_distance_um)
    if np.count_nonzero(band) >= cfg.min_ref_samples:
        return float(np.median(np.log(image[band]))), 'deep_band'
    deep = valid & (distance >= cfg.ref_min_distance_um)
    if np.count_nonzero(deep) >= cfg.min_ref_samples:
        return float(np.median(np.log(image[deep]))), 'deep_all'
    if fallback is not None:
        return float(fallback), 'slice_deep_fallback'
    if np.count_nonzero(valid) >= 8:
        d70 = float(np.percentile(distance[valid], 70))
        inner = valid & (distance >= d70)
        return float(np.median(np.log(image[inner]))), 'deepest_30pct'
    return None, 'none'


def fit_region_profile(centers, medians, counts, cfg, reference=None):
    keep = np.isfinite(medians) & (centers >= cfg.fit_min_distance_um)
    if keep.sum() < 3:
        return None
    x, w = centers[keep], counts[keep].astype(float)
    sigma = cfg.profile_smooth_um / cfg.bin_width_um
    y = ndi.gaussian_filter1d(medians[keep], sigma, mode='nearest') if sigma > 0 else medians[keep].copy()
    near = np.flatnonzero(x <= cfg.peak_search_max_um)
    peak = int(near[np.argmax(y[near])]) if near.size else 0
    fitted = y.copy()
    fitted[peak:] = _decreasing(y[peak:], w[peak:])
    ref = _weighted_median(fitted, w) if reference is None else float(reference)
    return dict(x=x, smoothed=y, fitted=fitted, peak_index=peak, peak_um=float(x[peak]), reference=ref)


def _perimeter_segments(region_mask, spacing_um, segment_length_um):
    """Map every pixel in region_mask to its nearest outer-contour arc position and segment id."""
    padded = np.pad(region_mask.astype(np.float32), 1)
    contours = find_contours(padded, 0.5)
    if not contours:
        return None
    contour = max(contours, key=len) - 1.0  # outer boundary in working-grid (y, x)
    diffs = np.diff(contour, axis=0)
    seg_ds = np.hypot(diffs[:, 0], diffs[:, 1]) * spacing_um
    arc = np.concatenate([[0.0], np.cumsum(seg_ds)])
    perimeter_um = float(arc[-1])
    n_seg = int(round(perimeter_um / max(segment_length_um, 1e-6)))
    if n_seg < 2:
        n_seg = 1
    seg_len = perimeter_um / n_seg if perimeter_um > 0 else segment_length_um
    pts = np.argwhere(region_mask).astype(np.float32)
    tree = cKDTree(contour.astype(np.float32))
    _, nearest = tree.query(pts, workers=-1)
    s_um = arc[nearest] % max(perimeter_um, 1e-6)
    seg_id = np.minimum((s_um / max(seg_len, 1e-6)).astype(np.int32), n_seg - 1)
    return dict(pts=pts, s_um=s_um, seg_id=seg_id, n_seg=n_seg,
                perimeter_um=perimeter_um, segment_length_um=float(seg_len))


def _sample_cyclic_table(table, s_um, d_um, seg_len, d_grid):
    """Bilinear interpolation on (cyclic segment index, distance grid)."""
    n_seg = table.shape[0]
    d_idx = np.interp(d_um, d_grid, np.arange(len(d_grid), dtype=np.float64))
    d0 = np.floor(d_idx).astype(np.int32)
    d1 = np.minimum(d0 + 1, len(d_grid) - 1)
    wd = d_idx - d0
    if n_seg == 1:
        return (1.0 - wd) * table[0, d0] + wd * table[0, d1]
    u = (s_um / max(seg_len, 1e-6) - 0.5) % n_seg
    k0 = np.floor(u).astype(np.int32) % n_seg
    k1 = (k0 + 1) % n_seg
    wk = u - np.floor(u)
    v0 = (1.0 - wd) * table[k0, d0] + wd * table[k0, d1]
    v1 = (1.0 - wd) * table[k1, d0] + wd * table[k1, d1]
    return (1.0 - wk) * v0 + wk * v1


def _smooth_in_region(field, region_mask, sigma_px):
    if sigma_px <= 0:
        return field
    num = ndi.gaussian_filter(np.where(region_mask, field, 0.0).astype(np.float32), sigma_px)
    den = ndi.gaussian_filter(region_mask.astype(np.float32), sigma_px)
    out = np.zeros_like(field, dtype=np.float32)
    out[region_mask] = num[region_mask] / np.maximum(den[region_mask], 1e-6)
    return out


