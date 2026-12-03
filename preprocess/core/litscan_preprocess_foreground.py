"""V4 foreground detector and separately labelled tissue regions."""
from __future__ import annotations
import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu
def _background(image, mask, override, notes):
    positive = image[image > 0]
    if positive.size == 0:
        raise ValueError("image has no positive signal")
    if mask is not None and np.any(~mask):
        samples = image[~mask]
        samples = samples[samples > 0]
        if samples.size == 0:
            samples = np.zeros(1, dtype=np.float32)
        else:
            samples = samples[samples <= np.percentile(samples, 75)]
    elif mask is None:
        logs = np.log(np.maximum(positive, np.finfo(np.float32).tiny))
        if np.ptp(logs) < 1e-5:
            raise ValueError("constant image needs an explicit foreground mask")
        threshold = np.exp(threshold_otsu(np.clip(logs, None, np.percentile(logs, 99.8))))
        samples = positive[positive < threshold]
        if not samples.size:
            raise ValueError("cannot identify background; provide mask and background")
    else:
        samples = np.zeros(1, dtype=np.float32)
        notes.append("background_unobserved: full foreground; zero offset assumed unless supplied")
    level = float(np.median(samples)) if override is None else float(override)
    noise = float(1.4826 * np.median(np.abs(samples - np.median(samples))))
    return level, max(noise, float(np.max(image)) * 1e-6)

def _foreground(image, mask, background, noise, *, tight=False):
    if mask is not None:
        return mask.astype(bool), mask.astype(np.float32)
    if tight:
        floor = max(3.0 * noise, 1e-6)
        positive = image[np.isfinite(image) & (image > floor)]
        if positive.size < 8:
            positive = image[np.isfinite(image) & (image > 0)]
        low_frac = 0.75
    else:
        positive = image[image > 0]
        low_frac = 0.12
    threshold = float(np.exp(threshold_otsu(np.log(np.maximum(positive, 1e-6)))))
    low = background + max(3.0 * noise, low_frac * (threshold - background))
    high = max(threshold, low + noise)
    support = image > low
    mask = ndimage.binary_propagation(image > high, mask=support)
    mask = ndimage.binary_closing(mask, iterations=1)
    labels, count = ndimage.label(mask)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = sizes >= max(8, image.size * 0.00015)
    keep[0] = False
    mask = keep[labels]
    # Fill only small enclosed gaps, not large anatomical cavities or open fissures.
    holes = ndimage.binary_fill_holes(mask) & ~mask
    labels, count = ndimage.label(holes)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    small = sizes <= max(16, image.size * 0.0005)
    small[0] = False
    mask |= small[labels]
    if np.count_nonzero(mask) < 8:
        raise ValueError("automatic foreground is empty or too small; provide a mask")
    probability = np.clip((image - background) / max(high - background, noise), 0, 1)
    probability = ndimage.gaussian_filter(probability, 0.7)
    return mask, np.where(mask, np.maximum(probability, 0.5), 0).astype(np.float32)

def region_geometry(pair, pixel_um, cfg, *, post_background=True):
    """Shared C0/C1 geometry; fill each component separately, preserving external gaps.

    No watershed subdivision of glands or nuclei. Region means disconnected tissue,
    not histological classes. No cross-component closing or core-threshold carving.
    """
    stride = max(1, int(np.ceil(max(pair[0].shape) / cfg.working_size)))
    work = [np.asarray(im[::stride, ::stride], dtype=np.float32) for im in pair]
    masks, noises = [], []
    for im in work:
        positive = im[np.isfinite(im) & (im > 0)]
        if positive.size < 8:
            masks.append(np.zeros(im.shape, bool)); noises.append(0.0); continue
        if np.ptp(positive) <= max(float(positive.max()) * 1e-6, 1e-6):
            masks.append(np.isfinite(im) & (im > 0))
            noises.append(float(positive.max()) * 1e-6)
            continue
        offset, noise = _background(im, None, None, [])
        if post_background:
            offset = 0.0
        mask, _ = _foreground(im, None, offset, noise, tight=post_background)
        masks.append(mask); noises.append(float(noise))
    cover = np.isfinite(work[0]) & np.isfinite(work[1]) & ((work[0] > 0) | (work[1] > 0))
    labels, count = ndimage.label((masks[0] | masks[1]) & cover)
    spacing = float(pixel_um) * stride
    min_pixels = max(8, int(np.ceil(cfg.min_region_area_mm2 * 1e6 / spacing**2)))
    components = []
    for label in range(1, count + 1):
        component = labels == label
        area = int(component.sum())
        if area >= min_pixels:
            components.append((area, component))
    # Largest first so small foreground islands completely enclosed inside a larger
    # tissue region are merged into it instead of carving an artificial inner hole.
    components.sort(key=lambda item: item[0], reverse=True)
    regions = np.zeros(labels.shape, np.int32)
    filled_masks = []
    region_id = 0
    for _, component in components:
        merged_into = 0
        for parent_id, parent_filled in filled_masks:
            if np.all(parent_filled[component]):
                merged_into = parent_id
                break
        if merged_into > 0:
            regions[component] = merged_into
        else:
            region_id += 1
            regions[component] = region_id
            filled_masks.append((region_id, ndimage.binary_fill_holes(component)))
    original = regions.copy()
    for label, filled_full in filled_masks:
        filled = filled_full & cover
        regions[filled & (original == 0) & (regions == 0)] = label
    distance = np.zeros(regions.shape, np.float32)
    for label in range(1, region_id + 1):
        mask = regions == label
        # Measure distance to the outer contour only (ignore any remaining internal holes);
        # padding treats the image edge as an observed cut edge, not a 3D surface.
        outer = ndimage.binary_fill_holes(mask)
        distance[mask] = ndimage.distance_transform_edt(np.pad(outer, 1), sampling=spacing)[1:-1, 1:-1][mask]
    return dict(work=work, foreground=masks, labels=regions, distance_um=distance,
                stride=stride, spacing_um=spacing, noise=noises)
