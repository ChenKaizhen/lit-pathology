"""C1 haze removal by one in-tissue constant per layer (replaces V6's post-distance 500 um rolling ball).

The constant is estimated from tissue pixels only, so edge and core get the same subtraction
(V6's rolling ball touches the dark outside near the edge and therefore subtracts less there).
Values are not clipped here; apply_gain in the distance step clips negatives to 0.
"""
import numpy as np
from .config import HazeConstantConfig


def haze_constant(work_c1, labels, cfg):
    tissue = (labels > 0) & np.isfinite(work_c1)
    if not tissue.any():
        raise ValueError('No tissue pixels to estimate the C1 haze constant')
    return float(np.percentile(work_c1[tissue], cfg.percentile))


def subtract_c1_constant(pair, geometry, cfg=None, rows=1024):
    cfg = cfg or HazeConstantConfig()
    if not cfg.enabled:
        return list(pair), dict(enabled=False, constant=0.0)
    c = haze_constant(geometry['work'][1], geometry['labels'], cfg)
    out = np.empty(pair[1].shape, np.float32)
    for y in range(0, out.shape[0], rows):
        out[y:y + rows] = np.asarray(pair[1][y:y + rows], np.float32) - np.float32(c)
    after = geometry['work'][1][geometry['labels'] > 0] - c
    return [pair[0], out], dict(enabled=True, method='in_tissue_constant', percentile=cfg.percentile,
                                constant=c, clipped_here=False,
                                tissue_fraction_nonpositive_after=float(np.mean(after <= 0)))
