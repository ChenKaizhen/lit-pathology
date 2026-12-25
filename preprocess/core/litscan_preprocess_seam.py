"""One straight seam; local paired strips estimate a single gain per channel/layer."""
import json
from pathlib import Path
import numpy as np
from ..config.litscan_preprocess_config import SeamConfig, ContourGainConfig
from .litscan_preprocess_foreground import region_geometry

def load_seam_decision(path, **kwargs):
    # Geometry is portable between drive letters; the user selects the matching record.
    return json.loads(Path(path).read_text(encoding='utf-8'))

def geometry(decision, shape, pixel_um):
    stride = int(decision['stride'])
    points = np.asarray(decision['decision']['vertices'], float) * stride
    center = points.mean(0)
    centered = points - center
    if len(points) < 2 or not np.isfinite(points).all() or np.sum(centered**2) <= 1e-12:
        raise ValueError('A seam needs at least two distinct finite vertices')
    theta = .5 * np.arctan2(2 * np.sum(centered[:, 0] * centered[:, 1]),
                            np.sum(centered[:, 0]**2) - np.sum(centered[:, 1]**2))
    direction = np.array([np.cos(theta), np.sin(theta)])
    if direction @ (points[-1] - points[0]) < 0: direction *= -1
    normal = np.array([-direction[1], direction[0]])
    return center, direction, normal

def correct_seam_pair(pair, pixel_um, *, decision=None, cfg=None):
    cfg = cfg or SeamConfig()
    if not cfg.enabled:
        return [np.asarray(im, np.float32).copy() for im in pair], dict(enabled=False, reason='disabled')
    if decision is None:
        return [np.asarray(im, np.float32).copy() for im in pair], dict(enabled=False, reason='missing_decision')
    if not decision['decision']['enabled']:
        return [np.asarray(im, np.float32).copy() for im in pair], dict(enabled=False, reason='decision_disabled')
    if cfg.estimator not in ('local', 'review'):
        raise ValueError('seam.estimator must be local or review')
    if not 0 <= cfg.strength <= 1 or cfg.max_gain < 1 or cfg.ramp_um <= 0:
        raise ValueError('Invalid seam strength, gain cap, or ramp')
    center, direction, normal = geometry(decision, pair[0].shape, pixel_um)
    stride = max(1, int(np.ceil(max(pair[0].shape) / 1400)))
    work = [np.asarray(im[::stride, ::stride], np.float32) for im in pair]
    tissue = region_geometry(work, pixel_um * stride, ContourGainConfig(working_size=1400), post_background=False)
    support = tissue['foreground'][0] | tissue['foreground'][1]
    yy, xx = np.mgrid[:work[0].shape[0], :work[0].shape[1]]
    dx, dy = xx * stride - center[0], yy * stride - center[1]
    distance = (dx * normal[0] + dy * normal[1]) * pixel_um
    along = (dx * direction[0] + dy * direction[1]) * pixel_um
    lo, hi = cfg.band_um
    side_masks = [(distance <= -lo) & (distance >= -hi), (distance >= lo) & (distance <= hi)]
    segment_ids = np.floor(along / cfg.along_window_um).astype(int)
    outputs, details = [], []
    for c, image in enumerate(pair):
        im = work[c]
        positive = im[np.isfinite(im) & (im > 0)]
        offset = float(np.percentile(positive, cfg.offset_percentile))
        ratios = []
        for segment in np.unique(segment_ids[support & (abs(distance) <= hi)]):
            selected = support & (segment_ids == segment) & np.isfinite(im) & (im > offset)
            values = [im[selected & side] - offset for side in side_masks]
            if min(v.size for v in values) >= cfg.min_samples:
                ratios.append(float(np.log(np.median(values[0]) / np.median(values[1]))))
        saved = decision['decision']['metadata']['channels'][c]
        review = float(saved['dark_sign'] * np.log(saved['gain']))
        if cfg.estimator == 'review':
            signed, source = review, 'saved_review_gain_explicit'
        elif ratios:
            signed, source = float(np.median(ratios)), 'current_layer_paired_local_strips'
        else:
            # Never silently turn an annotation into an identity correction.
            signed, source = review, 'saved_review_fallback_no_paired_strips'
        signed = float(np.clip(signed, -np.log(cfg.max_gain), np.log(cfg.max_gain)) * cfg.strength)
        maximum = float(np.exp(abs(signed)))
        out = np.empty(image.shape, np.float32)
        # Analytic full-resolution ramp removes the old nearest-grid staircase.
        cols = np.arange(image.shape[1]) - center[0]
        for y in range(0, image.shape[0], cfg.strip_rows):
            end = min(y + cfg.strip_rows, image.shape[0])
            d = (cols[None, :] * normal[0] + (np.arange(y, end)[:, None] - center[1]) * normal[1]) * pixel_um
            ramp = np.clip((d if signed >= 0 else -d) / cfg.ramp_um + 0.5, 0, 1)
            gain = 1 + (maximum - 1) * ramp
            block = np.asarray(image[y:end], np.float32)
            out[y:end] = np.where(block > 0, np.maximum(offset + (block - offset) * gain, 0), 0)
        outputs.append(out)
        details.append(dict(channel=c, offset=offset, maximum_gain=maximum, dark_sign=1 if signed >= 0 else -1,
                            signed_log_gain=signed, matched_segments=len(ratios), estimator=source,
                            saved_review_gain=float(saved['gain'])))
    return outputs, dict(enabled=True, channels=details, band_um=list(cfg.band_um), ramp_um=cfg.ramp_um,
                         line_extends_to_image_edges=True)
