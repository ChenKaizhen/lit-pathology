"""Reference-free structural evaluation for single-plane preprocessing outputs."""

import csv
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.morphology import thin
import tifffile

from .litscan_preprocess_convert_he import E_OD, H_OD
from .litscan_preprocess_foreground import region_geometry
from .litscan_preprocess_histogram_align import foreground_mask
from ..io.litscan_preprocess_artifacts import dump_json


def gradient_similarity(source, target, mask, pixel_um, sigma_um, min_gradient):
    source = np.asarray(source, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return None, 'empty_valid_roi'
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        return None, 'nonfinite_image'
    gradients = []
    for image in (source, target):
        smooth = ndimage.gaussian_filter(image, sigma_um / pixel_um, mode='reflect')
        gradients.append([ndimage.sobel(smooth, axis=axis, mode='reflect')[mask].astype(np.float64)
                          / (8 * pixel_um) for axis in (0, 1)])
    source_energy = sum(np.dot(component, component) for component in gradients[0])
    target_energy = sum(np.dot(component, component) for component in gradients[1])
    minimum_energy = min_gradient ** 2 * np.count_nonzero(mask)
    if source_energy <= minimum_energy:
        return None, 'insufficient_raw_gradient'
    if target_energy <= minimum_energy:
        return 0.0, 'insufficient_output_gradient'
    dot = sum(np.dot(left, right) for left, right in zip(*gradients))
    score = 100 * np.clip(dot / np.sqrt(source_energy * target_energy), 0, 1)
    return float(score), None


def compare_edges(source, target, mask, pixel_um, tolerance_um):
    source = np.asarray(source, dtype=bool) & mask
    target = np.asarray(target, dtype=bool) & mask
    area = int(np.count_nonzero(mask))
    source_count = int(np.count_nonzero(source))
    target_count = int(np.count_nonzero(target))
    result = dict(valid_pixels=area, source_edges=source_count, target_edges=target_count,
                  source_edge_density=source_count / area if area else None,
                  target_edge_density=target_count / area if area else None,
                  retention_percent=None, unmatched_percent=None,
                  distance_median_um=None, distance_p95_um=None, reason=None)
    if not area:
        result['reason'] = 'empty_valid_roi'
    elif not source_count or not target_count:
        result['reason'] = 'no_source_edges' if not source_count else 'no_target_edges'
    if source_count and target_count:
        source_distance = ndimage.distance_transform_edt(~source, sampling=pixel_um)
        target_distance = ndimage.distance_transform_edt(~target, sampling=pixel_um)
        distances = target_distance[source]
        result['retention_percent'] = float(100 * np.mean(distances <= tolerance_um))
        result['unmatched_percent'] = float(100 * np.mean(source_distance[target] > tolerance_um))
        result['distance_median_um'] = float(np.median(distances))
        result['distance_p95_um'] = float(np.percentile(distances, 95))
    elif source_count:
        result['retention_percent'] = 0.0
    elif target_count:
        result['unmatched_percent'] = 100.0
    return result


def extract_edges(image, pixel_um, sigma_um, threshold):
    smooth = ndimage.gaussian_filter(np.asarray(image, dtype=np.float32), sigma_um / pixel_um, mode='reflect')
    gradient = np.hypot(ndimage.sobel(smooth, axis=0, mode='reflect'),
                        ndimage.sobel(smooth, axis=1, mode='reflect')) / (8 * pixel_um)
    return thin(gradient > threshold)


def inverse_pseudo_he(rgb, config):
    matrix = config.strength * np.column_stack((config.ke * E_OD, config.kh * H_OD))
    if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 2:
        return None, None, 'render_matrix_not_invertible'
    if np.linalg.cond(matrix) > 10000:
        return None, None, 'render_matrix_ill_conditioned'
    valid = np.all((rgb > 0) & (rgb < 255), axis=-1)
    optical_density = -np.log(np.maximum(np.asarray(rgb, dtype=np.float32), 1) / 255.0)
    pair = optical_density @ np.linalg.pinv(matrix).T
    return [pair[..., 0], pair[..., 1]], valid, None


def _mask_patch(mask, stride, y0, y1, x0, x1):
    rows = np.minimum(np.arange(y0, y1) // stride, mask.shape[0] - 1)
    columns = np.minimum(np.arange(x0, x1) // stride, mask.shape[1] - 1)
    return mask[np.ix_(rows, columns)]


def _valid_interior(mask, margin):
    return ndimage.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1] > margin


def _render_inputs(pair, config):
    pair = [np.maximum(image, 0) for image in pair]
    if config.clip_normalized:
        pair = [np.clip(image, 0, 1) for image in pair]
    if config.c1_baseline > 0:
        pair[1] = np.maximum(pair[1] - config.c1_baseline, 0)
    return pair


def _overlay(source, target, valid, pixel_um, tolerance_um):
    source = source & valid
    target = target & valid
    color = np.zeros((*valid.shape, 4), dtype=np.float32)
    color[~valid] = (0, 0, 0, 0.5)
    if source.any() and target.any():
        source_matched = source & (ndimage.distance_transform_edt(~target, sampling=pixel_um) <= tolerance_um)
        target_unmatched = target & (ndimage.distance_transform_edt(~source, sampling=pixel_um) > tolerance_um)
    else:
        source_matched = np.zeros_like(source)
        target_unmatched = target
    color[source_matched] = (0, 1, 0, 0.9)
    color[source & ~source_matched] = (1, 0, 0, 0.9)
    color[target_unmatched] = (0, 0.8, 1, 0.9)
    return color


def summarize_rows(rows):
    metrics = ('retention_percent', 'unmatched_percent', 'distance_median_um', 'distance_p95_um',
               'coverage_percent', 'low_window_percent', 'high_window_percent', 'nonpositive_percent',
               'render_input_changed_percent', 'rgb_endpoint_percent')
    groups = {}
    for row in rows:
        for metric in metrics:
            value = row.get(metric)
            if value is None or value == '':
                continue
            value = float(value)
            if np.isfinite(value):
                key = (row['stage'], row['channel'], metric)
                patient = row['patient']
                stack = row['stack_id']
                groups.setdefault(key, {}).setdefault(patient, {}).setdefault(stack, []).append(value)
    result = []
    for (stage, channel, metric), patients in sorted(groups.items()):
        values = [np.median([np.median(stack_values) for stack_values in stacks.values()])
                  for stacks in patients.values()]
        result.append(dict(stage=stage, channel=channel, metric=metric, patients=len(patients),
                           stacks=sum(len(stacks) for stacks in patients.values()),
                           roi_values=sum(len(items) for stacks in patients.values() for items in stacks.values()),
                           median=float(np.median(values)), p10=float(np.percentile(values, 10)),
                           p90=float(np.percentile(values, 90))))
    return result


def evaluate_layer(session, record, *, roi_size=512, max_rois=12, sigma_um=1.0,
                   min_gradient=0.001, min_coverage=0.8, save_visualizations=True):
    """Evaluate bounded full-resolution ROIs from the saved outputs of one target."""
    pixel_um = float(session.volume.pixel_um)
    if (not np.isfinite([pixel_um, sigma_um, min_gradient, min_coverage]).all() or pixel_um <= 0
            or roi_size < 8 or max_rois < 1 or sigma_um < 0 or min_gradient <= 0
            or not 0 <= min_coverage <= 1):
        raise ValueError('Invalid evaluation pixel size, ROI size, count, sigma, gradient or coverage')
    paths = getattr(session, 'evaluation_paths', session.paths)
    with ExitStack() as stack:
        def open_image(path):
            image = tifffile.memmap(path, mode='r')
            stack.callback(image._mmap.close)
            return image
        raw = [open_image(path) for path in paths['00_raw']]
        rgb = open_image(session.details['he_tiff'])
        return _evaluate_images(session, record, raw, rgb, pixel_um=pixel_um,
                                roi_size=roi_size, max_rois=max_rois, sigma_um=sigma_um,
                                min_gradient=min_gradient, min_coverage=min_coverage,
                                save_visualizations=save_visualizations)


def _evaluate_images(session, record, raw, rgb, *, pixel_um, roi_size, max_rois, sigma_um,
                     min_gradient, min_coverage, save_visualizations):
    geometry = region_geometry(raw, pixel_um, session.cfg.contour_gain, post_background=False)
    mask = foreground_mask(geometry)
    if not mask.any():
        raise ValueError('Evaluation foreground is empty')
    stride = geometry['stride']
    scales = []
    for image in raw:
        values = np.asarray(image[::stride, ::stride])[mask]
        finite = values[np.isfinite(values)]
        if not len(finite):
            scales.append(None)
        else:
            low, high = np.percentile(finite, (1, 99))
            scales.append((float(low), float(high)) if high > low else None)
    height, width = raw[0].shape
    candidates = []
    for y0 in range(0, height, roi_size):
        for x0 in range(0, width, roi_size):
            y1, x1 = min(y0 + roi_size, height), min(x0 + roi_size, width)
            if _mask_patch(mask, stride, y0, y1, x0, x1).sum() >= 64:
                candidates.append((y0, y1, x0, x1))
    if not candidates:
        raise ValueError('Evaluation has no ROI with sufficient foreground')
    indices = np.linspace(0, len(candidates) - 1, min(max_rois, len(candidates)), dtype=int)
    margin = int(np.ceil(4 * sigma_um / pixel_um)) + 1
    directory = Path(session.output) / 'evaluation'
    directory.mkdir(parents=True, exist_ok=True)
    parameters = dict(algorithm='gradient_vector_cosine_v1', roi_size_px=roi_size, max_rois=max_rois,
                      sigma_um=sigma_um, min_gradient_per_um=min_gradient, min_coverage=min_coverage,
                      raw_scale_percentiles=[1, 99], raw_scales=scales, foreground_stride=stride,
                      roi_margin_px=margin, minimum_valid_pixels=64, mask_source='raw_union_automatic_unreviewed',
                      selected_rois=len(indices), candidate_rois=len(candidates), pixel_um=pixel_um,
                      pseudo_he=session.cfg.to_dict()['pseudo_he'])
    rows = []
    if save_visualizations:
        import matplotlib.pyplot as plt
    for roi_number, index in enumerate(indices):
        y0, y1, x0, x1 = candidates[index]
        section = np.s_[y0:y1, x0:x1]
        tissue = _mask_patch(mask, stride, y0, y1, x0, x1)
        tissue_count = int(tissue.sum())
        input_pair = [np.asarray(image[section], dtype=np.float32) for image in raw]
        rgb_patch = np.asarray(rgb[section])
        recovered, rgb_valid, inverse_error = inverse_pseudo_he(rgb_patch, session.cfg.pseudo_he)
        if rgb_valid is None:
            rgb_valid = np.all((rgb_patch > 0) & (rgb_patch < 255), axis=-1)
        valid = _valid_interior(tissue & rgb_valid, margin)
        if inverse_error:
            valid[:] = False
        coverage = float(valid.sum() / tissue_count)
        mask_path = directory / f'roi_{roi_number:03d}_valid.npz'
        np.savez_compressed(mask_path, valid=valid)
        if save_visualizations:
            fig, axes = plt.subplots(2, 3, figsize=(12, 8), squeeze=False)
        for channel in (0, 1):
            scale = scales[channel]
            raw_scaled = (input_pair[channel] - scale[0]) / (scale[1] - scale[0]) if scale else None
            score, reason = None, inverse_error
            if reason is None and raw_scaled is None:
                reason = 'constant_or_nonfinite_raw_scale'
            if reason is None and valid.sum() < 64:
                reason = 'insufficient_valid_pixels'
            if reason is None and coverage < min_coverage:
                reason = 'insufficient_coverage'
            if reason is None:
                score, reason = gradient_similarity(raw_scaled, recovered[channel], valid, pixel_um,
                                                    sigma_um, min_gradient)
            rows.append(dict(roi=roi_number, y=y0, x=x0, height=y1-y0, width=x1-x0,
                             channel=f'C{channel}', tissue_pixels=tissue_count, valid_pixels=int(valid.sum()),
                             coverage_percent=100 * coverage, valid_mask=str(mask_path), score=score, reason=reason))
            if save_visualizations:
                axes[channel, 0].imshow(raw_scaled if raw_scaled is not None else input_pair[channel], cmap='gray')
                axes[channel, 0].set_title(f'C{channel} raw')
                axes[channel, 1].imshow(recovered[channel] if recovered is not None else np.zeros_like(tissue), cmap='gray')
                axes[channel, 1].set_title(f'C{channel} recovered')
                axes[channel, 2].imshow(rgb_patch)
                axes[channel, 2].imshow(np.ma.masked_where(valid, ~valid), cmap='gray', alpha=0.5, vmin=0, vmax=1)
                axes[channel, 2].set_title(f'Score: {score:.1f}' if score is not None else f'Unavailable: {reason}')
                for axis in axes[channel]:
                    axis.axis('off')
        if save_visualizations:
            fig.tight_layout()
            fig.savefig(directory / f'roi_{roi_number:03d}.png', dpi=120)
            plt.close(fig)
    channel_scores = []
    for channel in ('C0', 'C1'):
        scores = [row['score'] for row in rows if row['channel'] == channel and row['score'] is not None]
        channel_scores.append(float(np.median(scores)) if scores else None)
    score = float(np.mean(channel_scores)) if all(value is not None for value in channel_scores) else None
    status = 'not_evaluable' if score is None else ('partial' if any(row['reason'] for row in rows) else 'complete')
    report_path = directory / 'report.json'
    dump_json(report_path, dict(status=status, structure_score=score, channel_scores=channel_scores,
                                parameters=parameters, rois=rows,
                                notice='Experimental structural similarity, not diagnostic validation.'))
    return dict(status=status, structure_score=score, report=str(report_path), roi_count=len(indices))