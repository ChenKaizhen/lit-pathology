"""Reference-free structural evaluation for single-plane preprocessing outputs."""

import csv
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.morphology import thin
import tifffile

from .litscan_preprocess_convert_he import E_OD, H_OD
from .litscan_preprocess_foreground import region_geometry
from .litscan_preprocess_histogram_align import foreground_mask
from ..io.litscan_preprocess_artifacts import dump_json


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
                   tolerance_um=None, threshold=0.02):
    """Evaluate bounded full-resolution ROIs from the saved outputs of one target."""
    pixel_um = float(session.volume.pixel_um)
    if (not np.isfinite([pixel_um, sigma_um, threshold]).all() or pixel_um <= 0
            or roi_size < 8 or max_rois < 1 or sigma_um < 0 or threshold <= 0):
        raise ValueError('Invalid evaluation pixel size, ROI size, count, sigma or threshold')
    tolerance_um = 2 * pixel_um if tolerance_um is None else float(tolerance_um)
    if not np.isfinite(tolerance_um) or tolerance_um < 0:
        raise ValueError('Evaluation tolerance must be non-negative')
    raw = [tifffile.memmap(path, mode='r') for path in session.paths['00_raw']]
    aligned = [tifffile.memmap(path, mode='r') for path in session.paths[f'{len(session.cfg.stage_order) + 1:02d}_aligned']]
    normalized = [tifffile.memmap(path, mode='r') for path in session.paths[session.normalized_stage]]
    rgb = tifffile.memmap(session.details['he_tiff'], mode='r')
    geometry = region_geometry(raw, pixel_um, session.cfg.contour_gain, post_background=False)
    mask = foreground_mask(geometry)
    if not mask.any():
        raise ValueError('Evaluation foreground is empty')
    stride = geometry['stride']
    scales = []
    for image in raw:
        values = np.asarray(image[::stride, ::stride])[mask]
        low, high = np.percentile(values[np.isfinite(values)], (1, 99))
        scales.append((float(low), float(high)))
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
    margin = int(np.ceil(4 * sigma_um / pixel_um)) + int(np.ceil(tolerance_um / pixel_um)) + 1
    directory = Path(session.output) / 'evaluation'
    directory.mkdir(parents=True, exist_ok=True)
    parameters = dict(roi_size_px=roi_size, max_rois=max_rois, sigma_um=sigma_um,
                      tolerance_um=tolerance_um, gradient_threshold_per_um=threshold,
                      raw_scale_percentiles=[1, 99], raw_scales=scales, foreground_stride=stride,
                      roi_margin_px=margin, minimum_valid_pixels=64, mask_source='raw_union_automatic_unreviewed',
                      selected_rois=len(indices), candidate_rois=len(candidates),
                      pixel_um=pixel_um, normalization_windows=session.windows,
                      normalization_clip=session.cfg.normalize.clip,
                      pseudo_he=session.cfg.to_dict()['pseudo_he'])
    rows = []
    import matplotlib.pyplot as plt
    for roi_number, index in enumerate(indices):
        y0, y1, x0, x1 = candidates[index]
        section = np.s_[y0:y1, x0:x1]
        tissue = _mask_patch(mask, stride, y0, y1, x0, x1)
        tissue_count = int(tissue.sum())
        input_pair = [np.asarray(image[section], dtype=np.float32) for image in raw]
        normalized_pair = [np.asarray(image[section], dtype=np.float32) for image in normalized]
        rgb_patch = np.asarray(rgb[section])
        recovered, rgb_valid, inverse_error = inverse_pseudo_he(rgb_patch, session.cfg.pseudo_he)
        if rgb_valid is None:
            rgb_valid = np.all((rgb_patch > 0) & (rgb_patch < 255), axis=-1)
        render_pair = _render_inputs(normalized_pair, session.cfg.pseudo_he)
        valid_preprocess = _valid_interior(tissue, margin)
        valid_render = _valid_interior(tissue & rgb_valid, margin)
        if inverse_error:
            valid_render[:] = False
        fig, axes = plt.subplots(2, 4, figsize=(16, 8), squeeze=False)
        for channel in (0, 1):
            low, high = scales[channel]
            raw_scaled = (input_pair[channel] - low) / (high - low) if high > low else None
            normalized_edges = extract_edges(normalized_pair[channel], pixel_um, sigma_um, threshold)
            source_render_edges = extract_edges(render_pair[channel], pixel_um, sigma_um, threshold)
            raw_edges = (extract_edges(raw_scaled, pixel_um, sigma_um, threshold)
                         if raw_scaled is not None else np.zeros_like(tissue))
            recovered_edges = (extract_edges(recovered[channel], pixel_um, sigma_um, threshold)
                               if recovered is not None else np.zeros_like(tissue))
            aligned_patch = np.asarray(aligned[channel][section])
            window_low, window_high = session.windows[channel]
            common = dict(stack_id=record['stack_id'], patient=record['patient'], z=session.z,
                          roi=roi_number, y=y0, x=x0, height=y1-y0, width=x1-x0,
                          channel=f'C{channel}', tissue_pixels=tissue_count,
                          low_window_percent=float(100 * np.mean((aligned_patch[tissue] > 0) & (aligned_patch[tissue] <= window_low))),
                          high_window_percent=float(100 * np.mean(aligned_patch[tissue] >= window_high)),
                          nonpositive_percent=float(100 * np.mean(aligned_patch[tissue] <= 0)),
                          render_input_changed_percent=float(100 * np.mean(render_pair[channel][tissue] != normalized_pair[channel][tissue])),
                          rgb_endpoint_percent=float(100 * np.mean(~rgb_valid[tissue])))
            for stage, before, after, valid, reason in (
                    ('raw_to_normalized', raw_edges, normalized_edges, valid_preprocess,
                     'constant_raw_scale' if raw_scaled is None else None),
                    ('normalized_to_render_input', normalized_edges, source_render_edges, valid_preprocess, None),
                    ('render_input_to_pseudo_he', source_render_edges, recovered_edges, valid_render, inverse_error)):
                metrics = compare_edges(before, after, valid, pixel_um, tolerance_um)
                if reason is None and metrics['valid_pixels'] < 64:
                    reason = 'insufficient_valid_pixels'
                if reason:
                    metrics.update(retention_percent=None, unmatched_percent=None, distance_median_um=None,
                                   distance_p95_um=None, reason=reason)
                rows.append(dict(**common, stage=stage, coverage_percent=float(100 * valid.sum() / tissue_count), **metrics))
            axes[channel, 0].imshow(raw_scaled if raw_scaled is not None else input_pair[channel], cmap='gray')
            axes[channel, 0].set_title(f'C{channel} raw')
            for axis, image, before, after, valid, title in (
                    (axes[channel, 1], normalized_pair[channel], raw_edges, normalized_edges, valid_preprocess, 'raw -> normalized'),
                    (axes[channel, 2], render_pair[channel], normalized_edges, source_render_edges, valid_preprocess, 'normalized -> render input'),
                    (axes[channel, 3], rgb_patch, source_render_edges, recovered_edges, valid_render, 'render input -> pseudo HE')):
                axis.imshow(image, cmap='gray' if image.ndim == 2 else None)
                unavailable = title == 'render input -> pseudo HE' and inverse_error is not None
                if not unavailable:
                    axis.imshow(_overlay(before, after, valid, pixel_um, tolerance_um))
                axis.set_title(f'C{channel} {title}' + (' (unavailable)' if unavailable else ''))
            for axis in axes[channel]:
                axis.axis('off')
        fig.suptitle('Green: matched input; red: unmatched input; cyan: unmatched output')
        fig.tight_layout()
        fig.savefig(directory / f'roi_{roi_number:03d}.png', dpi=120)
        plt.close(fig)
    csv_path = directory / 'metrics.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    evaluable = sum(row['retention_percent'] is not None or row['unmatched_percent'] is not None for row in rows)
    status = 'not_evaluable' if not evaluable else ('partial' if any(row['reason'] for row in rows) else 'complete')
    report_path = directory / 'report.json'
    dump_json(report_path, dict(status=status, parameters=parameters, metrics=rows,
                                notice='Uncalibrated image-quality screening, not diagnostic validation.'))
    return dict(status=status, report=str(report_path), metrics=str(csv_path), roi_count=len(indices))