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
from .litscan_preprocess_foreground import region_geometry
from ..config.litscan_preprocess_config import ContourGainConfig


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


def correct_contour_gain_pair(pair, pixel_um, cfg=None, **kwargs):
    cfg = cfg or ContourGainConfig()
    if not cfg.enabled:
        geometry = region_geometry(pair, pixel_um, cfg)
        labels = geometry['labels']
        artifacts = dict(labels=labels, distance_um=geometry['distance_um'],
                         gains=[np.ones(labels.shape, np.float32) for _ in (0, 1)],
                         segment_map=np.full(labels.shape, -1, np.int32),
                         stride=geometry['stride'], foreground=geometry['foreground'],
                         spacing_um=geometry['spacing_um'])
        return [pair[0], pair[1]], artifacts, dict(enabled=False, reason='disabled',
                                                    region_count=int(labels.max()), profiles=[], segments=[])
    if cfg.bin_width_um <= 0 or cfg.profile_smooth_um < 0 or not 0 <= cfg.strength <= 1:
        raise ValueError('Invalid distance bin, smoothing, or strength')
    if not (0 < cfg.min_gain <= 1 <= cfg.max_gain) or not 0 <= cfg.dim_strength <= 1:
        raise ValueError('Invalid distance gain bounds or dim strength')
    geometry = region_geometry(pair, pixel_um, cfg)
    labels, distance = geometry['labels'], geometry['distance_um']
    spacing = float(geometry['spacing_um'])
    gains = [np.ones(labels.shape, np.float32) for _ in (0, 1)]
    segment_map = np.full(labels.shape, -1, np.int32)
    profiles = []
    segment_summaries = []
    d_grid = np.arange(0.0, cfg.dim_max_distance_um + cfg.bin_width_um, cfg.bin_width_um)
    dim_w_grid = dim_weight(d_grid, cfg)
    spatial_sigma_px = cfg.gain_spatial_smooth_um / spacing if cfg.gain_spatial_smooth_um > 0 else 0.0

    # Slice-level deep reference across all regions so small fragments (d_max < ref_min)
    # inherit the main tissue's core intensity instead of their own over-stained interior.
    slice_deep_ref = [None, None]
    for c, image in enumerate(geometry['work']):
        valid_all = (labels > 0) & geometry['foreground'][c] & np.isfinite(image) & (image > 0)
        band_all = valid_all & (distance >= cfg.ref_min_distance_um) & (distance <= cfg.ref_max_distance_um)
        if np.count_nonzero(band_all) >= cfg.min_ref_samples:
            slice_deep_ref[c] = float(np.median(np.log(image[band_all])))
        else:
            deep_all = valid_all & (distance >= cfg.ref_min_distance_um)
            if np.count_nonzero(deep_all) >= cfg.min_ref_samples:
                slice_deep_ref[c] = float(np.median(np.log(image[deep_all])))

    for label in range(1, int(labels.max()) + 1):
        region = labels == label
        seg_info = _perimeter_segments(region, spacing, cfg.segment_length_um)
        if seg_info is None:
            continue
        pts_y = seg_info['pts'][:, 0].astype(np.int32)
        pts_x = seg_info['pts'][:, 1].astype(np.int32)
        n_seg = seg_info['n_seg']
        seg_id_pix = seg_info['seg_id']
        s_um_pix = seg_info['s_um']
        d_pix = distance[pts_y, pts_x]
        segment_map[pts_y, pts_x] = seg_id_pix

        dim_fields = [None, None]
        bright_fields = [None, None]
        fitted_channels = []
        dim_domain = region & (distance < cfg.dim_max_distance_um)

        for c, image in enumerate(geometry['work']):
            valid = region & geometry['foreground'][c] & np.isfinite(image) & (image > 0)
            centers, medians, counts = binned_log_profile(image, valid, distance, cfg.bin_width_um, cfg.min_bin_samples)
            ref_reg, ref_reg_src = _deep_reference_log(image, valid, distance, cfg, fallback=slice_deep_ref[c])
            fit_reg = fit_region_profile(centers, medians, counts, cfg, reference=ref_reg)
            record = dict(region=label, channel=c, n_segments=n_seg,
                          perimeter_um=seg_info['perimeter_um'],
                          segment_length_um=seg_info['segment_length_um'],
                          centers_um=centers.tolist(),
                          raw_median_intensity=[float(np.exp(m)) if np.isfinite(m) else None for m in medians],
                          counts=counts.tolist())
            if fit_reg is None or ref_reg is None:
                profiles.append(dict(record, status='identity_insufficient_distance_bins'))
                continue

            # 1) Perimeter-segmented rim dimming (d <= dim_max_distance_um).
            dim_table = np.zeros((n_seg, len(d_grid)), dtype=np.float64)
            valid_pix = valid[pts_y, pts_x]
            img_pix = image[pts_y, pts_x]
            seg_records = []
            for k in range(n_seg):
                in_seg = (seg_id_pix == k) & valid_pix
                seg_d = d_pix[in_seg]
                seg_img = img_pix[in_seg]
                if seg_img.size < cfg.min_segment_bin_samples:
                    seg_records.append(dict(segment=k, status='skipped', pixels=int(seg_img.size)))
                    continue
                # Local deep reference for this segment, falling back to region deep reference.
                band = (seg_d >= cfg.ref_min_distance_um) & (seg_d <= cfg.ref_max_distance_um)
                if np.count_nonzero(band) >= cfg.min_ref_samples:
                    ref_k, ref_src = float(np.median(np.log(seg_img[band]))), 'seg_deep_band'
                else:
                    deep = seg_d >= cfg.ref_min_distance_um
                    if np.count_nonzero(deep) >= cfg.min_ref_samples:
                        ref_k, ref_src = float(np.median(np.log(seg_img[deep]))), 'seg_deep_all'
                    else:
                        ref_k, ref_src = ref_reg, ref_reg_src
                # Binned profile for this segment.
                dmax_k = float(seg_d.max())
                nbin_k = max(1, int(np.ceil((dmax_k + 1e-6) / cfg.bin_width_um)))
                c_k = (np.arange(nbin_k) + 0.5) * cfg.bin_width_um
                idx_k = np.minimum((seg_d / cfg.bin_width_um).astype(int), nbin_k - 1)
                logs_k = np.log(seg_img)
                med_k = np.full(nbin_k, np.nan)
                cnt_k = np.bincount(idx_k, minlength=nbin_k)
                for b in np.flatnonzero(cnt_k >= cfg.min_segment_bin_samples):
                    med_k[b] = np.median(logs_k[idx_k == b])
                fit_k = fit_region_profile(c_k, med_k, cnt_k, cfg, reference=ref_k)
                rim_mask = (seg_d >= cfg.fit_min_distance_um) & (seg_d < cfg.peak_search_max_um)
                rim_med = float(np.median(seg_img[rim_mask])) if np.any(rim_mask) else None
                rim_over_ref = float(rim_med / np.exp(ref_k)) if rim_med is not None else None
                if fit_k is None:
                    seg_records.append(dict(segment=k, status='insufficient_bins', pixels=int(seg_img.size),
                                            ref_intensity=float(np.exp(ref_k)), rim_median=rim_med))
                    continue
                if rim_over_ref is not None and rim_over_ref <= 1.0:
                    delta_k = np.zeros_like(d_grid, dtype=np.float64)
                else:
                    prof_grid = np.interp(d_grid, fit_k['x'], fit_k['fitted'])
                    delta_k = np.minimum(ref_k - prof_grid, 0.0) * cfg.dim_strength * dim_w_grid
                dim_table[k] = delta_k
                seg_records.append(dict(
                    segment=k, status='fitted', pixels=int(seg_img.size),
                    ref_intensity=float(np.exp(ref_k)), ref_source=ref_src,
                    rim_median=rim_med,
                    rim_over_ref=rim_over_ref,
                    peak_um=fit_k['peak_um'],
                    min_dim_gain=float(np.exp(delta_k.min())),
                    centers_um=c_k.tolist(),
                    raw_median_intensity=[float(np.exp(m)) if np.isfinite(m) else None for m in med_k],
                    fit_centers_um=fit_k['x'].tolist(),
                    fitted_intensity=np.exp(fit_k['fitted']).tolist(),
                ))

            if n_seg > 1 and cfg.segment_smooth_sigma > 0:
                dim_table = ndi.gaussian_filter1d(dim_table, cfg.segment_smooth_sigma, axis=0, mode='wrap')

            delta_dim_pix = _sample_cyclic_table(dim_table, s_um_pix, d_pix, seg_info['segment_length_um'], d_grid)

            # 2) Region-level deep brightening (smoothly enabled over dim_max - taper .. dim_max).
            log_prof_reg = np.interp(d_pix, fit_reg['x'], fit_reg['fitted'])
            bright_w = 1.0 - dim_weight(d_pix, cfg)
            delta_bright_pix = np.maximum(ref_reg - log_prof_reg, 0.0) * cfg.strength * bright_w

            dim_field = np.zeros(labels.shape, dtype=np.float32)
            dim_field[pts_y, pts_x] = delta_dim_pix.astype(np.float32)
            dim_field = _smooth_in_region(dim_field, dim_domain, spatial_sigma_px)
            dim_field[~dim_domain] = 0.0

            bright_field = np.zeros(labels.shape, dtype=np.float32)
            bright_field[pts_y, pts_x] = delta_bright_pix.astype(np.float32)
            bright_field = _smooth_in_region(bright_field, region, spatial_sigma_px)

            dim_fields[c] = dim_field
            bright_fields[c] = bright_field
            fitted_channels.append(c)

            profiles.append(dict(record, status='fitted', fit_centers_um=fit_reg['x'].tolist(),
                                 smoothed_intensity=np.exp(fit_reg['smoothed']).tolist(),
                                 fitted_intensity=np.exp(fit_reg['fitted']).tolist(),
                                 peak_um=fit_reg['peak_um'], reference_intensity=float(np.exp(ref_reg)),
                                 reference_source=ref_reg_src))
            segment_summaries.append(dict(region=label, channel=c, n_segments=n_seg,
                                          perimeter_um=seg_info['perimeter_um'], segments=seg_records))

        # Bound C1/C0 rim-dimming divergence so nuclear/cytoplasm ratio stays stable near the edge.
        if (len(fitted_channels) == 2 and cfg.max_channel_delta_diff is not None
                and cfg.max_channel_delta_diff >= 0):
            half_cap = np.float32(0.5 * cfg.max_channel_delta_diff)
            mean_dim = 0.5 * (dim_fields[0] + dim_fields[1])
            half_diff = np.clip(0.5 * (dim_fields[1] - dim_fields[0]), -half_cap, half_cap)
            dim_fields[0] = np.where(dim_domain, np.minimum(mean_dim - half_diff, 0.0), 0.0).astype(np.float32)
            dim_fields[1] = np.where(dim_domain, np.minimum(mean_dim + half_diff, 0.0), 0.0).astype(np.float32)

        for c in fitted_channels:
            delta_field = dim_fields[c] + bright_fields[c]
            gains[c][region] = np.exp(np.clip(delta_field[region], np.log(cfg.min_gain), np.log(cfg.max_gain)))

    # Smoothly extend the nearest edge gain outside the regions to avoid a gain=1 halo.
    outside = labels == 0
    if labels.any() and cfg.outside_taper_um > 0:
        d_out, ix = ndi.distance_transform_edt(outside, sampling=geometry['spacing_um'], return_indices=True)
        t = np.clip(d_out / cfg.outside_taper_um, 0, 1)
        weight = 1 - t*t*(3 - 2*t)
        for gain in gains:
            nearest = gain[tuple(ix)]
            gain[outside] = np.exp(np.log(nearest[outside]) * weight[outside])

    outputs = [apply_gain(im, gains[c], geometry['stride'], rows=cfg.strip_rows) for c, im in enumerate(pair)]
    artifacts = dict(labels=labels, distance_um=distance, gains=gains, segment_map=segment_map,
                     stride=geometry['stride'], foreground=geometry['foreground'],
                     spacing_um=geometry['spacing_um'])
    return outputs, artifacts, dict(
        region_count=int(labels.max()), profiles=profiles, segments=segment_summaries,
        geometry='2D connected tissue regions; perimeter-segmented rim dimming (~1 mm) + region deep brightening',
    )


def rim_core_ratio(pair, artifacts, rim_um=(45.0, 200.0), core_min_um=400.0):
    """Median core/rim intensity ratio per channel over foreground pixels of all regions."""
    stride, d = artifacts['stride'], artifacts['distance_um']
    out = []
    for c, image in enumerate(pair):
        work = np.asarray(image[::stride, ::stride], np.float32)[:d.shape[0], :d.shape[1]]
        valid = (artifacts['labels'] > 0) & artifacts['foreground'][c] & np.isfinite(work) & (work > 0)
        rim = work[valid & (d >= rim_um[0]) & (d < rim_um[1])]
        core = work[valid & (d >= core_min_um)]
        ratio = float(np.median(core) / np.median(rim)) if rim.size and core.size else float('nan')
        out.append(dict(channel=c, rim_median=float(np.median(rim)) if rim.size else None,
                        core_median=float(np.median(core)) if core.size else None,
                        core_over_rim=ratio, rim_pixels=int(rim.size), core_pixels=int(core.size)))
    return out


def evaluate_distance_criteria(before_work, after_work, artifacts, details,
                               bright_threshold=1.15, rim_um=(10.0, 150.0), core_min_um=400.0):
    """Compute pre-registered criteria on the main tissue region and shared foreground."""
    labels, d, seg_map = artifacts['labels'], artifacts['distance_um'], artifacts['segment_map']
    counts = np.bincount(labels.ravel())
    main = int(counts[1:].argmax() + 1) if counts.size > 1 else 0
    results = dict(main_region=main, bright_threshold=bright_threshold,
                   rim_um=list(rim_um), core_min_um=core_min_um, channels=[])
    for c in (0, 1):
        seg_entry = next((s for s in details['segments'] if s['region'] == main and s['channel'] == c), None)
        segs = seg_entry['segments'] if seg_entry else []
        bright_ids = {s['segment'] for s in segs
                      if s.get('status') == 'fitted' and s.get('rim_over_ref') is not None
                      and s['rim_over_ref'] >= bright_threshold}
        dim_ids = {s['segment'] for s in segs
                   if s.get('status') == 'fitted' and s.get('rim_over_ref') is not None
                   and s['rim_over_ref'] <= 1.0}
        valid = (labels == main) & artifacts['foreground'][c] & (before_work[c] > 0) & (after_work[c] > 0)
        in_bright = valid & np.isin(seg_map, list(bright_ids))
        in_dim = valid & np.isin(seg_map, list(dim_ids))
        rim_m = (d >= rim_um[0]) & (d < rim_um[1])
        core_m = d >= core_min_um

        def _ratio(img, rim_sel, core_sel):
            r, k = img[rim_sel], img[core_sel]
            return float(np.median(r) / np.median(k)) if r.size and k.size else None

        br_before = _ratio(before_work[c], in_bright & rim_m, valid & core_m)
        br_after = _ratio(after_work[c], in_bright & rim_m, valid & core_m)
        dim_gains = artifacts['gains'][c][in_dim & rim_m]
        dim_gain_med = float(np.median(dim_gains)) if dim_gains.size else None
        deep_mask = (labels > 0) & artifacts['foreground'][c] & (d >= 300.0)
        deep_dim_frac = float(np.mean(artifacts['gains'][c][deep_mask] < 0.99)) if np.any(deep_mask) else 0.0

        results['channels'].append(dict(
            channel=c,
            bright_segment_count=len(bright_ids),
            dim_segment_count=len(dim_ids),
            bright_rim_over_core_before=br_before,
            bright_rim_over_core_after=br_after,
            bright_rim_pass=bool(br_after is not None and 0.80 <= br_after <= 1.25),
            dim_rim_median_gain=dim_gain_med,
            dim_rim_pass=bool(dim_gain_med is not None and 0.90 <= dim_gain_med <= 1.10),
            deep_dimmed_fraction=deep_dim_frac,
            deep_dimmed_pass=bool(deep_dim_frac <= 0.02),
        ))

    # C1/C0 log-ratio stability per 20 um distance bin over shared foreground.
    edges = np.arange(0, float(d.max()) + 20.0, 20.0)
    both = (labels > 0) & artifacts['foreground'][0] & artifacts['foreground'][1]
    ok = both & (before_work[0] > 0) & (before_work[1] > 0) & (after_work[0] > 0) & (after_work[1] > 0)
    idx = np.digitize(d[ok], edges) - 1
    lr_b = np.log(before_work[1][ok] / before_work[0][ok])
    lr_a = np.log(after_work[1][ok] / after_work[0][ok])
    diffs = [float(np.median(lr_a[idx == i]) - np.median(lr_b[idx == i]))
             for i in range(len(edges) - 1) if np.sum(idx == i) >= 32]
    span = float(max(diffs) - min(diffs)) if diffs else None
    results['c1_c0_log_ratio_change_span'] = span
    results['c1_c0_span_pass'] = bool(span is not None and span <= 0.15)
    return results


def apply_gain(image, gain, stride, *, offset=0.0, rows=192):
    """Grid i corresponds to native pixel i*stride. Never expand the whole gain map."""
    out = np.empty(image.shape, np.float32)
    cols = np.arange(image.shape[1], dtype=float) / stride
    for y in range(0, image.shape[0], rows):
        end = min(y + rows, image.shape[0])
        coord = np.broadcast_arrays(np.arange(y, end)[:, None] / stride, cols[None, :])
        g = ndi.map_coordinates(gain, np.asarray(coord), order=1, mode='nearest', prefilter=False)
        block = np.asarray(image[y:end], np.float32)
        out[y:end] = np.where(block > 0, np.maximum(offset + (block - offset) * g, 0), 0)
    return out
