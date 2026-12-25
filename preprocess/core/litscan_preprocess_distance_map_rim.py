"""V8 rim distance correction, adapted for the LITScan pipeline.

Geometry defaults to the input pair; callers may supply a separate geometry or geometry pair.
Differences from V6:
  * all medians are taken on linear intensities over every valid tissue pixel (including <= 0) and
    then logged (NaN if the median <= 0), so haze-subtracted dark pixels are not silently dropped;
  * each perimeter segment k gets an undamped dimming table D_k(d) = min(log R_k - f_k(d), 0);
  * cross-segment cyclic Gaussian smoothing (sigma = segment_smooth_sigma, as V6) is applied in
    peak-aligned coordinates r = d - p_k, with the peak positions p_k smoothed the same way, so a narrow
    rim keeps its width and depth instead of being spread over neighbouring distances;
  * the dimming field gets only light isotropic smoothing (dim_spatial_smooth_um, 10 um);
  * dim_strength 1.0.
Deep brightening, gain bounds and outside taper are V6. The optional channel-difference
cap is disabled by default. Supported near-edge peaks activate dimming continuously.
Negative values are clipped to 0 by apply_gain after the gain is applied.
"""
import numpy as np
from scipy import ndimage as ndi
from .litscan_preprocess_foreground import region_geometry
from .litscan_preprocess_distance_map import (apply_gain, dim_weight, fit_region_profile, _perimeter_segments,
                                              _smooth_in_region, _sample_cyclic_table)
from ..config.litscan_preprocess_config import RimGainConfig


def _log_median(values):
    if values.size == 0:
        return np.nan
    m = float(np.median(values))
    return float(np.log(m)) if m > 0 else np.nan


def binned_linear_log_profile(image, valid, distance, bin_width_um, min_samples):
    dmax = float(distance[valid].max()) if valid.any() else 0.0
    nbin = max(1, int(np.ceil((dmax + 1e-6) / bin_width_um)))
    centers = (np.arange(nbin) + .5) * bin_width_um
    index = np.minimum((distance[valid] / bin_width_um).astype(int), nbin - 1)
    values = image[valid]
    medians, counts = np.full(nbin, np.nan), np.bincount(index, minlength=nbin)
    for b in np.flatnonzero(counts >= min_samples):
        medians[b] = _log_median(values[index == b])
    return centers, medians, counts


def deep_reference(values, d, cfg, fallback=None, fallback_src='slice_deep_fallback'):
    band = (d >= cfg.ref_min_distance_um) & (d <= cfg.ref_max_distance_um)
    if np.count_nonzero(band) >= cfg.min_ref_samples:
        r = _log_median(values[band])
        if np.isfinite(r):
            return r, 'deep_band'
    deep = d >= cfg.ref_min_distance_um
    if np.count_nonzero(deep) >= cfg.min_ref_samples:
        r = _log_median(values[deep])
        if np.isfinite(r):
            return r, 'deep_all'
    if fallback is not None:
        return float(fallback), fallback_src
    if values.size >= 8:
        inner = d >= np.percentile(d, 70)
        r = _log_median(values[inner])
        if np.isfinite(r):
            return r, 'deepest_30pct'
    return None, 'none'


def _cyclic_gauss(x, sigma, axis=0):
    return ndi.gaussian_filter1d(x, sigma, axis=axis, mode='wrap') if sigma > 0 and x.shape[axis] > 1 else x


def _fill_cyclic(values, default):
    """Fill NaN entries by cyclic linear interpolation over finite neighbours."""
    v = np.asarray(values, float)
    ok = np.isfinite(v)
    if not ok.any():
        return np.full_like(v, default)
    if ok.all():
        return v
    n = len(v)
    idx = np.flatnonzero(ok)
    xp = np.concatenate([idx - n, idx, idx + n])
    return np.interp(np.arange(n), xp, np.tile(v[idx], 3))


def smooth_peak_aligned(table, peaks, d_grid, r_grid, sigma, default_peak):
    """Shift each segment curve to r = d - p_k, smooth cyclically across segments, return (aligned, p_smooth)."""
    original_peaks = _fill_cyclic(peaks, default_peak)
    p = _cyclic_gauss(original_peaks, sigma)
    aligned = np.stack([np.interp(r_grid + original_peaks[k], d_grid, table[k], left=table[k][0], right=0.0)
                        for k in range(table.shape[0])])
    return _cyclic_gauss(aligned, sigma, axis=0), p


def peak_activation(fit, centers, medians, counts, reference, cfg):
    """Activate only a measured, contiguous near-edge excess; return smooth strength.

    Width is measured on supported original bins, so missing bins never bridge a peak.
    Thresholds are explicit starting assumptions, not calibrated biological cutoffs.
    """
    start, full = cfg.peak_activation_start_ratio, cfg.peak_activation_full_ratio
    if not 1 <= start < full or cfg.peak_min_width_um <= 0:
        raise ValueError('Require 1 <= activation start < full and positive peak width')
    profile = np.interp(centers, fit['x'], fit['smoothed'])
    excess = (np.isfinite(medians) & (counts >= cfg.min_segment_bin_samples)
              & (centers >= cfg.fit_min_distance_um) & (centers <= cfg.peak_search_max_um)
              & (profile > reference + np.log(start)))
    runs, n = ndi.label(excess)
    candidates = []
    for k in range(1, n + 1):
        selected = runs == k
        if selected.sum() * cfg.bin_width_um >= cfg.peak_min_width_um:
            candidates.append(float(np.max(profile[selected]) - reference))
    if not candidates:
        return 0.0
    t = np.clip((max(candidates) - np.log(start)) / (np.log(full) - np.log(start)), 0, 1)
    return float(t * t * (3 - 2 * t))


def sample_aligned(aligned, p_smooth, s_um, d_um, seg_len, r_grid):
    n_seg = aligned.shape[0]
    if n_seg == 1:
        p = np.full(d_um.shape, p_smooth[0])
    else:
        u = (s_um / max(seg_len, 1e-6) - 0.5) % n_seg
        k0 = np.floor(u).astype(np.int32) % n_seg
        wk = u - np.floor(u)
        p = (1 - wk) * p_smooth[k0] + wk * p_smooth[(k0 + 1) % n_seg]
    return _sample_cyclic_table(aligned, s_um, d_um - p, seg_len, r_grid)


def correct_rim_gain_pair(pair, pixel_um, cfg=None, geometry_pair=None, geometry=None):
    """Correct a native pair using geometry from the pair or an explicitly supplied source."""
    cfg = cfg or RimGainConfig()
    if not cfg.enabled:
        if geometry is None:
            geometry = region_geometry(geometry_pair if geometry_pair is not None else pair, pixel_um, cfg)
        labels = geometry['labels']
        artifacts = dict(labels=labels, distance_um=geometry['distance_um'],
                         gains=[np.ones(labels.shape, np.float32) for _ in (0, 1)],
                         segment_map=np.full(labels.shape, -1, np.int32), stride=geometry['stride'],
                         foreground=geometry['foreground'], spacing_um=geometry['spacing_um'])
        return list(pair), artifacts, dict(method='rim', enabled=False, reason='disabled',
                                          region_count=int(labels.max()), profiles=[], segments=[])
    if not (0 < cfg.min_gain <= 1 <= cfg.max_gain) or not 0 <= cfg.dim_strength <= 1:
        raise ValueError('Invalid distance gain bounds or dim strength')
    if geometry is None:
        geometry = region_geometry(geometry_pair if geometry_pair is not None else pair, pixel_um, cfg)
    labels, distance = geometry['labels'], geometry['distance_um']
    stride, spacing = geometry['stride'], float(geometry['spacing_um'])
    h, w = labels.shape
    work = [np.asarray(im[::stride, ::stride], np.float32)[:h, :w] for im in pair]
    gains = [np.ones(labels.shape, np.float32) for _ in (0, 1)]
    segment_map = np.full(labels.shape, -1, np.int32)
    profiles, segment_summaries = [], []
    d_grid = np.arange(0.0, cfg.dim_max_distance_um + 4 * cfg.peak_search_max_um, cfg.bin_width_um)
    r_grid = np.arange(-cfg.peak_search_max_um - cfg.bin_width_um, d_grid[-1] + cfg.bin_width_um, cfg.bin_width_um)
    bright_sigma_px = cfg.gain_spatial_smooth_um / spacing if cfg.gain_spatial_smooth_um > 0 else 0.0
    dim_sigma_px = cfg.dim_spatial_smooth_um / spacing if cfg.dim_spatial_smooth_um > 0 else 0.0

    def valid_mask(c, where):
        return where & geometry['foreground'][c] & np.isfinite(work[c])

    slice_deep_ref = []
    for c in (0, 1):
        v = valid_mask(c, labels > 0)
        slice_deep_ref.append(deep_reference(work[c][v], distance[v], cfg)[0])

    for label in range(1, int(labels.max()) + 1):
        region = labels == label
        seg_info = _perimeter_segments(region, spacing, cfg.segment_length_um)
        if seg_info is None:
            continue
        pts_y = seg_info['pts'][:, 0].astype(np.int32)
        pts_x = seg_info['pts'][:, 1].astype(np.int32)
        n_seg, seg_id_pix, s_um_pix = seg_info['n_seg'], seg_info['seg_id'], seg_info['s_um']
        d_pix = distance[pts_y, pts_x]
        segment_map[pts_y, pts_x] = seg_id_pix
        dim_fields, bright_fields, fitted_channels = [None, None], [None, None], []
        dim_domain = region & (distance < cfg.dim_max_distance_um)

        for c in (0, 1):
            image = work[c]
            valid = valid_mask(c, region)
            centers, medians, counts = binned_linear_log_profile(image, valid, distance, cfg.bin_width_um,
                                                                 cfg.min_bin_samples)
            ref_reg, ref_reg_src = deep_reference(image[valid], distance[valid], cfg, fallback=slice_deep_ref[c])
            fit_reg = fit_region_profile(centers, medians, counts, cfg, reference=ref_reg) if ref_reg is not None else None
            record = dict(region=label, channel=c, n_segments=n_seg, perimeter_um=seg_info['perimeter_um'],
                          segment_length_um=seg_info['segment_length_um'], centers_um=centers.tolist(),
                          raw_median_intensity=[float(np.exp(m)) if np.isfinite(m) else None for m in medians],
                          counts=counts.tolist())
            if fit_reg is None:
                profiles.append(dict(record, status='identity_insufficient_distance_bins'))
                continue

            table = np.zeros((n_seg, len(d_grid)))
            peaks = np.full(n_seg, np.nan)
            valid_pix, img_pix = valid[pts_y, pts_x], image[pts_y, pts_x]
            seg_records = []
            for k in range(n_seg):
                in_seg = (seg_id_pix == k) & valid_pix
                seg_d, seg_img = d_pix[in_seg], img_pix[in_seg]
                if seg_img.size < cfg.min_segment_bin_samples:
                    seg_records.append(dict(segment=k, status='skipped', pixels=int(seg_img.size)))
                    continue
                ref_k, ref_src = deep_reference(seg_img, seg_d, cfg, fallback=ref_reg, fallback_src='region')
                if ref_src == 'deepest_30pct':
                    ref_k, ref_src = ref_reg, 'region'
                c_k, med_k, cnt_k = binned_linear_log_profile(seg_img, np.ones(seg_img.shape, bool), seg_d,
                                                              cfg.bin_width_um, cfg.min_segment_bin_samples)
                fit_k = fit_region_profile(c_k, med_k, cnt_k, cfg, reference=ref_k)
                rim_mask = (seg_d >= cfg.fit_min_distance_um) & (seg_d < cfg.peak_search_max_um)
                rim_med = float(np.median(seg_img[rim_mask])) if np.any(rim_mask) else None
                rim_over_ref = float(rim_med / np.exp(ref_k)) if rim_med is not None else None
                if fit_k is None:
                    seg_records.append(dict(segment=k, status='insufficient_bins', pixels=int(seg_img.size),
                                            ref_intensity=float(np.exp(ref_k)), rim_median=rim_med,
                                            rim_over_ref=rim_over_ref))
                    continue
                activation = peak_activation(fit_k, c_k, med_k, cnt_k, ref_k, cfg)
                if activation > 0:
                    table[k] = activation * np.minimum(ref_k - np.interp(d_grid, fit_k['x'], fit_k['fitted']), 0.0)
                    if table[k].min() < 0:
                        peaks[k] = fit_k['peak_um']
                seg_records.append(dict(
                    segment=k, status='fitted', pixels=int(seg_img.size), ref_intensity=float(np.exp(ref_k)),
                    ref_source=ref_src, rim_median=rim_med, rim_over_ref=rim_over_ref, peak_um=fit_k['peak_um'],
                    peak_activation=activation,
                    min_dim_gain_unsmoothed=float(np.exp(cfg.dim_strength * table[k][d_grid < cfg.dim_max_distance_um].min())),
                    centers_um=c_k.tolist(),
                    raw_median_intensity=[float(np.exp(m)) if np.isfinite(m) else None for m in med_k],
                    fit_centers_um=fit_k['x'].tolist(), fitted_intensity=np.exp(fit_k['fitted']).tolist()))

            aligned, p_smooth = smooth_peak_aligned(table, peaks, d_grid, r_grid, cfg.segment_smooth_sigma,
                                                    default_peak=fit_reg['peak_um'])
            delta_dim_pix = (sample_aligned(aligned, p_smooth, s_um_pix, d_pix, seg_info['segment_length_um'], r_grid)
                             * cfg.dim_strength * dim_weight(d_pix, cfg))
            log_prof_reg = np.interp(d_pix, fit_reg['x'], fit_reg['fitted'])
            delta_bright_pix = np.maximum(ref_reg - log_prof_reg, 0.0) * cfg.strength * (1.0 - dim_weight(d_pix, cfg))

            dim_field = np.zeros(labels.shape, np.float32)
            dim_field[pts_y, pts_x] = delta_dim_pix
            dim_field = _smooth_in_region(dim_field, dim_domain, dim_sigma_px)
            dim_field[~dim_domain] = 0.0
            bright_field = np.zeros(labels.shape, np.float32)
            bright_field[pts_y, pts_x] = delta_bright_pix
            bright_field = _smooth_in_region(bright_field, region, bright_sigma_px)
            dim_fields[c], bright_fields[c] = np.minimum(dim_field, 0.0), bright_field
            fitted_channels.append(c)
            profiles.append(dict(record, status='fitted', fit_centers_um=fit_reg['x'].tolist(),
                                 smoothed_intensity=np.exp(fit_reg['smoothed']).tolist(),
                                 fitted_intensity=np.exp(fit_reg['fitted']).tolist(), peak_um=fit_reg['peak_um'],
                                 reference_intensity=float(np.exp(ref_reg)), reference_source=ref_reg_src,
                                 smoothed_segment_peaks_um=p_smooth.tolist()))
            segment_summaries.append(dict(region=label, channel=c, n_segments=n_seg,
                                          perimeter_um=seg_info['perimeter_um'], segments=seg_records))

        if len(fitted_channels) == 2 and cfg.max_channel_delta_diff is not None and cfg.max_channel_delta_diff >= 0:
            half_cap = np.float32(0.5 * cfg.max_channel_delta_diff)
            mean_dim = 0.5 * (dim_fields[0] + dim_fields[1])
            half_diff = np.clip(0.5 * (dim_fields[1] - dim_fields[0]), -half_cap, half_cap)
            dim_fields[0] = np.where(dim_domain, np.minimum(mean_dim - half_diff, 0.0), 0.0).astype(np.float32)
            dim_fields[1] = np.where(dim_domain, np.minimum(mean_dim + half_diff, 0.0), 0.0).astype(np.float32)
        for c in fitted_channels:
            delta = dim_fields[c] + bright_fields[c]
            gains[c][region] = np.exp(np.clip(delta[region], np.log(cfg.min_gain), np.log(cfg.max_gain)))

    outside = labels == 0
    if labels.any() and cfg.outside_taper_um > 0:
        d_out, ix = ndi.distance_transform_edt(outside, sampling=spacing, return_indices=True)
        t = np.clip(d_out / cfg.outside_taper_um, 0, 1)
        weight = 1 - t * t * (3 - 2 * t)
        for gain in gains:
            nearest = gain[tuple(ix)]
            gain[outside] = np.exp(np.log(nearest[outside]) * weight[outside])

    outputs = [apply_gain(im, gains[c], stride, rows=cfg.strip_rows) for c, im in enumerate(pair)]
    artifacts = dict(labels=labels, distance_um=distance, gains=gains, segment_map=segment_map,
                     stride=stride, foreground=geometry['foreground'], spacing_um=spacing)
    return outputs, artifacts, dict(
        region_count=int(labels.max()), profiles=profiles, segments=segment_summaries, method='rim', enabled=True,
        geometry='V8: linear-median per-segment rim dimming, peak-aligned cross-segment smoothing + V6 deep brightening')
