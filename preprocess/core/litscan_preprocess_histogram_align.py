"""Scale-only domain alignment (smoothed log mode for both C0 and C1 by default) and histogram summaries.

Samples are taken at the same pixels for C0 and C1 (both positive inside the shared
tissue foreground), so the C1/C0 log-ratio histogram is defined on identical pixels.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.optimize import least_squares
from ..config.litscan_preprocess_config import DomainAlignConfig, NormalizeConfig


def foreground_mask(artifacts):
    """Full tissue foreground mask on the working grid (C0 | C1 union regions).

    Matches V3/V4's union tissue mask so C1 P95 is estimated across all tissue
    (stroma + epithelium) rather than biased upward toward high-C1 intersections.
    """
    labels = artifacts['labels'] > 0
    if np.count_nonzero(labels) >= 64:
        return labels
    fg = artifacts['foreground']
    return fg[0] | fg[1]


def sample_pair(pair, mask, stride, cfg=None):
    cfg = cfg or DomainAlignConfig()
    rng = np.random.default_rng(cfg.seed)
    work = [np.asarray(im[::stride, ::stride], np.float32)[:mask.shape[0], :mask.shape[1]] for im in pair]
    ok = mask & np.isfinite(work[0]) & np.isfinite(work[1]) & (work[0] > 0) & (work[1] > 0)
    index = np.flatnonzero(ok)
    if not index.size:
        raise ValueError('No positive shared foreground samples for domain alignment')
    if index.size > cfg.max_samples_per_layer:
        index = np.sort(rng.choice(index, cfg.max_samples_per_layer, replace=False))
    return [w.ravel()[index].copy() for w in work]


def log_histogram(values, value_range, bins):
    """Density histogram of log10(values) on a fixed range so source/reference are comparable."""
    values = np.asarray(values, float)
    values = values[np.isfinite(values) & (values > 0)]
    density, edges = np.histogram(np.log10(values), bins=bins, range=value_range, density=True)
    return dict(centers=((edges[:-1] + edges[1:]) / 2).tolist(), density=density.tolist())


def ratio_histogram(samples, cfg=None):
    cfg = cfg or DomainAlignConfig()
    ratio = np.asarray(samples[1], float) / np.asarray(samples[0], float)
    return log_histogram(ratio, cfg.ratio_log10_range, cfg.hist_bins)


def fitted_rightmost_peak(values, cfg):
    """Select the rightmost supported log-histogram maximum, fit one Gaussian + baseline.

    This selects by fitted intensity position, not peak height. Weak/noisy tail
    maxima below the declared prominence/mass thresholds are not anchors.
    No percentile or highest-frequency fallback is applied on fitting failure.
    """
    logs = np.log10(np.asarray(values, float))
    lo, hi = np.quantile(logs, [.001, .999])
    if hi <= lo:
        raise ValueError('C1 peak fitting needs a nonconstant distribution')
    counts, edges = np.histogram(logs, bins=cfg.bins, range=(lo, hi))
    centers = (edges[:-1] + edges[1:]) / 2
    dx = float(edges[1] - edges[0])
    smooth = gaussian_filter1d(counts.astype(float), cfg.smooth_sigma_bins)
    peaks, properties = find_peaks(smooth, prominence=cfg.peak_prominence_fraction * smooth.max(), width=2)
    candidates = []
    for j, peak in enumerate(peaks):
        half_width = max(4, int(np.ceil(properties['widths'][j])))
        left, right = max(0, peak-half_width), min(len(centers), peak+half_width+1)
        # Keep the fit local to this maximum when another supported peak is nearby.
        if j: left = max(left, int((peaks[j-1] + peak) / 2))
        if j+1 < len(peaks): right = min(right, int((peak + peaks[j+1]) / 2)+1)
        x, y = centers[left:right], counts[left:right].astype(float)
        mass = int(y.sum())
        if len(x) < 7 or mass < max(cfg.peak_min_samples, cfg.peak_min_mass_fraction * len(logs)):
            continue
        initial_sigma = max(dx, properties['widths'][j]*dx/2.355)
        def model(p):
            amplitude, mu, sigma, baseline = p
            return baseline + amplitude*np.exp(-.5*((x-mu)/sigma)**2)
        p0 = [max(float(y.max()-y.min()), 1.), centers[peak], min(initial_sigma, x[-1]-x[0]), float(y.min())]
        fit = least_squares(lambda p: (model(p)-y)/np.sqrt(np.maximum(y, 1)), p0,
                            bounds=([0, x[0], dx*.5, 0], [np.inf, x[-1], x[-1]-x[0], np.inf]),
                            max_nfev=1000)
        amplitude, mu, sigma, baseline = map(float, fit.x)
        # A boundary solution or almost-flat fit is not a resolved peak.
        if not fit.success or not x[0]+dx*.25 < mu < x[-1]-dx*.25 or amplitude < .05*smooth.max():
            continue
        candidates.append(dict(mu_log10=mu, intensity=10**mu, sigma_log10=sigma,
                               amplitude=amplitude, baseline=baseline, mass=mass,
                               prominence=float(properties['prominences'][j]),
                               fit_range_log10=[float(x[0]), float(x[-1])], cost=float(fit.cost)))
    if not candidates:
        raise ValueError('C1: no supported fitted peak; inspect the histogram (no automatic P95 fallback)')
    selected = max(candidates, key=lambda p:p['mu_log10'])
    return dict(selected=selected, candidates=candidates,
                histogram_centers=centers.tolist(), histogram_counts=counts.tolist(),
                selection='rightmost fitted peak passing prominence and sample-mass thresholds',
                model='single Gaussian plus constant baseline in log10-intensity histogram')


def fit_profile(samples, cfg=None, norm_cfg=None):
    cfg = cfg or DomainAlignConfig()
    norm_cfg = norm_cfg or NormalizeConfig()
    channels = []
    for c, values in enumerate(samples):
        values = np.asarray(values, float)
        if not len(values):
            raise ValueError(f'C{c}: empty profile')
        log = np.log10(values)
        lo, hi = np.quantile(log, [.001, .999])
        if hi <= lo:
            hi = lo + 1e-3
        counts, edges = np.histogram(log, bins=cfg.bins, range=(lo, hi))
        density = gaussian_filter1d(counts.astype(float), cfg.smooth_sigma_bins)
        centers = (edges[:-1] + edges[1:]) / 2
        mode = float(10 ** centers[np.argmax(density)])
        peak_fit = fitted_rightmost_peak(values, cfg) if c == 1 else None
        anchor = mode if c == 0 else peak_fit['selected']['intensity']
        anchor_type = 'log_mode' if c == 0 else 'rightmost_fitted_peak'
        p = np.percentile(values, [0.01, 1, 10, 50, 90, 99, 99.9])
        channels.append(dict(anchor=anchor, anchor_type=anchor_type,
                             p95=float(np.percentile(values, cfg.c1_percentile)),
                             log_mode=mode, percentiles=dict(zip(['P0.01', 'P1', 'P10', 'P50', 'P90', 'P99', 'P99.9'],
                                                                 map(float, p))),
                             window_low=float(np.percentile(values, norm_cfg.low_percentile)),
                             window_high=float(np.percentile(values, norm_cfg.high_percentile)),
                             log_histogram=log_histogram(values, cfg.hist_log10_range, cfg.hist_bins),
                             sample_count=int(len(values)), peak_fit=peak_fit))
    return dict(channels=channels, ratio_histogram=ratio_histogram(samples, cfg),
                window_percentiles=[norm_cfg.low_percentile, norm_cfg.high_percentile])


def alignment_scales(source, reference):
    return [reference['channels'][c]['anchor'] / source['channels'][c]['anchor'] for c in (0, 1)]


def align_pair(pair, source, reference):
    scales = alignment_scales(source, reference)
    return [np.asarray(im, np.float32) * np.float32(scales[c]) for c, im in enumerate(pair)], scales


def scale_samples(samples, scales):
    return [np.asarray(s, float) * scales[c] for c, s in enumerate(samples)]
