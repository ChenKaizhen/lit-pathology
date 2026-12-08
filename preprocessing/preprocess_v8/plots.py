"""V8 figures (English labels only)."""
import numpy as np
from scipy import ndimage as ndi
import matplotlib.pyplot as plt
from .common.domain_align import log_histogram
from .diagnostics import distance_profile, main_region


def summary_figure(session, stack_id):
    """One PNG: all stages, domain histograms, geometry, gain maps and H&E."""
    stages = list(session.previews)
    fig = plt.figure(figsize=(28, 20))
    grid = fig.add_gridspec(5, len(stages), height_ratios=[1, 1, 1.2, 1.2, 1.8])
    for c in (0, 1):
        limit = upper(session.previews['00_raw'][c])
        for j, name in enumerate(stages):
            ax = fig.add_subplot(grid[c, j])
            normalized = name == '05_normalized'
            ax.imshow(session.previews[name][c], cmap='gray', vmin=0, vmax=1 if normalized else limit)
            ax.set_title(f'C{c} | {name}\n0-{1 if normalized else limit:.4g}', fontsize=9)
            ax.axis('off')
    split = len(stages) // 2
    from .common.domain_align import log_histogram
    for c, sl in enumerate((slice(0, split), slice(split, len(stages)))):
        ax = fig.add_subplot(grid[2, sl])
        for label, samples, color in [('Before alignment', session.samples[c], 'tab:orange'),
                ('After alignment', session.samples[c] * session.scales[c], 'tab:green')]:
            h = log_histogram(samples, session.cfg.domain_align.hist_log10_range, session.cfg.domain_align.hist_bins)
            ax.plot(h['centers'], h['density'], color=color, label=label)
        h = session.reference['channels'][c]['log_histogram']
        ax.plot(h['centers'], h['density'], color='tab:blue', label='Reference domain')
        ax.set_title(f'C{c} | scale={session.scales[c]:.4g} | {session.profile["channels"][c]["anchor_type"]}')
        ax.set_xlabel('log10 intensity'); ax.set_ylabel('Probability density'); ax.legend(fontsize=8)
    maps = session.maps
    for j in range(3):
        sl = slice(j * len(stages) // 3, (j+1) * len(stages) // 3)
        ax = fig.add_subplot(grid[3, sl])
        if j == 0:
            field = np.ma.masked_where(maps['labels'] == 0, maps['distance_um'])
            im = ax.imshow(field, cmap='viridis')
            if field.count() and field.max() > 100:
                ax.contour(field, levels=np.arange(100, float(field.max()), 100), colors='white', linewidths=.4)
            ax.set_title('Shared tissue distance (um)')
        else:
            field = np.ma.masked_where(maps['labels'] == 0, np.log2(maps['gains'][j-1]))
            im = ax.imshow(field, cmap='RdBu_r', vmin=-2, vmax=1)
            ax.set_title(f'C{j-1} | log2 gain')
        fig.colorbar(im, ax=ax, fraction=.03); ax.axis('off')
    ax = fig.add_subplot(grid[4, :split]); ax.imshow(session.he); ax.axis('off'); ax.set_title('Final pseudo-H&E')
    # Display one native high-C1 patch without reading any TIFF a second time.
    c1 = session.previews['05_normalized'][1]
    # Native normalized image determines the detail location, not the gain field.
    sm = ndi.gaussian_filter(c1, 2) if c1.size else c1
    cy, cx = np.unravel_index(np.argmax(sm), sm.shape)
    cy, cx = cy * session.stride, cx * session.stride
    crop = (slice(max(0, cy-256), min(session.pair[0].shape[0], cy+256)),
            slice(max(0, cx-256), min(session.pair[0].shape[1], cx+256)))
    from .render import render_pseudo_he
    detail = render_pseudo_he([im[crop] for im in session.pair], cfg=session.cfg.pseudo_he, already_normalized=True)
    ax = fig.add_subplot(grid[4, split:]); ax.imshow(detail); ax.axis('off'); ax.set_title('Native high-C1 detail')
    fig.suptitle(f'{stack_id} | Z{session.z} | V8 single-layer inspection | Shared raw gray windows', fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, .97))
    return fig

LABELS = {'v6': 'V6 baseline', 'v8': 'V8 independent distance correction'}
COLORS = {'v6': 'tab:blue', 'v8': 'tab:red', 'before': 'tab:gray'}


def step_comparison(before, after, title):
    """Use the input P99.5 window for both columns, including negative-to-zero display."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for c in (0, 1):
        limit = upper(before[c])
        for j, pair in enumerate((before, after)):
            axes[c, j].imshow(pair[c], cmap='gray', vmin=0, vmax=limit)
            axes[c, j].set_title(f'C{c} | {"Before" if j == 0 else title} | shared 0-{limit:.4g}')
            axes[c, j].axis('off')
    fig.tight_layout()
    return fig


def geometry_figure(geometry):
    """Show intensity, filled regions and exterior distances on the same working grid."""
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    axes[0].imshow(geometry['work'][1], cmap='gray', vmin=0, vmax=upper(geometry['work'][1]))
    labels = geometry['labels']
    if labels.any(): axes[0].contour(labels > 0, levels=[.5], colors='cyan', linewidths=.6)
    axes[0].set_title('C1 and shared outer boundary')
    axes[1].imshow(np.ma.masked_where(labels == 0, labels), cmap='tab20', interpolation='nearest')
    axes[1].set_title('Disconnected tissue regions')
    d = np.ma.masked_where(labels == 0, geometry['distance_um'])
    im = axes[2].imshow(d, cmap='viridis'); fig.colorbar(im, ax=axes[2], label='Distance (um)')
    if labels.any() and d.max() > 100:
        axes[2].contour(d, levels=np.arange(100, float(d.max()), 100), colors='white', linewidths=.4)
    axes[2].set_title('Outer-boundary distance and contours')
    for ax in axes: ax.axis('off')
    fig.tight_layout()
    return fig


def normalization_comparison(before, after, windows):
    """Equivalent display windows under U=(S-low)/(high-low)."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for c, (low, high) in enumerate(windows):
        axes[c, 0].imshow(before[c], cmap='gray', vmin=low, vmax=high)
        axes[c, 1].imshow(after[c], cmap='gray', vmin=0, vmax=1)
        axes[c, 0].set_title(f'C{c} | Aligned | {low:.4g}-{high:.4g}')
        axes[c, 1].set_title(f'C{c} | Normalized | 0-1')
        for ax in axes[c]: ax.axis('off')
    fig.tight_layout()
    return fig


def upper(image):
    pos = image[np.isfinite(image) & (image > 0)]
    return float(np.percentile(pos, 99.5)) if pos.size else 1.0


def stage_figure(pair, title, uppers=None, lower=0.0):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for c, image in enumerate(pair):
        up = uppers[c] if uppers else upper(image)
        axes[c].imshow(image, cmap='gray', vmin=lower, vmax=up)
        axes[c].set_title(f'C{c} | {title} | display {lower:.4g}-{up:.4g}'); axes[c].axis('off')
    fig.tight_layout()
    return fig


def haze_diagnostic_figure(work_c1, labels, distance, constant, percentile, d_max=1200.0, bin_um=25.0):
    """C1 low percentiles and median vs distance (all tissue, pre-haze) with the chosen constant."""
    sel = (labels > 0) & np.isfinite(work_c1)
    d, v = distance[sel], work_c1[sel]
    edges = np.arange(0, d_max + bin_um, bin_um)
    x = (edges[:-1] + edges[1:]) / 2
    stats = {q: [] for q in (5, 10, 50)}
    for lo, hi in zip(edges[:-1], edges[1:]):
        vv = v[(d >= lo) & (d < hi)]
        for q in stats:
            stats[q].append(np.percentile(vv, q) if vv.size >= 32 else np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for q, col in zip(stats, ('tab:purple', 'tab:orange', 'k')):
        axes[0].plot(x, stats[q], color=col, label=f'C1 P{q} per distance bin')
    axes[0].axhline(constant, color='tab:red', ls='--', label=f'Haze constant = P{percentile:g} of tissue = {constant:.0f}')
    axes[0].set_xlabel('Distance to tissue edge (um)'); axes[0].set_ylabel('C1 intensity (post-background)')
    axes[0].set_title('C1 floor vs distance (all tissue regions, before haze)'); axes[0].legend(fontsize=8); axes[0].grid(alpha=.3)
    h, b = np.histogram(v, bins=400, range=(np.percentile(v, 0.1), np.percentile(v, 99.5)))
    axes[1].plot((b[:-1] + b[1:]) / 2, h, color='k')
    axes[1].axvline(constant, color='tab:red', ls='--', label='Haze constant')
    axes[1].set_xlabel('C1 intensity'); axes[1].set_ylabel('Pixel count (working grid)')
    axes[1].set_title('C1 histogram in tissue (before haze)'); axes[1].legend(fontsize=8)
    fig.tight_layout()
    return fig


def gain_figure(branches):
    names = list(branches)
    fig, axes = plt.subplots(2, len(names), figsize=(6.5 * len(names), 10), squeeze=False)
    for c in (0, 1):
        for j, m in enumerate(names):
            maps = branches[m]['maps']
            g = np.where(maps['labels'] > 0, maps['gains'][c], np.nan)
            im = axes[c, j].imshow(np.log2(g), cmap='RdBu_r', vmin=-1, vmax=1)
            axes[c, j].set_title(f'{LABELS[m]} | C{c} | log2 gain', fontsize=9); axes[c, j].axis('off')
            fig.colorbar(im, ax=axes[c, j], fraction=0.04)
    fig.tight_layout()
    return fig


def gain_profile_figure(branches, d_max=700.0):
    """Median log2 gain vs distance in the main region (rim dimming depth and width)."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
    for c in (0, 1):
        for m, b in branches.items():
            maps = b['maps']
            x, med = distance_profile(maps['gains'][c], maps, c, d_max=d_max)
            axes[c].plot(x, np.log2(med), color=COLORS[m], label=LABELS[m])
        axes[c].axhline(0, color='k', lw=.8)
        axes[c].set_xlabel('Distance to tissue edge (um)'); axes[c].set_ylabel('Median log2 gain')
        axes[c].set_title(f'C{c} | distance gain vs distance (main region)'); axes[c].legend(fontsize=8); axes[c].grid(alpha=.3)
    fig.tight_layout()
    return fig


def curve_figure(series, title, d_max=None, ylabel='Median intensity'):
    """series: {label: (branch, key, color, ls)}; full distance range unless d_max is given."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for c in (0, 1):
        ax = axes[c]
        for label, (b, key, col, ls) in series.items():
            x, y = distance_profile(b[key][c], b['maps'], c, d_max=d_max)
            ax.plot(x, y, color=col, ls=ls, lw=1.8, label=label)
        for lo, hi, col in [(30, 200, 'tab:orange'), (100, 350, 'tab:purple')]:
            ax.axvspan(lo, hi, color=col, alpha=0.06)
        ax.set_xlabel('Distance to tissue edge (um)'); ax.set_ylabel(ylabel)
        ax.set_title(f'C{c} | {title} | main region'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def histogram_figure(branches, cfg):
    names = list(branches)
    fig, axes = plt.subplots(2, len(names), figsize=(6.5 * len(names), 9), squeeze=False)
    for j, m in enumerate(names):
        b = branches[m]
        for c in (0, 1):
            ax = axes[c, j]
            for label, values, col in [('Before', b['samples'][c], 'tab:orange'),
                                       ('Aligned', b['samples'][c] * b['scales'][c], 'tab:green')]:
                h = log_histogram(values, cfg.domain_align.hist_log10_range, cfg.domain_align.hist_bins)
                ax.plot(h['centers'], h['density'], color=col, label=label)
            h = b['reference']['channels'][c]['log_histogram']
            ax.plot(h['centers'], h['density'], color='tab:blue', label=f'Reference domain ({m})')
            ax.axvline(np.log10(b['reference']['channels'][c]['anchor']), color='tab:blue', ls=':')
            ax.set_xlim(0.5, 4.8)
            ax.set_title(f'{LABELS[m]} | C{c} | scale={b["scales"][c]:.4g}', fontsize=9)
            ax.set_xlabel('log10 intensity'); ax.set_ylabel('Probability density'); ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def pair_compare_figure(branches, stage_key, title, normalized=True):
    names = list(branches)
    fig, axes = plt.subplots(2, len(names), figsize=(6.5 * len(names), 10), squeeze=False)
    for c in (0, 1):
        up = 1.0 if normalized else max(upper(branches[m]['previews'][stage_key][c]) for m in names)
        for j, m in enumerate(names):
            axes[c, j].imshow(branches[m]['previews'][stage_key][c], cmap='gray', vmin=0, vmax=up)
            axes[c, j].set_title(f'{LABELS[m]} | C{c} | {title} | 0-{up:.3g}', fontsize=9); axes[c, j].axis('off')
    fig.tight_layout()
    return fig


def he_figure(branches, key='he_preview', title='Pseudo-H&E'):
    names = list(branches)
    fig, axes = plt.subplots(1, len(names), figsize=(7.5 * len(names), 7), squeeze=False)
    for j, m in enumerate(names):
        axes[0, j].imshow(branches[m][key]); axes[0, j].axis('off')
        axes[0, j].set_title(f'{LABELS[m]} | {title}', fontsize=10)
    fig.tight_layout()
    return fig


def crop_box_figure(he, box, stride, title):
    (y0, y1), (x0, x1) = box
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(he); ax.axis('off')
    ax.add_patch(plt.Rectangle((x0 / stride, y0 / stride), (x1 - x0) / stride, (y1 - y0) / stride,
                               fill=False, ec='yellow', lw=2))
    ax.set_title(title)
    fig.tight_layout()
    return fig
