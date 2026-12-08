"""Result presentation shared by the workstation summary and notebook."""
import numpy as np
import matplotlib.pyplot as plt
from .core.litscan_preprocess_histogram_align import log_histogram

def stage_figure(pair, title):
    fig, axes = plt.subplots(1,2,figsize=(13,5))
    for c, image in enumerate(pair):
        pos = image[np.isfinite(image)&(image>0)]
        upper = 1. if title.startswith('06_') else (float(np.percentile(pos,99.5)) if pos.size else 1.)
        axes[c].imshow(image,cmap='gray',vmin=0,vmax=upper)
        axes[c].set_title(f'C{c} | {title} | display 0–{upper:.4g}')
        axes[c].axis('off')
    fig.tight_layout()
    return fig

def draw_histogram(ax, session, c):
    for label, values, color in [('Before',session.samples[c],'tab:orange'),
                                 ('Aligned',session.samples[c]*session.scales[c],'tab:green')]:
        h = log_histogram(values,session.cfg.domain_align.hist_log10_range,session.cfg.domain_align.hist_bins)
        ax.plot(h['centers'],h['density'],color=color,label=label)
    ref = session.reference['channels'][c]
    h = ref['log_histogram']; ax.plot(h['centers'],h['density'],color='tab:blue',label='21592F reference')
    if c == 1:
        for profile,color,label in [(session.profile,'tab:orange','Source fit'),(session.reference,'tab:blue','Reference fit')]:
            fit = profile['channels'][c]['peak_fit']; p=fit['selected']
            x = np.linspace(*p['fit_range_log10'],100)
            y = p['baseline']+p['amplitude']*np.exp(-.5*((x-p['mu_log10'])/p['sigma_log10'])**2)
            counts=np.asarray(fit['histogram_counts']); centers=np.asarray(fit['histogram_centers'])
            y /= counts.sum()*(centers[1]-centers[0])
            ax.plot(x,y,'--',color=color,label=label)
            ax.axvline(p['mu_log10'],color=color,ls=':',alpha=.7)
    ax.set_title(f'C{c} | scale={session.scales[c]:.4g} | '+session.profile['channels'][c]['anchor_type'])
    ax.set_xlabel('log10 intensity'); ax.set_ylabel('Probability density'); ax.legend(fontsize=8)

def summary_figure(session, stack_id):
    stages=list(session.previews)
    fig=plt.figure(figsize=(28,16)); grid=fig.add_gridspec(4,len(stages),height_ratios=[1,1,1.25,1.8])
    for c in (0,1):
        raw=session.previews['00_raw'][c]; pos=raw[raw>0]
        upper=float(np.percentile(pos,99.5)) if pos.size else 1.
        for j,name in enumerate(stages):
            image=session.previews[name][c]
            ax=fig.add_subplot(grid[c,j]); ax.imshow(image,cmap='gray',vmin=0,vmax=1 if name==session.normalized_stage else upper)
            ax.set_title(f'C{c} | {name}\n0–{1 if name==session.normalized_stage else upper:.4g}',fontsize=9); ax.axis('off')
    split=len(stages)//2
    for c,sl in enumerate((slice(0,split),slice(split,len(stages)))):
        draw_histogram(fig.add_subplot(grid[2,sl]),session,c)
    if session.cfg.correction_method == 'e6_v1':
        method = 'E6 v1' if session.cfg.contour_gain.enabled else 'E6 v1 bypassed'
    else:
        method = 'E6' if session.cfg.correction_method == 'e6' and session.cfg.contour_gain.enabled else 'V6'
    for sl,image,title in [(slice(0,split),session.p95_control_he(),'P95 anchor control | same upstream and H&E settings'),
                            (slice(split,len(stages)),session.he,f'{method} | rightmost fitted C1 peak')]:
        ax=fig.add_subplot(grid[3,sl]); ax.imshow(image); ax.set_title(title); ax.axis('off')
    fig.suptitle(f'{stack_id} | Z{session.z} | Single-layer inspection | Raw through H&E | Shared raw gray windows',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.97))
    return fig
