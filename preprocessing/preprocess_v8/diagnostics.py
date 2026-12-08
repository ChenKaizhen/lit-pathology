"""Descriptive radial plots; not biological quality criteria."""
import numpy as np

def distance_profile(work, maps, c, bin_um=10.0, d_max=None):
    labels, d = maps['labels'], maps['distance_um']
    valid = (labels == main_region(labels)) & maps['foreground'][c] & np.isfinite(work) & (work > 0)
    d_max = float(d[valid].max()) if d_max is None else d_max
    edges = np.arange(0, d_max + bin_um, bin_um)
    idx = np.digitize(d[valid], edges) - 1
    values = work[valid]
    med = np.array([np.median(values[idx == i]) if np.sum(idx == i) >= 32 else np.nan for i in range(len(edges) - 1)])
    return (edges[:-1] + edges[1:]) / 2, med

def main_region(labels):
    counts = np.bincount(labels.ravel())
    return int(counts[1:].argmax() + 1) if counts.size > 1 else 0
