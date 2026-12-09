"""Single-plane TIFF I/O and strip-wise interpolation; raw inputs stay read-only."""
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import tifffile
from scipy.ndimage import sobel

def dump_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(value):
        if isinstance(value, np.ndarray): return value.tolist()
        if isinstance(value, np.generic): return value.item()
        if isinstance(value, Path): return str(value)
        raise TypeError(type(value).__name__)
    path.write_text(json.dumps(data, indent=2, default=convert, allow_nan=False), encoding='utf-8')

def new_run(root, prefix):
    path = Path(root) / (prefix + '_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    path.mkdir(parents=True)
    return path

def save_pair(folder, stage, pair, pixel_um, z):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for c, image in enumerate(pair):
        path = folder / f'z{z:04d}_{stage}_C{c}.tif'
        tifffile.imwrite(path, np.asarray(image, np.float32), bigtiff=True,
                         metadata=dict(axes='YX', pixel_um=pixel_um, z=z, channel=c, stage=stage),
                         resolution=(10000 / pixel_um,) * 2, resolutionunit='CENTIMETER')
        paths.append(str(path))
    return paths

def save_gradient_pair(folder, pair, pixel_um, z, *, strip_rows=192):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for channel, image in enumerate(pair):
        path = folder / f'z{z:04d}_gradient_C{channel}.tif'
        gradient = tifffile.memmap(path, shape=image.shape, dtype='float32', bigtiff=True,
                                  metadata=dict(axes='YX', pixel_um=pixel_um, z=z, channel=channel,
                                                method='sobel_magnitude', units='normalized_intensity_per_um',
                                                boundary='reflect'),
                                  resolution=(10000 / pixel_um,) * 2, resolutionunit='CENTIMETER')
        try:
            for start in range(0, image.shape[0], strip_rows):
                end = min(start + strip_rows, image.shape[0])
                halo_start = max(0, start - 1)
                halo_end = min(image.shape[0], end + 1)
                strip = np.asarray(image[halo_start:halo_end], dtype=np.float32)
                dx = sobel(strip, axis=1, mode='reflect')
                dy = sobel(strip, axis=0, mode='reflect')
                magnitude = np.hypot(dx, dy) / np.float32(8 * pixel_um)
                gradient[start:end] = magnitude[start - halo_start:end - halo_start]
            gradient.flush()
        finally:
            gradient._mmap.close()
        paths.append(str(path))
    return paths
