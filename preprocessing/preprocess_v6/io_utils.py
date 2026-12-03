"""Single-plane TIFF I/O and strip-wise interpolation; raw inputs stay read-only."""
import json
from datetime import datetime
from pathlib import Path
import numpy as np
import tifffile
from scipy import ndimage as ndi
from .volume_io import StitchedVolume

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
