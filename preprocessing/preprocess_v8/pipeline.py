"""Reference construction using the same preprocessing modules as target stacks."""
import gc, hashlib, json
from pathlib import Path
import numpy as np
from .common.io_utils import StitchedVolume, dump_json
from .config import PipelineConfigV8, PACKAGE_ROOT
from .foreground import region_geometry
from .seam import correct_seam_pair
from .background import subtract_background_pair
from .haze import subtract_c1_constant
from .contour_gain import correct_contour_gain_pair
from .domain_align import sample_pair, foreground_mask, fit_profile

def preparation_key(cfg):
    config=cfg.to_dict(); config.pop('pseudo_he')
    files=sorted(PACKAGE_ROOT.glob('*.py'))+sorted((PACKAGE_ROOT/'common').glob('*.py'))
    return hashlib.sha256((json.dumps(config,sort_keys=True)+''.join(p.read_text(encoding='utf-8') for p in files)).encode()).hexdigest()

def work_of(pair, maps):
    stride, (h, w) = maps['stride'], maps['labels'].shape
    return [np.asarray(im[::stride, ::stride], np.float32)[:h, :w] for im in pair]

def geometry_step(bg_pair, pixel_um, cfg):
    """Tissue mask, regions and distance map from the post-background, pre-haze pair (same as V6)."""
    return region_geometry(bg_pair, pixel_um, cfg.contour_gain)

def haze_step(bg_pair, geometry, cfg, stride_display=None):
    pair, info = subtract_c1_constant(bg_pair, geometry, cfg.c1_haze)
    branch = dict(pair=pair, haze=info, previews={})
    if stride_display:
        branch['previews']['03_haze'] = preview(pair, stride_display)
    return branch

def distance_step(branch, pixel_um, cfg, geometry, stride_display=None):
    """V8 distance correction on the haze-subtracted pair; then source histogram profile."""
    before = branch['pair']
    out, maps, details = correct_contour_gain_pair(before, pixel_um, cfg.contour_gain, geometry=geometry)
    branch.update(before_work=work_of(before, maps), pair=out, maps=maps, details=details)
    branch['after_work'] = work_of(out, maps)
    gc.collect()
    branch['samples'] = sample_pair(out, foreground_mask(maps), maps['stride'], cfg.domain_align)
    branch['profile'] = fit_profile(branch['samples'], cfg.domain_align, cfg.normalize)
    if stride_display:
        branch['previews']['04_distance'] = preview(out, stride_display)
    return branch

def run_to_profile(bg_pair, pixel_um, cfg):
    geometry = geometry_step(bg_pair, pixel_um, cfg)
    return distance_step(haze_step(bg_pair, geometry, cfg), pixel_um, cfg, geometry)

def ensure_reference(input_path, decision, folder, cfg=None, z_indices=None):
    """reference reference prepared with exactly the V8 stages (cached by code + config hash)."""
    if not z_indices: raise ValueError('Provide reference Z indices explicitly')
    cfg = cfg or PipelineConfigV8()
    volume = StitchedVolume(str(input_path))
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    sig = hashlib.sha256((preparation_key(cfg) + str(volume.path) + json.dumps(decision, sort_keys=True)
                          + str(tuple(z_indices))).encode()).hexdigest()
    path = folder / f'reference_v8_{sig[:12]}.json'
    if path.exists():
        ref = json.loads(path.read_text(encoding='utf-8')); ref['reference_file'] = str(path)
        return ref
    samples, constants = [[], []], []
    for z in z_indices:
        print(f'BUILD V8 REFERENCE reference Z{z}', flush=True)
        bg_pair, _, _ = upstream(volume, z, decision, cfg)
        branch = run_to_profile(bg_pair, volume.pixel_um, cfg)
        constants.append(branch['haze']['constant'])
        for c in (0, 1): samples[c].append(branch['samples'][c])
        del branch, bg_pair; gc.collect()
    profile = fit_profile([np.concatenate(s) for s in samples], cfg.domain_align, cfg.normalize)
    profile.update(input_path=str(volume.path), selected_z=list(z_indices), method='v8', haze_constants=constants,
                   preparation_key=preparation_key(cfg), signature=sig, config=cfg.to_dict(),
                   reference_file=str(path), scope='selected_reference_layers_not_whole_volume')
    dump_json(path, profile)
    return profile

def preview(pair, stride):
    return [np.asarray(im[::stride, ::stride], np.float32).copy() for im in pair]

def display_stride(volume):
    return max(1, int(np.ceil(max(volume.shape_yx) / 1200)))

def upstream(volume, z, decision, cfg):
    """Seam gain and 800 um background surface (identical for every method).

    Returns the native background-subtracted pair plus display previews of raw/seam/background.
    """
    stride = display_stride(volume)
    pair = [volume.read(z, c) for c in (0, 1)]
    previews = {'00_raw': preview(pair, stride)}
    pair, seam = correct_seam_pair(pair, volume.pixel_um, decision=decision, cfg=cfg.seam)
    previews['01_seam'] = preview(pair, stride)
    pair, bg = subtract_background_pair(pair, volume.pixel_um, cfg.background)
    previews['02_background'] = preview(pair, stride)
    gc.collect()
    return pair, previews, dict(seam=seam, background=bg)
