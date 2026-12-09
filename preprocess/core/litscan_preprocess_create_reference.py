"""Build the existing 21592F reference with exactly the target preprocessing stages."""
import gc
import hashlib
import json
from pathlib import Path
from uuid import uuid4
import numpy as np
from ..config.litscan_preprocess_config import PACKAGE_ROOT, PipelineConfig
from ..io.litscan_preprocess_io import StitchedVolume
from ..io.litscan_preprocess_artifacts import dump_json
from .litscan_preprocess_histogram_align import fit_profile

def ensure_reference(input_path, decision, folder, cfg=None, z_indices=(150,218,240), *, prepare_layer, warning_folder=None):
    cfg = cfg or PipelineConfig()
    volume = StitchedVolume(str(input_path))
    # Include input, Z and manual decision: do not reuse a reference from another geometry.
    import hashlib
    signature = hashlib.sha256((preparation_key(cfg)+str(volume.path)+json.dumps(decision,sort_keys=True)+str(tuple(z_indices))).encode()).hexdigest()
    folder = Path(folder); folder.mkdir(parents=True,exist_ok=True)
    path = folder/f'reference_21592F_{signature[:12]}.json'
    if path.exists():
        profile = json.loads(path.read_text(encoding='utf-8'))
        if not profile.get('warnings'):
            profile['reference_file'] = str(path)
            return profile
    samples, layers = [[],[]], []
    build_folder = folder / f'layers_{signature[:12]}_{uuid4().hex}'
    for z in z_indices:
        print(f'BUILD REFERENCE 21592F Z{z}',flush=True)
        session = prepare_layer(volume,z,decision,build_folder/f'z{z:04d}',cfg)
        for c in (0,1): samples[c].append(session.samples[c])
        layers.append(session.details)
        del session; gc.collect()
    profile = fit_profile([np.concatenate(s) for s in samples],cfg.domain_align,cfg.normalize)
    warnings = [dict(z=layer['z'], **warning) for layer in layers for warning in layer.get('warnings', [])]
    if warnings:
        warning_folder = Path(warning_folder) if warning_folder is not None else folder / f'uncached_{uuid4().hex}'
        path = warning_folder / f'reference_21592F_{signature[:12]}.json'
    profile.update(input_path=str(volume.path), selected_z=list(z_indices), preparation_key=preparation_key(cfg),
                   signature=signature, config=cfg.to_dict(), layers=layers,
                   reference_file=str(path), scope='three_reference_layers_not_whole_volume', warnings=warnings)
    dump_json(path,profile)
    return profile


def preparation_key(cfg):
    names = ('core/litscan_preprocess_seam.py', 'core/litscan_preprocess_foreground.py', 'core/litscan_preprocess_subtract_bg.py', 'core/litscan_preprocess_background_utils.py', 'core/litscan_preprocess_rollingball.py', 'core/litscan_preprocess_custom_steps.py', 'core/litscan_preprocess_distance_map.py', 'core/litscan_preprocess_histogram_align.py', 'io/litscan_preprocess_io.py', 'litscan_preprocess_pipeline.py', 'core/litscan_preprocess_create_reference.py')
    data = cfg.to_dict(); data.pop('pseudo_he')
    if cfg.correction_method == 'rim':
        names += ('core/litscan_preprocess_distance_map_rim.py',)
    else:
        data.pop('rim')
    if cfg.correction_method in ('e6', 'e6_v1'):
        names += ('core/litscan_preprocess_distance_map_e6.py',)
        if cfg.correction_method == 'e6_v1':
            names += ('core/litscan_preprocess_distance_map_e6_v1.py',)
    else:
        data.pop('e6')
    sources = [PACKAGE_ROOT / name for name in names]
    sources.append(PACKAGE_ROOT.parent / 'common' / 'data' / 'litscan_tiff_pages.py')
    return hashlib.sha256((json.dumps(data,sort_keys=True)+''.join(source.read_text(encoding='utf-8') for source in sources)).encode()).hexdigest()
