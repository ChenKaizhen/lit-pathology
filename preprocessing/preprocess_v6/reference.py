"""Build the existing 21592F reference with exactly the target preprocessing stages."""
import gc
import json
from pathlib import Path
import numpy as np
from .config import PACKAGE_ROOT, PipelineConfig
from .io_utils import StitchedVolume, dump_json
from .seam import load_seam_decision
from .workflow import LayerSession, preparation_key
from .domain_align import fit_profile

def ensure_reference(input_path, decision, folder, cfg=None, z_indices=(150,218,240)):
    cfg = cfg or PipelineConfig()
    volume = StitchedVolume(str(input_path))
    # Include input, Z and manual decision: do not reuse a reference from another geometry.
    import hashlib
    signature = hashlib.sha256((preparation_key(cfg)+str(volume.path)+json.dumps(decision,sort_keys=True)+str(tuple(z_indices))).encode()).hexdigest()
    folder = Path(folder); folder.mkdir(parents=True,exist_ok=True)
    path = folder/f'reference_21592F_{signature[:12]}.json'
    if path.exists():
        profile = json.loads(path.read_text(encoding='utf-8'))
        profile['reference_file'] = str(path)
        return profile
    samples, layers = [[],[]], []
    for z in z_indices:
        print(f'BUILD REFERENCE 21592F Z{z}',flush=True)
        session = LayerSession(volume,z,decision,folder/f'layers_{signature[:12]}'/f'z{z:04d}',cfg)
        for method in (session.seam,session.background,session.distance,session.haze): method()
        for c in (0,1): samples[c].append(session.samples[c])
        layers.append(session.details)
        del session; gc.collect()
    profile = fit_profile([np.concatenate(s) for s in samples],cfg.domain_align,cfg.normalize)
    profile.update(input_path=str(volume.path), selected_z=list(z_indices), preparation_key=preparation_key(cfg),
                   signature=signature, config=cfg.to_dict(), layers=layers,
                   reference_file=str(path), scope='three_reference_layers_not_whole_volume')
    dump_json(path,profile)
    return profile
