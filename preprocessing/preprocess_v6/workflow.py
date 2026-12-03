"""Stateful single-layer workflow used by both the notebook and workstation runner."""
import gc
import hashlib
import json
from pathlib import Path
import numpy as np
import tifffile
from .config import PipelineConfig, PACKAGE_ROOT
from .io_utils import dump_json, save_pair
from .seam import correct_seam_pair
from .background import subtract_background_pair, subtract_c1_haze_pair
from .contour_gain import correct_contour_gain_pair
from .domain_align import sample_pair, foreground_mask, fit_profile, align_pair, alignment_scales
from .normalize_he import normalize_pair, reference_windows, render_pseudo_he

class LayerSession:
    """One native layer in memory; only small stage previews are retained."""
    def __init__(self, volume, z, decision, output, cfg=None):
        self.volume, self.z, self.decision = volume, int(z), decision
        self.cfg = cfg or PipelineConfig()
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.stride = max(1, int(np.ceil(max(volume.shape_yx)/1200)))
        self.pair = [volume.read(z,c) for c in (0,1)]
        self.previews, self.paths = {}, {}
        self.details = dict(z=int(z), input_path=str(volume.path), pixel_um=volume.pixel_um,
                            config=self.cfg.to_dict(), scope='single_layer_inspection_not_full_stack')
        self.record('00_raw')

    def record(self, name):
        self.paths[name] = save_pair(self.output, name, self.pair, self.volume.pixel_um, self.z)
        self.previews[name] = [np.asarray(im[::self.stride,::self.stride], np.float32).copy() for im in self.pair]
        self.details['stage_paths'] = self.paths
        dump_json(self.output/'run.json', self.details)
        gc.collect()
        return self.previews[name]

    def seam(self):
        self.pair, self.details['seam'] = correct_seam_pair(self.pair, self.volume.pixel_um,
                                                          decision=self.decision, cfg=self.cfg.seam)
        return self.record('01_seam')

    def background(self):
        self.pair, self.details['background'] = subtract_background_pair(self.pair, self.volume.pixel_um, self.cfg.background)
        return self.record('02_background')

    def distance(self):
        self.pair, self.maps, self.details['distance'] = correct_contour_gain_pair(self.pair, self.volume.pixel_um, self.cfg.contour_gain)
        return self.record('03_distance')

    def haze(self):
        self.pair, self.details['c1_haze'] = subtract_c1_haze_pair(self.pair, self.volume.pixel_um, self.cfg.c1_haze)
        self.samples = sample_pair(self.pair, foreground_mask(self.maps), self.maps['stride'], self.cfg.domain_align)
        self.profile = fit_profile(self.samples, self.cfg.domain_align, self.cfg.normalize)
        self.details['source_profile'] = self.profile
        return self.record('04_c1_haze')

    def align(self, reference):
        self.reference = reference
        self.pair, self.scales = align_pair(self.pair, self.profile, reference)
        self.details.update(alignment_scales=self.scales, reference=reference.get('reference_file'),
                            reference_preparation_key=reference.get('preparation_key'))
        return self.record('05_aligned')

    def normalize(self):
        self.windows = reference_windows(self.reference)
        self.pair = normalize_pair(self.pair, self.windows, clip=self.cfg.normalize.clip)
        self.details['normalization_windows'] = self.windows
        return self.record('06_normalized')

    def render(self):
        path = self.output/f'z{self.z:04d}_07_pseudo_he.tif'
        rgb = tifffile.memmap(path, shape=(*self.pair[0].shape,3), dtype='uint8', bigtiff=True, photometric='rgb',
                              metadata=dict(axes='YXS', pixel_um=self.volume.pixel_um, z=self.z),
                              resolution=(10000/self.volume.pixel_um,)*2, resolutionunit='CENTIMETER')
        for y in range(0,self.pair[0].shape[0],192):
            rgb[y:y+192] = render_pseudo_he([im[y:y+192] for im in self.pair], cfg=self.cfg.pseudo_he, already_normalized=True)
        rgb.flush()
        self.he = rgb[::self.stride,::self.stride].copy()
        rgb._mmap.close()
        self.details['he_tiff'] = str(path)
        dump_json(self.output/'run.json',self.details)
        return self.he

    def p95_control_he(self):
        """Same upstream pixels/reference windows; change only the C1 anchor to P95."""
        scales = alignment_scales(self.profile,self.reference)
        scales[1] = self.reference['channels'][1]['p95']/self.profile['channels'][1]['p95']
        pair = [im*np.float32(scales[c]) for c,im in enumerate(self.previews['04_c1_haze'])]
        normalized = normalize_pair(pair, self.windows, clip=self.cfg.normalize.clip)
        return render_pseudo_he(normalized, cfg=self.cfg.pseudo_he, already_normalized=True)

def preparation_key(cfg):
    names = ('seam.py','foreground.py','background.py','contour_gain.py','domain_align.py','normalize_he.py','workflow.py')
    data = cfg.to_dict(); data.pop('pseudo_he')
    return hashlib.sha256((json.dumps(data,sort_keys=True)+''.join((PACKAGE_ROOT/n).read_text(encoding='utf-8') for n in names)).encode()).hexdigest()
